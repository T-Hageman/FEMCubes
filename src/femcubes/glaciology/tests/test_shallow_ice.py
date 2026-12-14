"""Tests for the shallow-ice, shallow-ice BC and level-set models on a subdomain."""

import numpy as np
import pytest
import ufl
from dolfinx.fem.petsc import assemble_vector
from petsc4py import PETSc

import femcubes.glaciology  # noqa: F401 - ensure model registration
from femcubes.core.mesh.mesh import Mesh
from femcubes.mesh_generators.two_squared import Sample_Parameters
from femcubes.core.physics.physics import Physics
from femcubes.glaciology.level_set import LevelSet
from femcubes.glaciology.shallow_ice import ShallowIce, h_penalty_factor
from femcubes.glaciology.shallow_ice_bc import ShallowIceBC


def _build_left_ice_case(bc_boundary="left", level_set=False, front=False):
    """Return ``(mesh, models)`` with all shallow-ice models on ``domain:left`` (with ``front``, an ice front on "left")."""
    params = Sample_Parameters()
    params.dt = 0.1
    params.gravity = -9.81
    params.Materials = {
        "Ice": {"C_base": 1.0e-4, "Friction_Model": "Weertman", "Front_Ocean_Stress": False},
        "Water": {"Density": 1030.0, "WaterHeight": 0.0},
    }
    params.Solution_Steps = {"v": 0, "h": 1}
    params.Field_Orders = {"v": 1, "h": 0, "Temperature": 1}
    params.Models = {
        "Shallow": {"Type": "Glaciology:ShallowIce", "domain": "domain:left"},
        "Inlet": {"Type": "Glaciology:ShallowIceBC", "boundary": bc_boundary, "h": 100.0, "v_x": 1.0},
    }
    if front:
        params.Models["Front"] = {"Type": "Glaciology:ShallowIceBC", "boundary": "left", "Front_Ocean_Stress": True}
    if level_set:
        params.Solution_Steps["LS"] = 2
        params.Field_Orders["LS"] = 1
        params.Level_Set = {"Transition_Width": 0.1}
        params.Models["Margin"] = {"Type": "Glaciology:LevelSet", "Velocity_Field": "v", "domain": "domain:left"}
    mesh = Mesh(params)
    models = {"Shallow": ShallowIce("Shallow", params, mesh), "Inlet": ShallowIceBC("Inlet", params, mesh)}
    if front:
        models["Front"] = ShallowIceBC("Front", params, mesh)
    if level_set:
        models["Margin"] = LevelSet("Margin", params, mesh)
    mesh.finalize_test_functions()
    return mesh, models


def _residual_sum(mesh, form) -> float:
    residual = assemble_vector(mesh.Compile_Form(form))
    residual.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    return residual.sum()


def test_shallow_ice_fields_only_live_on_its_subdomain():
    mesh, models = _build_left_ice_case(level_set=True)

    for field_name in ("v", "vOld", "h", "hOld", "hOld2", "z", "T", "LS", "LSOld", "LS_phase"):
        assert mesh.Get_Field_Support(field_name).domain_names == ("domain:left",)
    shallow = models["Shallow"]
    for step in (shallow.step_V, shallow.step_H):
        K, F = shallow.assemble_KF(step)
        assert mesh.Compile_Form(K) is not None
        assert mesh.Compile_Form(F) is not None


def test_shallow_ice_thickness_flux_leaves_through_the_subdomain_interface():
    mesh, models = _build_left_ice_case()
    shallow = models["Shallow"]
    shallow.initialize_fields()
    mesh.Constant_Field("h", 2.0)
    mesh.Get_Field("v").x.array.reshape(-1, 2)[:, 0] = 1.0

    _K, F = shallow.assemble_KF(shallow.step_H)

    # Summing over all test functions leaves the net boundary flux of h*v:
    # inflow through "left" balances the outflow through the interface.
    assert _residual_sum(mesh, F) == pytest.approx(0.0, abs=1.0e-10)

    K_v, F_v = shallow.assemble_KF(shallow.step_V)
    assert mesh.Compile_Form(K_v) is not None
    assert mesh.Compile_Form(F_v) is not None


@pytest.mark.parametrize("v_x, inflow", [(0.0, 0.0), (1.0, 100.0), (-1.0, 0.0)])
def test_shallow_ice_bc_lets_the_inflow_thickness_enter_with_the_velocity(v_x, inflow):
    mesh, models = _build_left_ice_case()
    models["Shallow"].initialize_fields()
    mesh.Get_Field("v").x.array.reshape(-1, 2)[:, 0] = v_x
    inlet = models["Inlet"]

    _K, F = inlet.assemble_KF(inlet.step_H)

    # (h_inlet - h) <v.n>_- over the left face of unit length (n = -e_x, h = 0):
    # h_inlet v_x enters where the ice flows in, nothing where it flows out.
    assert _residual_sum(mesh, F) == pytest.approx(-inflow * mesh.params.L, abs=1.0e-10)
    assert inlet.get_bcs_for_field("v")


def test_shallow_ice_bc_rejects_the_removed_thickness_penalty():
    params = Sample_Parameters()
    params.Solution_Steps = {"v": 0, "h": 1}
    params.Models = {"Inlet": {"Type": "Glaciology:ShallowIceBC", "boundary": "left", "h": 100.0, "h_penalty": 1.0}}
    mesh = Mesh(params)

    with pytest.raises(ValueError, match="h_penalty"):
        ShallowIceBC("Inlet", params, mesh)


def test_shallow_ice_bc_rejects_boundaries_outside_the_ice_subdomain():
    _mesh, models = _build_left_ice_case(bc_boundary="right")
    inlet = models["Inlet"]

    with pytest.raises(ValueError, match="cannot act on field 'h'"):
        inlet.assemble_KF(inlet.step_H)


def test_level_set_on_a_subdomain_assembles_and_reinitializes():
    mesh, models = _build_left_ice_case(level_set=True)
    margin = models["Margin"]
    x = ufl.SpatialCoordinate(mesh.mesh)
    mesh.Set_From_Expression("LS", 3.0 * (0.5 - x[0]))
    mesh.Constant_Field("h", 1.0)

    K, F = margin.assemble_KF(margin.step_LS)
    assert mesh.Compile_Form(K) is not None
    assert mesh.Compile_Form(F) is not None

    assert margin.reinitialize()
    LS = mesh.Get_Field("LS")
    coordinates = LS.function_space.tabulate_dof_coordinates()
    # Signed distance to the sampled zero contour x = 0.5 (no longer 3x steeper).
    np.testing.assert_allclose(LS.x.array, 0.5 - coordinates[:, 0], atol=2.0e-2)


def test_shallow_ice_lumped_thickness_terms_assemble_on_its_subdomain():
    mesh, _ = _build_left_ice_case()
    params = mesh.params
    params.ModelNames = ["Shallow", "Inlet"]
    mesh = Mesh(params)
    physics = Physics(mesh, params)
    physics.Initialize_Fields()
    mesh.Constant_Field("hOld", 1.0)
    mesh.Constant_Field("h", 2.0)
    mesh.Get_Field("v").x.array.reshape(-1, 2)[:, 0] = 1.0

    K, F = physics.Get_Kmat_Fvec(physics.models["Shallow"].step_H)

    # Lumped capacity (h - hOld) / dt over the unit-area left square, the
    # inflow h_inlet v_x through the unit-length left face and the outflow
    # h v_x through the interface to the right square.
    assert F.sum() == pytest.approx(1.0 / params.dt - 100.0 + 2.0, rel=1.0e-10)
    assert K.getSize()[0] == F.getSize()


@pytest.mark.parametrize("dt", [0.1, 3.0e6])
def test_shallow_ice_negative_thickness_penalty_is_relative_to_the_capacity(dt):
    mesh, _ = _build_left_ice_case()
    params = mesh.params
    params.dt = dt
    params.ModelNames = ["Shallow"]
    mesh = Mesh(params)
    physics = Physics(mesh, params)
    physics.Initialize_Fields()
    mesh.Constant_Field("hOld", 0.0)
    mesh.Constant_Field("h", -0.01)

    K, F = physics.Get_Kmat_Fvec(physics.models["Shallow"].step_H)

    # Lumped capacity h / dt over the unit-area left square, plus the penalty
    # h_penalty_factor times it, whatever the time step; v = 0.
    assert F.sum() == pytest.approx(-0.01 * (1.0 + h_penalty_factor) / dt, rel=1.0e-10)
    assert K.getDiagonal().sum() == pytest.approx((1.0 + h_penalty_factor) / dt, rel=1.0e-10)


RHO_ICE, RHO_WATER, GRAVITY = 917.0, 1030.0, 9.81


@pytest.mark.parametrize("z, pressure", [
    (10.0, 0.5 * RHO_ICE * GRAVITY * 100.0**2),                                  # grounded, dry bed: no water
    (-200.0, 0.5 * RHO_ICE * GRAVITY * 100.0**2 * (1.0 - RHO_ICE / RHO_WATER)),  # floating
])
def test_shallow_ice_bc_front_ocean_stress_acts_on_its_boundary(z, pressure):
    mesh, models = _build_left_ice_case(front=True)
    models["Shallow"].initialize_fields()
    mesh.Constant_Field("h", 100.0)
    mesh.Constant_Field("z", z)
    front = models["Front"]

    K, F = front.assemble_KF(front.step_V)

    # -P (dv . n) over the left face (n = -e_x, unit length); summing over
    # all test functions adds the two velocity components.
    assert _residual_sum(mesh, F) == pytest.approx(pressure * mesh.params.L, rel=1.0e-10)
    assert K is None


@pytest.mark.parametrize("z, grounded", [(10.0, 1.0), (-200.0, 0.0)])
def test_shallow_ice_grounded_field_and_global_measures(z, grounded):
    mesh, models = _build_left_ice_case()
    mesh.params.Global_Measures = {}
    shallow = models["Shallow"]
    shallow.initialize_fields()
    mesh.Constant_Field("h", 50.0)
    mesh.Constant_Field("z", z)
    mesh.Get_Field("v").x.array.reshape(-1, 2)[:, 0] = 1.0

    shallow.commit()
    shallow.Update_Global_Measures()
    models["Inlet"].Update_Global_Measures()

    np.testing.assert_allclose(mesh.Get_Field("grounded").x.array, grounded)
    measures = mesh.params.Global_Measures
    assert measures["Shallow_Volume"] == pytest.approx(50.0, rel=1.0e-10)
    assert measures["Shallow_Grounded_Area"] == pytest.approx(grounded, abs=1.0e-10)
    assert measures["Shallow_Floating_Area"] == pytest.approx(1.0 - grounded, abs=1.0e-10)
    # h_inlet v enters through "left", h v leaves through the interface to the right square.
    assert measures["Inlet_Inflow"] == pytest.approx(100.0, rel=1.0e-10)
    assert measures["Shallow_Outflow"] == pytest.approx(50.0, rel=1.0e-10)
    assert "Shallow_Inflow" not in measures
