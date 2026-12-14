"""Higher-order phase field (HO-AT1, HO-AT2): the penalty that ties the auxiliary gradient to grad(phi)."""

import pytest

import femcubes.boundary  # noqa: F401  (registers Boundary:PrescribedValue)
from femcubes.core.mesh.mesh import Mesh
from femcubes.core.params_template import ParamsTemplate
from femcubes.core.physics.physics import Physics
from femcubes.core.solvers.time_solver import TimeSolver
from femcubes.mesh_generators.rectangle import Sample_Parameters
from femcubes.solids.phase_field import PhaseField

ELL = 1.0


def _half_crack_energy(pf_formulation, penalty_factor=None):
    """PRIVATE: crack energy (Crack_Length) of a strip with phi = 1 on its left edge, the symmetry plane of a crack.

    Without driving force, the phase field takes the profile that minimizes the crack energy, so Crack_Length is
    half the energy of a crack of the strip's height: Ly / 2 if the formulation dissipates Gc per unit crack area.
    """
    models = {
        # the AT1 types need phi >= 0, which the smooth penalty keeps (history irreversibility does not)
        "pf": {"Type": PhaseField.MODEL_TYPE, "Material": "Steel",
               "Irreversible_Method": "Penalty" if "AT1" in pf_formulation else "Hist", "CDF_field": "DrivingEnergy"},
        "Crack": {"Type": "Boundary:PrescribedValue", "boundary": "left", "field": "phasefield", "value": 1.0},
    }
    if pf_formulation.startswith("HO"):
        # symmetric profile: zero gradient on the symmetry plane
        models["Symmetry"] = {"Type": "Boundary:PrescribedValue", "boundary": "left", "field": "phasefield_grad_x",
                              "value": 0.0}
    if penalty_factor is not None:
        models["pf"]["Gradient_Penalty_Factor"] = penalty_factor

    class Params(ParamsTemplate):
        MeshType = "Rectangle"
        dim = 2
        Lx = 10.0 * ELL                 # AT2 profiles decay as exp(-x/ell) or (1 + 2x/ell) exp(-2x/ell); AT1 ends by 2.1 ell
        Ly = 0.5 * ELL
        dx = ELL / 8.0
        Global_Measures: dict = {}
        Materials: dict = {"Steel": {"Gc": 1.0, "ell": ELL, "kappa": 1.0e-3, "PF_formulation": pf_formulation}}
        Solution_Steps = {"phasefield": 0}
        Field_Orders = {"phasefield": 2}
        ModelNames: list = list(models)
        Models: dict = models
        start_time = 0.0
        end_time = 1.0
        dt = 1.0
        TimeStepControl = {"Type": "None"}
        rel_tol = 1e-10
        abs_tol = 1e-14
        Plot_Fields: list = []
        Plot_Measures: list = []

    params = Params()
    mesh = Mesh(params)
    mesh.Add_Quadrature_Field("DrivingEnergy", "Crack driving energy", ())
    physics = Physics(mesh, params)
    physics.Initialize_Fields()
    mesh.Zero_Field("DrivingEnergy")
    TimeSolver(params, physics).run()
    return params.Global_Measures["Crack_Length"] / (0.5 * params.Ly)


@pytest.mark.parametrize("pf_formulation", ["AT1", "AT2", "HO-AT1", "HO-AT2"])
def test_a_crack_costs_gc_per_unit_area(pf_formulation):
    # For the AT1 types the smooth irreversibility penalty lets phi dip slightly below 0 (by up to its tolerance,
    # 1e-2) near the edge of the support, which lowers the energy a little further
    tolerance = 0.015 if "AT1" in pf_formulation else 0.01
    assert _half_crack_energy(pf_formulation) == pytest.approx(1.0, abs=tolerance)


def test_a_weak_gradient_penalty_underestimates_the_crack_energy():
    # A penalty as large as the gradient terms leaves q free to depart from grad(phi): the crack is cheaper.
    assert _half_crack_energy("HO-AT2", penalty_factor=1.0) < 0.8


def _phase_field(pf_formulation, order, **settings):
    """PRIVATE: construct the phase-field model on a small rectangle."""
    params = Sample_Parameters()
    params.Materials = {"Ice": {"Gc": 1.0, "ell": 0.25, "kappa": 1.0e-3, "PF_formulation": pf_formulation}}
    params.Field_Orders = {"phasefield": order}
    params.Solution_Steps = {"phasefield": 0}
    params.Models = {"pf": {"Type": PhaseField.MODEL_TYPE, "Material": "Ice", "Irreversible_Method": "Penalty",
                            **settings}}
    return PhaseField("pf", params, Mesh(params))


@pytest.mark.parametrize("pf_formulation", ["HO-AT1", "HO-AT2"])
def test_higher_order_formulations_need_a_quadratic_phase_field(pf_formulation):
    with pytest.raises(ValueError, match="order 2 or more"):
        _phase_field(pf_formulation, 1)
    assert _phase_field(pf_formulation, 2).gradient_penalty_factor == 100.0


@pytest.mark.parametrize("pf_formulation, factor, message", [
    ("AT2", 100.0, "only applies to HO-AT1 and HO-AT2"),
    ("HO-AT2", 0.0, "positive finite"),
    ("HO-AT2", float("inf"), "positive finite"),
])
def test_gradient_penalty_factor_is_validated(pf_formulation, factor, message):
    with pytest.raises(ValueError, match=message):
        _phase_field(pf_formulation, 2, Gradient_Penalty_Factor=factor)
