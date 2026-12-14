"""Tests for the AppliedTorsion boundary model."""

import numpy as np
import pytest
from dolfinx.fem.petsc import assemble_matrix

from femcubes.boundary.torsion import AppliedTorsion


def test_torsion_uses_mesh_boundary_integrator(
    boundary_model_mesh, BoundaryModel_Test_Params, monkeypatch
):
    params = BoundaryModel_Test_Params
    params.t = 0.0
    params.dt = 0.1
    params.Solution_Steps = {"u": 1}
    params.Models = {
        "Twist": {
            "boundary": "left",
            "plane": "xy",
            "rate": 0.5,
            "Dummy": 10.0,
        }
    }

    model = AppliedTorsion("Twist", params, boundary_model_mesh)
    original = boundary_model_mesh.get_Boundary_Integrator
    calls = []

    def _wrapped_integrator():
        calls.append(True)
        return original()

    monkeypatch.setattr(boundary_model_mesh, "get_Boundary_Integrator", _wrapped_integrator)

    model.assemble_KF(model.step)

    assert len(calls) == 1


def test_torsion_acts_on_a_subdomain_field(subdomain_boundary_mesh, SubdomainBoundary_Test_Params):
    params = SubdomainBoundary_Test_Params
    params.Models = {
        "Twist": {"boundary": "left", "plane": "xy", "rate": 0.5, "Dummy": 10.0, "domain": "domain:left"},
        "Outside": {"boundary": "top", "plane": "xy", "rate": 0.5, "Dummy": 10.0},
    }

    model = AppliedTorsion("Twist", params, subdomain_boundary_mesh)
    tangent, residual = model.assemble_KF(model.step)
    stiffness = assemble_matrix(subdomain_boundary_mesh.Compile_Form(tangent))
    stiffness.assemble()

    # The penalty stiffness integrates to Dummy * |left| per component.
    total = subdomain_boundary_mesh.mesh.comm.allreduce(stiffness.getValuesCSR()[2].sum())
    assert total == pytest.approx(2 * 10.0 * 1.0)
    subdomain_boundary_mesh.Compile_Form(residual)
    with pytest.raises(ValueError, match="cannot act on field 'u'"):
        outside = AppliedTorsion("Outside", params, subdomain_boundary_mesh)
        outside.assemble_KF(outside.step)


def test_torsion_measures_torque_of_penalty_traction(boundary_model_mesh, BoundaryModel_Test_Params):
    params = BoundaryModel_Test_Params
    params.t = 0.0
    params.dt = 0.1
    params.Global_Measures = {}
    params.Solution_Steps = {"u": 1}
    params.Models = {"Twist": {"boundary": "left", "plane": "xy", "rate": 0.5, "Dummy": 10.0}}

    model = AppliedTorsion("Twist", params, boundary_model_mesh)
    model.Update_Global_Measures()

    # u = 0 on x = 0, 0 <= y <= 2: the traction is D * u_target, its torque D sin(omega) * int y^2 dy.
    omega = 0.5 * 0.1
    assert params.Global_Measures["Twist_Angle"] == pytest.approx(omega)
    assert params.Global_Measures["Twist_Torque"] == pytest.approx(10.0 * np.sin(omega) * 8.0 / 3.0)


def _torsion_with_cutoff(params, mesh, cutoff=0.2):
    """PRIVATE: An AppliedTorsion with ``Torque_Cutoff`` at t = 100, dt = 1 and end_time = 250."""
    params.t = 100.0
    params.dt = 1.0
    params.end_time = 250.0
    params.Global_Measures = {}
    params.Solution_Steps = {"u": 1}
    params.Models = {"Twist": {"boundary": "left", "plane": "xy", "rate": 0.5, "Dummy": 10.0, "Torque_Cutoff": cutoff}}
    return AppliedTorsion("Twist", params, mesh)


def test_torsion_commit_adjusts_end_time_around_torque_cutoff(boundary_model_mesh, BoundaryModel_Test_Params):
    params = BoundaryModel_Test_Params
    model = _torsion_with_cutoff(params, boundary_model_mesh)

    params.Global_Measures["Twist_Torque"] = 10.0
    model.commit()
    assert params.Global_Measures["Twist_Torque_max"] == 10.0
    assert params.end_time == 250.0

    params.Global_Measures["Twist_Torque"] = 1.0
    model.commit()
    assert params.end_time == 151.0

    # A reversed torque (rebound) is still a dropped torque, whatever its size
    params.Global_Measures["Twist_Torque"] = -5.0
    model.commit()
    assert params.end_time == 151.0
    assert params.Global_Measures["Twist_Torque_max"] == 10.0

    params.Global_Measures["Twist_Torque"] = 5.0
    model.commit()
    assert params.end_time == 250.0


def test_torsion_torque_cutoff_does_not_depend_on_time_step(boundary_model_mesh, BoundaryModel_Test_Params):
    params = BoundaryModel_Test_Params
    model = _torsion_with_cutoff(params, boundary_model_mesh)
    params.Global_Measures["Twist_Torque"] = 10.0
    model.commit()

    params.dt = 1.0e-6
    params.Global_Measures["Twist_Torque"] = 1.0
    model.commit()
    assert params.end_time == pytest.approx(100.0 + 51.0e-6)


def test_torsion_without_cutoff_keeps_end_time(boundary_model_mesh, BoundaryModel_Test_Params):
    params = BoundaryModel_Test_Params
    model = _torsion_with_cutoff(params, boundary_model_mesh)
    model.torque_cutoff = None
    for torque in (10.0, 0.1):
        params.Global_Measures["Twist_Torque"] = torque
        model.commit()
    assert params.end_time == 250.0
    assert params.Global_Measures["Twist_Torque_max"] == 10.0


@pytest.mark.parametrize("cutoff", [0.0, 1.0, -0.1, 1.5])
def test_torsion_rejects_torque_cutoff_outside_unit_interval(boundary_model_mesh, BoundaryModel_Test_Params, cutoff):
    with pytest.raises(ValueError, match="Torque_Cutoff"):
        _torsion_with_cutoff(BoundaryModel_Test_Params, boundary_model_mesh, cutoff)
