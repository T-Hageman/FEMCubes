"""Tests for the DisplacementControl boundary model."""

import pytest

from femcubes.boundary.displacement_control import DisplacementControl


def test_displacement_control_uses_mesh_boundary_integrator(
    boundary_model_mesh, BoundaryModel_Test_Params, monkeypatch
):
    params = BoundaryModel_Test_Params
    params.t = 0.0
    params.dt = 0.1
    params.Solution_Steps = {"u": 1}
    params.Models = {
        "BC_Left": {
            "boundary": "left",
            "field": "u_x",
            "rate": 0.5,
            "Dummy": 10.0,
            "F_Cutoff": 0.05
        }
    }
    params.Global_Measures = {}

    model = DisplacementControl("BC_Left", params, boundary_model_mesh)
    original = boundary_model_mesh.get_Boundary_Integrator
    calls = []

    def _wrapped_integrator():
        calls.append(True)
        return original()

    monkeypatch.setattr(boundary_model_mesh, "get_Boundary_Integrator", _wrapped_integrator)

    model.assemble_KF(model.step)
    model.Update_Global_Measures()

    assert len(calls) == 2


def test_displacement_control_parses_full_field_without_component(
    boundary_model_mesh, BoundaryModel_Test_Params
):
    params = BoundaryModel_Test_Params
    params.Solution_Steps = {"u": 1}
    params.Models = {
        "BC_Left": {
            "boundary": "left",
            "field": "u",
            "rate": 0.5,
            "Dummy": 10.0,
            "F_Cutoff": 0.05
        }
    }

    model = DisplacementControl("BC_Left", params, boundary_model_mesh)

    assert model.field_name == "u"
    assert model.component is None


def test_displacement_control_clamps_negative_time_before_penalty_force(
    boundary_model_mesh, BoundaryModel_Test_Params
):
    params = BoundaryModel_Test_Params
    params.t = -0.2
    params.dt = 0.1
    params.Solution_Steps = {"u": 1}
    params.Models = {
        "BC_Left": {
            "boundary": "left",
            "field": "u_x",
            "rate": 0.5,
            "Dummy": 10.0,
            "F_Cutoff": 0.05
        }
    }

    model = DisplacementControl("BC_Left", params, boundary_model_mesh)
    refresh = model.Update_Weak_Constants(
        params.t,
        params.dt,
        model.step,
    )

    assert refresh is False
    assert float(model.u_target.value) == 0.0


def test_displacement_control_commit_adjusts_end_time_around_force_cutoff(
    boundary_model_mesh, BoundaryModel_Test_Params
):
    params = BoundaryModel_Test_Params
    params.t = 100.0
    params.dt = 1.0
    params.end_time = 250.0
    params.Solution_Steps = {"u": 1}
    params.Models = {
        "BC_Left": {
            "boundary": "left",
            "field": "u_x",
            "rate": 0.5,
            "Dummy": 10.0,
            "F_Cutoff": 0.2,
        }
    }
    params.Global_Measures = {
        "BC_Left_F": 1.0,
        "BC_Left_u": 0.5,
    }

    model = DisplacementControl("BC_Left", params, boundary_model_mesh)
    model.F_max = 10.0

    model.commit()

    assert model.changed_tmax
    assert model.original_tmax == 250.0
    assert params.end_time == 151.0

    params.Global_Measures["BC_Left_F"] = 5.0
    params.Global_Measures["BC_Left_u"] = 1.0

    model.commit()

    assert not model.changed_tmax
    assert params.end_time == 250.0


def test_displacement_control_acts_on_a_subdomain_field(
    subdomain_boundary_mesh, SubdomainBoundary_Test_Params
):
    params = SubdomainBoundary_Test_Params
    params.Models = {
        "BC": {"boundary": "left", "field": "u_x", "rate": 0.5, "Dummy": 10.0, "domain": "domain:left"},
        "Outside": {"boundary": "bottom", "field": "u_x", "rate": 0.5, "Dummy": 10.0},
        "Wrong": {"boundary": "left", "field": "u_x", "rate": 0.5, "Dummy": 10.0, "domain": "domain:right"},
    }

    model = DisplacementControl("BC", params, subdomain_boundary_mesh)
    model.assemble_KF(model.step)
    model.Update_Global_Measures()

    # u = 0 against the target rate * (t + dt) on the unit-length left edge.
    assert params.Global_Measures["BC_F"] == pytest.approx(10.0 * 0.5 * 0.1)

    with pytest.raises(ValueError, match="cannot act on field 'u'"):
        DisplacementControl("Outside", params, subdomain_boundary_mesh).assemble_KF(model.step)
    with pytest.raises(ValueError, match="does not bound domain"):
        DisplacementControl("Wrong", params, subdomain_boundary_mesh)


def _cutoff_model(boundary_model_mesh, params, negative_time=False):
    """PRIVATE: A DisplacementControl with F_Cutoff 0.2 after a peak force of 10."""
    params.Solution_Steps = {"u": 1}
    params.Models = {
        "BC_Left": {
            "boundary": "left",
            "field": "u_x",
            "rate": 0.5,
            "Dummy": 10.0,
            "F_Cutoff": 0.2,
            "negativeTime": negative_time,
        }
    }
    params.end_time = 250.0
    model = DisplacementControl("BC_Left", params, boundary_model_mesh)
    model.F_max = 10.0
    return model


def test_displacement_control_force_cutoff_does_not_depend_on_time_step(
    boundary_model_mesh, BoundaryModel_Test_Params
):
    # Early in the run and with a large time step (t + dt < 100 dt), the drop of the force alone ends the run
    params = BoundaryModel_Test_Params
    model = _cutoff_model(boundary_model_mesh, params)
    params.t = 15.0
    params.dt = 5.0
    params.Global_Measures = {"BC_Left_F": 1.0, "BC_Left_u": 10.0}

    model.commit()

    assert model.changed_tmax
    assert params.end_time == 270.0


@pytest.mark.parametrize("negative_time, expect_cutoff", [(False, False), (True, True)])
def test_displacement_control_force_cutoff_only_while_loading(
    boundary_model_mesh, BoundaryModel_Test_Params, negative_time, expect_cutoff
):
    # Before t = 0 the target is held at zero unless negativeTime is set: a low force there is not a failure
    params = BoundaryModel_Test_Params
    model = _cutoff_model(boundary_model_mesh, params, negative_time)
    params.t = -20.0
    params.dt = 5.0
    params.Global_Measures = {"BC_Left_F": 1.0, "BC_Left_u": 0.0}

    model.commit()

    assert model.changed_tmax == expect_cutoff
    assert params.end_time == (235.0 if expect_cutoff else 250.0)


def test_displacement_control_force_cutoff_without_force_history(
    boundary_model_mesh, BoundaryModel_Test_Params
):
    # A zero force before any load (F_max = 0) neither divides by zero nor ends the run
    params = BoundaryModel_Test_Params
    model = _cutoff_model(boundary_model_mesh, params)
    model.F_max = 0.0
    params.t = 0.0
    params.dt = 1.0
    params.Global_Measures = {"BC_Left_F": 0.0, "BC_Left_u": 0.5}

    model.commit()

    assert not model.changed_tmax
    assert params.end_time == 250.0


def test_displacement_control_arc_length_scale_after_hold_phase(
    boundary_model_mesh, BoundaryModel_Test_Params
):
    # A hold phase (no change of the applied displacement) leaves the force scale unset instead of dividing by zero;
    # the first loading step sets it from the force and displacement increments
    params = BoundaryModel_Test_Params
    params.t = -10.0
    params.dt = 1.0
    params.Solution_Steps = {"u": 1}
    params.Models = {"BC_Left": {"boundary": "left", "field": "u_x", "rate": 0.5, "Dummy": 10.0}}
    params.end_time = 250.0
    model = DisplacementControl("BC_Left", params, boundary_model_mesh)

    params.Global_Measures = {"BC_Left_F": 3.0, "BC_Left_u": 0.0}
    model.commit()
    assert model.F0 is None

    params.Global_Measures = {"BC_Left_F": 7.0, "BC_Left_u": 1.0}
    model.commit()
    assert model.F0 == pytest.approx(2.0)  # Force change 4 over a loading time of 1.0 / 0.5 = 2


def test_displacement_control_arc_length_measure(boundary_model_mesh, BoundaryModel_Test_Params):
    # Without a force scale only the loading time counts; with it, the force increment is scaled by it
    params = BoundaryModel_Test_Params
    params.t = 1.0
    params.dt = 1.0
    params.Solution_Steps = {"u": 1}
    params.Models = {"BC_Left": {"boundary": "left", "field": "u_x", "rate": 0.5, "Dummy": 10.0}}
    params.Global_Measures = {}
    model = DisplacementControl("BC_Left", params, boundary_model_mesh)
    model.uOld = 0.5

    model.Update_Global_Measures()
    force = params.Global_Measures["BC_Left_F"]
    assert params.Global_Measures["BC_Left_ArcLen"] == pytest.approx(1.0)

    model.F0 = 2.0
    model.Update_Global_Measures()
    assert params.Global_Measures["BC_Left_ArcLen"] == pytest.approx((force**2 / 4.0 + 1.0)**0.5)


@pytest.mark.parametrize("negative_time", [False, True])
def test_displacement_control_measures_use_the_held_target(
    boundary_model_mesh, BoundaryModel_Test_Params, negative_time
):
    # Before t = 0 the weak form holds the target at zero; the force and displacement measures must report that
    # target, or the force of an unloaded body during a hold phase becomes D * rate * t and sets F_max
    params = BoundaryModel_Test_Params
    params.t = -20.0
    params.dt = 5.0
    params.Solution_Steps = {"u": 1}
    params.Models = {"BC_Left": {"boundary": "left", "field": "u_x", "rate": 0.5, "Dummy": 10.0,
                                 "negativeTime": negative_time}}
    params.Global_Measures = {}
    model = DisplacementControl("BC_Left", params, boundary_model_mesh)

    model.Update_Weak_Constants(params.t, params.dt, model.step)
    model.Update_Global_Measures()

    target = 0.5 * (params.t + params.dt) if negative_time else 0.0
    assert float(model.u_target.value) == target
    assert params.Global_Measures["BC_Left_u"] == target
    if negative_time:
        assert params.Global_Measures["BC_Left_F"] != 0.0
    else:
        assert params.Global_Measures["BC_Left_F"] == 0.0
