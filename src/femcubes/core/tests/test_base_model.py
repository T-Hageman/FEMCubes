"""Tests for ``femcubes.core.base_model``."""

import numpy as np
import pytest

from femcubes.core.base_model import BaseModel
from femcubes.core.params_template import ParamsTemplate


class _DummyParams(ParamsTemplate):
    pass


class _RegisteredTestModel(BaseModel):
    MODEL_TYPE = "Test:Registered"

    def Get_Weak_Form(self, time_constant, dt_constant, step):
        return None


def test_get_model_class_returns_registered_model():
    assert BaseModel.get_model_class("Test:Registered") is _RegisteredTestModel


def test_get_model_class_reports_available_models_for_unknown_type():
    with pytest.raises(ValueError, match="Unknown model type: Test:Missing"):
        BaseModel.get_model_class("Test:Missing")

    try:
        BaseModel.get_model_class("Test:Missing")
    except ValueError as exc:
        message = str(exc)

    assert "Available:" in message
    assert "Test:Registered" in message


def test_base_model_init_sets_common_attributes():
    params = _DummyParams()
    mesh = object()
    model = _RegisteredTestModel("Dummy", params, mesh)

    assert model.name == "Dummy"
    assert model.params is params
    assert model.mesh is mesh
    assert model.type == "Test:Registered"


def test_base_model_get_weak_form_must_be_overridden():
    params = _DummyParams()
    model = BaseModel("Base", params, object())

    with pytest.raises(NotImplementedError, match="must implement Get_Weak_Form"):
        model.Get_Weak_Form(0.0, 1.0, 0)


def test_base_model_optional_hooks_default_to_noop():
    params = _DummyParams()
    model = _RegisteredTestModel("Dummy", params, object())

    assert model.initialize_fields() is None
    assert model.Post_Remesh() is None
    assert model.get_bcs_for_field("u") is None
    assert model.Update_Weak_Constants(0.0, 1.0, 0) is False
    assert model.commit() is None
    assert model.reset_step() is None


def _clock(dt, steps):
    """PRIVATE: The time solver's clock after ``steps`` steps of ``dt`` (accumulated, with its rounding)."""
    t = 0.0
    for _ in range(steps):
        t += dt
    return t


# (clock at the switch, switching time, dt): the switching time above, below and at the clock
_SWITCHES = {
    "switch_above_clock": (50.0, 0.05e-3 / 1.0e-6, 1.0),               # 50.00000000000001
    "switch_below_clock": (50.0, float(np.nextafter(50.0, 0.0)), 1.0),
    "exact": (50.0, 50.0, 1.0),
    "switch_above_clock_small_dt": (50.0, 0.05e-3 / 1.0e-6, 1.0e-8),
    "switch_above_clock_dt_below_clock_resolution": (1000.0, float(np.nextafter(1000.0, 2000.0)), 1.0e-8),
    "clock_above_switch": (_clock(0.1, 10000), 1000.0, 0.1),           # clock 1000.0000000001588
    "clock_below_switch": (_clock(0.1, 1000), 100.0, 0.1),             # clock 99.9999999999986
}


@pytest.mark.parametrize("clock, switch, dt", _SWITCHES.values(), ids=_SWITCHES.keys())
def test_adjoining_time_windows_hand_over_without_gap_or_overlap(clock, switch, dt):
    # Windows (-inf, switch] and [switch, inf): every step is active in exactly one of them, the step ending at the
    # clock in the first, the step starting at it in the second, and neither window is active a step early or late.
    model = _RegisteredTestModel("Dummy", _DummyParams(), object())

    def windows(start):
        return (model._weak_time_window_active(start, dt, None, switch),
                model._weak_time_window_active(start, dt, switch, None))

    assert windows(clock - 2.0 * dt) == (True, False)
    assert windows(clock - dt) == (True, False)
    assert windows(clock) == (False, True)
    assert windows(clock + dt) == (False, True)
