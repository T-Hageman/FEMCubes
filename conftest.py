"""Project-wide pytest configuration."""

import pytest

from femcubes.core.params_template import ParamsTemplate


def pytest_collection_modifyitems(session, config, items):
    """Schedule long full-model regressions before shorter unit-style tests."""
    items.sort(
        key=lambda item: 0 if item.get_closest_marker("full_model") is not None else 1
    )


@pytest.fixture(autouse=True)
def _own_default_output_dir(tmp_path, monkeypatch):
    """Give every test its own default output folder, inside its pytest ``tmp_path``.

    Without it, every test that does not set ``output_dir`` writes to the
    default ``Results`` folder of the working directory, which tests running
    in parallel share (one resets or appends to another's time history). The
    folder is created only when a test writes output, and pytest removes it
    with the test's ``tmp_path`` (see ``tmp_path_retention_policy`` in
    ``pyproject.toml``: only the folders of failed tests of the last run are
    kept). Tests that set ``output_dir`` keep theirs.
    """
    monkeypatch.setattr(ParamsTemplate, "output_dir", str(tmp_path / "femcubes_output"))
