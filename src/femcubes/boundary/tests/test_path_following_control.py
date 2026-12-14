"""Tests for the PathFollowingControl boundary model and the path-following update of the Newton solver."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

import femcubes.boundary  # noqa: F401 - ensure model registration
import femcubes.solids  # noqa: F401 - ensure model registration
from femcubes.boundary.path_following_control import PathFollowingControl, _admissible_load_increments
from femcubes.core.mesh.mesh import Mesh
from femcubes.core.params_template import ParamsTemplate
from femcubes.core.physics.physics import Physics
from femcubes.core.solvers.solver_enums import LinearSolver
from femcubes.core.solvers.time_solver import TimeSolver
from femcubes.core.utils.mpi_utils import comm

RATE, DT, LY = 4.0e-4, 1.0, 4.0


# ----------------------------------------------------------------------
# Nested intervals
# ----------------------------------------------------------------------

def test_admissible_load_increments_without_constraining_points_is_unbounded():
    assert _admissible_load_increments([0.3, -1.0], [0.0, 1e-20], 1.0, 1e-12) == (-np.inf, np.inf)


def test_admissible_load_increments_bound_from_rising_and_falling_points():
    a = np.array([0.0, 0.5, 0.2, 0.0])
    b = np.array([2.0, 1.0, -1.0, 0.0])
    lower, upper = _admissible_load_increments(a, b, 1.0, 1e-12)

    # Rising points: x <= (1 - a) / b = 0.5 and 0.5; falling point: x >= (1 - 0.2) / -1 = -0.8.
    assert upper == pytest.approx(0.5)
    assert lower == pytest.approx(-0.8)
    assert np.all(a + upper * b <= 1.0 + 1e-14)
    assert np.max(a + upper * b) == pytest.approx(1.0)


def test_admissible_load_increments_report_an_empty_interval():
    lower, upper = _admissible_load_increments([2.0, 2.0], [1.0, -1.0], 1.0, 1e-12)

    assert lower > upper


# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------

def _settings(**extra):
    return {"BC": {"boundary": "left", "field": "u_x", "rate": 0.5, "strain_rate": 1.0e-3, "Dummy": 10.0, **extra}}


def test_path_following_control_rejects_a_non_positive_strain_rate(boundary_model_mesh, BoundaryModel_Test_Params):
    params = BoundaryModel_Test_Params
    params.Solution_Steps = {"u": 1}
    params.Models = _settings(strain_rate=0.0)

    with pytest.raises(ValueError, match="strain_rate must be positive"):
        PathFollowingControl("BC", params, boundary_model_mesh)


@pytest.mark.parametrize("solver", ["LBFGS", "NewtonTrustRegion", "NewtonContinuation"])
def test_path_following_control_requires_the_newton_solver(boundary_model_mesh, BoundaryModel_Test_Params, solver):
    params = BoundaryModel_Test_Params
    params.Solution_Steps = {"u": 1}
    params.Step_Solvers = {1: solver}
    params.Models = _settings()

    with pytest.raises(ValueError, match="needs Step_Solvers"):
        PathFollowingControl("BC", params, boundary_model_mesh)


def test_path_following_control_rejects_stagnation_acceptance(boundary_model_mesh, BoundaryModel_Test_Params):
    params = BoundaryModel_Test_Params
    params.Solution_Steps = {"u": 1}
    params.Stagnation_Accept_Factor = 10.0
    params.Models = _settings()

    with pytest.raises(ValueError, match="Stagnation_Accept_Factor"):
        PathFollowingControl("BC", params, boundary_model_mesh)


def test_path_following_control_rejects_inertia(boundary_model_mesh, BoundaryModel_Test_Params):
    params = BoundaryModel_Test_Params
    params.Solution_Steps = {"u": 1}
    params.Materials = {"Steel": {"Inertia": True}}
    params.Models = _settings()

    with pytest.raises(ValueError, match="quasi-static"):
        PathFollowingControl("BC", params, boundary_model_mesh)


# ----------------------------------------------------------------------
# Uniaxial strain: every strain is proportional to the load
# ----------------------------------------------------------------------

def _uniaxial_case(strain_rate, search="None"):
    """Run a uniaxial-strain bar (u_x = 0 on the sides, u_y = 0 at the bottom) loaded at the top by the path-following
    control; return the load, force and largest controlled strain increment after each step."""
    youngs, poisson = 10.0e9, 0.3
    shear = youngs / (2.0 * (1.0 + poisson))

    class Params(ParamsTemplate):
        Global_Measures: dict = {}
        MeshType = "Rectangle"
        dx = 0.5
        dim = 2
        Lx = 2.0
        Ly = LY
        Materials = {"Steel": {"Density": 1.0, "Youngs": youngs, "Poisson": poisson, "LE_Damping": 0.0,
                               "Shear": shear, "Bulk": youngs / (3.0 * (1.0 - 2.0 * poisson)),
                               "Lame": shear * 2.0 * poisson / (1.0 - 2.0 * poisson), "Inertia": False}}
        gravity = 0.0
        Plot_Fields: list = []
        Solution_Steps = {"u": 0}
        Field_Orders = {"u": 2}
        Models = {
            "Solid": {"Type": "Solid:LinearElastic", "Material": "Steel", "DamageModel": None},
            "BC_Left": {"Type": "Boundary:PrescribedValue", "boundary": "left", "field": "u_x", "value": 0.0},
            "BC_Right": {"Type": "Boundary:PrescribedValue", "boundary": "right", "field": "u_x", "value": 0.0},
            "BC_Bottom": {"Type": "Boundary:PrescribedValue", "boundary": "bottom", "field": "u_y", "value": 0.0},
            "BC_Top": {"Type": "Boundary:PathFollowingControl", "boundary": "top", "field": "u_y", "rate": RATE,
                       "strain_rate": strain_rate, "Dummy": 1.0e14},
        }
        ModelNames = list(Models)
        Linear_Solver = LinearSolver.LU
        n_passes = 1
        max_it = 25
        line_search = search != "None"
        line_search_lims = [0.1, 1.0]
        Step_Line_Searches = {0: search}
        rel_tol = 1.0e-3
        abs_tol = 1.0e-6
        output_dir = None
        start_time = 0.0
        end_time = 4.0
        dt = DT
        Newmark_Beta = 0.25
        Newmark_Gamma = 0.5

    params = Params()
    mesh = Mesh(params)
    physics = Physics(mesh, params)
    physics.Initialize_Fields()
    history = []
    commit = physics.commit

    def commit_and_record():
        commit()
        history.append([params.Global_Measures[f"BC_Top_{name}"] for name in ("u", "F", "Strain_Increment")])

    physics.commit = commit_and_record
    TimeSolver(params, physics).run()
    return np.array(history)


@pytest.mark.parametrize("search", ["None", "Backtracking", "Exact"])
def test_strain_limit_sets_the_load_increment_with_every_line_search(search):
    """The strain is eps_yy = u / Ly everywhere: after the first step (no strain history, so the rate limit) each
    step adds the load that raises the strain by strain_rate * dt, up to the compliance of the penalty."""
    strain_rate = 5.0e-5
    history = _uniaxial_case(strain_rate, search)
    loads = history[:, 0]

    assert loads[0] == pytest.approx(RATE * DT, rel=1e-12)
    np.testing.assert_allclose(np.diff(loads), strain_rate * DT * LY, rtol=1e-4)
    np.testing.assert_allclose(history[1:, 2], strain_rate * DT, rtol=1e-9)


def test_rate_limit_governs_when_the_strain_limit_is_loose():
    """With a loose strain limit the control is displacement control: the load follows rate * t."""
    history = _uniaxial_case(1.0)

    np.testing.assert_allclose(history[:, 0], RATE * DT * np.arange(1, 5), rtol=1e-12)
    assert np.all(history[1:, 2] < 1.0 * DT)


# ----------------------------------------------------------------------
# MPI
# ----------------------------------------------------------------------

def _run_mpi_subprocess(output: Path) -> list:
    mpirun = shutil.which("mpirun")
    if mpirun is None:
        pytest.skip("mpirun not available")
    project_root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(project_root) if not pythonpath else f"{project_root}{os.pathsep}{pythonpath}"
    cmd = [mpirun, "-n", "2", sys.executable, __file__, "--mpi-check", str(output)]
    if os.geteuid() == 0:
        cmd.insert(1, "--allow-run-as-root")
    result = subprocess.run(cmd, cwd=project_root, capture_output=True, text=True, env=env, timeout=600)
    if result.returncode != 0:
        raise AssertionError("MPI PathFollowingControl run failed:\n" + "\n".join([result.stdout, result.stderr]).strip())
    return json.loads(output.read_text())


@pytest.mark.mpi
def test_mpi_path_following_matches_serial(tmp_path):
    """Two ranks: the strain limit is reduced over all ranks, so the loads match the serial run."""
    distributed = np.array(_run_mpi_subprocess(tmp_path / "mpi.json"))
    serial = _uniaxial_case(5.0e-5)

    np.testing.assert_allclose(distributed, serial, rtol=1e-9)


if __name__ == "__main__" and "--mpi-check" in sys.argv:
    result = _uniaxial_case(5.0e-5).tolist()
    if comm.rank == 0:
        Path(sys.argv[sys.argv.index("--mpi-check") + 1]).write_text(json.dumps(result))
