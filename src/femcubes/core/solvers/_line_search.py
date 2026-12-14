"""Internal line searches shared by the nonlinear solvers of one staggered step.

Every search works on PETSc vectors through callables (the residual at the current state, the update of the fields),
so that each solver passes its own residual and update; nothing here reads the mesh or the physics. The solvers reach
the searches through ``_StepSolverBase._run_line_search``.
"""

from dataclasses import dataclass
import numbers
from typing import Callable

import numpy as np

from femcubes.core.utils.mpi_utils import mprint


#: The searches and their options, with the defaults (None: the global ``line_search_lims``).
SEARCH_OPTIONS = {
    "Backtracking": {"Limits": None},
    "Wolfe": {"Limits": None, "Tolerance": 0.9, "Max_Trials": 20, "Max_Residual_Growth": 2.0},
    "Exact": {"Limits": None, "Tolerance": 1.0e-2},
    "None": {},
}


@dataclass(frozen=True)
class LineSearchOutcome:
    """Outcome of one line search.

    ``alpha`` is the accepted step length, ``nonfinite_trials`` the number of
    trials whose residual (or directional derivative) was NaN or infinite, and
    ``merit_decreased`` whether the accepted step decreased the quantity the
    search controls: the merit ``0.5 ||F||^2`` for ``"Backtracking"``, the
    force-vector norm for ``"Wolfe"``, and for ``"Exact"`` the energy, certified
    by ``psi(alpha) <= 0`` or the tolerance met at the accepted point (exact for
    a convex energy). ``search`` names the search that produced the step (a
    fallback is recorded by its own name).
    """

    alpha: float
    nonfinite_trials: int
    merit_decreased: bool
    search: str = "Backtracking"


@dataclass(frozen=True)
class SearchProblem:
    """PRIVATE: What every search needs.

    ``F0`` is the assembled residual at the base state; ``evaluate(step)`` may overwrite its storage, so a search reads
    it before its first trial. ``direction`` is the search direction (not limited), ``update(increment, step)`` adds an
    increment to the fields of the step, and ``limits`` are ``[alpha_min, alpha_max]``.
    """

    F0: object
    direction: object
    step: int
    evaluate: Callable
    update: Callable
    limits: object


class TrialPath:
    """PRIVATE: Moves the state of the step to the trial point of step length ``alpha``.

    Without ``limit`` the trial points are ``u0 + alpha d``, reached by applying the change of step length. With
    ``limit(increment, step)`` (in place) they are ``u0 + limit(alpha d)``: each move returns to ``u0`` first, so that
    the limit is evaluated there.
    """

    def __init__(self, problem, limit=None):
        self.direction = problem.direction
        self.step = problem.step
        self.update = problem.update
        self.limit = limit
        self.alpha = 0.0
        self._applied = None

    def move_to(self, target):
        """PRIVATE: Move to the trial point of step length ``target``."""
        if self.limit is not None:
            if self._applied is not None:           # back to u0, where the limiting is evaluated
                self._applied.scale(-1.0)
                self.update(self._applied, self.step)
                self._applied.destroy()
                self._applied = None
            if target > 0.0:
                self._applied = _scaled_copy(self.direction, target)
                self.limit(self._applied, self.step)
                self.update(self._applied, self.step)
        else:
            change = _scaled_copy(self.direction, target - self.alpha)
            try:
                self.update(change, self.step)
            finally:
                change.destroy()
        self.alpha = target

    def close(self):
        """PRIVATE: Release the vector of the applied increment."""
        if self._applied is not None:
            self._applied.destroy()
            self._applied = None


def search_entry(entry):
    """PRIVATE: Validate one entry of ``Step_Line_Searches``: a search name, or ``{"Type": name, <options>}``.

    Returns ``(name, options)`` with only the options given; unknown names, unknown options of the search and invalid
    values raise ``ValueError`` (``TypeError`` for an entry of another type).
    """
    if isinstance(entry, str):
        name, options = entry, {}
    elif isinstance(entry, dict):
        if "Type" not in entry:
            raise ValueError(f"A line-search entry given as a dictionary needs its search under 'Type': {entry!r}.")
        options = {key: value for key, value in entry.items() if key != "Type"}
        name = entry["Type"]
    else:
        raise TypeError(f"A line-search entry must be a search name or a dictionary with 'Type', not {entry!r}.")
    if name not in SEARCH_OPTIONS:
        raise ValueError(f"Unknown line search {name!r}; the searches are {sorted(SEARCH_OPTIONS)}.")
    unknown = sorted(set(options) - set(SEARCH_OPTIONS[name]))
    if unknown:
        allowed = sorted(SEARCH_OPTIONS[name]) or "none"
        raise ValueError(f"Unknown options {unknown} of the line search {name!r}; its options are {allowed}.")
    for key, value in options.items():
        _check_option(name, key, value)
    return name, dict(options)


def check_limits(limits, owner):
    """PRIVATE: Raise unless ``limits`` is ``[alpha_min, alpha_max]`` with finite 0 < alpha_min <= alpha_max."""
    try:
        alpha_min, alpha_max = (float(value) for value in limits)
    except (TypeError, ValueError):
        raise ValueError(f"{owner} must be [alpha_min, alpha_max], not {limits!r}.") from None
    if not (np.isfinite(alpha_min) and np.isfinite(alpha_max) and 0.0 < alpha_min <= alpha_max):
        raise ValueError(f"{owner} must contain finite positive values [alpha_min, alpha_max] with alpha_min <= alpha_max, "
                         f"not {limits!r}.")


def _check_option(name, key, value):
    """PRIVATE: Raise for an invalid value of option ``key`` of search ``name``."""
    owner = f"Option {key!r} of the line search {name!r}"
    if key == "Limits":
        check_limits(value, owner)
    elif key == "Tolerance":
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not 0.0 < value < 1.0:
            raise ValueError(f"{owner} must lie in (0, 1), not {value!r}.")
    elif key == "Max_Trials":
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
            raise ValueError(f"{owner} must be a positive integer, not {value!r}.")
    elif key == "Max_Residual_Growth":
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not (np.isfinite(value) and value > 0.0):
            raise ValueError(f"{owner} must be a positive number, not {value!r}.")


# ----------------------------------------------------------------------
# Searches
# ----------------------------------------------------------------------

def backtracking(problem, path):
    """PRIVATE: Halve the step from 1 down to ``alpha_min`` until 0.5 ||F||^2 decreases (simple decrease).

    Accepts the first trial whose merit is below ``(1 - 1e-12)`` times the starting merit. Without one, the trial
    with the smallest merit is kept if it lies below the starting merit, otherwise the last (smallest) trial.
    """
    phi0 = 0.5 * problem.F0.norm()**2
    mprint(f"\t\tStarting Line Search: Initial merit = {phi0:.6e}")
    if phi0 <= 1.0e-30:
        mprint("\t\t\tAccepted alpha = 0.000000")
        return LineSearchOutcome(0.0, 0, True)

    alpha = 1.0
    alpha_min = float(problem.limits[0])
    shrink = 0.5
    best_alpha = 0.0
    best_phi = phi0
    merit_tol = 1.0e-12 * phi0
    nonfinite_trials = 0

    try:
        while alpha >= alpha_min:
            path.move_to(alpha)

            F_trial = problem.evaluate(problem.step)
            phi = 0.5 * F_trial.norm()**2
            mprint(f"\t\t\tTrial alpha = {alpha:.6f}, |F|2 = {phi:.6e}")
            if not np.isfinite(phi):
                nonfinite_trials += 1

            if phi < best_phi:
                best_phi = phi
                best_alpha = alpha

            if phi <= phi0 - merit_tol:
                mprint(f"\t\t\tAccepted alpha = {alpha:.6f}")
                return LineSearchOutcome(alpha, nonfinite_trials, True)

            alpha *= shrink

        if best_alpha > 0.0 and best_alpha != path.alpha:
            path.move_to(best_alpha)

        mprint(f"\t\t\tAccepted alpha = {path.alpha:.6f}")
        return LineSearchOutcome(path.alpha, nonfinite_trials, best_phi < phi0)
    finally:
        path.close()


def wolfe(problem, tolerance, max_trials, max_residual_growth, prefer_residual=False):
    """PRIVATE: Safeguarded secant search on ``psi(alpha) = F(x + alpha p) . p`` with the strong-Wolfe curvature test.

    Accepts a trial with ``|psi| <= tolerance |psi(0)|``, positive curvature ``alpha (psi - psi(0)) > 0`` and
    ``||F|| <= max_residual_growth ||F0||``; there is no sufficient-decrease condition. With ``prefer_residual``,
    reaching the curvature tolerance ends the search and the curvature-valid trial with the smallest ``||F||`` is
    kept. Returns the outcome; ``merit_decreased`` reports ``||F|| < ||F0||`` at the accepted point.
    """
    alpha_min = float(problem.limits[0])
    alpha_max = float(problem.limits[1])
    if (not np.isfinite(alpha_min) or not np.isfinite(alpha_max) or alpha_min <= 0.0 or alpha_max < alpha_min):
        raise ValueError("line_search_lims must contain finite positive values [alpha_min, alpha_max] with alpha_min <= alpha_max.")

    direction = problem.direction
    step = problem.step
    psi0 = problem.F0.dot(direction)
    force_norm0 = problem.F0.norm()
    mprint(f"\t\tStarting l-BFGS Directional Line Search: F.p = {psi0:.6e}"
    )
    if force_norm0 <= 1.0e-30:
        mprint("\t\t\tAccepted alpha = 0.000000")
        return LineSearchOutcome(0.0, 0, False, "Wolfe")

    if not np.isfinite(psi0) or psi0 >= 0.0:
        _apply_scaled(problem, alpha_min)
        mprint(f"\t\t\tForced minimum alpha = {alpha_min:.6f}: direction is not a finite descent direction")
        return LineSearchOutcome(alpha_min, 0, False, "Wolfe")

    curvature_tolerance = tolerance
    if (not np.isfinite(curvature_tolerance) or not 0.0 < curvature_tolerance < 1.0):
        raise ValueError("curvature_tolerance must be finite and between 0 and 1.")
    projection_tolerance = curvature_tolerance * abs(psi0)
    residual_limit = max_residual_growth * force_norm0
    direction_norm = direction.norm()

    current_alpha = 0.0
    alpha = min(max(1.0, alpha_min), alpha_max)
    lower_alpha = 0.0
    lower_psi = psi0
    upper_alpha = None
    upper_psi = None
    best_alpha = None
    best_force_norm = np.inf
    best_projection = np.inf
    best_residual_alpha = None
    best_residual_norm = force_norm0
    residual_backtracking = False
    evaluated_alphas = []
    norms = {}
    nonfinite_trials = 0

    def outcome(accepted):
        return LineSearchOutcome(accepted, nonfinite_trials, bool(norms.get(accepted, np.inf) < force_norm0), "Wolfe")

    for _ in range(max_trials):
        evaluated_alphas.append(alpha)
        _apply_scaled(problem, alpha - current_alpha)
        current_alpha = alpha

        F_trial = problem.evaluate(step)
        psi = F_trial.dot(direction)
        force_norm = F_trial.norm()
        norms[alpha] = force_norm
        if not (np.isfinite(psi) and np.isfinite(force_norm)):
            nonfinite_trials += 1
        curvature = alpha * (psi - psi0)
        curvature_scale = alpha * direction_norm * (force_norm + force_norm0)
        positive_curvature = (np.isfinite(curvature) and curvature > 1.0e-12 * curvature_scale)
        residual_safe = (np.isfinite(force_norm) and force_norm <= residual_limit)

        mprint(f"\t\t\tTrial alpha = {alpha:.6f}, F.p = {psi:.6e}, |F|2 = {force_norm:.6e}")

        if (np.isfinite(force_norm) and force_norm < best_residual_norm):
            best_residual_norm = force_norm
            best_residual_alpha = alpha

        if (np.isfinite(psi) and positive_curvature and residual_safe):
            projection = abs(psi)
            if (force_norm < best_force_norm or (force_norm == best_force_norm and projection < best_projection)):
                best_force_norm = force_norm
                best_projection = projection
                best_alpha = alpha
            if projection <= projection_tolerance:
                if prefer_residual:
                    break
                mprint(f"\t\t\tAccepted alpha = {alpha:.6f}")
                return outcome(alpha)

        if (not residual_backtracking and alpha >= alpha_max and np.isfinite(psi) and psi < 0.0 and force_norm >= force_norm0):
            residual_backtracking = True

        if residual_backtracking:
            if (np.isfinite(force_norm) and force_norm < force_norm0):
                mprint(f"\t\t\tAccepted residual-reducing alpha = {alpha:.6f}")
                return outcome(alpha)
            next_alpha = max(alpha_min, 0.5 * alpha)
        elif not np.isfinite(psi):
            next_alpha = max(alpha_min, 0.5 * alpha)
        else:
            if psi >= 0.0:
                if upper_alpha is None or alpha < upper_alpha:
                    upper_alpha = alpha
                    upper_psi = psi
            elif alpha > lower_alpha and (upper_alpha is None or alpha < upper_alpha):
                lower_alpha = alpha
                lower_psi = psi

            if upper_alpha is not None:
                bracket_width = upper_alpha - lower_alpha
                if bracket_width <= 1.0e-12 * max(1.0, alpha_max):
                    break

                denominator = upper_psi - lower_psi
                if np.isfinite(denominator) and abs(denominator) > 1.0e-30:
                    next_alpha = upper_alpha - upper_psi * bracket_width / denominator
                else:
                    next_alpha = 0.5 * (lower_alpha + upper_alpha)

                margin = 0.1 * bracket_width
                if (not np.isfinite(next_alpha) or next_alpha <= lower_alpha + margin or next_alpha >= upper_alpha - margin):
                    next_alpha = 0.5 * (lower_alpha + upper_alpha)
            elif positive_curvature and residual_safe:
                if alpha >= alpha_max:
                    if force_norm < force_norm0:
                        mprint(f"\t\t\tAccepted residual-reducing boundary alpha = {alpha:.6f}")
                        return outcome(alpha)
                    residual_backtracking = True
                    next_alpha = max(alpha_min, 0.5 * alpha)
                else:
                    next_alpha = min(alpha_max, 2.0 * alpha)
            else:
                next_alpha = max(alpha_min, 0.5 * alpha)

        next_alpha = min(max(next_alpha, alpha_min), alpha_max)
        if abs(next_alpha - alpha) <= 1.0e-14 * max(1.0, alpha):
            break
        if any(abs(next_alpha - previous_alpha) <= 1.0e-14 * max(1.0, next_alpha) for previous_alpha in evaluated_alphas):
            break
        alpha = next_alpha

    if best_alpha is not None:
        if best_alpha != current_alpha:
            _apply_scaled(problem, best_alpha - current_alpha)
        mprint(f"\t\t\tAccepted lowest-residual curvature alpha = {best_alpha:.6f}")
        return outcome(best_alpha)

    if best_residual_alpha is not None:
        if best_residual_alpha != current_alpha:
            _apply_scaled(problem, best_residual_alpha - current_alpha)
        mprint(f"\t\t\tAccepted best residual-reducing alpha = {best_residual_alpha:.6f}")
        return outcome(best_residual_alpha)

    if current_alpha != alpha_min:
        _apply_scaled(problem, alpha_min - current_alpha)
    mprint(f"\t\t\tForced minimum alpha = {alpha_min:.6f}: no curvature-producing trial was found")
    return outcome(alpha_min)


def exact(problem, tolerance, dirichlet_rows, fallback):
    """PRIVATE: The exact line search: the root of ``psi(alpha) = F . p`` in ``(0, alpha_max]`` by bisection.

    Follows Heinzmann et al. (2026), Algorithm 2, on the admissible line: a Dirichlet increment that is still pending
    (``F0`` holds the mismatch ``g`` in the owned ``dirichlet_rows``) is applied in full first, ``y0 = u0 - g``, and the
    search runs along the direction with its Dirichlet entries zeroed, so that every trial satisfies the Dirichlet
    conditions and ``psi`` is the derivative of the incremental energy along the line. Accepts ``alpha_max`` when
    ``psi(alpha_max) <= 0`` or ``|psi(alpha_max)| <= tolerance |psi(0)|``; otherwise bisects the sign change until
    ``|psi| <= tolerance |psi(0)|`` or the bracket is narrower than ``alpha_min``, and then takes the left end of the
    bracket (``psi < 0``) if it is not 0, else its right end. A non-finite trial counts as beyond the minimum. When
    ``psi(0)`` is not negative and finite (not a descent direction of an energy), the state returns to ``u0`` and
    ``fallback(F0)`` runs (with a copy of ``F0``, as the predictor's evaluation may overwrite its storage).

    Returns ``(outcome, applied)``: ``applied`` is the increment actually applied from ``u0`` when it is not
    ``alpha p`` (a pending Dirichlet increment), else None; the caller owns it.
    """
    alpha_min = float(problem.limits[0])
    alpha_max = float(problem.limits[1])
    step = problem.step
    rows = np.asarray(dirichlet_rows, dtype=np.int64)
    p = problem.direction.copy()
    predictor = problem.direction.duplicate()
    predictor.set(0.0)
    saved_F0 = None
    applied = None
    try:
        # Every rank writes, also one without Dirichlet rows: a write changes the state of a vector, and PETSc reuses
        # a cached norm only while the state is unchanged, so writing on some ranks only would make the norm below
        # reduce on those ranks alone (a deadlock).
        with p.localForm() as local:
            local.array[rows] = 0.0
        with predictor.localForm() as local:
            local.array[rows] = -problem.F0.getArray(readonly=True)[rows]
        pending = predictor.norm()
        if pending > 0.0:
            saved_F0 = problem.F0.copy()
            problem.update(predictor, step)
            mprint(f"\t\tDirichlet increment applied before the line search (|g| = {pending:.6e})")
            F_base = problem.evaluate(step)
        else:
            F_base = problem.F0
        psi0 = F_base.dot(p)
        mprint(f"\t\tStarting Line Search (exact): F.p = {psi0:.6e}")
        if not np.isfinite(psi0) or psi0 >= 0.0:
            if pending > 0.0:
                predictor.scale(-1.0)
                problem.update(predictor, step)
            outcome = fallback(problem.F0 if saved_F0 is None else saved_F0)
            return outcome, None

        line = SearchProblem(F_base, p, step, problem.evaluate, problem.update, problem.limits)
        path = TrialPath(line)
        threshold = tolerance * abs(psi0)
        nonfinite_trials = 0

        def trial(alpha):
            nonlocal nonfinite_trials
            path.move_to(alpha)
            F_trial = problem.evaluate(step)
            psi = F_trial.dot(p)
            force_norm = F_trial.norm()
            mprint(f"\t\t\tTrial alpha = {alpha:.6f}, F.p = {psi:.6e}, |F| = {force_norm:.6e}")
            if not (np.isfinite(psi) and np.isfinite(force_norm)):
                nonfinite_trials += 1
                return None
            return psi

        psi = trial(alpha_max)
        accepted = None
        if psi is not None and (psi <= 0.0 or abs(psi) <= threshold):
            accepted = (alpha_max, psi)
        else:
            left, right = 0.0, alpha_max
            psi_left, psi_right = psi0, psi
            while right - left > alpha_min:
                alpha = 0.5 * (left + right)
                psi = trial(alpha)
                if psi is not None and abs(psi) <= threshold:
                    accepted = (alpha, psi)
                    break
                if psi is not None and psi < 0.0:
                    left, psi_left = alpha, psi
                else:
                    right, psi_right = alpha, psi
            if accepted is None:
                if left > 0.0:
                    path.move_to(left)
                    accepted = (left, psi_left)
                else:
                    if path.alpha != right:
                        path.move_to(right)
                    accepted = (right, psi_right)
        alpha, psi = accepted
        decreased = psi is not None and (psi <= 0.0 or abs(psi) <= threshold)
        mprint(f"\t\t\tAccepted alpha = {alpha:.6f}")
        if pending > 0.0:
            applied = predictor.copy()
            applied.axpy(alpha, p)
        return LineSearchOutcome(alpha, nonfinite_trials, bool(decreased), "Exact"), applied
    finally:
        for vector in (p, predictor, saved_F0):
            if vector is not None:
                vector.destroy()


def full_step(problem, limit=None):
    """PRIVATE: Take the full step ``d`` (limited in place by ``limit(d, step)`` when given)."""
    if limit is not None:
        limit(problem.direction, problem.step)
    problem.update(problem.direction, problem.step)
    return LineSearchOutcome(1.0, 0, False, "None")


def halve_until_finite(increment, step, update, is_finite, max_halvings=10):
    """PRIVATE: Halve an applied ``increment`` (taking the state back by half of it) while ``is_finite()`` is false,
    at most ``max_halvings`` times. ``increment`` ends as the last increment kept."""
    for _halving in range(max_halvings):
        if is_finite():
            break
        increment.scale(-0.5)
        update(increment, step)
        increment.scale(-1.0)


# ----------------------------------------------------------------------
# Internal Helpers
# ----------------------------------------------------------------------

def _scaled_copy(vector, scale):
    """PRIVATE: An owned copy of ``vector`` scaled by ``scale``."""
    scaled = vector.copy()
    scaled.scale(scale)
    return scaled


def _apply_scaled(problem, scale):
    """PRIVATE: Add ``scale`` times the direction to the fields, releasing the temporary vector."""
    scaled = _scaled_copy(problem.direction, scale)
    try:
        problem.update(scaled, problem.step)
    finally:
        scaled.destroy()
