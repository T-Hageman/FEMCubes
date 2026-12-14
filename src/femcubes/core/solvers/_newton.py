"""Internal Newton--Raphson solver of one staggered step, with the residual-norm line search."""

import time

import numpy as np

from femcubes.core.utils.mpi_utils import mprint
from femcubes.core.solvers._step_solver_base import _BestIterate, _StepSolverBase


class _Newton(_StepSolverBase):
    """PRIVATE: Newton--Raphson iterations with optional backtracking line search (``Step_Solvers``: ``"Newton"``)."""

    def solve_innerstep_newton(self, step: int, residual_scale: np.ndarray) -> None:
        """Solve one staggered model step with Newton--Raphson."""
        K, F = self.physics.Get_Kmat_Fvec(step)
        self._initialize_solver(F, step)
        final_residual = np.inf
        best = _BestIterate()
        failing_line_searches = 0
        initial_norm = None

        for iteration in range(self.max_iterations):
            t_start_iteration = time.time()
            workspace = self._solve_linear_system(K, F, step)
            if self._line_search_type(step) != "None":
                # the line search limits each trial step itself (see Perform_LineSearch)
                self._record_limited_field_updates(workspace.du, step)
                self.Perform_LineSearch(F, workspace.du, step)
                if self.line_search_nonfinite_abort > 0:
                    outcome = self.last_line_search_outcome
                    failing = outcome.nonfinite_trials > 0 and not outcome.merit_decreased
                    failing_line_searches = failing_line_searches + 1 if failing else 0
                    if failing_line_searches >= self.line_search_nonfinite_abort:
                        mprint(f"\t\tWARNING: Line search met non-finite residuals without reducing the merit "
                               f"in {failing_line_searches} consecutive iterations; aborting step {step}.")
                        raise RuntimeError(
                            f"Staggered step {step} line search produced non-finite residuals without "
                            f"descent in {failing_line_searches} consecutive Newton iterations."
                        )
            else:
                self._limit_positive_update(workspace.du, step)
                self._record_field_updates(workspace.du, step)
                self._update_solution(workspace.du, step)
            self._apply_path_following(workspace, step)
            K, F = self.physics.Get_Kmat_Fvec(step)

            residual = self._check_innerstep_convergence(F,step,iteration,residual_scale,t_start_iteration,initial_norm)
            final_residual = residual.norm
            initial_norm = residual.norm if initial_norm is None else initial_norm
            if residual.converged:
                mprint(f"\t\tConverged in {iteration+1} iterations!")
                return
            if self._track_best_iterate(best, residual.norm, step):
                break

        if self._accept_best_iterate(best, step):
            return
        self._raise_innerstep_nonconvergence(step, final_residual, iteration + 1)

    def Perform_LineSearch(self, F_old, du, step):
        """Apply the line search of ``step`` to the Newton update ``du`` and return the accepted step length.

        The search is the step's entry of ``Step_Line_Searches``; steps without
        one, or with ``"None"``, use ``"Backtracking"``: safeguarded residual-norm
        backtracking (halving until ``0.5 ||F||^2`` decreases).

        The trial iterates are ``u0 + alpha du``; when the step solves fields with
        bounds or update caps (``Positive_Fields``, ``Fraction_Fields``,
        ``Max_Field_Update``), they are ``u0 + B(alpha c du)`` instead: ``c`` is the
        ``Max_Field_Update`` factor ``tanh(m) / m`` of the full step ``du`` (1 without
        a cap), so that the trial steps scale with ``alpha``, and ``B`` the limiting
        of ``Positive_Fields`` and ``Fraction_Fields`` evaluated at ``u0``. Limiting
        the full step first and then scaling it would search along a direction that
        need not decrease the residual norm; the limited path follows ``c du`` for
        small ``alpha``, so a Newton direction ``du`` decreases it for small enough
        steps.

        Parameters
        ----------
        F_old : PETSc.Vec
            Residual vector before the trial update.
        du : PETSc.Vec
            Current nonlinear search direction (not yet limited).
        step : int
            Staggered solution step being updated.
        """
        search = self._step_line_search(step)
        return self._run_line_search(search if search in ("Exact", "Wolfe") else "Backtracking", F_old, du, step)

    def _apply_path_following(self, workspace, step):
        """PRIVATE: Apply the load increment of each path-following model of ``step`` after the Newton update.

        A path-following model (one with ``Path_Following_Increment``, e.g. ``Boundary:PathFollowingControl``) sets
        its load from a control equation. It receives ``solve``, which solves with the tangent factorized for this
        iteration for another right-hand side, and ``residual``, which returns a copy of the residual at the current
        state; it returns the change of the step's fields that goes with its load increment, or ``None``. The
        update and its line search before this call are those of the fixed load, so every line search applies.
        """
        for model in self.physics.models.values():
            path_following_increment = getattr(model, "Path_Following_Increment", None)
            if path_following_increment is None:
                continue
            du = path_following_increment(step, lambda rhs: self._solve_again(workspace, rhs),
                                          lambda: self.physics.Get_Fvec(step).copy())
            if du is not None:
                self._update_solution(du, step)
                du.destroy()

    @staticmethod
    def _solve_again(workspace, rhs):
        """PRIVATE: Solve with the operator (and factorization) of the last linear solve of ``workspace`` for ``rhs``."""
        solution = workspace.du.duplicate()
        workspace.ksp.solve(rhs, solution)
        return solution
