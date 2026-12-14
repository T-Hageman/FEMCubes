from dolfinx import fem
import numpy as np
from mpi4py import MPI
from ufl import conditional, grad, gt, inner, max_value, min_value, sqrt, sym

from femcubes.boundary.displacement_control import DisplacementControl
from femcubes.core.utils.mpi_utils import comm


class PathFollowingControl(DisplacementControl):
    r"""Displacement control that follows snap-back: the load is set by the strain increment ahead of the cracks.

    The model loads a boundary through the same penalty as
    ``Boundary:DisplacementControl``, but its target displacement
    :math:`\bar{u}` (the load) is not prescribed: in every step it grows at
    most by ``rate`` times the time step, and less, or decreases, when the
    largest strain increment outside the cracks would otherwise exceed
    :math:`\Delta\tau` = ``strain_rate`` times the time step. This is the
    control by maximum strain increment outside the crack (CMSIOC) of
    :cite:t:`Loiseau2026`, which builds on :cite:t:`Chen1990`: it limits the
    crack growth per step, so the run follows the equilibrium path through
    snap-back, where the displacement-controlled run jumps. Before the cracks
    grow, the rate limit governs and the model acts as
    ``Boundary:DisplacementControl``. Once the strain limit governs, the time
    is a path parameter rather than physical time. Supports 2-D and 3-D
    meshes (not axisymmetric); only the ``_x`` and ``_y`` components can be
    loaded.

    .. rubric:: Fields

    * ``field``: the loaded field, a displacement provided by a solid model,
      with a suffix ``_x`` or ``_y`` for the loaded component. The control
      uses the strain of the full vector field and its committed value
      ``<field>Old``.
    * ``Crack_Field`` (optional): the phase field :math:`\alpha`, read with
      its committed value ``<Crack_Field>Old``.
    * ``<name>_Strain_Increment``: quadrature field on ``Control_Domain``
      holding the controlled strain increment :math:`g` below, written each
      Newton iteration.

    .. rubric:: Weak form

    As ``Boundary:DisplacementControl``, with the load :math:`\bar{u}` of
    this model as target:
    :math:`R_u = \int_{\Gamma_\mathrm{b}} D\,(u - \bar{u})\,\delta u\,\mathrm{d}s`.

    .. rubric:: Outside the weak form

    * Load: after every Newton update of the step (and its line search, done
      at a fixed load) the Newton solver asks the model for a load increment
      :math:`\Delta\lambda`. With :math:`\Delta u_1` the response of the
      step to a unit increase of :math:`\bar{u}` (one more solve with the
      factorized tangent of the iteration), the controlled strain increment
      at each quadrature point of ``Control_Domain`` is

      .. math::

          g = (1 - \alpha_n)\,\frac{\varepsilon_n}{\|\varepsilon_n\|} :
          \bigl(\varepsilon(u) - \varepsilon_n + \Delta\lambda\,\varepsilon(\Delta u_1)\bigr)
          = a + \Delta\lambda\,b,

      with :math:`\varepsilon_n` the strain and :math:`\alpha_n` the phase
      field at the start of the step (points with :math:`\varepsilon_n = 0`
      do not count, and without ``Crack_Field`` :math:`\alpha_n = 0`, the
      control of :cite:t:`Chen1990`). The weight :math:`1 - \alpha_n`
      excludes the cracks, whose opening would otherwise govern. The model
      takes the largest :math:`\Delta\lambda` with :math:`g \le \Delta\tau`
      at every point (the nested intervals of :cite:t:`Lorentz2004`) and
      with :math:`\bar{u} \le \bar{u}_n + \dot{u}\,\Delta t`, and adds
      :math:`\Delta\lambda` to the load and
      :math:`\Delta\lambda\,\Delta u_1` to the fields. If no load satisfies
      all points, the step fails, and the time solver retries it with a
      smaller time step.
    * The unit-load right-hand side is the change of the residual with the
      load (exact, as the residual is affine in :math:`\bar{u}`), assembled
      once per mesh.
    * Global measures as ``Boundary:DisplacementControl`` (``<name>_u`` is
      the load :math:`\bar{u}`), plus ``<name>_Strain_Increment``, the
      largest :math:`g` of the last step. ``F_Cutoff`` ends the run as
      there.
    * No Dirichlet conditions.

    The control assumes quasi-static loading and is rejected with inertia
    (``"Inertia"`` in a material), with a step solver other than
    ``"Newton"``, and with ``Stagnation_Accept_Factor`` (which restores
    fields of an earlier iterate but not the load). All line searches apply.
    As the strain of an element ahead of a crack scales with the crack
    opening over the element size, :math:`\Delta\tau` must be chosen for the
    mesh near the cracks.

    Example model settings
    ----------------------

    .. code-block:: python

        class Params(ParamsTemplate):
            Solution_Steps = {"u": 0, "phasefield": 1}  # REQUIRED: entry for the loaded field
            Models = {
                "BC_Right": {
                    "Type": "Boundary:PathFollowingControl",  # REQUIRED
                    "boundary": "right",      # REQUIRED: boundary group
                    "field": "u_x",           # REQUIRED: displacement field with suffix _x or _y
                    "rate": 1.0e-6,           # REQUIRED: largest loading rate (m/s)
                    "strain_rate": 1.0e-4,    # REQUIRED: largest rate of the strain increment outside the cracks (1/s)
                    "Dummy": 1.0e16,          # REQUIRED: penalty stiffness D (Pa/m)
                    "Crack_Field": "phasefield",  # OPTIONAL (default None): phase field excluded from the control
                    "Control_Domain": "domain",   # OPTIONAL (default "domain"): domain group of the controlled points
                    "F_Cutoff": 0.05,         # OPTIONAL (default None, off): end the run once |F/F_max| drops below this
                    "negativeTime": False,    # OPTIONAL (default False): load also for t + dt < 0
                    "domain": "domain",       # OPTIONAL (default "domain", the full mesh): domain group the boundary bounds
                },
            }
    """

    MODEL_TYPE = "Boundary:PathFollowingControl"

    def __init__(self, name, params, mesh):
        super().__init__(name, params, mesh)
        settings = self.params.Models[self.name]
        self.strain_rate = settings["strain_rate"]
        if not self.strain_rate > 0.0:
            raise ValueError(f"{self.MODEL_TYPE} '{name}': strain_rate must be positive, not {self.strain_rate}.")
        self.crack_field = settings.get("Crack_Field", None)
        self.control_domain = settings.get("Control_Domain", "domain")
        self._reject_unsupported_settings()

        self.load = self._ramp(getattr(self.params, "start_time", 0.0))
        self.load_old = self.load
        self.u_target.value = self.load
        self.max_strain_increment = 0.0

        self.increment_field = f"{self.name}_Strain_Increment"
        mesh.Add_Quadrature_Field(self.increment_field, "Controlled strain increment [-]", domain=self.control_domain)
        self._unit_load = None
        self._direction = None
        self._expressions = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def Update_Weak_Constants(self, time_constant, dt_constant, step: int) -> bool:
        """Keep the target at the load of this model, which only the path-following update changes."""
        return False

    def Path_Following_Increment(self, step, solve, residual):
        """Return the field change of the load increment after a Newton update of ``step`` (see the class docstring).

        Parameters
        ----------
        step : int
            The staggered step just updated; other steps return ``None``.
        solve : callable
            ``solve(rhs)`` returns the solution with the factorized tangent of the iteration.
        residual : callable
            ``residual()`` returns a copy of the residual of the step at the current state.

        Returns
        -------
        PETSc.Vec or None
            ``Delta lambda`` times the unit-load response, to be added to the fields of the step.

        Raises
        ------
        RuntimeError
            If no load increment keeps the strain increment below its limit at every point.
        """
        if step != self.step:
            return None
        direction = solve(self._unit_load_vector(residual))
        a, b = self._control_coefficients(direction, step)
        limit = self.strain_rate * self.params.dt
        scale = comm.allreduce(float(np.max(np.abs(b), initial=0.0)), op=MPI.MAX)
        lower, upper = _admissible_load_increments(a, b, limit, 1.0e-10 * scale)
        lower = comm.allreduce(lower, op=MPI.MAX)
        upper = comm.allreduce(upper, op=MPI.MIN)
        rate_limit = self.load_old + self._ramp(self.params.t + self.params.dt) - self._ramp(self.params.t) - self.load
        increment = min(upper, rate_limit)
        if increment < lower - 1.0e-12 * (abs(lower) + abs(increment)):
            direction.destroy()
            raise RuntimeError(f"{self.name}: no load increment keeps the strain increment outside the cracks below "
                               f"{limit:.3e} at every point (interval [{lower:.3e}, {increment:.3e}]).")

        g = a + increment * b
        self.mesh.fields[self.increment_field].x.array[:] = g
        self.max_strain_increment = comm.allreduce(float(np.max(g, initial=-np.inf)), op=MPI.MAX)
        self.load += increment
        self.u_target.value = self.load
        direction.scale(increment)
        return direction

    def Update_Global_Measures(self) -> None:
        """Report the force, the load and the largest controlled strain increment of the step."""
        super().Update_Global_Measures()
        self.params.Global_Measures[f"{self.name}_Strain_Increment"] = self.max_strain_increment

    def commit(self) -> None:
        """Commit the load; force measures and ``F_Cutoff`` as ``Boundary:DisplacementControl``."""
        super().commit()
        self.load_old = self.load

    def reset_step(self) -> None:
        """Restore the load of the last committed step."""
        self.load = self.load_old
        self.u_target.value = self.load

    def Post_Remesh(self) -> None:
        """Recreate the target constant and drop the mesh-bound unit load and expressions."""
        super().Post_Remesh()
        if self._unit_load is not None:
            self._unit_load.destroy()
        self._unit_load = None
        self._direction = None
        self._expressions = None

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _applied_displacement(self, time, dt) -> float:
        """PRIVATE: The load, which is the target displacement of the penalty."""
        return self.load

    def _ramp(self, time) -> float:
        """PRIVATE: ``rate * time``, held at zero for negative times unless ``negativeTime``."""
        return self.rate * time if (time >= 0.0 or self.negativeTime) else 0.0

    def _reject_unsupported_settings(self) -> None:
        """PRIVATE: Reject settings under which the load of the model would not be consistent with the fields."""
        method = (getattr(self.params, "Step_Solvers", None) or {}).get(self.step, "Newton")
        if method != "Newton":
            raise ValueError(f"{self.MODEL_TYPE} '{self.name}' needs Step_Solvers[{self.step}] = 'Newton', the solver "
                             f"that applies its load increments, not {method!r}.")
        if getattr(self.params, "Stagnation_Accept_Factor", None) is not None:
            raise ValueError(f"{self.MODEL_TYPE} '{self.name}' cannot be combined with Stagnation_Accept_Factor, which "
                             f"restores the fields of an earlier iterate but not the load.")
        inertial = [name for name, material in (getattr(self.params, "Materials", None) or {}).items()
                    if isinstance(material, dict) and material.get("Inertia", False)]
        if inertial:
            raise ValueError(f"{self.MODEL_TYPE} '{self.name}' assumes quasi-static loading, but materials "
                             f"{inertial} have Inertia: True.")

    def _unit_load_vector(self, residual):
        """PRIVATE: ``-dR/d(load)``, from two residual assemblies, cached until the mesh changes."""
        if self._unit_load is None:
            base = residual()
            self.u_target.value = self.load + 1.0
            try:
                shifted = residual()
            finally:
                self.u_target.value = self.load
            base.axpy(-1.0, shifted)
            shifted.destroy()
            self._unit_load = base
        return self._unit_load

    def _control_coefficients(self, direction, step):
        """PRIVATE: ``a`` and ``b`` of the controlled strain increment ``g = a + Delta lambda b`` at the local points."""
        expressions = self._control_expressions()
        names = self.mesh.step_fields[step]
        offsets = self.mesh.get_step_block_offsets(step)
        k = names.index(self.field_name)
        with direction.localForm() as local:
            values = local.array_r[offsets[k]:offsets[k + 1]]
            self._direction.x.array[: values.size] = values
        self._direction.x.scatter_forward()
        return tuple(self.mesh.Evaluate_At_Field_Points(self.increment_field, expression)[:, 0]
                     for expression in expressions)

    def _control_expressions(self):
        """PRIVATE: UFL expressions of ``a`` and ``b``, built once per mesh."""
        if self._expressions is None:
            old_name = f"{self.field_name}Old"
            if old_name not in self.mesh.fields:
                raise ValueError(f"{self.MODEL_TYPE} '{self.name}' needs the committed field '{old_name}' of the "
                                 f"loaded field, which no model provides.")
            u = self.mesh.Get_Field(self.field_name)
            if len(u.ufl_shape) != 1:
                raise ValueError(f"{self.MODEL_TYPE} '{self.name}' controls the strain of field '{self.field_name}', "
                                 f"which must be a vector field.")
            u_old = self.mesh.Get_Field(old_name)
            self._direction = fem.Function(u.function_space)
            eps_old = sym(grad(u_old))
            norm_old = sqrt(inner(eps_old, eps_old))
            weight = 1.0
            if self.crack_field is not None:
                crack_old = self.mesh.Get_Field(f"{self.crack_field}Old")
                support = self.mesh.Get_Field_Support(self.crack_field)
                if not support.is_full and self.control_domain not in support.domain_names:
                    raise ValueError(f"{self.MODEL_TYPE} '{self.name}': Crack_Field '{self.crack_field}' does not "
                                     f"cover Control_Domain '{self.control_domain}'.")
                weight = 1.0 - min_value(max_value(crack_old, 0.0), 1.0)
            factor = conditional(gt(norm_old, 0.0), weight / conditional(gt(norm_old, 0.0), norm_old, 1.0), 0.0)
            self._expressions = (factor * inner(sym(grad(u)) - eps_old, eps_old),
                                 factor * inner(sym(grad(self._direction)), eps_old))
        return self._expressions


def _admissible_load_increments(a, b, limit, threshold):
    """PRIVATE: Bounds ``(lower, upper)`` on ``x`` such that ``a + x b <= limit`` at every point.

    The nested intervals of Lorentz and Badel (2004): a point with ``b > threshold`` bounds ``x`` from above, one with
    ``b < -threshold`` from below; other points do not constrain ``x``. Without bounds the result is (-inf, inf).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    rising = b > threshold
    falling = b < -threshold
    upper = float(np.min((limit - a[rising]) / b[rising], initial=np.inf))
    lower = float(np.max((limit - a[falling]) / b[falling], initial=-np.inf))
    return lower, upper
