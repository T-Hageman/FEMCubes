"""Boundary condition model for shallow-ice thickness and level-set transport."""

import math
from typing import List, Optional

from dolfinx import fem
from mpi4py import MPI
from ufl import FacetNormal, conditional, dot, lt

from femcubes.core.base_model import BaseModel
from femcubes.glaciology.ice_material import IceMaterial
from femcubes.glaciology.level_set import smooth_level_set_heaviside
from femcubes.glaciology.shallow_ice import _front_pressure, _grounded_indicator, _ocean_parameters


class ShallowIceBC(BaseModel):
    r"""Thickness, velocity and level-set boundary conditions for :doc:`shallow_ice`.

    The model sets the boundary values of the shallow-ice problem on one
    boundary group. The velocity components and the level-set value are
    imposed strongly, whereas the thickness, a discontinuous (DG) field,
    enters as the upwind value of the inflow facets, so that exactly
    :math:`h_\mathrm{in}\,\mathbf{v}\cdot\mathbf{n}` of ice flows in. With
    ``Front_Ocean_Stress``, the boundary is an ice front: the difference
    between the ice and ocean pressures acts on it, as on the level-set
    front inside the domain, so that ice reaching an outflow boundary is not
    left traction-free. Every entry is optional; a model without any
    contributes nothing. 2-D (``v_x``, ``v_y``).

    .. rubric:: Fields

    * ``h``, ``v``: provided by :doc:`shallow_ice`; ``LS``: provided by
      :doc:`level_set`. ``boundary`` must lie on the support of ``h`` for the
      inflow term.
    * Registers no fields.

    .. rubric:: Weak form

    With ``h`` set, the contribution to the residual of ``h`` (step of
    ``h``), with test function :math:`\delta h` and :math:`\Gamma_b` the
    boundary group ``boundary``, is

    .. math::

        R_h = \int_{\Gamma_b} H\,(h_\mathrm{in} - h)\,
              \langle\mathbf{v}\cdot\mathbf{n}\rangle_-\,\delta h\,\mathrm{d}s,

    with :math:`h_\mathrm{in}` = ``h``, :math:`\langle x\rangle_- = \min(x, 0)`,
    the outward normal :math:`\mathbf{n}` and the active-ice weight
    :math:`H` (1 without a level set) of :doc:`shallow_ice`. Added to the
    outer-boundary flux of :doc:`shallow_ice`, which uses the interior
    thickness, it makes :math:`h_\mathrm{in}` the upwind thickness of the
    facets where ice flows in; facets with :math:`\mathbf{v}\cdot\mathbf{n}\ge0`
    keep the interior thickness, and without inflow velocity no ice enters.

    With ``Front_Ocean_Stress``, the contribution to the residual of
    :math:`\mathbf{v}` (step of ``v``), with test function
    :math:`\delta\mathbf{v}` and outward normal :math:`\mathbf{n}`, is

    .. math::

        R_{\mathbf{v}} = -\int_{\Gamma_b} H\,P\,\delta\mathbf{v}\cdot\mathbf{n}\,\mathrm{d}s,

    with the front pressure :math:`P` and the active-ice weight :math:`H`
    (1 without a level set) of :doc:`shallow_ice`, which applies the same
    pressure on the level-set front: the depth-integrated membrane stress
    of the ice balances the pressure difference
    :math:`\tfrac12|g|(\rho h^2 - \rho_o d^2)`, for example
    :math:`\tfrac12\rho|g|h^2(1-\rho/\rho_o)` for floating ice
    :cite:p:`Macayeal1989`. The Jacobians are exact.

    .. rubric:: Outside the weak form

    * Dirichlet conditions on ``v``: component 0 to ``v_x`` and component 1
      to ``v_y``, each only if given.
    * With ``h``: global measure ``<name>_Inflow``, the ice entering
      through the boundary,
      :math:`\int_{\Gamma_b} H\,h_\mathrm{in}\,\langle-\mathbf{v}\cdot\mathbf{n}\rangle_+\,\mathrm{d}s`
      (m^3/s).
    * Dirichlet condition on ``LS``: ``LS`` if given; otherwise, if ``h`` is
      given and ``Solution_Steps`` contains ``"LS"``,
      :math:`3w` with :math:`w` = ``Level_Set["Transition_Width"]``
      (fully inside ice). None for velocity-only boundaries.
    * No state variables or outputs.

    Example model settings
    ----------------------

    .. code-block:: python

        class Params(ParamsTemplate):
            Solution_Steps = {"v": 0, "h": 1, "LS": 2}  # REQUIRED: "v" and "h"; "LS" OPTIONAL
            Level_Set = {"Transition_Width": 2000.0}    # REQUIRED with "LS" in Solution_Steps (m)
            Models = {
                "BC_Inlet": {
                    "Type": "Glaciology:ShallowIceBC",  # REQUIRED
                    "boundary": "left",                 # REQUIRED: boundary group
                    "h": 100.0,                         # OPTIONAL (default None): thickness h_in of the inflowing ice (m)
                    "LS": 6000.0,                       # OPTIONAL (default 3 w if "h" is given, else None): LS value (m)
                    "v_x": 1.0e-5,                      # OPTIONAL (default None): x velocity (m/s)
                    "v_y": 0.0,                         # OPTIONAL (default None): y velocity (m/s)
                },
                "BC_Outlet": {
                    "Type": "Glaciology:ShallowIceBC",  # REQUIRED
                    "boundary": "right",                # REQUIRED: boundary group
                    "Front_Ocean_Stress": True,         # OPTIONAL (default False): ice/ocean pressure on the boundary
                },
            }
    """

    MODEL_TYPE = "Glaciology:ShallowIceBC"

    def __init__(self, name, params, mesh):
        super().__init__(name, params, mesh)

        model_cfg = params.Models[name]
        self.boundary = model_cfg["boundary"]
        self.h_inlet: Optional[float] = model_cfg.get("h", None)
        self.LS: Optional[float] = model_cfg.get("LS", None)
        if "h_penalty" in model_cfg:
            raise ValueError("Glaciology:ShallowIceBC has no 'h_penalty': the inflow thickness 'h' is the upwind "
                             "thickness of the inflow facets, without a penalty.")
        self.v_x: Optional[float] = model_cfg.get("v_x", None)
        self.v_y: Optional[float] = model_cfg.get("v_y", None)
        self.front_ocean_stress: bool = bool(model_cfg.get("Front_Ocean_Stress", False))

        self.step_V = params.Solution_Steps["v"]
        self.step_H = params.Solution_Steps["h"]
        self.step_LS = params.Solution_Steps.get("LS", None)
        self.default_LS = self._get_default_level_set_value(params)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def Get_Weak_Form(self, time_constant, dt_constant, step: int):
        """Add the inflow thickness on the inflow facets (step of ``h``) and the front pressure (step of ``v``).

        Returns ``None`` when neither applies to ``step``.
        """
        K, F = None, None
        if step == self.step_H and self.h_inlet is not None:
            K, F = self._inflow_forms(step)

        if step == self.step_V and self.front_ocean_stress:
            K_v, F_v = self._front_stress_forms(step)
            F = F_v if F is None else F + F_v
            if K_v is not None:
                K = K_v if K is None else K + K_v

        return None if F is None else (K, F)

    def Update_Global_Measures(self) -> None:
        """With an inflow thickness, set ``<name>_Inflow``, the ice entering through the boundary (m^3/s)."""
        if self.h_inlet is None:
            return
        v = self.mesh.Get_Field("v")
        normal_velocity = dot(v, FacetNormal(self.mesh.mesh))
        inflow = self._active_weight() * self.h_inlet * conditional(lt(normal_velocity, 0.0), -normal_velocity, 0.0)
        ds_boundary = self.mesh.Get_Field_Boundary_Integrator("h", self.boundary)
        local = fem.assemble_scalar(self.mesh.Compile_Form(inflow * ds_boundary))
        self.params.Global_Measures[f"{self.name}_Inflow"] = self.mesh.mesh.comm.allreduce(float(local), op=MPI.SUM)

    def get_bcs_for_field(self, field_name: str) -> Optional[List]:
        """Return strong Dirichlet BCs contributed by this boundary model."""
        if field_name == "v":
            bcs = []
            if self.v_x is not None:
                bcs += self.mesh.Build_Increment_Dirichlet_BCs("v", self.boundary, self.v_x, component=0)
            if self.v_y is not None:
                bcs += self.mesh.Build_Increment_Dirichlet_BCs("v", self.boundary, self.v_y, component=1)
            return bcs if bcs else None

        if field_name == "LS":
            if self.LS is not None:
                return self.mesh.Build_Increment_Dirichlet_BCs("LS", self.boundary, self.LS)
            if self.h_inlet is not None:
                return self.mesh.Build_Increment_Dirichlet_BCs("LS", self.boundary, self.default_LS)
            return None

        return None

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _inflow_forms(self, step: int):
        """PRIVATE: Return ``(K, F)`` replacing the interior by the inflow thickness on the inflow facets."""
        h = self.mesh.Get_Field("h", step=self.step_H)
        v = self.mesh.Get_Field("v", step=self.step_V)
        h_t = self.mesh.Get_TestFunction("h", self.step_H)
        h_tr = self.mesh.Get_Trial_Function("h", self.step_H)
        ds_boundary = self.mesh.Get_Field_Boundary_Integrator("h", self.boundary)
        normal = FacetNormal(self.mesh.mesh)
        active = self._active_weight()

        normal_velocity = dot(v, normal)
        inflow_velocity = conditional(lt(normal_velocity, 0.0), normal_velocity, 0.0)
        F = active * (self.h_inlet - h) * inflow_velocity * h_t * ds_boundary
        K = -active * h_tr * inflow_velocity * h_t * ds_boundary
        if step == self.step_V:
            v_tr = self.mesh.Get_Trial_Function("v", self.step_V)
            is_inflow = conditional(lt(normal_velocity, 0.0), 1.0, 0.0)
            K += active * (self.h_inlet - h) * is_inflow * dot(v_tr, normal) * h_t * ds_boundary
        return K, F

    def _active_weight(self):
        """PRIVATE: Return the active-ice weight of the level set, or 1 without one."""
        if self.step_LS is None:
            return 1.0
        return smooth_level_set_heaviside(self.mesh.Get_Field("LS"), float(self.params.Level_Set["Transition_Width"]))

    def _front_stress_forms(self, step: int):
        """PRIVATE: Return ``(K, F)`` of the front pressure on the boundary (``K`` is ``None`` unless ``h`` shares the step)."""
        h = self.mesh.Get_Field("h", step=self.step_H)
        z = self.mesh.Get_Field("z")
        h_tr = self.mesh.Get_Trial_Function("h", self.step_H)
        v_t = self.mesh.Get_TestFunction("v", self.step_V)
        rho = IceMaterial().Get_Density(0.0, self.mesh.Get_Field("T"))
        rho_ocean, sea_level = _ocean_parameters(self.params)
        grounded = _grounded_indicator(h, z, rho, rho_ocean, sea_level, self.params.gravity)
        pressure, pressure_tr = _front_pressure(h, h_tr, z, grounded, rho, rho_ocean, sea_level, self.params.gravity)
        active = self._active_weight()

        normal = FacetNormal(self.mesh.mesh)
        ds_boundary = self.mesh.Get_Field_Boundary_Integrator("v", self.boundary)
        F = -active * pressure * dot(v_t, normal) * ds_boundary
        K = -active * pressure_tr * dot(v_t, normal) * ds_boundary if step == self.step_H else None
        return K, F

    def _get_default_level_set_value(self, params) -> Optional[float]:
        """PRIVATE: Return the default LS inflow value for prescribed-height boundaries."""
        if self.step_LS is None:
            return None

        width = float(params.Level_Set["Transition_Width"])
        if not math.isfinite(width) or width <= 0.0:
            raise ValueError("Glaciology:ShallowIceBC Level_Set_Transition_Width must be a positive finite number.")
        return 3.0 * width
