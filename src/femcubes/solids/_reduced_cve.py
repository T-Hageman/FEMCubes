"""PRIVATE: reduced (invariant) integration-point update of ``Solid:Cohesive_ViscoElastic``.

The local problem of the C++ kernel of ``Solid:Cohesive_ViscoElastic_Kernel`` (stress,
J2 creep multiplier and one or two cohesive multipliers, Fischer-Burmeister complementarity)
is isotropic: with the trial strain ``eps - eps_v_old = e_v i_hat + e_q n`` (``i_hat`` the unit
volumetric direction, ``n`` the unit deviatoric direction; in-plane components for intrinsic
2-D), the creep strain, the cohesive strain directions of every ``FailureType`` and the stress
all lie in span(i_hat, n). The stress is ``a i_hat + b n`` and the unknowns reduce to the creep
multiplier and the cohesive multipliers, two or three scalars per point:

* the creep-only state (no cohesive strain) solves the scalar equation ``x = c (1 - x)^n``
  in one dimensionless number; it is solved once per creep exponent and tabulated;
* the cohesive modes are tested at the creep-only state exactly as in the kernel (the drive
  of each mode at a probe multiplier, and the dual-norm onset test of the split r2 criteria);
* only if a mode is active, the reduced complementarity system is solved by a semi-smooth
  Newton method (Fischer-Burmeister, backtracking line search) in two or three unknowns;
* the consistent tangent follows by implicit differentiation of the reduced system, plus the
  rotation of ``n`` with the strain;
* plane stress solves sigma_zz(e_zz) = 0 per point (safeguarded Newton), with the condensed
  tangent of the kernel.

The failure potentials F(eta) of all failure types are written in the reduced coordinates
(eta = eta_v i_hat + eta_q n) with the kernel's branch selection, penalties and
regularizations, so the update reproduces the kernel to its tolerance. Points at which the
reduced Newton method does not converge are recomputed by the kernel (``fallback``).

The point update is compiled (``cpp_kernels/cohesive_viscoelastic/reduced_cve.cpp``, class
``ReducedCohesiveViscoElasticKernels`` of the kernel module); this module holds its Python
interface: the validated constants, the creep-only table and the fallback.
"""

import functools
import math
from dataclasses import dataclass

import numpy as np

from femcubes.solids.cpp_kernels.cohesive_viscoelastic._cohesive_viscoelastic_kernels_cpp import (
    ReducedCohesiveViscoElasticKernels as _ReducedKernels,
    condense_zz as _condense_zz_tangents,
)

# Failure types of the reduced update ("r2_opening" is solved in principal space, femcubes.solids._principal_cve).
FAILURE_TYPES = ("r1", "r1_DP", "r2_coaxial", "r2_coaxial_DP", "r2_voldev", "r2_voldev_DP")
DP_TYPES = ("r1_DP", "r2_coaxial_DP", "r2_voldev_DP")

# Creep-only table: log10 of the creep number c from -30 to 14 (44001 points, 0.001 decades).
CREEP_TABLE = (-30.0, 14.0, 44001)


@dataclass(frozen=True)
class ReducedCVEMaterial:
    """Material constants of the reduced local problem, as used by the C++ kernel.

    ``nd`` is 2 for intrinsic 2-D (``true_2d``) and 3 for plane strain, plane stress and 3-D.
    ``bulk`` is the bulk modulus the kernel uses (cohesive viscosity, elastic energy and the
    DP confinement): ``lame + shear`` in intrinsic 2-D, the material's ``Bulk`` otherwise
    (:meth:`from_model_constants` applies this). ``viscosity`` is the J2 stress scale (0
    disables creep), ``DP_phi`` in degrees.

    ``lame``, ``shear``, ``bulk``, ``viscosity`` and ``f_t`` are numbers, or arrays with one
    value per point of the update for spatially varying properties; the other constants, and
    the creep exponent, are the same for all points.
    """

    nd: int
    lame: float
    shear: float
    bulk: float
    viscosity: float
    n_exp: float
    f_t: float
    f_s: float
    kappa: float
    failure_type: str
    G2_over_G1: float = 1.0
    DP_phi: float = 0.0
    DP_q: float = 0.0

    def __post_init__(self):
        if self.nd not in (2, 3):
            raise ValueError(f"nd must be 2 (intrinsic 2-D) or 3, got {self.nd}.")
        if self.failure_type not in FAILURE_TYPES:
            raise ValueError(f"Unknown FailureType {self.failure_type!r}; supported: {sorted(FAILURE_TYPES)}.")
        if not np.all((self.shear > 0.0) & (self.bulk > 0.0) & (self.lame + 2.0 * self.shear / self.nd > 0.0)):
            raise ValueError("The reduced update needs positive shear and bulk moduli.")
        if not (np.all(self.f_t > 0.0) and self.f_s > 0.0):
            raise ValueError("The reduced update needs positive strengths f_t and f_s.")
        if self.failure_type in ("r2_voldev", "r2_voldev_DP") and not np.all(self.f_t < self.f_s):
            raise ValueError("r2_voldev and r2_voldev_DP need f_s > f_t.")
        if not (0.0 < self.kappa <= 1.0):
            raise ValueError("kappa must satisfy 0 < kappa <= 1.")
        if np.any(self.viscosity < 0.0) or (np.any(self.viscosity > 0.0) and self.n_exp < 1.0):
            raise ValueError("The reduced update needs viscosity >= 0 and a creep exponent n >= 1.")
        if not self.G2_over_G1 > 0.0:
            raise ValueError("G2_over_G1 must be positive.")
        if self.failure_type in DP_TYPES:
            if self.DP_phi < 0.0 or self.DP_q < self.f_s or (self.DP_phi <= 0.0 and self.DP_q > self.f_s):
                raise ValueError("DP criteria need DP_phi >= 0, DP_q >= f_s, and DP_phi > 0 when DP_q > f_s.")

    @classmethod
    def from_model_constants(cls, *, true_2d, lame, shear, bulk, viscosity, n_exp, f_t, f_s, kappa, failure_type,
                             G2_over_G1=1.0, DP_phi=0.0, DP_q=None):
        """Constants as ``Solid:Cohesive_ViscoElastic`` passes them to its kernel (``DP_q`` defaults to f_s)."""
        return cls(nd=2 if true_2d else 3, lame=lame, shear=shear, bulk=(lame + shear) if true_2d else bulk,
                   viscosity=viscosity, n_exp=n_exp, f_t=f_t, f_s=f_s, kappa=kappa, failure_type=failure_type,
                   G2_over_G1=G2_over_G1, DP_phi=DP_phi, DP_q=f_s if DP_q is None else DP_q)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def k_vol(self) -> float:
        """Stiffness along the unit volumetric direction, nd lame + 2 shear."""
        return self.nd * self.lame + 2.0 * self.shear

    @property
    def k_dev(self) -> float:
        """Stiffness along unit deviatoric directions, 2 shear."""
        return 2.0 * self.shear

    @property
    def gamma(self) -> float:
        """Norm of the J2 flow direction, sqrt(nd / 2)."""
        return math.sqrt(self.nd / 2.0)

    @property
    def youngs(self) -> float:
        """Young's modulus of the nd-dimensional material."""
        lame, mu = self.lame, self.shear
        if self.nd == 2:
            return 4.0 * mu * (lame + mu) / (lame + 2.0 * mu)
        return mu * (3.0 * lame + 2.0 * mu) / (lame + mu)


@functools.lru_cache(maxsize=8)
def creep_only_table(n_exp):
    """Creep-only solution s_v = -log(1 - x) of x = c (1 - x)^n on the table grid (bisection to
    round-off), with ds_v / dlog10(c): (axis (lo, step), s_v, ds_v)."""
    lo, hi, n = CREEP_TABLE
    log_c = np.linspace(lo, hi, n)
    c = 10.0 ** log_c
    x_lo, x_hi = np.zeros(n), np.ones(n)
    for _ in range(200):
        mid = 0.5 * (x_lo + x_hi)
        below = mid - c * (1.0 - mid) ** n_exp < 0.0
        x_lo, x_hi = np.where(below, mid, x_lo), np.where(below, x_hi, mid)
    x = 0.5 * (x_lo + x_hi)
    s_v = -np.log1p(-x)
    dx_dc = (1.0 - x) ** n_exp / (1.0 + n_exp * c * (1.0 - x) ** (n_exp - 1.0))
    ds_v = c * math.log(10.0) * dx_dc / (1.0 - x)
    return np.array([lo, (hi - lo) / (n - 1)]), s_v, ds_v


class ReducedCVEUpdate:
    """Integration-point update of ``Solid:Cohesive_ViscoElastic`` in reduced form (every FailureType but "r2_opening").

    Called like the C++ kernel, ``update(strain, dt, damage, stress, eta, eta_old, strain_v,
    strain_v_old, tangent, elastic_energy, psi, lambda_v, lambda_c, lambda_c_old)`` with flat
    arrays (Mandel vectors of 6, tangents of 36, two cohesive multipliers per point); writes
    ``stress``, ``eta``, ``strain_v``, ``tangent``, ``elastic_energy``, ``psi``, ``lambda_v``
    and ``lambda_c`` and returns the number of points recomputed by ``fallback``. The reduced
    solution depends only on the strain, the committed viscous strain, the time step and the
    damage; ``eta_old`` and ``lambda_c_old`` (the kernel's warm start) are passed on to the
    fallback only. The arrays the update writes, ``strain`` included, have to be C-contiguous
    float64 arrays (a ``TypeError`` otherwise, as a copy would not be written back).

    ``plane_stress=True`` (``material.nd == 3``): e_zz is solved from sigma_zz = 0 and written
    back into ``strain``; the tangent is condensed, with zero zz row and column, as in the
    kernel. ``fallback`` is a kernel-signature update (the C++ kernel of the same material) for
    points at which the reduced Newton method does not converge; without it such points raise.
    With per-point properties in ``material``, its arrays hold one value per point of the call.
    The tolerances below are read when the update is built.
    """

    TOL = 1.0e-12                   # reduced residual, relative to the stress scale
    MAX_ITER = 60
    PLANE_STRESS_TOL = 1.0e-9       # |sigma_zz| relative to max(d f, |sigma_xx| + |sigma_yy|)
    PLANE_STRESS_MAX_ITER = 60

    def __init__(self, material: ReducedCVEMaterial, plane_stress=False, fallback=None):
        if plane_stress and material.nd != 3:
            raise ValueError("Plane stress needs the 3-D (nd = 3) reduced material.")
        self.material = material
        self.plane_stress = bool(plane_stress)
        self.fallback = fallback
        m = material
        self._kernel = _ReducedKernels(m.nd, m.failure_type, float(m.n_exp), float(m.f_s), float(m.kappa),
                                       float(m.G2_over_G1), float(m.DP_phi), float(m.DP_q), self.plane_stress,
                                       *creep_only_table(float(m.n_exp)), self.TOL, self.MAX_ITER,
                                       self.PLANE_STRESS_TOL, self.PLANE_STRESS_MAX_ITER)
        # one value for all points, or one per point
        self._properties = [np.ascontiguousarray(value, dtype=np.float64).reshape(-1)
                            for value in (m.lame, m.shear, m.bulk, m.viscosity, m.f_t)]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def __call__(self, strain, dt, damage, stress, eta, eta_old, strain_v, strain_v_old, tangent,
                 elastic_energy, psi, lambda_v, lambda_c, lambda_c_old):
        if damage.size == 0:
            return 0
        failed = self._kernel(strain, float(dt), damage, *self._properties, stress, eta, strain_v, strain_v_old,
                              tangent, elastic_energy, psi, lambda_v, lambda_c)
        return self._recompute_failed(failed, strain, dt, damage, stress, eta, eta_old, strain_v, strain_v_old,
                                      tangent, elastic_energy, psi, lambda_v, lambda_c, lambda_c_old)

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _recompute_failed(self, failed, strain, dt, damage, stress, eta, eta_old, strain_v, strain_v_old, tangent,
                          elastic_energy, psi, lambda_v, lambda_c, lambda_c_old):
        """PRIVATE: recompute the points the reduced Newton method did not converge at with the fallback."""
        idx = np.flatnonzero(failed)
        if idx.size == 0:
            return 0
        if self.fallback is None:
            raise RuntimeError(f"Reduced CVE update did not converge at {idx.size} points and has no fallback.")
        n = damage.size
        views = [a.reshape(n, -1) for a in (strain, stress, eta, eta_old, strain_v, strain_v_old, tangent,
                                            elastic_energy, psi, lambda_v, lambda_c, lambda_c_old)]
        sub = [np.ascontiguousarray(v[idx]).ravel() for v in views]
        dam = np.ascontiguousarray(damage.reshape(n)[idx])
        self._call_fallback(idx, sub, dt, dam)
        for v, s in zip(views, sub):
            v[idx] = s.reshape(idx.size, -1)
        return int(idx.size)

    def _call_fallback(self, idx, sub, dt, damage):
        """PRIVATE: run the fallback on the points ``idx``; ``sub`` holds their arrays in the
        kernel's order (strain, stress, ..., lambda_c_old), ``damage`` their damage."""
        self.fallback(sub[0], dt, damage, *sub[1:])


def _condense_zz(tangent):
    """PRIVATE: plane-stress condensation of the (n, 36) tangents (C-contiguous float64) in place:
    C - C[:, zz] C[zz, :] / C[zz, zz], with zero zz row and column (as in the C++ kernel)."""
    _condense_zz_tangents(tangent)
