"""PRIVATE: principal-space integration-point update of the opening-only r2 criterion, and of the
criterion in the frame of a crack built on it.

Used by ``Solid:Cohesive_ViscoElastic`` with ``FailureType`` "r2_opening" and "r2_crack_frame"; the
C++ kernel of ``Solid:Cohesive_ViscoElastic_Kernel`` has its own implementation of "r2_opening". The
failure potential of "r2_opening" is that of "r2_voldev",

    F(eta) = d sqrt(A tr(eta)^2 + B |dev eta|^2),   A = (f_t_vol / 3)^2,   B = 2 f_s^2 / 3,

but the cohesive strain is restricted to positive semidefinite tensors (no principal cohesive
strain is negative: cracks open, they do not close or slide without opening) instead of
tr(eta) >= 0. The damaged material then carries every stress state without a tensile
principal stress like the intact material (a no-tension material at full damage).

The local problem, min over eta >= 0 of (e - eta) : C : (e - eta) / 2 + F(eta) with the trial
strain e = eps - eps_v_old, is isotropic and convex, so eta is coaxial with e and the unknowns
are its three principal values eta_i >= 0. With the support S of eta fixed, the elastic
stiffness (lame 1 1^T + 2 mu I) and the quadratic form of F ((A - B/3) 1 1^T + B I) restricted
to S share their eigenvectors (1_S and its complement), and stationarity reduces to one scalar
equation in the value of the potential, with a monotone Newton iteration. The seven supports
are enumerated; the feasible candidate (eta_S >= 0) of lowest energy is the minimizer. The
consistent tangent follows from the derivative of the principal stresses (implicit
differentiation on the support) and the rotation of the principal axes.

With J2 creep (creep strain increment dt gamma (gamma |s| / viscosity)^n s / |s| of the stress
deviator s, as in the kernel), the creep-only state comes from the reduced update; only where
the opening is active there, the principal creep increment v (coaxial with e) is solved by
Newton's method on v - dt g(|s|) s(e - v) = 0 with the opening solution as inner problem.

Three stress components (plane strain and 3-D). Plane stress solves sigma_zz = 0 for the
out-of-plane strain per point around this update and condenses the tangent.

"r2_crack_frame" (no creep) distinguishes points with a crack from points without one. A point has a crack
once it has opened; until then it responds as above with the potential d f_t |eta| (A = f_t^2 / 3,
B = f_t^2). A point with a crack has a cohesive strain in the frame of the crack normal n: an opening
along n, a slip on the crack plane and, while the crack is open, a strain in the crack plane, see
:func:`crack_frame_state`. The normal is that of the phase-field crack (:func:`orientation_normals`),
and where the phase field defines none the stored direction of the largest opening reached. This makes
the problem anisotropic: eta is not coaxial with e. A residual stiffness of the total strain is added
at every point, as fully damaged material with an open crack has no other stiffness.

The point functions and the update are compiled (``cpp_kernels/cohesive_viscoelastic/principal_cve.cpp``,
class ``PrincipalCohesiveViscoElasticKernels`` and the point functions of the kernel module); this module
holds their Python interface: the validated constants, the strength scales and the tolerances.
"""

import numpy as np

from femcubes.solids._reduced_cve import ReducedCVEUpdate, creep_only_table
from femcubes.solids.cpp_kernels.cohesive_viscoelastic import _cohesive_viscoelastic_kernels_cpp as _kernels

#: components of the cohesive history per point for "r2_crack_frame": the driving force, the largest
#: principal opening reached, and the Mandel vector of n n^T of the direction n of that opening
CRACK_HISTORY_SLOTS = 8

#: Relative tolerance of the bound of :func:`within_opening_bound` (as in the C++ kernel).
_OPENING_BOUND_TOLERANCE = 1.0e-12


def principal_values(mandel):
    """Principal values (n, 3), largest first, of the symmetric tensors ``mandel`` (n, 6), in
    closed form (trigonometric solution; accurate to about 1e-8 of the deviator norm)."""
    return _kernels.principal_values(mandel)


def strength_ratio(stress, damage, A, B, opening_only):
    """Stress relative to the strength surface of F = d sqrt(A tr(eta)^2 + B |dev eta|^2):
    below 1 inside the surface, 1 on it.

    For "r2_voldev" (tr(eta) >= 0) this is the gauge sqrt(<tr s>_+^2 / (9 A) + |dev s|^2 / B) / d.
    With ``opening_only`` (eta positive semidefinite) the same expression is evaluated for the
    tensile part of the stress (negative principal stresses set to zero), an upper bound of the
    gauge that is exact when no principal stress is compressive. ``damage``, ``A`` and ``B`` are
    numbers or arrays of per-point values.
    """
    return _kernels.principal_strength_ratio(stress, damage, A, B, bool(opening_only))


def opening_strength_scales(f_t, f_s):
    """(A, B) of F = d sqrt(A tr(eta)^2 + B |dev eta|^2): the "r2_voldev" scales (uniaxial tensile
    strength f_t, deviatoric scale 2 f_s / sqrt(3)). ``f_t`` is a number or an array of per-point
    values."""
    if not np.all((0.0 < np.asarray(f_t)) & (np.asarray(f_t) < f_s)):
        raise ValueError("r2_opening needs 0 < f_t < f_s.")
    f_t_vol = f_t / np.sqrt(1.0 - (f_t / f_s) ** 2)
    return (f_t_vol / 3.0) ** 2, 2.0 * f_s * f_s / 3.0


def within_opening_bound(f_t, f_s):
    """Whether f_t <= sqrt(2/3) f_s, per value of ``f_t``: the bound of "r2_opening" up to which
    uniaxial tension opens the lateral directions as well, so that f_t is its uniaxial tensile
    strength. Beyond it only the loaded direction opens, at a larger stress."""
    return (np.asarray(f_t, dtype=float) / f_s) ** 2 <= (2.0 / 3.0) * (1.0 + _OPENING_BOUND_TOLERANCE)


def principal_state(e, d, lame, shear, A, B):
    """Principal-space solution for trial principal strains ``e`` (m, 3) and damage ``d`` (m);
    ``lame``, ``shear``, ``A`` and ``B`` are numbers or arrays (m) of per-point values.

    Returns (sigma, eta, D, F): principal stresses and cohesive strains (m, 3), the derivative
    of the principal stresses with respect to the principal strains (m, 3, 3) and the undamaged
    potential sqrt(A tr(eta)^2 + B |dev eta|^2) (m)."""
    sigma, eta, D, pot = _kernels.principal_state(e, d, lame, shear, A, B)
    return sigma, eta, D.reshape(-1, 3, 3), pot


def crack_frame_strengths(f_t, f_s, f_c):
    """(f_t, f_s, f_c) of the "r2_crack_frame" potential as arrays or numbers: ``f_t`` the uniaxial tensile
    strength and ``f_c`` the compressive strength along an open crack (numbers or arrays of per-point
    values) and ``f_s`` the shear strength of the crack plane (a number). All have to be positive."""
    if not (np.all(np.asarray(f_t) > 0.0) and f_s > 0.0 and np.all(np.asarray(f_c) > 0.0)):
        raise ValueError("r2_crack_frame needs f_t > 0, f_s > 0 and f_c > 0.")
    return np.asarray(f_t, dtype=float), float(f_s), np.asarray(f_c, dtype=float)


def crack_frame_release(lame, shear):
    """Default of the bound k of "r2_crack_frame" (the strain released in the crack plane relative to the
    opening) for the Lame constants ``lame`` and ``shear``: 1, or (1 - nu) / (2 nu) = (lame + 2 shear) / (2 lame)
    where that is smaller (a Poisson ratio nu above 1/3). Up to this value a closed crack has the stiffness
    of intact material under a compressive strain normal to it."""
    return min(1.0, (lame + 2.0 * shear) / (2.0 * lame)) if lame > 0.0 else 1.0


def crack_frame_indicator(stress, f_t):
    """Strength indicator of "r2_crack_frame" for intact material (no crack plane yet) and principal
    stresses ``stress`` (m, 3): negative inside the strength surface, zero on it. The norm of the
    tensile principal stresses over f_t, minus 1."""
    return _kernels.crack_frame_indicator(stress, f_t)


def crack_normals(plane):
    """Unit normals (m, 3) from the stored Mandel vectors ``plane`` (m, 6) of n n^T, and which
    points have one (m,). The tensor, and not n, is stored because it has no sign: the transfer of the
    history to a refined mesh interpolates it per component. A point has a normal if the trace of
    its tensor exceeds 1/2; the normal is the principal direction of the largest principal value."""
    return _kernels.crack_normals(plane)


def orientation_normals(orientation, minimum=1.0e-3, ratio=2.0):
    """Unit crack normals (m, 3) of the phase-field crack from its orientation tensors ``orientation``
    (m, 6, Mandel), and where they are defined (m,). The tensor is T = ell^2 q q^T + ell^4 H H, with q the
    gradient of the phase field and H its second gradient: its largest principal direction is the crack
    normal, on the flanks of the band (q) and on its centre line, where q vanishes (H). The normal is
    defined where the largest principal value exceeds ``minimum`` and ``ratio`` times the next one; the
    update uses the defaults."""
    return _kernels.orientation_normals(orientation, float(minimum), float(ratio))


def crack_frame_state(e, d, lame, shear, f_t, f_s, f_c, normal, release, tol=1.0e-12, max_iter=200):
    """Solution of "r2_crack_frame" at points with a crack, for Mandel trial strains ``e`` (m, 6), damage
    ``d`` (m), unit crack normals ``normal`` (m, 3) and ``lame``, ``shear``, ``f_t``, ``f_s``, ``f_c``
    (numbers or arrays (m) of per-point values); ``release`` is the number k below.

    With n the normal and t_1, t_2 in the crack plane, the cohesive strain has an opening a = n . eta n, a
    slip gamma_k = 2 n . eta t_k and a strain M = (t_k . eta t_l) in the crack plane, with the potential

        F = d sqrt(f_t^2 a^2 + f_s^2 |gamma|^2 + f_t^2 |M_+|^2 + f_c^2 |M_-|^2),

    M_+ and M_- the positive and negative parts of M, and the constraints a >= 0 (a crack does not
    interpenetrate) and |M_i| <= k a for the principal values M_i of M (the strain in the plane is
    released in proportion to the opening, and not in a closed crack). The local problem, the minimum of
    (e - eta) : C : (e - eta) / 2 + F(eta) over the admissible eta, is convex.

    The material is isotropic, so M has the principal directions of the trial strain in the crack plane and
    the slip the direction of its shear on the plane: the unknowns are x = (a, M_1, M_2) and |gamma|. With
    rho = d / (F / d) they solve a problem that is quadratic per combination of the signs of M_1 and M_2
    and of the constraints that are active:

    * neither bound active (4 combinations of signs): the matrix is diagonal plus lame 1 1^T and is inverted
      by the Sherman-Morrison formula. An admissible solution of one of them is the minimizer.
    * otherwise a principal value lies on its bound, M_i = +-k a (12 combinations, with the other one free
      or on its bound as well), or a = 0 and M = 0. The admissible solution whose multipliers of the active
      bounds are non-negative (the optimality conditions) is the minimizer; where round-off leaves none or
      several, the one of lowest energy.

    The energies are taken relative to x = 0, -s . x + x K x / 2 + rho x W x / 2 with s the trial stress, K the
    elastic and W the strength matrix of the frame, which do not cancel where x is small against e. A point
    stays elastic where the limit of rho F(rho) / d as rho -> infinity (the level of the trial stress in the
    strength surface with the bounds) is at most d; elsewhere rho is the only root of rho F(rho) / d - d,
    found by Newton's method in log(rho) inside a bracket.

    Returns a dict with ``stress`` and ``eta`` (m, 6), the consistent ``tangent`` (m, 6, 6), ``potential``
    (F / d, zero at points that stay elastic), ``drive`` (the part of F / d from the opening, the slip and
    M_+: the work of the tensile and shear stresses), ``elastic_energy``, ``opening`` (largest principal
    value of eta) and ``plane`` (m, 6, the Mandel vector of n n^T of its principal direction)."""
    return _kernels.crack_frame_state(e, d, lame, shear, f_t, f_s, f_c, normal, float(release), float(tol),
                                      int(max_iter))


def coupled_state(e, d, v0, creep, n_exp, lame, shear, A, B, start=None, tol=1.0e-12, max_iter=60,
                  roundoff=1.0e-14):
    """Principal-space solution with creep: principal creep increments v (m, 3) with
    v = creep |s|^(n - 1) s, s the deviator of the principal stresses of ``principal_state(e - v)``,
    from the start ``v0``. ``creep`` = dt gamma^(n + 1) / viscosity^n. ``start`` is the result of
    ``principal_state(e - v0, ...)`` if the caller has it. ``creep``, ``lame``, ``shear``, ``A``
    and ``B`` are numbers or arrays (m) of per-point values. Converged where |v - g s| (g = creep |s|^(n - 1))
    is at most ``tol`` max|e| plus ``roundoff`` n g (|lame| + 2 shear) max(|e|, |v|), the scale of its
    round-off: s is the stress of strain differences, small against them where creep is fast.

    Returns (sigma, eta, D, F, v, converged): as ``principal_state``, with D the derivative of
    the principal stresses with respect to the trial principal strains e (creep included)."""
    sigma, eta, D, pot, v, converged = _kernels.principal_coupled_state(
        e, d, v0, creep, float(n_exp), lame, shear, A, B, None if start is None else tuple(start), float(tol),
        int(max_iter), float(roundoff))
    return sigma, eta, D.reshape(-1, 3, 3), pot, v, converged


def _inverse3(M):
    """PRIVATE: inverses of the 3 x 3 matrices M (..., 3, 3), from the adjugate, as in the update. A
    singular matrix gives non-finite entries instead of an exception, which would stall a parallel run
    if raised on one rank only."""
    M = np.asarray(M, dtype=float)
    return _kernels.principal_inverse3(M).reshape(M.shape)


class PrincipalCVEUpdate:
    """Integration-point update of "r2_opening" and "r2_crack_frame", called like the C++ kernel
    (flat arrays, Mandel vectors of 6, tangents of 36). Writes ``stress``, ``eta``, ``strain_v``,
    ``tangent``, ``elastic_energy``, ``psi``, ``lambda_v`` and ``lambda_c``; returns 0 (no fallback
    points). ``lambda_c`` has two values per point for "r2_opening" (the potential, 0) and
    ``CRACK_HISTORY_SLOTS`` for "r2_crack_frame": the driving force, the largest principal opening reached
    and the Mandel vector of n n^T of its direction; the last two are read from ``lambda_c_old``
    (the committed state), which no other failure type reads. ``viscosity`` is the J2 stress scale
    (0: no creep), ``n_exp`` the creep exponent. ``lame``, ``shear``, ``f_t`` and ``viscosity`` are
    numbers, or arrays with one value per point of every call (spatially varying properties);
    ``f_s``, ``kappa`` and ``n_exp`` are the same for all points. The arrays the update writes,
    ``strain`` included, have to be C-contiguous float64 arrays (a ``TypeError`` otherwise, as a copy
    would not be written back).

    "r2_crack_frame" needs ``f_c`` (the compressive strength along an open crack, a number or per-point
    values), ``k_release`` (the bound of the strain in the crack plane relative to the opening) and
    ``kappa_s`` (the residual stiffness of the total strain, as a fraction of the elastic stiffness), and
    its call takes ``orientation``: the orientation tensors (points, 6) of the phase-field crack, see
    :func:`orientation_normals` (``None``: the stored direction of the largest opening is the normal).

    A point at which a local iteration does not converge gets a non-finite stress and the elastic
    tangent, and no exception is raised: the residual of such a trial state is then non-finite
    on every rank, which the line search and the step control of the solver handle, whereas an
    exception on a single rank stalls a parallel run. A point with a non-finite strain keeps its
    non-finite stress.

    ``plane_stress=True``: e_zz is solved from sigma_zz = 0 and written back into ``strain``; the
    tangent is condensed, with zero zz row and column, as in the kernel. The tolerances below are read
    at each call; the creep-only state uses those of ``ReducedCVEUpdate``, read when the update is built."""

    PLANE_STRESS_TOL = 1.0e-9       # |sigma_zz| relative to max(d f, |sigma_xx| + |sigma_yy|)
    PLANE_STRESS_ROUNDOFF = 1.0e-12  # ... plus this fraction of the elastic trial stress (its round-off)
    PLANE_STRESS_MAX_ITER = 60
    COUPLED_TOL = 1.0e-12           # creep: |v - g(|s|) s| relative to max |e|
    COUPLED_ROUNDOFF = 1.0e-14      # ... plus this fraction of n g (|lame| + 2 shear) max(|e|, |v|) (its round-off)
    COUPLED_MAX_ITER = 60
    CRACK_FRAME_TOL = 1.0e-12       # r2_crack_frame: |rho F / d - d| relative to d
    CRACK_FRAME_MAX_ITER = 200

    #: failure types solved in principal space
    FAILURE_TYPES = ("r2_opening", "r2_crack_frame")

    def __init__(self, *, lame, shear, f_t, f_s, kappa, viscosity=0.0, n_exp=1.0, plane_stress=False,
                 true_2d=False, failure_type="r2_opening", f_c=None, k_release=None, kappa_s=None):
        if failure_type not in self.FAILURE_TYPES:
            raise ValueError(f"The principal-space update solves {self.FAILURE_TYPES}, not {failure_type!r}.")
        self.failure_type = failure_type
        if true_2d:
            raise NotImplementedError(f"{failure_type} is not implemented for true_2d.")
        lame, shear, f_t, viscosity = (np.asarray(value, dtype=float) for value in (lame, shear, f_t, viscosity))
        if not np.all((shear > 0.0) & (3.0 * lame + 2.0 * shear > 0.0)):
            raise ValueError(f"{failure_type} needs positive shear and bulk moduli.")
        if not 0.0 < kappa <= 1.0:
            raise ValueError("kappa must satisfy 0 < kappa <= 1.")
        if np.any(viscosity < 0.0) or (np.any(viscosity > 0.0) and n_exp < 1.0):
            raise ValueError(f"{failure_type} needs viscosity >= 0 and a creep exponent n >= 1.")
        self.lame, self.shear, self.kappa = lame, shear, float(kappa)
        self.viscosity, self.n_exp = viscosity, float(n_exp)
        crack_frame = failure_type == "r2_crack_frame"
        if crack_frame:
            if np.any(viscosity > 0.0):
                raise NotImplementedError("r2_crack_frame is not implemented with creep.")
            if f_c is None or k_release is None or kappa_s is None:
                raise ValueError("r2_crack_frame needs f_c, k_release and kappa_s.")
            if not (k_release > 0.0 and 0.0 < kappa_s <= 1.0):
                raise ValueError("r2_crack_frame needs k_release > 0 and 0 < kappa_s <= 1.")
            # strengths (f_t, f_s) in the places of (A, B)
            self.A, self.B, self.f_c = crack_frame_strengths(f_t, f_s, f_c)
            self.k_release, self.kappa_s = float(k_release), float(kappa_s)
        else:
            self.A, self.B = opening_strength_scales(f_t, f_s)
            if not np.all(within_opening_bound(f_t, f_s)):
                raise ValueError("r2_opening requires f_t <= sqrt(2/3) f_s for f_t to be the uniaxial tensile strength.")
        self.plane_stress = bool(plane_stress)
        self.strength = np.maximum(f_t, float(f_s))
        creep = bool(np.any(self.viscosity > 0.0))
        # with creep, the creep-only state of every point is the reduced update with unreachable strengths
        self._kernel = _kernels.PrincipalCohesiveViscoElasticKernels(
            failure_type, self.kappa, self.n_exp, float(f_s), self.k_release if crack_frame else 0.0,
            self.kappa_s if crack_frame else 0.0, self.plane_stress, creep_only_table(self.n_exp) if creep else None,
            ReducedCVEUpdate.TOL, ReducedCVEUpdate.MAX_ITER)
        # one value for all points, or one per point; r2_opening does not use f_c
        self._properties = [np.ascontiguousarray(value, dtype=np.float64).reshape(-1)
                            for value in (lame, shear, f_t, viscosity, self.f_c if crack_frame else 0.0,
                                          self.A, self.B)]

    def __call__(self, strain, dt, damage, stress, eta, eta_old, strain_v, strain_v_old, tangent,
                 elastic_energy, psi, lambda_v, lambda_c, lambda_c_old, orientation=None):
        if orientation is not None and self.failure_type != "r2_crack_frame":
            raise ValueError(f"{self.failure_type} takes no orientation.")
        self._kernel(strain, float(dt), damage, *self._properties, stress, eta, strain_v, strain_v_old, tangent,
                     elastic_energy, psi, lambda_v, lambda_c, lambda_c_old, orientation,
                     self.PLANE_STRESS_TOL, self.PLANE_STRESS_ROUNDOFF, self.PLANE_STRESS_MAX_ITER,
                     self.COUPLED_TOL, self.COUPLED_ROUNDOFF, self.COUPLED_MAX_ITER, self.CRACK_FRAME_TOL,
                     self.CRACK_FRAME_MAX_ITER)
        return 0
