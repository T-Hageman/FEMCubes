#pragma once
// reduced_cve.h
// Reduced (invariant) integration-point update of Solid:Cohesive_ViscoElastic for the failure
// types r1, r1_DP, r2_coaxial, r2_coaxial_DP, r2_voldev and r2_voldev_DP.
//
// Split:
//   reduced_cve.cpp         - point update and point loop
//   reduced_cve_pybind.cpp  - pybind11 class ReducedCohesiveViscoElasticKernels
//
// The local problem of the kernel (cohesive_viscoelastic_kernels.h) is isotropic. With the trial
// strain eps - eps_v_old = e_v i_hat + e_q n (i_hat the unit volumetric direction, n the unit
// deviatoric direction; in-plane components for intrinsic 2-D), the stress is a i_hat + b n and
// the cohesive strain eta_v i_hat + eta_q n, and the unknowns reduce to the creep multiplier and
// one or two cohesive multipliers. The algorithm is described in femcubes/solids/_reduced_cve.py.
//
// Mandel notation as in the kernel: [e11, e22, e33, sqrt2 e23, sqrt2 e13, sqrt2 e12]; tangents
// are 6 x 6 row major; two cohesive multipliers are stored per point.

#include "cohesive_viscoelastic_kernels.h"

#include <cstddef>
#include <string>

namespace cohesive_viscoelastic {
namespace reduced {

/// Failure potential in the reduced coordinates (eta_v, eta_q).
enum class Surface { R1, R2, R2_COAXIAL_DP, R1_DP };

/// Constants that are the same for all points of an update.
struct Material {
    int     nd;               ///< 2 for intrinsic 2-D, 3 for plane strain, plane stress and 3-D
    Surface surface;
    int     num_multipliers;  ///< 2 for r1, r1_DP, r2_voldev, r2_voldev_DP; 1 for r2_coaxial, r2_coaxial_DP
    bool    dp_split;         ///< r2_voldev_DP: deviatoric strength confined by the elastic pressure
    double  n_exp;            ///< creep exponent
    double  f_s;
    double  kappa;
    double  G2_over_G1;
    double  tan_phi;          ///< tan of the Drucker-Prager friction angle
    double  DP_q;
};

/// The constants of a failure type; rejects r2_opening and unknown types, and nd other than 2 or 3.
Material make_material(int nd, const std::string& failure_type, double n_exp, double f_s, double kappa,
                       double G2_over_G1, double DP_phi, double DP_q);

/// Properties that may vary between points. ``bulk`` is the bulk modulus of the kernel
/// (lame + shear in intrinsic 2-D), ``viscosity`` the J2 stress scale (0: no creep).
struct Properties {
    double lame;
    double shear;
    double bulk;
    double viscosity;
    double f_t;
};

/// Constants of one point for the time step dt.
struct PointConstants {
    double nd;
    double k_vol;        ///< stiffness along i_hat, nd lame + 2 shear
    double k_dev;        ///< stiffness along unit deviatoric directions, 2 shear
    double gamma;        ///< norm of the J2 flow direction, sqrt(nd / 2)
    double sd;           ///< sqrt(nd)
    double visc_coh;     ///< cohesive viscosity of the kernel
    double viscosity;
    double f_t;
    double f_t_vol;      ///< volumetric scale of the r2 potentials
    double f_s_dev;      ///< deviatoric scale of the r2 potentials
    double bulk;
    double creep_rate;   ///< dt (gamma / viscosity)^n, 0 without creep
    double creep_coef;   ///< gamma dt (gamma k_dev / viscosity)^n, the creep-only number per e_q^(n - 1)
};

PointConstants point_constants(const Material& m, const Properties& p, double dt);

/// Creep-only solution s_v = -log(1 - x) of x = c (1 - x)^n on a uniform grid of log10(c), and
/// ds_v / dlog10(c) (femcubes.solids._reduced_cve.creep_only_table). Views, not owned.
struct CreepTable {
    double        lo;     ///< log10(c) of the first value
    double        step;   ///< grid step in log10(c)
    std::size_t   size;
    const double* s_v;
    const double* ds_v;
};

/// Tolerances of the reduced Newton method and of the plane-stress iteration.
struct Settings {
    double tol;                    ///< reduced residual, relative to the stress scale
    int    max_iter;
    double plane_stress_tol;       ///< |sigma_zz| relative to max(d f, |sigma_xx| + |sigma_yy|)
    int    plane_stress_max_iter;
};

/// Reduced state of one point: the stress coordinates (a, b) and their derivatives with
/// respect to the trial invariants (e_v, e_q), the multipliers, eta and the undamaged potential.
struct PointState {
    double a, da_v, da_q;
    double b, db_v, db_q;
    double lambda_v;
    double eta_v, eta_q;
    double lambda_1, lambda_2;
    double psi;
    bool   converged;
};

/// Reduced state at the trial invariants (e_v, e_q) and the clamped damage d.
PointState point_state(const Material& m, const PointConstants& c, const CreepTable& table, const Settings& s,
                       double e_v, double e_q, double d);

/// Output arrays of one point.
struct PointOutput {
    double* stress;          ///< 6
    double* eta;             ///< 6
    double* strain_v;        ///< 6
    double* tangent;         ///< 36
    double* elastic_energy;  ///< 1
    double* psi;             ///< 1
    double* lambda_v;        ///< 1
    double* lambda_c;        ///< 2
};

/// Update of one point with total strain eps and committed viscous strain eps_v_old (6 each).
/// Returns false, and writes nothing, where the reduced Newton method does not converge.
bool update_point(const Material& m, const PointConstants& c, const CreepTable& table, const Settings& s,
                  const double* eps, const double* eps_v_old, double damage, const PointOutput& out);

/// e_zz with sigma_zz = 0 (plane stress, nd = 3) for the in-plane strain of eps. Returns false,
/// leaving e_zz unchanged, where the iteration or a reduced Newton method does not converge.
bool plane_stress_e_zz(const Material& m, const PointConstants& c, const CreepTable& table, const Settings& s,
                       const double* eps, const double* eps_v_old, double damage, double& e_zz);

/// Plane-stress condensation of a tangent (36, row major) in place:
/// C - C[:, zz] C[zz, :] / C[zz, zz], with zero zz row and column (as in the kernel).
void condense_zz(double* tangent);

/// Per-point property arrays: each holds one value for all points or one value per point.
struct PropertyArrays {
    const double* lame;
    const double* shear;
    const double* bulk;
    const double* viscosity;
    const double* f_t;
    std::ptrdiff_t lame_stride, shear_stride, bulk_stride, viscosity_stride, f_t_stride;   ///< 0 or 1

    bool uniform() const;
    Properties at(std::ptrdiff_t i) const;
};

/// Update of n points, flat arrays as in the kernel call (strain, stress, eta, strain_v and
/// strain_v_old 6 per point, tangent 36, lambda_c 2). With plane stress, e_zz is solved and
/// written into strain and the tangent is condensed. Points at which a reduced Newton method
/// (or the plane-stress iteration) does not converge are marked in failed and keep their
/// outputs, which are the kernel's warm-start inputs. Returns the number of failed points.
std::ptrdiff_t update_points(const Material& m, const Settings& s, const CreepTable& table, bool plane_stress,
                             const PropertyArrays& properties, std::ptrdiff_t n, double* strain, double dt,
                             const double* damage, const double* strain_v_old, double* stress, double* eta,
                             double* strain_v, double* tangent, double* elastic_energy, double* psi,
                             double* lambda_v, double* lambda_c, bool* failed);

} // namespace reduced
} // namespace cohesive_viscoelastic
