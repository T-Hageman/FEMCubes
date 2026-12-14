#pragma once
// principal_cve.h
// Principal-space integration-point update of Solid:Cohesive_ViscoElastic for the failure types
// r2_opening and r2_crack_frame. The algorithm is described in femcubes/solids/_principal_cve.py.
//
// Split:
//   principal_cve.cpp         - point functions and point updates
//   principal_cve_pybind.cpp  - pybind11 bindings: vectorized point functions and the class
//                               PrincipalCohesiveViscoElasticKernels
//
// Mandel notation as in the kernel: [e11, e22, e33, sqrt2 e23, sqrt2 e13, sqrt2 e12]; tangents
// are 6 x 6 row major. Principal values and directions are in ascending order, as returned by
// numpy.linalg.eigh, except for principal_values (largest first).

#include "reduced_cve.h"

#include <cstddef>

namespace cohesive_viscoelastic {
namespace principal {

/// Components of lambda_c per point for r2_crack_frame: the driving force, the largest principal
/// opening reached and the Mandel vector of n n^T of its direction n.
constexpr int CRACK_HISTORY_SLOTS = 8;
/// Components of lambda_c per point for r2_opening: the undegraded potential and 0.
constexpr int OPENING_HISTORY_SLOTS = 2;

// --------------------------------------------------------------------------
//  Point functions
// --------------------------------------------------------------------------

/// Principal values (3, largest first) of a symmetric tensor (Mandel vector), in closed form.
void principal_values(const double* mandel, double* values);

/// Stress relative to the strength surface of F = d sqrt(A tr(eta)^2 + B |dev eta|^2); with
/// opening_only for the tensile part of the stress.
double strength_ratio(const double* stress, double damage, double A, double B, bool opening_only);

/// Strength indicator of r2_crack_frame for intact material: the norm of the tensile principal
/// stresses (3) over f_t, minus 1.
double crack_frame_indicator(const double* principal_stress, double f_t);

/// Inverse of a 3 x 3 matrix (row major) from the adjugate; non-finite entries if it is singular.
void inverse3(const double* M, double* inverse);

/// Principal-space solution of r2_opening for the trial principal strains e (3).
struct PrincipalState {
    double sigma[3];    ///< principal stresses
    double eta[3];      ///< principal cohesive strains
    double D[9];        ///< dsigma_i / de_j, row major
    double potential;   ///< undamaged potential sqrt(A tr(eta)^2 + B |dev eta|^2)
    double theta[3];    ///< (sigma_i - sigma_j) / (e_i - e_j) for the pairs (0, 1), (0, 2), (1, 2) where both
                        ///< directions open or both do not (NaN for the others)
};

PrincipalState principal_state(const double* e, double d, double lame, double shear, double A, double B);

/// Principal-space solution with creep: principal creep increments v with v = creep |s|^(n - 1) s.
struct CoupledState {
    PrincipalState state;   ///< D is the derivative with respect to the trial principal strains, creep included
    double v[3];
    bool converged;
};

/// ``start`` is principal_state(e - v0) if the caller has it, or nullptr. Converged where |v - g s| is at most
/// tol max|e| plus roundoff n g (|lame| + 2 shear) max(|e|, |v|), the scale of its round-off.
CoupledState coupled_state(const double* e, double d, const double* v0, double creep, double n_exp, double lame,
                           double shear, double A, double B, const PrincipalState* start, double tol, int max_iter,
                           double roundoff);

/// Mandel response of a point (opening_response and crack_frame_state).
struct Response {
    double stress[6];
    double eta[6];
    double tangent[36];
    double potential;        ///< F / d, zero where the point stays elastic
    double drive;            ///< part of the potential that drives the damage
    double elastic_energy;
    double opening;          ///< largest principal value of eta
    double plane[6];         ///< Mandel vector of n n^T of its principal direction
};

/// Opening-only solution (potential d f_t |eta|) for the Mandel trial strain e.
Response opening_response(const double* e, double d, double lame, double shear, double f_t);

/// r2_crack_frame at a point with a crack of unit normal ``normal`` (3).
Response crack_frame_state(const double* e, double d, double lame, double shear, double f_t, double f_s, double f_c,
                           const double* normal, double release, double tol, int max_iter);

/// Crack normal of a stored Mandel vector of n n^T; false (and a zero normal) where the trace is at most 1/2.
bool crack_normal(const double* plane, double* normal);

/// Crack normal of an orientation tensor (Mandel): its largest principal direction; true where the largest
/// principal value exceeds ``minimum`` and ``ratio`` times the next one.
bool orientation_normal(const double* orientation, double minimum, double ratio, double* normal);

// --------------------------------------------------------------------------
//  Update
// --------------------------------------------------------------------------

enum class FailureType { OPENING, CRACK_FRAME };

/// Constants that are the same for all points.
struct Constants {
    FailureType failure_type;
    double kappa;
    double n_exp;
    double f_s;          ///< shear strength (r2_crack_frame) or the deviatoric scale's f_s (r2_opening)
    double k_release;    ///< r2_crack_frame: bound of the in-plane strain relative to the opening
    double kappa_s;      ///< r2_crack_frame: residual stiffness of the total strain
    bool creep;          ///< any point creeps: the creep-only state of every point is the reduced update's
};

/// Tolerances, read by the Python class at each call.
struct Settings {
    double plane_stress_tol;
    double plane_stress_roundoff;
    int    plane_stress_max_iter;
    double coupled_tol;
    double coupled_roundoff;
    int    coupled_max_iter;
    double crack_frame_tol;
    int    crack_frame_max_iter;
};

/// Properties that may vary between points; (A, B) are the strength scales of r2_opening, (f_t, f_s) for
/// r2_crack_frame.
struct Properties {
    double lame, shear, f_t, viscosity, f_c, A, B;
};

/// Per-point property arrays: each holds one value for all points or one value per point.
struct PropertyArrays {
    const double* lame;
    const double* shear;
    const double* f_t;
    const double* viscosity;
    const double* f_c;
    const double* A;
    const double* B;
    std::ptrdiff_t lame_stride, shear_stride, f_t_stride, viscosity_stride, f_c_stride, A_stride, B_stride;

    Properties at(std::ptrdiff_t i) const;
};

/// The reduced update of the creep-only state: r2_voldev with unreachable strengths.
struct CreepOnly {
    reduced::Material   material;
    reduced::CreepTable table;
    reduced::Settings   settings;
};

/// Update of n points, flat arrays as in the kernel call (lambda_c and lambda_c_old with the history slots of
/// the failure type). ``orientation`` (6 per point, r2_crack_frame) may be nullptr. With plane stress, e_zz
/// is solved and written into strain and the tangent is condensed. Points at which a local iteration does
/// not converge get a non-finite stress and the elastic tangent; a non-finite strain keeps its non-finite stress.
void update_points(const Constants& c, const Settings& s, const CreepOnly* creep_only, bool plane_stress,
                   const PropertyArrays& properties, std::ptrdiff_t n, double* strain, double dt,
                   const double* damage, const double* strain_v_old, double* stress, double* eta, double* strain_v,
                   double* tangent, double* elastic_energy, double* psi, double* lambda_v, double* lambda_c,
                   const double* lambda_c_old, const double* orientation);

} // namespace principal
} // namespace cohesive_viscoelastic
