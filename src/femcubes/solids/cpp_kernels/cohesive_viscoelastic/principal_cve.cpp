// principal_cve.cpp
// Point functions and point updates of the principal-space update (principal_cve.h). They follow
// the NumPy implementation they replace operation by operation: the same candidates in the same
// order, the same comparisons and tolerances, and NaN propagated where numpy.maximum, minimum and
// clip propagate it.

#include "principal_cve.h"
#include "plane_stress_iteration.h"

#include <Eigen/Dense>

#include <cmath>
#include <limits>

namespace cohesive_viscoelastic {
namespace principal {

namespace {

constexpr double SQRT2 = 1.4142135623730951;
constexpr double PI = 3.141592653589793;
constexpr double NOT_A_NUMBER = std::numeric_limits<double>::quiet_NaN();
/// Mandel components 3, 4, 5 (sqrt2 yz, sqrt2 xz, sqrt2 xy): their tensor index pairs.
constexpr int SHEAR_PAIRS[3][2] = {{1, 2}, {0, 2}, {0, 1}};

// principal_state
constexpr int    OPENING_NEWTON_STEPS = 100;
constexpr double OPENING_NEWTON_TOL   = 1.0e-15;   // Newton step relative to F that ends the iteration
constexpr double OPENING_ONSET_TOL    = 1.0e-10;   // F below this times sqrt(min(A, B)) max|e|: elastic tangent
// Mandel tangent of a coaxial stress
constexpr double EQUAL_PRINCIPAL_TOL  = 1.0e-7;    // principal strain gap relative to max|e| treated as zero
// coupled_state
constexpr int    LINE_SEARCH_STEPS    = 30;
constexpr double LINE_SEARCH_DECREASE = 1.0e-4;
constexpr double STAGNATION_FACTOR    = 1.0e3;     // accepted residual when the line search stagnates
// crack_frame_state
constexpr double BOUND_MARGIN         = 1.0e-12;   // relative margin of the bound |M_i| <= k a
constexpr double TINY                 = 1.0e-300;
constexpr int    BRACKET_STEPS        = 400;
constexpr double BRACKET_GROWTH       = 4.0;
constexpr double BRACKET_TOL          = 4.0e-16;   // relative width of a bracket that ends the iteration
// crack normal of the orientation tensor (the defaults of orientation_normals in Python)
constexpr double ORIENTATION_MINIMUM  = 1.0e-3;
constexpr double ORIENTATION_RATIO    = 2.0;

using Mat3 = Eigen::Matrix3d;

/// numpy.maximum and numpy.minimum: NaN if either value is NaN.
inline double nan_max(double a, double b) { return std::isnan(a) ? a : (std::isnan(b) ? b : (a >= b ? a : b)); }
inline double nan_min(double a, double b) { return std::isnan(a) ? a : (std::isnan(b) ? b : (a <= b ? a : b)); }
/// numpy.clip: NaN stays NaN.
inline double clip(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }

inline double sum3(const double* a) { return a[0] + a[1] + a[2]; }
inline double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline double abs_max3(const double* a) { return nan_max(nan_max(std::abs(a[0]), std::abs(a[1])), std::abs(a[2])); }

inline double norm6(const double* a) {
    double sum = 0.0;
    for (int k = 0; k < 6; ++k)
        sum += a[k] * a[k];
    return std::sqrt(sum);
}

inline bool all_finite6(const double* a) {
    for (int k = 0; k < 6; ++k)
        if (!std::isfinite(a[k]))
            return false;
    return true;
}

Mat3 mandel_to_tensor(const double* v) {
    Mat3 T;
    for (int a = 0; a < 3; ++a)
        T(a, a) = v[a];
    for (int c = 0; c < 3; ++c) {
        const int a = SHEAR_PAIRS[c][0], b = SHEAR_PAIRS[c][1];
        T(a, b) = T(b, a) = v[3 + c] / SQRT2;
    }
    return T;
}

/// Mandel vector of q q^T.
void outer_mandel(const double* q, double* out) {
    for (int a = 0; a < 3; ++a)
        out[a] = q[a] * q[a];
    for (int c = 0; c < 3; ++c)
        out[3 + c] = SQRT2 * q[SHEAR_PAIRS[c][0]] * q[SHEAR_PAIRS[c][1]];
}

/// numpy.linalg.eigh of a symmetric 3 x 3 tensor: ascending values w, unit eigenvectors as the columns of Q.
void eigh3(const Mat3& T, double* w, Mat3& Q) {
    Eigen::SelfAdjointEigenSolver<Mat3> solver(T);
    for (int i = 0; i < 3; ++i)
        w[i] = solver.eigenvalues()(i);
    Q = solver.eigenvectors();
}

/// Principal values w, directions Q (columns) and Mandel vectors P[i] of n_i n_i of a Mandel strain.
void principal_frame(const double* e, double* w, Mat3& Q, double (*P)[6]) {
    eigh3(mandel_to_tensor(e), w, Q);
    for (int i = 0; i < 3; ++i) {
        const double q[3] = {Q(0, i), Q(1, i), Q(2, i)};
        outer_mandel(q, P[i]);
    }
}

/// Mandel tangent of a coaxial stress: the derivative D of the principal stresses sigma with respect to the
/// principal strains w, plus the rotation of the principal axes, (sigma_i - sigma_j) / (w_i - w_j) per pair:
/// ``theta`` where it is finite (known in closed form), otherwise the difference quotient, or D_ii - D_ij
/// where the gap is at the round-off of the principal strains.
void mandel_tangent(const double* D, const double* sigma, const double* w, const Mat3& Q, const double (*P)[6],
                    const double* known, double* t) {
    for (int k = 0; k < 6; ++k)
        for (int l = 0; l < 6; ++l) {
            double sum = 0.0;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    sum += D[3 * i + j] * P[i][k] * P[j][l];
            t[6 * k + l] = sum;
        }
    const double scale = abs_max3(w);
    static const int PAIRS[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int q = 0; q < 3; ++q) {
        const int i = PAIRS[q][0], j = PAIRS[q][1];
        double G[6];    // unit shear (n_i n_j + n_j n_i) / sqrt(2)
        for (int a = 0; a < 3; ++a)
            G[a] = SQRT2 * Q(a, i) * Q(a, j);
        for (int c = 0; c < 3; ++c) {
            const int a = SHEAR_PAIRS[c][0], b = SHEAR_PAIRS[c][1];
            G[3 + c] = Q(a, i) * Q(b, j) + Q(b, i) * Q(a, j);
        }
        const double gap = w[i] - w[j];
        const double theta = std::isfinite(known[q]) ? known[q]
                             : std::abs(gap) <= EQUAL_PRINCIPAL_TOL * scale ? D[3 * i + i] - D[3 * i + j]
                                                                            : (sigma[i] - sigma[j]) / gap;
        for (int k = 0; k < 6; ++k)
            for (int l = 0; l < 6; ++l)
                t[6 * k + l] += theta * G[k] * G[l];
    }
}

void elastic_mandel(double lame, double shear, double* C) {
    for (int k = 0; k < 36; ++k)
        C[k] = 0.0;
    for (int r = 0; r < 3; ++r)
        for (int q = 0; q < 3; ++q)
            C[6 * r + q] = lame;
    for (int k = 0; k < 6; ++k)
        C[7 * k] += 2.0 * shear;
}

/// C e with all 36 products, so that a non-finite strain component reaches every stress component it
/// multiplies (also by zero), as in the matrix product it replaces.
void elastic_product(const double* C, const double* e, double* out) {
    for (int k = 0; k < 6; ++k) {
        double sum = 0.0;
        for (int l = 0; l < 6; ++l)
            sum += C[6 * k + l] * e[l];
        out[k] = sum;
    }
}

// --------------------------------------------------------------------------
//  r2_crack_frame: the problem in the frame of the crack for a given rho
// --------------------------------------------------------------------------

/// Constants of a point with a crack in its frame (n, t_1, t_2).
struct FramePoint {
    double mu2, lam, shear;
    double eps[3];      ///< e_n and the principal in-plane strains
    double rhs[3];      ///< trial stress K eps
    double wt, wc, f_s, gam_norm, release;
};

struct FrameSolution {
    double x[3];        ///< a, M_1, M_2
    double g;           ///< |gamma|
    double weights[3];
    double size;        ///< F / d
    double dsize;       ///< its derivative with respect to rho
    int    bounds[2];   ///< per principal value of M the sign of an active bound (0: none); 2, 2 for a = M = 0
};

/// Energy of the candidate x relative to that of x = 0: -s . x + x K x / 2 + rho x W x / 2, with s = K eps.
/// The energy itself, (eps - x) K (eps - x) / 2 + rho x W x / 2, is the small difference of large terms
/// where x is small against eps (large rho: small damage, and the elastic test), so that comparisons of
/// it are decided by round-off.
double frame_gap(const FramePoint& p, double rho, const double* w, const double* x) {
    const double sx = sum3(x);
    double weighted = 0.0;
    for (int j = 0; j < 3; ++j)
        weighted += w[j] * (x[j] * x[j]);
    return -dot3(p.rhs, x) + 0.5 * (p.mu2 * dot3(x, x) + p.lam * (sx * sx)) + 0.5 * rho * weighted;
}

/// Multiplier of the bound sign * M_i <= k a at a candidate x on it: sign times the i-th component of the
/// residual force s - (K + rho W) x. The candidate satisfies the optimality conditions if it is not negative.
double frame_multiplier(const FramePoint& p, double rho, const double* w, const double* x, int i, double sign) {
    return sign * (p.rhs[i] - (p.mu2 * x[i] + p.lam * sum3(x) + rho * w[i] * x[i]));
}

FrameSolution frame_solve(const FramePoint& p, double rho) {
    FrameSolution r{};
    double best = 0.0;    // a = 0 and M = 0
    double dx[3] = {0.0, 0.0, 0.0};
    for (int j = 0; j < 3; ++j)
        r.weights[j] = p.wt;
    r.bounds[0] = r.bounds[1] = 2;
    bool interior = false;
    static const double SIGNS[4][2] = {{1.0, 1.0}, {1.0, -1.0}, {-1.0, 1.0}, {-1.0, -1.0}};
    for (const auto& sign : SIGNS) {
        const double s1 = sign[0], s2 = sign[1];
        const double w[3] = {p.wt, s1 > 0.0 ? p.wt : p.wc, s2 > 0.0 ? p.wt : p.wc};
        double inv[3];
        for (int j = 0; j < 3; ++j)
            inv[j] = 1.0 / (p.mu2 + rho * w[j]);
        // (diag + lam 1 1^T)^-1 v by the Sherman-Morrison formula
        const auto apply = [&](const double* v, double* out) {
            double res[3];
            for (int j = 0; j < 3; ++j)
                res[j] = inv[j] * v[j];
            const double factor = p.lam * sum3(res) / (1.0 + p.lam * sum3(inv));
            for (int j = 0; j < 3; ++j)
                out[j] = res[j] - inv[j] * factor;
        };
        double cand[3];
        apply(p.rhs, cand);
        const double limit = p.release * cand[0] * (1.0 + BOUND_MARGIN);
        const bool ok = cand[0] >= 0.0 && cand[1] * s1 >= 0.0 && cand[2] * s2 >= 0.0
                        && std::abs(cand[1]) <= limit && std::abs(cand[2]) <= limit;
        const double value = ok ? frame_gap(p, rho, w, cand) : 0.0;
        if (ok && value < best) {
            best = value;
            double wx[3];
            for (int j = 0; j < 3; ++j) {
                r.x[j] = cand[j];
                r.weights[j] = w[j];
                wx[j] = w[j] * cand[j];
            }
            r.bounds[0] = r.bounds[1] = 0;
            apply(wx, dx);
            interior = true;
        }
    }
    if (!interior) {
        // x = y_a c + y_i e_i, with c = (1, +-k or 0, +-k or 0) and i the principal value that is free;
        // st: 1, -1 free with that sign, 2, -2 on the bound of that sign.
        // The problem is convex, so the admissible candidate with non-negative multipliers is the minimizer.
        // It is preferred to the admissible candidate of lowest energy, which it is in exact arithmetic: near
        // a change of the active set the energies of neighbouring candidates differ by the square of their
        // distance, so that round-off of the energies would select a candidate at a distance of sqrt(round-off).
        // Where round-off leaves no candidate with both, the one of lowest energy is taken.
        bool best_optimal = false;
        static const int STATES[4] = {1, -1, 2, -2};
        for (const int st1 : STATES) {
            for (const int st2 : STATES) {
                const bool on1 = std::abs(st1) == 2, on2 = std::abs(st2) == 2;
                if (!on1 && !on2)
                    continue;
                const double sg1 = st1 > 0 ? 1.0 : -1.0, sg2 = st2 > 0 ? 1.0 : -1.0;
                const double c[3] = {1.0, sg1 * p.release * (on1 ? 1.0 : 0.0), sg2 * p.release * (on2 ? 1.0 : 0.0)};
                const double w[3] = {p.wt, st1 > 0 ? p.wt : p.wc, st2 > 0 ? p.wt : p.wc};
                double diag[3];
                for (int j = 0; j < 3; ++j)
                    diag[j] = p.mu2 + rho * w[j];
                const double csum = sum3(c);
                const double Aaa = (c[0] * c[0] * diag[0] + c[1] * c[1] * diag[1] + c[2] * c[2] * diag[2])
                                   + p.lam * (csum * csum);
                const int free = !on1 ? 1 : (!on2 ? 2 : 0);
                double iaa, iai, iii;
                if (free) {
                    const double Aai = p.lam * csum, Aii = diag[free] + p.lam;
                    const double det = Aaa * Aii - Aai * Aai;
                    iaa = Aii / det;
                    iai = -Aai / det;
                    iii = Aaa / det;
                } else {
                    iaa = 1.0 / Aaa;
                    iai = 0.0;
                    iii = 0.0;
                }
                const auto apply = [&](const double* u, double* out) {
                    const double ua = dot3(u, c);
                    const double ui = free ? u[free] : 0.0;
                    const double factor = iaa * ua + iai * ui;
                    for (int j = 0; j < 3; ++j)
                        out[j] = factor * c[j];
                    if (free)
                        out[free] += iai * ua + iii * ui;
                };
                double cand[3];
                apply(p.rhs, cand);
                bool ok = cand[0] >= 0.0;
                if (free) {
                    const double sign = free == 1 ? st1 : st2;
                    ok = ok && cand[free] * sign >= 0.0
                         && std::abs(cand[free]) <= p.release * cand[0] * (1.0 + BOUND_MARGIN);
                }
                if (!ok)
                    continue;
                const double value = frame_gap(p, rho, w, cand);
                if (best_optimal && !(value < best))
                    continue;
                // a = 0 is the apex, at which a >= 0 is active as well: not decided by these multipliers
                const bool optimal = cand[0] > 0.0 && (!on1 || frame_multiplier(p, rho, w, cand, 1, sg1) >= 0.0)
                                     && (!on2 || frame_multiplier(p, rho, w, cand, 2, sg2) >= 0.0);
                if ((optimal && !best_optimal) || (optimal == best_optimal && value < best)) {
                    best = value;
                    best_optimal = optimal;
                    double wx[3];
                    for (int j = 0; j < 3; ++j) {
                        r.x[j] = cand[j];
                        r.weights[j] = w[j];
                        wx[j] = w[j] * cand[j];
                    }
                    apply(wx, dx);
                    r.bounds[0] = on1 ? (st1 > 0 ? 1 : -1) : 0;
                    r.bounds[1] = on2 ? (st2 > 0 ? 1 : -1) : 0;
                }
            }
        }
    }
    const double fs2 = p.f_s * p.f_s;
    const double slip_inv = 1.0 / (p.shear + rho * fs2);
    r.g = p.shear * p.gam_norm * slip_inv;
    double weighted = 0.0, weighted_dx = 0.0;
    for (int j = 0; j < 3; ++j) {
        weighted += r.weights[j] * (r.x[j] * r.x[j]);
        weighted_dx += r.weights[j] * r.x[j] * dx[j];
    }
    const double fg = p.f_s * r.g;
    r.size = std::sqrt(weighted + fg * fg);
    // d x / d rho = -(K + rho W)^-1 W x on the free directions, here with the opposite sign
    r.dsize = -(weighted_dx + std::pow(p.f_s, 4.0) * r.g * r.g * slip_inv) / r.size;
    return r;
}

// --------------------------------------------------------------------------
//  Point updates
// --------------------------------------------------------------------------

/// Output arrays of one point.
struct PointOutput {
    double* stress;
    double* eta;
    double* strain_v;
    double* tangent;
    double* elastic_energy;
    double* psi;
    double* lambda_v;
    double* lambda_c;
};

/// Constants of one point for the time step.
struct PointContext {
    Properties p;
    double strength;                            ///< max(f_t, f_s), scale of the plane-stress tolerance
    double creep;                               ///< dt gamma^(n + 1) / viscosity^n, 0 without creep
    reduced::PointConstants creep_constants;    ///< of the creep-only update
};

PointContext point_context(const Constants& c, const CreepOnly* creep_only, const Properties& p, double dt) {
    PointContext ctx{};
    ctx.p = p;
    ctx.strength = nan_max(p.f_t, c.f_s);
    if (c.creep) {
        ctx.creep_constants = reduced::point_constants(
            creep_only->material, reduced::Properties{p.lame, p.shear, p.lame + 2.0 * p.shear / 3.0, p.viscosity, 1.0e30},
            dt);
        const double gamma = std::sqrt(1.5);
        ctx.creep = p.viscosity > 0.0 ? dt * std::pow(gamma, c.n_exp + 1.0) / std::pow(p.viscosity, c.n_exp) : 0.0;
    }
    return ctx;
}

/// The elastic state without creep.
void write_elastic(double lame, double shear, const double* e, const double* old, const PointOutput& out) {
    const double tr = sum3(e);
    double energy = 0.0;
    for (int k = 0; k < 6; ++k) {
        out.stress[k] = 2.0 * shear * e[k];
        if (k < 3)
            out.stress[k] += lame * tr;
        energy += out.stress[k] * e[k];
        out.strain_v[k] = old[k];
    }
    elastic_mandel(lame, shear, out.tangent);
    *out.elastic_energy = 0.5 * energy;
    *out.lambda_v = 0.0;
}

/// Mean and deviator norm of a Mandel stress.
void stress_invariants(const double* sig, double& mean, double& dev_norm) {
    mean = sum3(sig) / 3.0;
    double dev[6];
    for (int k = 0; k < 6; ++k)
        dev[k] = k < 3 ? sig[k] - mean : sig[k];
    dev_norm = norm6(dev);
}

/// r2_opening at one point with three normal strain components.
void update_opening_point(const Constants& c, const Settings& s, const CreepOnly* creep_only, const PointContext& ctx,
                          const double* eps, double dt, double damage, const double* old, const PointOutput& out) {
    const Properties& p = ctx.p;
    const double gamma = std::sqrt(1.5);
    double e[6];
    for (int k = 0; k < 6; ++k)
        e[k] = eps[k] - old[k];
    const double d = clip(damage, c.kappa, 1.0);
    if (c.creep) {
        double lambda_c[2];
        const reduced::PointOutput creep_out{out.stress, out.eta, out.strain_v, out.tangent, out.elastic_energy,
                                             out.psi, out.lambda_v, lambda_c};
        if (!reduced::update_point(creep_only->material, ctx.creep_constants, creep_only->table, creep_only->settings,
                                   eps, old, damage, creep_out)) {
            // only for a non-finite strain: the elastic state with a non-finite stress
            write_elastic(p.lame, p.shear, e, old, out);
            for (int k = 0; k < 6; ++k)
                out.stress[k] = NOT_A_NUMBER;
        }
    } else {
        write_elastic(p.lame, p.shear, e, old, out);
    }
    for (int k = 0; k < 6; ++k)
        out.eta[k] = 0.0;
    *out.psi = 0.0;
    out.lambda_c[0] = out.lambda_c[1] = 0.0;
    // opening needs a principal stress above d sqrt(A) at the creep-only state, bound from the invariants
    double mean, dev_norm;
    stress_invariants(out.stress, mean, dev_norm);
    const bool active = mean + std::sqrt(2.0 / 3.0) * dev_norm > d * std::sqrt(p.A);
    if (!(all_finite6(out.stress) && active))    // a non-finite strain keeps its non-finite stress
        return;
    double w[3], P[3][6];
    Mat3 Q;
    principal_frame(e, w, Q, P);
    double v[3];    // creep-only principal creep increments (coaxial with e)
    for (int i = 0; i < 3; ++i) {
        double sum = 0.0;
        for (int k = 0; k < 6; ++k)
            sum += P[i][k] * (out.strain_v[k] - old[k]);
        v[i] = sum;
    }
    double trial[3];
    for (int i = 0; i < 3; ++i)
        trial[i] = w[i] - v[i];
    PrincipalState st = principal_state(trial, d, p.lame, p.shear, p.A, p.B);
    if (!(st.potential > 0.0))
        return;
    bool converged = true;
    if (c.creep) {
        const CoupledState coupled = coupled_state(w, d, v, ctx.creep, c.n_exp, p.lame, p.shear, p.A, p.B, &st,
                                                   s.coupled_tol, s.coupled_max_iter, s.coupled_roundoff);
        st = coupled.state;
        converged = coupled.converged;
        // not converged: non-finite stress, which the line search and the step control of the solver
        // treat on all ranks together; an exception on one rank would not be
        if (!converged)
            for (int i = 0; i < 3; ++i)
                st.sigma[i] = NOT_A_NUMBER;
        for (int i = 0; i < 3; ++i)
            v[i] = coupled.v[i];
        for (int k = 0; k < 6; ++k)
            out.strain_v[k] = old[k] + (v[0] * P[0][k] + v[1] * P[1][k] + v[2] * P[2][k]);
        *out.lambda_v = std::sqrt(dot3(v, v)) / gamma;
    }
    for (int k = 0; k < 6; ++k) {
        out.stress[k] = st.sigma[0] * P[0][k] + st.sigma[1] * P[1][k] + st.sigma[2] * P[2][k];
        out.eta[k] = st.eta[0] * P[0][k] + st.eta[1] * P[1][k] + st.eta[2] * P[2][k];
    }
    if (converged)
        mandel_tangent(st.D, st.sigma, w, Q, P, st.theta, out.tangent);
    else
        elastic_mandel(p.lame, p.shear, out.tangent);
    double el[3];
    for (int i = 0; i < 3; ++i)
        el[i] = w[i] - v[i] - st.eta[i];
    const double se = sum3(el);
    *out.elastic_energy = 0.5 * (p.lame * (se * se) + 2.0 * p.shear * dot3(el, el));
    *out.psi = st.potential;
    out.lambda_c[0] = st.potential;
}

/// r2_crack_frame at one point with three normal strain components; lambda_c_old (8 values) is the committed
/// history, orientation (6 values) the orientation tensor of the phase-field crack or nullptr.
void update_crack_frame_point(const Constants& c, const Settings& s, const PointContext& ctx, const double* eps,
                              double damage, const double* old, const double* committed, const double* orientation,
                              const PointOutput& out) {
    const Properties& p = ctx.p;
    double e[6], C[36];
    for (int k = 0; k < 6; ++k)
        e[k] = eps[k] - old[k];
    const double d = clip(damage, c.kappa, 1.0);
    elastic_mandel(p.lame, p.shear, C);
    elastic_product(C, e, out.stress);
    double energy = 0.0;
    for (int k = 0; k < 6; ++k) {
        energy += out.stress[k] * e[k];
        out.strain_v[k] = old[k];
        out.eta[k] = 0.0;
    }
    for (int k = 0; k < 36; ++k)
        out.tangent[k] = C[k];
    *out.elastic_energy = 0.5 * energy;
    *out.lambda_v = 0.0;
    *out.psi = 0.0;
    double* history = out.lambda_c;
    history[0] = 0.0;
    for (int k = 1; k < CRACK_HISTORY_SLOTS; ++k)
        history[k] = committed[k];
    double normal[3];
    const bool cracked = crack_normal(committed + 2, normal);
    if (orientation != nullptr && cracked) {
        double found[3];
        if (orientation_normal(orientation, ORIENTATION_MINIMUM, ORIENTATION_RATIO, found))
            for (int i = 0; i < 3; ++i)
                normal[i] = found[i];
    }
    // points without a crack open where the norm of the tensile principal stresses exceeds d f_t, which is
    // at most sqrt(3) times the largest principal stress (bound from the invariants) and at most the norm
    // of the stress; crack_frame_state finds the elastic points with a crack itself
    double mean, dev_norm;
    stress_invariants(out.stress, mean, dev_norm);
    const double largest = std::sqrt(3.0) * (mean + std::sqrt(2.0 / 3.0) * dev_norm);
    const bool active = cracked || nan_min(largest, norm6(out.stress)) > d * p.f_t;
    if (all_finite6(out.stress) && active) {    // a non-finite strain keeps its non-finite stress
        const Response r = cracked ? crack_frame_state(e, d, p.lame, p.shear, p.f_t, c.f_s, p.f_c, normal, c.k_release,
                                                       s.crack_frame_tol, s.crack_frame_max_iter)
                                   : opening_response(e, d, p.lame, p.shear, p.f_t);
        if (r.potential > 0.0) {
            for (int k = 0; k < 6; ++k) {
                out.stress[k] = r.stress[k];
                out.eta[k] = r.eta[k];
            }
            for (int k = 0; k < 36; ++k)
                out.tangent[k] = r.tangent[k];
            *out.elastic_energy = r.elastic_energy;
            // the part of the potential that drives the damage: all of it without a crack
            *out.psi = r.drive;
            history[0] = r.drive;
            if (r.opening > committed[1]) {
                history[1] = r.opening;
                for (int k = 0; k < 6; ++k)
                    history[2 + k] = r.plane[k];
            }
        }
    }
    // residual stiffness of the total strain: an open, fully damaged crack has no other
    double residual[6];
    elastic_product(C, e, residual);
    double residual_energy = 0.0;
    for (int k = 0; k < 6; ++k) {
        residual[k] = c.kappa_s * residual[k];
        out.stress[k] += residual[k];
        residual_energy += residual[k] * e[k];
    }
    for (int k = 0; k < 36; ++k)
        out.tangent[k] += c.kappa_s * C[k];
    *out.elastic_energy += 0.5 * residual_energy;
}

void update_point_3d(const Constants& c, const Settings& s, const CreepOnly* creep_only, const PointContext& ctx,
                     const double* eps, double dt, double damage, const double* old, const double* committed,
                     const double* orientation, const PointOutput& out) {
    if (c.failure_type == FailureType::CRACK_FRAME)
        update_crack_frame_point(c, s, ctx, eps, damage, old, committed, orientation, out);
    else
        update_opening_point(c, s, creep_only, ctx, eps, dt, damage, old, out);
}

/// The update with e_zz solved from sigma_zz = 0 around the 3-D update, from the elastic plane-stress
/// strain. The tolerance has a floor at the round-off of the stress: at an opened, almost broken point with
/// large strains the stress is the small difference of large strains.
void update_plane_stress_point(const Constants& c, const Settings& s, const CreepOnly* creep_only,
                               const PointContext& ctx, double* eps, double dt, double damage, const double* old,
                               const double* committed, const double* orientation, const PointOutput& out,
                               int history_slots) {
    const Properties& p = ctx.p;
    const double d = clip(damage, c.kappa, 1.0);
    for (int k = 0; k < 6; ++k)
        out.stress[k] = out.eta[k] = out.strain_v[k] = 0.0;
    for (int k = 0; k < 36; ++k)
        out.tangent[k] = 0.0;
    *out.elastic_energy = *out.psi = *out.lambda_v = 0.0;
    for (int k = 0; k < history_slots; ++k)
        out.lambda_c[k] = 0.0;
    double z = old[2] - p.lame / (p.lame + 2.0 * p.shear) * (eps[0] - old[0] + eps[1] - old[1]);
    const double scale = nan_max(nan_max(std::abs(eps[0] - old[0]), std::abs(eps[1] - old[1])),
                                 1.0e-6 * ctx.strength / p.shear);
    double trial[6];
    for (int k = 0; k < 6; ++k)
        trial[k] = eps[k];
    const bool converged = solve_sigma_zz(z, scale, s.plane_stress_max_iter, [&](double value) {
        trial[2] = value;
        update_point_3d(c, s, creep_only, ctx, trial, dt, damage, old, committed, orientation, out);
        const double* sig = out.stress;
        double change = 0.0;
        for (int k = 0; k < 6; ++k)
            change = nan_max(change, std::abs(trial[k] - old[k]));
        const double tol = s.plane_stress_tol * nan_max(d * ctx.strength, std::abs(sig[0]) + std::abs(sig[1]))
                           + s.plane_stress_roundoff * (p.lame + 2.0 * p.shear) * change;
        // a non-finite stress (the 3-D update failed) ends the iteration
        return PlaneStressStep{true, !(std::abs(sig[2]) >= tol), sig[2], out.tangent[14]};
    });
    if (!converged)
        for (int k = 0; k < 6; ++k)
            out.stress[k] = NOT_A_NUMBER;
    if (!all_finite6(out.stress))
        elastic_mandel(p.lame, p.shear, out.tangent);
    eps[2] = z;
    reduced::condense_zz(out.tangent);
}

} // namespace

// ==========================================================================
//  Point functions
// ==========================================================================

void principal_values(const double* t, double* values) {
    const double mean = sum3(t) / 3.0;
    const double dx = t[0] - mean, dy = t[1] - mean, dz = t[2] - mean;
    const double yz = t[3] / SQRT2, xz = t[4] / SQRT2, xy = t[5] / SQRT2;
    const double j2 = 0.5 * (dx * dx + dy * dy + dz * dz) + yz * yz + xz * xz + xy * xy;
    const double j3 = dx * (dy * dz - yz * yz) - xy * (xy * dz - yz * xz) + xz * (xy * yz - dy * xz);
    const double radius = std::sqrt(j2 / 3.0);
    const double cos3 = radius > 0.0 ? j3 / (2.0 * std::pow(radius, 3.0)) : 1.0;
    const double angle = std::acos(clip(cos3, -1.0, 1.0)) / 3.0;
    const double shift[3] = {0.0, -2.0 * PI / 3.0, 2.0 * PI / 3.0};
    for (int i = 0; i < 3; ++i)
        values[i] = mean + 2.0 * radius * std::cos(angle + shift[i]);
}

double strength_ratio(const double* stress, double damage, double A, double B, bool opening_only) {
    double v[3];
    principal_values(stress, v);
    if (opening_only)
        for (int i = 0; i < 3; ++i)
            v[i] = nan_max(v[i], 0.0);
    double trace = sum3(v);
    const double dev2 = nan_max(dot3(v, v) - trace * trace / 3.0, 0.0);
    trace = nan_max(trace, 0.0);
    return std::sqrt(trace * trace / (9.0 * A) + dev2 / B) / damage;
}

double crack_frame_indicator(const double* principal_stress, double f_t) {
    double tensile[3];
    for (int i = 0; i < 3; ++i)
        tensile[i] = nan_max(principal_stress[i], 0.0);
    return std::sqrt(dot3(tensile, tensile)) / f_t - 1.0;
}

void inverse3(const double* M, double* inverse) {
    const double a = M[0], b = M[1], c = M[2];
    const double d = M[3], e = M[4], f = M[5];
    const double g = M[6], h = M[7], i = M[8];
    const double c00 = e * i - f * h, c01 = f * g - d * i, c02 = d * h - e * g;    // cofactors of the first row
    const double adjugate[9] = {c00, c * h - b * i, b * f - c * e,
                                c01, a * i - c * g, c * d - a * f,
                                c02, b * g - a * h, a * e - b * d};
    const double det = a * c00 + b * c01 + c * c02;
    for (int k = 0; k < 9; ++k)
        inverse[k] = adjugate[k] / det;
}

PrincipalState principal_state(const double* e, double d, double lame, double shear, double A, double B) {
    // sets of opening principal directions, in order of size
    static const bool SUPPORTS[7][3] = {{false, false, true}, {false, true, false}, {true, false, false},
                                        {false, true, true},  {true, false, true},  {true, true, false},
                                        {true, true, true}};
    PrincipalState out{};
    const double tr = sum3(e);
    double s[3];    // trial principal stresses
    for (int i = 0; i < 3; ++i)
        s[i] = lame * tr + 2.0 * shear * e[i];
    double best = 0.5 * dot3(s, e);    // energy of eta = 0
    bool support[3] = {false, false, false};
    for (const auto& mask : SUPPORTS) {
        const int k = int(mask[0]) + int(mask[1]) + int(mask[2]);
        const double kd = k, root_k = std::sqrt(kd);
        const double c1 = kd * lame + 2.0 * shear, c2 = 2.0 * shear;
        const double m1 = kd * (A - B / 3.0) + B, m2 = B;
        double par = 0.0;
        bool first = true;
        for (int i = 0; i < 3; ++i)
            if (mask[i]) {
                par = first ? s[i] : par + s[i];
                first = false;
            }
        par /= root_k;
        double perp[3] = {0.0, 0.0, 0.0}, perp2 = 0.0;
        first = true;
        for (int i = 0; i < 3; ++i)
            if (mask[i]) {
                perp[i] = s[i] - par / root_k;
                perp2 = first ? perp[i] * perp[i] : perp2 + perp[i] * perp[i];
                first = false;
            }
        const double a1 = m1 * par * par, a2 = m2 * perp2;
        if (!(a1 / (m1 * m1) + a2 / (m2 * m2) > d * d))    // dual norm on the support <= d
            continue;
        // root of g(F) = a1 / (c1 F + d m1)^2 + a2 / (c2 F + d m2)^2 - 1 (convex, decreasing):
        // Newton from a lower bound increases monotonically to the root
        double F = nan_max(nan_max((std::sqrt(a1) - d * m1) / c1, (std::sqrt(a2) - d * m2) / c2), 0.0);
        for (int it = 0; it < OPENING_NEWTON_STEPS; ++it) {
            const double u1 = c1 * F + d * m1, u2 = c2 * F + d * m2;
            const double g = a1 / (u1 * u1) + a2 / (u2 * u2) - 1.0;
            const double step = nan_max(g, 0.0) / (2.0 * (a1 * c1 / std::pow(u1, 3.0) + a2 * c2 / std::pow(u2, 3.0)));
            F += step;
            if (step <= OPENING_NEWTON_TOL * F)
                break;
        }
        const double u1 = c1 * F + d * m1, u2 = c2 * F + d * m2;
        double cand[3] = {0.0, 0.0, 0.0};
        bool admissible = true;
        for (int i = 0; i < 3; ++i)
            if (mask[i]) {
                cand[i] = F * par / u1 / root_k + (F / u2) * perp[i];
                admissible = admissible && cand[i] >= 0.0;
            }
        double el[3];
        for (int i = 0; i < 3; ++i)
            el[i] = e[i] - cand[i];
        const double sel = sum3(el);
        const double energy = 0.5 * (lame * (sel * sel) + 2.0 * shear * dot3(el, el)) + d * F;
        // An admissible stationary point on a support that contains the current one replaces it
        // without comparing energies: it minimises over a larger set, so its energy is not higher,
        // but where a direction just opens the two energies differ by less than round-off, and
        // keeping the smaller support there makes the stress jump between neighbouring strains.
        bool contains = true;
        for (int i = 0; i < 3; ++i)
            if (support[i] && !mask[i])
                contains = false;
        if (admissible && F > 0.0 && (contains || energy < best)) {
            best = energy;
            for (int i = 0; i < 3; ++i) {
                out.eta[i] = cand[i];
                support[i] = mask[i];
            }
            out.potential = F;
        }
    }
    const double seta = sum3(out.eta);
    for (int i = 0; i < 3; ++i)
        out.sigma[i] = s[i] - (lame * seta + 2.0 * shear * out.eta[i]);
    // Rotation term of a pair of directions that both open: on the support eta_i - eta_j = (F / u2) (s_i - s_j),
    // so sigma_i - sigma_j = 2 shear d B / u2 (e_i - e_j), with u2 = 2 shear F + d B; 2 shear for a pair that
    // does not open. In this form it has no cancellation where e_i and e_j are almost equal, and no switch to
    // the derivative at a threshold of their gap.
    static const int PAIRS[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int q = 0; q < 3; ++q) {
        const int i = PAIRS[q][0], j = PAIRS[q][1];
        out.theta[q] = support[i] != support[j] ? NOT_A_NUMBER
                       : support[i]           ? 2.0 * shear * d * B / (2.0 * shear * out.potential + d * B)
                                              : 2.0 * shear;
    }
    // dsigma/de = C - C X, (C + d Hess F)_SS X_S = C_S on the support
    double C[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            C[3 * i + j] = lame + (i == j ? 2.0 * shear : 0.0);
    for (int k = 0; k < 9; ++k)
        out.D[k] = C[k];
    // At the onset of opening (a kink of the stress) the system below is singular to working
    // precision; the elastic stiffness is a one-sided derivative there.
    if (out.potential > OPENING_ONSET_TOL * std::sqrt(nan_min(A, B)) * abs_max3(e)) {
        const double ab = A - B / 3.0;
        const double F = out.potential, F3 = std::pow(F, 3.0);
        double M[3];
        for (int i = 0; i < 3; ++i)
            M[i] = ab * seta + B * out.eta[i];
        double H[9], rhs[9];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                const double hess = (ab + (i == j ? B : 0.0)) / F - M[i] * M[j] / F3;
                const double value = C[3 * i + j] + d * hess;
                H[3 * i + j] = (support[i] && support[j] ? value : 0.0) + (support[i] || i != j ? 0.0 : 1.0);
                rhs[3 * i + j] = support[i] ? C[3 * i + j] : 0.0;
            }
        double Hinv[9], X[9];
        inverse3(H, Hinv);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                X[3 * i + j] = Hinv[3 * i] * rhs[j] + Hinv[3 * i + 1] * rhs[3 + j] + Hinv[3 * i + 2] * rhs[6 + j];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                out.D[3 * i + j] = C[3 * i + j] - (C[3 * i] * X[j] + C[3 * i + 1] * X[3 + j] + C[3 * i + 2] * X[6 + j]);
    }
    return out;
}

CoupledState coupled_state(const double* e, double d, const double* v0, double creep, double n_exp, double lame,
                           double shear, double A, double B, const PrincipalState* start, double tol, int max_iter,
                           double roundoff) {
    struct Evaluation {
        PrincipalState state;
        double s[3];        // deviator of the principal stresses
        double g;
        double residual[3];
        double merit;
        double tolerance;   // of |residual|
    };
    const double scale = abs_max3(e);
    const auto evaluate = [&](const double* v, const PrincipalState* known) {
        Evaluation r;
        if (known != nullptr) {
            r.state = *known;
        } else {
            const double trial[3] = {e[0] - v[0], e[1] - v[1], e[2] - v[2]};
            r.state = principal_state(trial, d, lame, shear, A, B);
        }
        const double mean = sum3(r.state.sigma) / 3.0;
        for (int i = 0; i < 3; ++i)
            r.s[i] = r.state.sigma[i] - mean;
        r.g = creep * std::pow(std::sqrt(dot3(r.s, r.s)), n_exp - 1.0);
        for (int i = 0; i < 3; ++i)
            r.residual[i] = v[i] - r.g * r.s[i];
        r.merit = dot3(r.residual, r.residual);
        // s is the stress of the strain differences e - v - eta, with an error of a few units of round-off of
        // (|lame| + 2 shear) max(|e|, |v|) where it is small against them (fast creep), which g s carries n
        // times, n - 1 of them through g. The residual is evaluated to about 3e-16 of n g (|lame| + 2 shear)
        // max(|e|, |v|) (measured at random states); roundoff times that scale is the floor of the tolerance.
        r.tolerance = tol * scale + roundoff * n_exp * r.g * (std::abs(lame) + 2.0 * shear) * nan_max(scale, abs_max3(v));
        return r;
    };
    // the incremental potential Phi(v) = W(e - v) + Psi(v), with W(e - v) = (e - v - eta) : C : (e - v - eta) / 2
    // + d F and the creep potential Psi, dPsi/dv = (|v| / creep)^(1 / n) v / |v| and Psi = n / (n + 1) |v| |dPsi/dv|;
    // the gradient dPsi/dv - s if asked for
    const auto potential = [&](const Evaluation& r, const double* v, double* gradient) {
        double el[3];
        for (int i = 0; i < 3; ++i)
            el[i] = e[i] - v[i] - r.state.eta[i];
        const double sel = sum3(el), norm_v = std::sqrt(dot3(v, v));
        const double s_v = norm_v > 0.0 && creep > 0.0 ? std::pow(norm_v / creep, 1.0 / n_exp) : 0.0;
        if (gradient != nullptr)
            for (int i = 0; i < 3; ++i)
                gradient[i] = (norm_v > 0.0 ? s_v * v[i] / norm_v : 0.0) - r.s[i];
        return 0.5 * (lame * (sel * sel) + 2.0 * shear * dot3(el, el)) + d * r.state.potential
               + n_exp / (n_exp + 1.0) * norm_v * s_v;
    };
    // I + d(g s)/d sigma D, with d(g s)/d sigma = g (P_dev + (n - 1) s s^T / |s|^2)
    const auto jacobian = [&](const Evaluation& r, double* J) {
        const double r2 = dot3(r.s, r.s);
        const double denominator = r2 > 0.0 ? r2 : 1.0;
        double slope[9];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                slope[3 * i + j] = r.g * (((i == j ? 1.0 : 0.0) - 1.0 / 3.0) + (n_exp - 1.0) * (r.s[i] * r.s[j] / denominator));
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                J[3 * i + j] = (i == j ? 1.0 : 0.0) + (slope[3 * i] * r.state.D[j] + slope[3 * i + 1] * r.state.D[3 + j]
                                                       + slope[3 * i + 2] * r.state.D[6 + j]);
    };
    double v[3] = {v0[0], v0[1], v0[2]};
    Evaluation state = evaluate(v, start);
    bool converged = std::sqrt(state.merit) <= state.tolerance;
    bool given_up = false;
    if (!converged) {
        // the creep increment of the stress at v0 (limited by the strength, unlike the creep-only v0) where it is closer
        const double v_trial[3] = {v[0] - state.residual[0], v[1] - state.residual[1], v[2] - state.residual[2]};
        const Evaluation trial = evaluate(v_trial, nullptr);
        if (trial.merit < state.merit) {
            for (int i = 0; i < 3; ++i)
                v[i] = v_trial[i];
            state = trial;
        }
        converged = std::sqrt(state.merit) <= state.tolerance;
    }
    for (int it = 0; it < max_iter && !converged && !given_up; ++it) {
        double J[9], Jinv[9], step[3];
        jacobian(state, J);
        inverse3(J, Jinv);
        for (int i = 0; i < 3; ++i)
            step[i] = -(Jinv[3 * i] * state.residual[0] + Jinv[3 * i + 1] * state.residual[1]
                        + Jinv[3 * i + 2] * state.residual[2]);
        double alpha = 1.0;
        bool accepted = false;
        for (int ls = 0; ls < LINE_SEARCH_STEPS; ++ls) {
            const double v_trial[3] = {v[0] + alpha * step[0], v[1] + alpha * step[1], v[2] + alpha * step[2]};
            const Evaluation trial = evaluate(v_trial, nullptr);
            if (trial.merit <= (1.0 - LINE_SEARCH_DECREASE * alpha) * state.merit) {
                for (int i = 0; i < 3; ++i)
                    v[i] = v_trial[i];
                state = trial;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            // Where the support of the opening changes, the residual is not differentiable, and its norm can have
            // a local minimum away from the solution: the step of one side increases it on the other. The solution
            // minimizes the incremental potential Phi, which is convex and differentiable; the step continues
            // along the Newton direction where that descends on Phi.
            double gradient[3];
            const double phi = potential(state, v, gradient);
            const double slope = dot3(gradient, step);
            alpha = 1.0;
            for (int ls = 0; ls < LINE_SEARCH_STEPS && slope < 0.0; ++ls) {
                const double v_trial[3] = {v[0] + alpha * step[0], v[1] + alpha * step[1], v[2] + alpha * step[2]};
                const Evaluation trial = evaluate(v_trial, nullptr);
                if (potential(trial, v_trial, nullptr) <= phi + LINE_SEARCH_DECREASE * alpha * slope) {
                    for (int i = 0; i < 3; ++i)
                        v[i] = v_trial[i];
                    state = trial;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
        }
        converged = std::sqrt(state.merit) <= state.tolerance;
        if (!accepted) {
            // no descent at round-off: accepted only if already there
            converged = std::sqrt(state.merit) <= STAGNATION_FACTOR * state.tolerance;
            given_up = true;
        }
    }
    CoupledState out{};
    out.state = state.state;
    double J[9], Jinv[9];
    jacobian(state, J);
    inverse3(J, Jinv);
    const double* D = state.state.D;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            out.state.D[3 * i + j] = D[3 * i] * Jinv[j] + D[3 * i + 1] * Jinv[3 + j] + D[3 * i + 2] * Jinv[6 + j];
    // v_i - v_j = g (sigma_i - sigma_j) and sigma_i - sigma_j = theta (e_i - v_i - e_j + v_j) per pair
    for (int q = 0; q < 3; ++q)
        out.state.theta[q] = state.state.theta[q] / (1.0 + state.g * state.state.theta[q]);
    for (int i = 0; i < 3; ++i)
        out.v[i] = v[i];
    out.converged = converged;
    return out;
}

Response opening_response(const double* e, double d, double lame, double shear, double f_t) {
    Response r{};
    double w[3], P[3][6];
    Mat3 Q;
    principal_frame(e, w, Q, P);
    const PrincipalState st = principal_state(w, d, lame, shear, f_t * f_t / 3.0, f_t * f_t);
    double el[3];
    for (int i = 0; i < 3; ++i)
        el[i] = w[i] - st.eta[i];
    int largest = 0;    // numpy.argmax: the first largest value, or the first NaN
    for (int i = 1; i < 3 && !std::isnan(st.eta[largest]); ++i)
        if (std::isnan(st.eta[i]) || st.eta[i] > st.eta[largest])
            largest = i;
    for (int k = 0; k < 6; ++k) {
        r.stress[k] = st.sigma[0] * P[0][k] + st.sigma[1] * P[1][k] + st.sigma[2] * P[2][k];
        r.eta[k] = st.eta[0] * P[0][k] + st.eta[1] * P[1][k] + st.eta[2] * P[2][k];
        r.plane[k] = P[largest][k];
    }
    mandel_tangent(st.D, st.sigma, w, Q, P, st.theta, r.tangent);
    r.potential = st.potential;
    r.drive = st.potential;
    const double sel = sum3(el);
    r.elastic_energy = 0.5 * (lame * (sel * sel) + 2.0 * shear * dot3(el, el));
    r.opening = st.eta[largest];
    return r;
}

Response crack_frame_state(const double* e, double d, double lame, double shear, double f_t, double f_s, double f_c,
                           const double* normal, double release, double tol, int max_iter) {
    Response out{};
    const Mat3 E = mandel_to_tensor(e);
    // frame: t_1 = n x axis / |n x axis| with the axis of the smallest component of n, t_2 = n x t_1
    int smallest = 0;    // numpy.argmin: the first smallest value, or the first NaN
    for (int i = 1; i < 3 && !std::isnan(std::abs(normal[smallest])); ++i)
        if (std::isnan(std::abs(normal[i])) || std::abs(normal[i]) < std::abs(normal[smallest]))
            smallest = i;
    double axis[3] = {0.0, 0.0, 0.0};
    axis[smallest] = 1.0;
    const auto cross = [](const double* a, const double* b, double* out3) {
        out3[0] = a[1] * b[2] - a[2] * b[1];
        out3[1] = a[2] * b[0] - a[0] * b[2];
        out3[2] = a[0] * b[1] - a[1] * b[0];
    };
    double t1[3], t2[3];
    cross(normal, axis, t1);
    const double length = std::sqrt(dot3(t1, t1));
    for (int i = 0; i < 3; ++i)
        t1[i] /= length;
    cross(normal, t1, t2);
    // principal directions of the strain in the crack plane
    double Et[3][2];    // E t
    for (int i = 0; i < 3; ++i) {
        Et[i][0] = E(i, 0) * t1[0] + E(i, 1) * t1[1] + E(i, 2) * t1[2];
        Et[i][1] = E(i, 0) * t2[0] + E(i, 1) * t2[1] + E(i, 2) * t2[2];
    }
    const double* tk[2] = {t1, t2};
    Eigen::Matrix2d plane_strain;
    for (int k = 0; k < 2; ++k)
        for (int l = 0; l < 2; ++l)
            plane_strain(k, l) = tk[k][0] * Et[0][l] + tk[k][1] * Et[1][l] + tk[k][2] * Et[2][l];
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver(plane_strain);
    const Eigen::Matrix2d V = solver.eigenvectors();
    double t[2][3];     // principal directions in the plane
    for (int l = 0; l < 2; ++l)
        for (int i = 0; i < 3; ++i)
            t[l][i] = t1[i] * V(0, l) + t2[i] * V(1, l);
    double En[3];
    for (int i = 0; i < 3; ++i)
        En[i] = E(i, 0) * normal[0] + E(i, 1) * normal[1] + E(i, 2) * normal[2];
    const double e_n = dot3(normal, En);
    double gam_e[2];    // engineering shear on the plane
    for (int l = 0; l < 2; ++l)
        gam_e[l] = 2.0 * dot3(En, t[l]);
    const double gam_norm = std::sqrt(gam_e[0] * gam_e[0] + gam_e[1] * gam_e[1]);
    FramePoint p{};
    p.mu2 = 2.0 * shear;
    p.lam = lame;
    p.shear = shear;
    p.eps[0] = e_n;
    p.eps[1] = solver.eigenvalues()(0);
    p.eps[2] = solver.eigenvalues()(1);
    for (int i = 0; i < 3; ++i) {
        double sum = 0.0;
        for (int j = 0; j < 3; ++j)
            sum += (2.0 * shear * (i == j ? 1.0 : 0.0) + lame) * p.eps[j];
        p.rhs[i] = sum;
    }
    p.wt = f_t * f_t;
    p.wc = f_c * f_c;
    p.f_s = f_s;
    p.gam_norm = gam_norm;
    p.release = release;
    const double* s_tr = p.rhs;

    double x[3] = {0.0, 0.0, 0.0}, weights[3] = {p.wt, p.wt, p.wt};
    double gam = 0.0, phi = 0.0;
    int bounds[2] = {0, 0};
    // elastic where the trial stress is inside the strength surface without the bounds on M, which lies
    // inside the one with them; elsewhere rho F(rho) / d grows with rho to the level of the trial stress
    const double tensile_n = nan_max(s_tr[0], 0.0) / f_t, slip = shear * gam_norm / f_s;
    double tensile = 0.0, compressive = 0.0;
    for (int k = 1; k < 3; ++k) {
        const double positive = nan_max(s_tr[k], 0.0), negative = nan_min(s_tr[k], 0.0);
        tensile += positive * positive;
        compressive += negative * negative;
    }
    const double level = std::sqrt(tensile_n * tensile_n + slip * slip + tensile / p.wt + compressive / p.wc);
    bool act = level > d;
    if (act) {
        // the level with the bounds, the limit of rho F(rho) / d: with x = y / rho, y minimizes
        // -s . y + y W y / 2 over the admissible set as rho -> infinity (K drops out), and the slip gives
        // shear |gamma| / f_s. Testing rho F(rho) at a large but finite rho instead leaves the points between
        // it and the limit elastic, a jump of the stress of K / (rho W) of it at the onset of opening.
        FramePoint limit = p;
        limit.mu2 = 0.0;
        limit.lam = 0.0;
        limit.gam_norm = 0.0;
        const double bounded = frame_solve(limit, 1.0).size;
        act = std::sqrt(bounded * bounded + slip * slip) > d;
    }
    if (act) {
        // h(rho) = rho F(rho) / d - d: negative as rho -> 0, positive as rho -> infinity, one root. Newton's
        // method in log(rho) inside a bracket, bisection of the bracket where a step leaves it
        double lo = 0.0;
        double hi = d / nan_max(frame_solve(p, TINY).size, TINY);
        for (int it = 0; it < BRACKET_STEPS; ++it) {
            if (!(hi * frame_solve(p, hi).size < d))
                break;
            lo = hi;
            hi *= BRACKET_GROWTH;
        }
        double rho = hi;
        for (int it = 0; it < max_iter; ++it) {
            const FrameSolution r = frame_solve(p, rho);
            const double h = rho * r.size - d;
            if (h < 0.0)
                lo = rho;
            else
                hi = rho;
            const double step = rho * std::exp(-h / (rho * (r.size + rho * r.dsize)));
            if (!(std::abs(h) > tol * d && hi - lo > BRACKET_TOL * hi))
                break;
            const double middle = lo > 0.0 ? std::sqrt(lo * hi) : 0.5 * hi;
            const bool inside = std::isfinite(step) && step > lo && step < hi;
            rho = inside ? step : middle;
        }
        const FrameSolution r = frame_solve(p, rho);
        for (int j = 0; j < 3; ++j) {
            x[j] = r.x[j];
            weights[j] = r.weights[j];
        }
        gam = r.g;
        phi = r.size;
        bounds[0] = r.bounds[0];
        bounds[1] = r.bounds[1];
    }
    double diff[3];
    for (int j = 0; j < 3; ++j)
        diff[j] = p.eps[j] - x[j];
    const double sdiff = sum3(diff);
    double sig[3];    // sigma_nn, S_1, S_2
    for (int j = 0; j < 3; ++j)
        sig[j] = 2.0 * shear * diff[j] + lame * sdiff;
    const double tau = shear * (gam_norm - gam);

    // orthonormal Mandel basis of the frame (columns): n n, t_1 t_1, t_2 t_2, t_1 t_2, n t_1, n t_2
    double R[6][6];
    const double* pairs[6][2] = {{normal, normal}, {t[0], t[0]}, {t[1], t[1]}, {t[0], t[1]}, {normal, t[0]}, {normal, t[1]}};
    for (int k = 0; k < 6; ++k) {
        const double* u = pairs[k][0];
        const double* v = pairs[k][1];
        for (int a = 0; a < 3; ++a)
            R[a][k] = (u[a] * v[a]) * (k < 3 ? 1.0 : SQRT2);
        for (int c = 0; c < 3; ++c) {
            const int a = SHEAR_PAIRS[c][0], b = SHEAR_PAIRS[c][1];
            R[3 + c][k] = (u[a] * v[b] + u[b] * v[a]) * (k < 3 ? 1.0 / SQRT2 : 1.0);
        }
    }
    const double unit_scale = nan_max(gam_norm, TINY);
    const double unit[2] = {gam_e[0] / unit_scale, gam_e[1] / unit_scale};
    const double stress_f[6] = {sig[0], sig[1], sig[2], 0.0, SQRT2 * tau * unit[0], SQRT2 * tau * unit[1]};
    const double eta_f[6] = {x[0], x[1], x[2], 0.0, gam * unit[0] / SQRT2, gam * unit[1] / SQRT2};
    Eigen::Matrix<double, 6, 6> C = Eigen::Matrix<double, 6, 6>::Zero();
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            C(i, j) = 2.0 * shear * (i == j ? 1.0 : 0.0) + lame;
    for (int k = 3; k < 6; ++k)
        C(k, k) = 2.0 * shear;
    Eigen::Matrix<double, 6, 6> tangent_f = C;
    if (act) {
        // T = C - C P (P^T (C + d Hess(F / d)) P)^-1 P^T C, with the free directions of eta as the columns of P
        const double size = phi;
        const double w1 = weights[1], w2 = weights[2], m1 = x[1], m2 = x[2];
        // rotation of the principal directions of M: d / F times mixed = (S_1 - S_2) / (M_1 - M_2), S and M
        // being coaxial. With both principal values free, S_i = (d / F) w_i M_i, and mixed is the mean of the
        // weights with |M_i| as factors, which has no cancellation (w_i is that of the sign of M_i). The
        // difference quotient would be the ratio of round-off where the in-plane strains are equal, such as a
        // strain along the normal, as M_1 - M_2 then comes from the round-off of the trial strain.
        // With a principal value on its bound, S_i holds the multiplier of the bound, and the quotient grows
        // without bound as M_1 - M_2 vanishes (the curvature of the bound in the rotation); the tangent then
        // tends to the one with that rotation fixed, which is used where the quotient is not finite.
        bool rotation_fixed = false;
        double mixed = 0.5 * (w1 + w2);
        if (bounds[0] == 0 && bounds[1] == 0) {
            const double total = std::abs(m1) + std::abs(m2);
            if (total > 0.0)
                mixed = (w1 * std::abs(m1) + w2 * std::abs(m2)) / total;
        } else if (bounds[0] != bounds[1]) {
            const double quotient = (sig[1] - sig[2]) / (m1 - m2) * size / d;
            if (std::isfinite(quotient))
                mixed = quotient;
            else
                rotation_fixed = true;
        }
        const double fs2 = f_s * f_s;
        const double HQ[6] = {2.0 * p.wt, 2.0 * w1, 2.0 * w2, 2.0 * mixed, 4.0 * fs2, 4.0 * fs2};
        const double q[6] = {2.0 * p.wt * x[0], 2.0 * w1 * m1, 2.0 * w2 * m2, 0.0, 4.0 * fs2 * eta_f[4],
                             4.0 * fs2 * eta_f[5]};
        const double size3 = std::pow(size, 3.0);
        Eigen::Matrix<double, 6, 6> A;
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                A(i, j) = C(i, j) + d * ((i == j ? HQ[i] : 0.0) / (2.0 * size) - q[i] * q[j] / (4.0 * size3));
        Eigen::Matrix<double, 6, 6> P = Eigen::Matrix<double, 6, 6>::Identity();
        const bool closed = x[0] <= 0.0;
        if (closed)
            for (int k = 0; k < 4; ++k)    // a closed crack only slips
                P(k, k) = 0.0;
        for (int i = 1; i < 3; ++i)
            if (!closed && bounds[i - 1] != 0) {
                P(i, i) = 0.0;
                P(i, 0) = release * bounds[i - 1];
            }
        // both principal values on the same bound: M is isotropic and has no directions to rotate
        if (!closed && ((bounds[0] != 0 && bounds[0] == bounds[1]) || rotation_fixed))
            P(3, 3) = 0.0;
        Eigen::Matrix<double, 6, 6> Ap = P.transpose() * A * P;
        for (int k = 0; k < 6; ++k)
            if (P(k, k) == 0.0)
                Ap(k, k) += 1.0;
        const Eigen::Matrix<double, 6, 6> Cp = C * P;
        tangent_f = C - Cp * Ap.partialPivLu().solve(Cp.transpose());
    }
    double eta[6];
    for (int k = 0; k < 6; ++k) {
        double sum_eta = 0.0, sum_stress = 0.0;
        for (int j = 0; j < 6; ++j) {
            sum_eta += R[k][j] * eta_f[j];
            sum_stress += R[k][j] * stress_f[j];
        }
        eta[k] = sum_eta;
        out.eta[k] = sum_eta;
        out.stress[k] = sum_stress;
    }
    double w_eta[3];
    Mat3 Q_eta;
    eigh3(mandel_to_tensor(eta), w_eta, Q_eta);
    const double lead[3] = {Q_eta(0, 2), Q_eta(1, 2), Q_eta(2, 2)};
    outer_mandel(lead, out.plane);
    // T = R T_f R^T
    double RT[6][6];
    for (int i = 0; i < 6; ++i)
        for (int l = 0; l < 6; ++l) {
            double sum = 0.0;
            for (int k = 0; k < 6; ++k)
                sum += R[i][k] * tangent_f(k, l);
            RT[i][l] = sum;
        }
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) {
            double sum = 0.0;
            for (int l = 0; l < 6; ++l)
                sum += RT[i][l] * R[j][l];
            out.tangent[6 * i + j] = sum;
        }
    out.potential = phi;
    if (phi > 0.0) {
        const double p1 = nan_max(x[1], 0.0), p2 = nan_max(x[2], 0.0), fg = f_s * gam;
        out.drive = (p.wt * (x[0] * x[0]) + fg * fg + (p.wt * (p1 * p1) + p.wt * (p2 * p2))) / phi;
    }
    out.elastic_energy = 0.5 * (dot3(sig, diff) + tau * (gam_norm - gam));
    out.opening = w_eta[2];
    return out;
}

bool crack_normal(const double* plane, double* normal) {
    const bool has = sum3(plane) > 0.5;
    normal[0] = normal[1] = normal[2] = 0.0;
    if (has) {
        double w[3];
        Mat3 Q;
        eigh3(mandel_to_tensor(plane), w, Q);
        for (int i = 0; i < 3; ++i)
            normal[i] = Q(i, 2);
    }
    return has;
}

bool orientation_normal(const double* orientation, double minimum, double ratio, double* normal) {
    double w[3];
    Mat3 Q;
    eigh3(mandel_to_tensor(orientation), w, Q);
    for (int i = 0; i < 3; ++i)
        normal[i] = Q(i, 2);
    return w[2] > minimum && w[2] > ratio * w[1];
}

// ==========================================================================
//  Update
// ==========================================================================

Properties PropertyArrays::at(std::ptrdiff_t i) const {
    return {lame[i * lame_stride], shear[i * shear_stride], f_t[i * f_t_stride], viscosity[i * viscosity_stride],
            f_c[i * f_c_stride], A[i * A_stride], B[i * B_stride]};
}

void update_points(const Constants& c, const Settings& s, const CreepOnly* creep_only, bool plane_stress,
                   const PropertyArrays& properties, std::ptrdiff_t n, double* strain, double dt,
                   const double* damage, const double* strain_v_old, double* stress, double* eta, double* strain_v,
                   double* tangent, double* elastic_energy, double* psi, double* lambda_v, double* lambda_c,
                   const double* lambda_c_old, const double* orientation) {
    const int slots = c.failure_type == FailureType::CRACK_FRAME ? CRACK_HISTORY_SLOTS : OPENING_HISTORY_SLOTS;
    const bool uniform = properties.lame_stride == 0 && properties.shear_stride == 0 && properties.f_t_stride == 0
                         && properties.viscosity_stride == 0 && properties.f_c_stride == 0
                         && properties.A_stride == 0 && properties.B_stride == 0;
    PointContext ctx{};
    if (uniform && n > 0)
        ctx = point_context(c, creep_only, properties.at(0), dt);
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        if (!uniform)
            ctx = point_context(c, creep_only, properties.at(i), dt);
        const PointOutput out{stress + 6 * i, eta + 6 * i, strain_v + 6 * i, tangent + 36 * i,
                              elastic_energy + i, psi + i, lambda_v + i, lambda_c + slots * i};
        const double* committed = lambda_c_old + slots * i;
        const double* point_orientation = orientation != nullptr ? orientation + 6 * i : nullptr;
        if (plane_stress)
            update_plane_stress_point(c, s, creep_only, ctx, strain + 6 * i, dt, damage[i], strain_v_old + 6 * i,
                                      committed, point_orientation, out, slots);
        else
            update_point_3d(c, s, creep_only, ctx, strain + 6 * i, dt, damage[i], strain_v_old + 6 * i, committed,
                            point_orientation, out);
    }
}

} // namespace principal
} // namespace cohesive_viscoelastic
