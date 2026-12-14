// reduced_cve.cpp
// Reduced (invariant) integration-point update of Solid:Cohesive_ViscoElastic, see reduced_cve.h.

#include "reduced_cve.h"
#include "plane_stress_iteration.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace cohesive_viscoelastic {
namespace reduced {

namespace {

// Thresholds of the reduced update (not shared with the kernel).
constexpr double DIRECTION_TOL   = 1.0e-30;   // |dev e| below which n is the default direction
constexpr double CREEP_FREE_TOL  = 1.0e-30;   // creep number below the table: s_v = c
constexpr double STRAIN_FLOOR    = 1.0e-300;  // e_q below which the creep-only number is zero
constexpr double FB_SMOOTH_TOL   = 1.0e-14;   // Fischer-Burmeister: kink below this times the strength
constexpr double LINE_SEARCH_DECREASE = 1.0e-4;
constexpr int    LINE_SEARCH_STEPS    = 30;
constexpr double STAGNATION_FACTOR    = 1.0e3;   // accepted residual when the line search stagnates

/// Unit volumetric direction and deviatoric projector of the nd-dimensional problem.
struct Geometry {
    double i_hat[6];
    double p_dev[6][6];
};

const Geometry& geometry(int nd) {
    static const Geometry planar = [] {
        Geometry g{};
        g.i_hat[0] = g.i_hat[1] = 1.0 / std::sqrt(2.0);
        g.p_dev[0][0] = g.p_dev[1][1] = 0.5;
        g.p_dev[0][1] = g.p_dev[1][0] = -0.5;
        g.p_dev[5][5] = 1.0;
        return g;
    }();
    static const Geometry spatial = [] {
        Geometry g{};
        for (int k = 0; k < 3; ++k)
            g.i_hat[k] = 1.0 / std::sqrt(3.0);
        for (int r = 0; r < 3; ++r)
            for (int s = 0; s < 3; ++s)
                g.p_dev[r][s] = (r == s ? 1.0 : 0.0) - 1.0 / 3.0;
        g.p_dev[3][3] = g.p_dev[4][4] = g.p_dev[5][5] = 1.0;
        return g;
    }();
    return nd == 2 ? planar : spatial;
}

/// (e_v, e_q) of a trial strain e (in-plane components for nd = 2); n is written to nvec.
void point_invariants(const double* e, int nd, double* nvec, double& e_v, double& e_q) {
    if (nd == 2) {
        e_v = (e[0] + e[1]) / std::sqrt(2.0);
        const double h = 0.5 * (e[0] - e[1]);
        nvec[0] = h;
        nvec[1] = -h;
        nvec[2] = 0.0;
        nvec[3] = 0.0;
        nvec[4] = 0.0;
        nvec[5] = e[5];
    } else {
        const double tr = e[0] + e[1] + e[2];
        e_v = tr / std::sqrt(3.0);
        for (int k = 0; k < 6; ++k)
            nvec[k] = e[k];
        for (int k = 0; k < 3; ++k)
            nvec[k] -= tr / 3.0;
    }
    double q = 0.0;
    for (int k = 0; k < 6; ++k)
        q += nvec[k] * nvec[k];
    q = std::sqrt(q);
    if (q > DIRECTION_TOL) {
        for (int k = 0; k < 6; ++k)
            nvec[k] = nvec[k] / q;
    } else {
        const Vec6& fallback = shared_kernels::default_deviatoric_direction(nd == 2);
        for (int k = 0; k < 6; ++k)
            nvec[k] = fallback(k);
    }
    e_q = q;
}

/// s_v(log10 c) of the creep-only state by cubic Hermite interpolation, and ds_v / de_q. Below
/// the table s_v = c (exact small-creep limit); above it the large-c asymptote
/// s_v ~ log(c) / n continues the last table value.
void point_creep(double c, double e_q, double n_exp, const CreepTable& t, double& s_v, double& ds_v) {
    if (c <= CREEP_FREE_TOL) {
        s_v = c;
        ds_v = (n_exp - 1.0) * c / e_q;
        return;
    }
    const double lo = t.lo, h = t.step;
    const std::size_t m = t.size;
    const double ln10 = std::log(10.0);
    const double L = std::log10(c);
    const double x = (L - lo) / h;
    if (x >= static_cast<double>(m - 1)) {
        s_v = t.s_v[m - 1] + (L - (lo + static_cast<double>(m - 1) * h)) * ln10 / n_exp;
        ds_v = (n_exp - 1.0) / (n_exp * e_q);
        return;
    }
    // x > 0 here except for c at the lower end of the table (and NaN c, which gives NaN)
    const std::size_t j = x > 0.0 ? static_cast<std::size_t>(std::floor(x)) : 0;
    const double u = x - static_cast<double>(j);
    const double u2 = u * u, u3 = u * u * u;
    const double y0 = t.s_v[j], y1 = t.s_v[j + 1], d0 = t.ds_v[j] * h, d1 = t.ds_v[j + 1] * h;
    s_v = ((2.0 * u3 - 3.0 * u2 + 1.0) * y0 + (u3 - 2.0 * u2 + u) * d0
           + (-2.0 * u3 + 3.0 * u2) * y1 + (u3 - u2) * d1);
    const double dsdx = ((6.0 * u2 - 6.0 * u) * y0 + (3.0 * u2 - 4.0 * u + 1.0) * d0
                         + (-6.0 * u2 + 6.0 * u) * y1 + (3.0 * u2 - 2.0 * u) * d1);
    ds_v = dsdx / h * (n_exp - 1.0) / (e_q * ln10);
}

/// Creep-only (s_v, ds_v / de_q) of one point.
void creep_only(double e_q, double creep_coef, double n_exp, const CreepTable& t, double& s_v, double& ds_v) {
    const double safe_eq = e_q > STRAIN_FLOOR ? e_q : 1.0;
    const double cnum = e_q > STRAIN_FLOOR ? creep_coef * std::pow(safe_eq, n_exp - 1.0) : 0.0;
    point_creep(cnum, safe_eq, n_exp, t, s_v, ds_v);
}

/// Failure potential F in reduced coordinates and its derivatives (see surface()).
struct SurfaceValue {
    double F, F_v, F_q;       ///< F and its gradient with respect to (eta_v, eta_q)
    double H_vv, H_vq, H_qq;  ///< Hessian
    double G_v, G_q;          ///< derivative of the gradient with respect to e_v (DP strengths)
    double psi;               ///< undamaged potential (F_damage of the kernel)
};

/// Potential at eta = eta_v i_hat + eta_q n, the pre-cohesive volumetric strain e_v and damage
/// d, with the branches, penalties and regularisations of shared/fracture_relations.h.
SurfaceValue surface(const Material& m, const PointConstants& c, double eta_v, double eta_q, double e_v, double d) {
    using namespace shared_kernels;
    const double sd = c.sd, f_t = c.f_t, f_s = m.f_s, bulk = c.bulk, tan_phi = m.tan_phi, dp_q = m.DP_q;
    const bool true_2d = m.nd == 2;
    const bool tension = e_v >= 0.0;
    const double trace_s = sd * e_v;
    const double sqrt_half = std::sqrt(0.5);
    const double rq = std::sqrt(eta_q * eta_q + ETA_DEV_EPS * ETA_DEV_EPS);
    const double f2s = sqrt_half * (rq - ETA_DEV_EPS);
    const double df2s = sqrt_half * eta_q / rq;
    const double ddf2s = sqrt_half * ETA_DEV_EPS * ETA_DEV_EPS / (rq * rq * rq);
    SurfaceValue r{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    switch (m.surface) {
    case Surface::R1:
        if (tension) {
            r.F = d * (f_t * eta_v / sd + f_s * f2s);
            r.F_v = d * f_t / sd;
            r.psi = f_t * eta_v / sd + f_s * f2s;
        } else {
            r.F = -COMPRESSION_PENALTY * f_t * eta_v / sd + d * f_s * f2s;
            r.F_v = -COMPRESSION_PENALTY * f_t / sd;
            r.psi = f_s * f2s;
        }
        r.F_q = d * f_s * df2s;
        r.H_qq = d * f_s * ddf2s;
        break;
    case Surface::R2: {
        const double f_t_vol = c.f_t_vol;
        const double f1 = tension ? f_t_vol * eta_v / sd : 0.0;
        const double df1 = tension ? f_t_vol / sd : 0.0;
        double f_dev = c.f_s_dev;
        double df_eta = 0.0;   // d f_dev / d eta_v
        double df_e = 0.0;     // d f_dev / d e_v
        if (m.dp_split && !tension) {
            // r2_voldev_DP: confinement from the elastic pressure of the pre-cohesive strain minus eta
            const double elastic_trace = sd * (e_v - eta_v);
            const double pressure = std::max(-bulk * elastic_trace, 0.0);
            const double confined = std::min(f_s + pressure * tan_phi, dp_q);
            f_dev = r2_deviatoric_strength_scale(confined, true_2d);
            if (elastic_trace < 0.0 && confined < dp_q) {
                const double scale = r2_deviatoric_strength_scale(bulk * tan_phi, true_2d);
                df_eta = scale * sd;
                df_e = -scale * sd;
            }
        }
        const double w = 0.5 * f_dev * f_dev;
        const double q2 = eta_q * eta_q;
        const double g_v = f1 * df1 + 0.5 * f_dev * q2 * df_eta;
        const double g_q = w * eta_q;
        const double h_vv = df1 * df1 + 0.5 * q2 * df_eta * df_eta;
        const double h_vq = f_dev * eta_q * df_eta;
        const double norm = std::sqrt(f1 * f1 + w * q2 + R2_POTENTIAL_NORM_EPS * R2_POTENTIAL_NORM_EPS);
        const double n3 = norm * norm * norm;
        r.F = d * (norm - R2_POTENTIAL_NORM_EPS);
        r.psi = norm - R2_POTENTIAL_NORM_EPS;
        r.F_v = d * g_v / norm;
        r.F_q = d * g_q / norm;
        r.H_vv = d * h_vv / norm - d * g_v * g_v / n3;
        r.H_vq = d * h_vq / norm - d * g_v * g_q / n3;
        r.H_qq = d * w / norm - d * g_q * g_q / n3;
        if (df_e != 0.0) {
            // derivative of the gradient with respect to the confined strength, times d f_dev / d e_v
            r.G_v = d * (0.5 * q2 * df_eta / norm - 0.5 * f_dev * q2 * g_v / n3) * df_e;
            r.G_q = d * (f_dev * eta_q / norm - 0.5 * f_dev * q2 * g_q / n3) * df_e;
        }
        if (!tension) {
            r.F += -COMPRESSION_PENALTY * f_t_vol * eta_v / sd;
            r.F_v += -COMPRESSION_PENALTY * f_t_vol / sd;
        }
        break;
    }
    case Surface::R2_COAXIAL_DP:
        if (e_v > 0.0) {
            const double f1 = f_t * eta_v / sd;
            const double df1 = f_t / sd;
            const double f2 = f_s * f2s;
            const double df2 = f_s * df2s;
            const double ddf2 = f_s * ddf2s;
            const double norm = std::sqrt(f1 * f1 + f2 * f2);
            const double reg = std::sqrt(f1 * f1 + f2 * f2 + COAXIAL_DP_NORM_REG);
            const double g_v = f1 * df1;
            const double g_q = f2 * df2;
            r.F = d * norm;
            r.psi = norm;
            r.F_v = d * g_v / reg;
            r.F_q = d * g_q / reg;
            r.H_vv = d / reg * (df1 * df1 - g_v * g_v / (reg * reg));
            r.H_vq = d / reg * (-g_v * g_q / (reg * reg));
            r.H_qq = d / reg * (df2 * df2 + f2 * ddf2 - g_q * g_q / (reg * reg));
        } else {
            const double q_dp = std::min(f_s - bulk * tan_phi * trace_s, dp_q);
            r.F = -COAXIAL_DP_COMPRESSION_PENALTY * f_t * eta_v / sd + d * q_dp * f2s;
            r.psi = q_dp * f2s;
            r.F_v = -COAXIAL_DP_COMPRESSION_PENALTY * f_t / sd;
            r.F_q = d * q_dp * df2s;
            r.H_qq = d * q_dp * ddf2s;
            if (q_dp < dp_q)
                r.G_q = -d * bulk * tan_phi * sd * df2s;
        }
        break;
    case Surface::R1_DP: {
        if (tension) {
            r.F = d * f_t * eta_v / sd;
            r.F_v = d * f_t / sd;
            r.psi = f_t * eta_v / sd;
        } else {
            r.F = -COMPRESSION_PENALTY * f_t * eta_v / sd;
            r.F_v = -COMPRESSION_PENALTY * f_t / sd;
        }
        const double q0 = std::max(f_s - f_t / 3.0 * tan_phi, 0.0);
        double q;
        if (trace_s * bulk >= f_t / 3.0) {
            q = q0;
        } else {
            q = std::min(f_s - trace_s * bulk * tan_phi, dp_q);
            if (q < dp_q)
                r.G_q = -d * bulk * tan_phi * sd * df2s;
        }
        r.F += d * q * f2s;
        r.psi += q0 * f2s / m.G2_over_G1;
        r.F_q = d * q * df2s;
        r.H_qq = d * q * ddf2s;
        break;
    }
    }
    return r;
}

/// Cohesive direction of mode i in reduced coordinates at the pre-cohesive strain (e_v, s_q),
/// and its derivatives with respect to e_v and s_q.
struct Direction {
    double v, q;
    double v_ev, q_ev;
    double v_sq, q_sq;
};

Direction direction(int nl, int i, double e_v, double s_q) {
    if (nl == 2) {
        if (i == 0)
            return {e_v >= 0.0 ? 1.0 : -1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        return {0.0, 1.0, 0.0, 0.0, 0.0, 0.0};
    }
    if (e_v < 0.0)
        return {0.0, 1.0, 0.0, 0.0, 0.0, 0.0};
    const double r2 = e_v * e_v + s_q * s_q + shared_kernels::DIRECTION_REG;
    const double r = std::sqrt(r2);
    const double r3 = r2 * r;
    return {e_v / r, s_q / r, (s_q * s_q + shared_kernels::DIRECTION_REG) / r3, -e_v * s_q / r3,
            -e_v * s_q / r3, (e_v * e_v + shared_kernels::DIRECTION_REG) / r3};
}

/// phi(x, y) = sqrt(x^2 + y^2) - x - y (stable form) and its partial derivatives.
void fischer_burmeister(double x, double y, double scale, double& phi, double& dphi_x, double& dphi_y) {
    const double r = std::sqrt(x * x + y * y);
    const double den = r + x + y;
    phi = den > 0.0 ? -2.0 * x * y / den : r - x - y;
    if (r > FB_SMOOTH_TOL * scale) {
        dphi_x = x / r - 1.0;
        dphi_y = y / r - 1.0;
    } else {
        dphi_x = dphi_y = 1.0 / std::sqrt(2.0) - 1.0;
    }
}

/// Reduced residual, Jacobians and stress coordinates at u = (Lambda_v, lambda_1[, lambda_2]).
struct System {
    double R[3];
    double J[3][3];     ///< dR/du
    double JE[3][2];    ///< dR/d(e_v, e_q)
    double a, b;
    double da_dL, db_dL;            ///< da/dLambda_v, db/dLambda_v
    double da_dl[2], db_dl[2];      ///< da/dlambda_i, db/dlambda_i
    double da_dev, da_deq, db_dev, db_deq;   ///< at fixed u
    double eta_v, eta_q;
    double psi;
};

/// R_0 = Lambda_v - creep_rate b^n (J2 creep); R_i = FB(k_dev lambda_i, drive_i) with the
/// cohesive drive dF/dlambda_i - sigma . dir_i + visc_coh lambda_i (the kernel's residual).
/// Writes the first nl + 1 rows of R, J and JE.
void system(const Material& m, const PointConstants& c, const double* u, double e_v, double e_q, double d,
            System& sys) {
    const int nl = m.num_multipliers;
    const double k_vol = c.k_vol, k_dev = c.k_dev, gamma = c.gamma, visc = c.visc_coh, n_exp = m.n_exp;
    const double lam_v = u[0];
    const double s_q = e_q - gamma * lam_v;
    Direction dirs[2];
    double eta_v = 0.0, eta_q = 0.0;
    double dev_dsv = 0.0, deq_dsv = 0.0, dev_dsq = 0.0, deq_dsq = 0.0;
    for (int i = 0; i < nl; ++i) {
        dirs[i] = direction(nl, i, e_v, s_q);
        const double lam = u[1 + i];
        eta_v += lam * dirs[i].v;
        eta_q += lam * dirs[i].q;
        dev_dsv += lam * dirs[i].v_ev;
        deq_dsv += lam * dirs[i].q_ev;
        dev_dsq += lam * dirs[i].v_sq;
        deq_dsq += lam * dirs[i].q_sq;
    }
    const double a = k_vol * (e_v - eta_v);
    const double b = k_dev * (s_q - eta_q);
    const SurfaceValue f = surface(m, c, eta_v, eta_q, e_v, d);
    const double w_v = f.F_v - a;
    const double w_q = f.F_q - b;
    // derivatives at fixed (e_v, e_q)
    const double dev_dL = -gamma * dev_dsq;
    const double deq_dL = -gamma * deq_dsq;
    const double da_dL = -k_vol * dev_dL;
    const double db_dL = -k_dev * (gamma + deq_dL);
    // derivatives at fixed u
    const double da_dev = k_vol * (1.0 - dev_dsv);
    const double da_deq = -k_vol * dev_dsq;
    const double db_dev = -k_dev * deq_dsv;
    const double db_deq = k_dev * (1.0 - deq_dsq);
    const double bp = std::max(b, 0.0);
    const double creep = c.creep_rate * std::pow(bp, n_exp);
    const double dcreep = bp > 0.0 ? n_exp * c.creep_rate * std::pow(bp, n_exp - 1.0) : 0.0;
    sys.R[0] = lam_v - creep;
    sys.J[0][0] = 1.0 - dcreep * db_dL;
    sys.JE[0][0] = -dcreep * db_dev;
    sys.JE[0][1] = -dcreep * db_deq;
    for (int j = 0; j < nl; ++j) {
        sys.da_dl[j] = -k_vol * dirs[j].v;
        sys.db_dl[j] = -k_dev * dirs[j].q;
        sys.J[0][1 + j] = -dcreep * sys.db_dl[j];
    }
    const double scale = std::max(d * std::max(c.f_t, m.f_s), 1.0e-300);
    for (int i = 0; i < nl; ++i) {
        const double dv = dirs[i].v, dq = dirs[i].q;
        const double drive = w_v * dv + w_q * dq + visc * u[1 + i];
        double phi, dphi_x, dphi_y;
        fischer_burmeister(k_dev * u[1 + i], drive, scale, phi, dphi_x, dphi_y);
        sys.R[1 + i] = phi;
        const double dwv_dL = f.H_vv * dev_dL + f.H_vq * deq_dL - da_dL;
        const double dwq_dL = f.H_vq * dev_dL + f.H_qq * deq_dL - db_dL;
        const double ddrive_dL = dwv_dL * dv + dwq_dL * dq - gamma * (w_v * dirs[i].v_sq + w_q * dirs[i].q_sq);
        sys.J[1 + i][0] = dphi_y * ddrive_dL;
        for (int j = 0; j < nl; ++j) {
            const double dwv = f.H_vv * dirs[j].v + f.H_vq * dirs[j].q - sys.da_dl[j];
            const double dwq = f.H_vq * dirs[j].v + f.H_qq * dirs[j].q - sys.db_dl[j];
            sys.J[1 + i][1 + j] = dphi_y * (dwv * dv + dwq * dq + (i == j ? visc : 0.0));
        }
        sys.J[1 + i][1 + i] += dphi_x * k_dev;
        const double dwv_dev = f.H_vv * dev_dsv + f.H_vq * deq_dsv + f.G_v - da_dev;
        const double dwq_dev = f.H_vq * dev_dsv + f.H_qq * deq_dsv + f.G_q - db_dev;
        const double dwv_deq = f.H_vv * dev_dsq + f.H_vq * deq_dsq - da_deq;
        const double dwq_deq = f.H_vq * dev_dsq + f.H_qq * deq_dsq - db_deq;
        sys.JE[1 + i][0] = dphi_y * (dwv_dev * dv + dwq_dev * dq + w_v * dirs[i].v_ev + w_q * dirs[i].q_ev);
        sys.JE[1 + i][1] = dphi_y * (dwv_deq * dv + dwq_deq * dq + w_v * dirs[i].v_sq + w_q * dirs[i].q_sq);
    }
    sys.a = a;
    sys.b = b;
    sys.da_dL = da_dL;
    sys.db_dL = db_dL;
    sys.da_dev = da_dev;
    sys.da_deq = da_deq;
    sys.db_dev = db_dev;
    sys.db_deq = db_deq;
    sys.eta_v = eta_v;
    sys.eta_q = eta_q;
    sys.psi = f.psi;
}

/// Solves J x = rhs (m <= 3) by Gaussian elimination with partial pivoting; rhs is overwritten
/// with x. Returns false for a singular matrix (rhs is then partly overwritten).
bool solve_small(const double (&J)[3][3], double* rhs, int m) {
    double A[3][3];
    for (int r = 0; r < m; ++r)
        for (int s = 0; s < m; ++s)
            A[r][s] = J[r][s];
    for (int k = 0; k < m; ++k) {
        int p = k;
        for (int r = k + 1; r < m; ++r)
            if (std::abs(A[r][k]) > std::abs(A[p][k]))
                p = r;
        if (A[p][k] == 0.0)
            return false;
        if (p != k) {
            for (int s = 0; s < m; ++s)
                std::swap(A[k][s], A[p][s]);
            std::swap(rhs[k], rhs[p]);
        }
        for (int r = k + 1; r < m; ++r) {
            const double f = A[r][k] / A[k][k];
            for (int s = k; s < m; ++s)
                A[r][s] -= f * A[k][s];
            rhs[r] -= f * rhs[k];
        }
    }
    for (int k = m - 1; k >= 0; --k) {
        double acc = rhs[k];
        for (int s = k + 1; s < m; ++s)
            acc -= A[k][s] * rhs[s];
        rhs[k] = acc / A[k][k];
    }
    return true;
}

/// Squared residual norm in stress units.
double merit(const double* R, int m, double k_dev) {
    const double r0 = k_dev * R[0];
    double acc = r0 * r0;
    for (int i = 1; i < m; ++i)
        acc += R[i] * R[i];
    return acc;
}

} // namespace

// ==========================================================================
//  Material and point constants
// ==========================================================================

Material make_material(int nd, const std::string& failure_type, double n_exp, double f_s, double kappa,
                       double G2_over_G1, double DP_phi, double DP_q) {
    if (nd != 2 && nd != 3)
        throw std::invalid_argument("nd must be 2 (intrinsic 2-D) or 3, got " + std::to_string(nd) + ".");
    Material m;
    m.nd = nd;
    if (failure_type == "r1")
        m.surface = Surface::R1;
    else if (failure_type == "r1_DP")
        m.surface = Surface::R1_DP;
    else if (failure_type == "r2_coaxial" || shared_kernels::is_voldev(failure_type))
        m.surface = Surface::R2;
    else if (failure_type == "r2_coaxial_DP")
        m.surface = Surface::R2_COAXIAL_DP;
    else
        throw std::invalid_argument("The reduced update solves r1, r1_DP, r2_coaxial, r2_coaxial_DP, r2_voldev and "
                                    "r2_voldev_DP, not '" + failure_type + "'.");
    m.num_multipliers = shared_kernels::get_cohesive_num_lambdas(failure_type);
    m.dp_split = failure_type == "r2_voldev_DP";
    m.n_exp = n_exp;
    m.f_s = f_s;
    m.kappa = kappa;
    m.G2_over_G1 = G2_over_G1;
    m.tan_phi = shared_kernels::dp_friction_slope(DP_phi);
    m.DP_q = DP_q;
    return m;
}

PointConstants point_constants(const Material& m, const Properties& p, double dt) {
    PointConstants c;
    c.nd = static_cast<double>(m.nd);
    c.k_vol = m.nd * p.lame + 2.0 * p.shear;
    c.k_dev = 2.0 * p.shear;
    c.gamma = std::sqrt(m.nd / 2.0);
    c.sd = std::sqrt(c.nd);
    c.visc_coh = cohesive_viscosity(p.bulk, m.kappa);
    c.viscosity = p.viscosity;
    c.f_t = p.f_t;
    c.f_t_vol = p.f_t;
    c.f_s_dev = m.f_s;
    if (m.surface == Surface::R2) {
        c.f_s_dev = shared_kernels::r2_deviatoric_strength_scale(m.f_s, m.nd == 2);
        if (m.num_multipliers == 2)
            c.f_t_vol = shared_kernels::r2_voldev_tensile_scale(p.f_t, m.f_s);
    }
    c.bulk = p.bulk;
    const bool creep = p.viscosity > 0.0;
    c.creep_rate = creep ? dt * std::pow(c.gamma / p.viscosity, m.n_exp) : 0.0;
    c.creep_coef = creep ? c.gamma * dt * std::pow(c.gamma * c.k_dev / p.viscosity, m.n_exp) : 0.0;
    return c;
}

bool PropertyArrays::uniform() const {
    return lame_stride == 0 && shear_stride == 0 && bulk_stride == 0 && viscosity_stride == 0 && f_t_stride == 0;
}

Properties PropertyArrays::at(std::ptrdiff_t i) const {
    return {lame[i * lame_stride], shear[i * shear_stride], bulk[i * bulk_stride], viscosity[i * viscosity_stride],
            f_t[i * f_t_stride]};
}

// ==========================================================================
//  Point state
// ==========================================================================

PointState point_state(const Material& m, const PointConstants& c, const CreepTable& table, const Settings& s,
                       double e_v, double e_q, double d) {
    const double k_vol = c.k_vol, k_dev = c.k_dev, gamma = c.gamma, sd = c.sd;
    const int nl = m.num_multipliers;
    double s_v, ds_v;
    creep_only(e_q, c.creep_coef, m.n_exp, table, s_v, ds_v);
    const double ex = std::exp(-s_v);
    const double lam_creep = e_q * (1.0 - ex) / gamma;
    const double a0 = k_vol * e_v;
    const double b0 = k_dev * e_q * ex;
    // activity test at the creep-only state, with probe multipliers (kernel)
    const double s_q0 = e_q - gamma * lam_creep;
    double eta_v = 0.0, eta_q = 0.0;
    for (int i = 0; i < nl; ++i) {
        const Direction dir = direction(nl, i, e_v, s_q0);
        eta_v += LAMBDA_COH_PROBE * dir.v;
        eta_q += LAMBDA_COH_PROBE * dir.q;
    }
    const SurfaceValue probe = surface(m, c, eta_v, eta_q, e_v, d);
    const double strength = std::max(c.f_t, m.f_s);
    const double min_exceed = ACTIVITY_TOL * d * strength;
    bool active[2] = {false, false};
    double drives[2] = {0.0, 0.0};
    bool any_active = false;
    for (int i = 0; i < nl; ++i) {
        const Direction dir = direction(nl, i, e_v, s_q0);
        drives[i] = (probe.F_v - a0) * dir.v + (probe.F_q - b0) * dir.q;
        if (drives[i] < -min_exceed) {
            active[i] = true;
            any_active = true;
        }
    }
    if (nl == 2 && m.surface == Surface::R2 && e_v >= 0.0) {
        // Split r2 in tension: the onset is the dual norm of the volumetric and deviatoric stress
        // projections. The probe drives are not a valid test here: at probe multipliers the
        // smoothed norm's gradient points along (1, 1), and inside the surface the kernel then
        // finds "regularised roots" (multipliers ~1e-7 f_t/E) where the sharp potential has none.
        const double ratio = std::hypot(std::max(a0, 0.0) / (d * c.f_t_vol / sd),
                                        std::max(b0, 0.0) / (d * c.f_s_dev / std::sqrt(2.0)));
        active[0] = ratio > 1.0 + ONSET_TOL && a0 > 0.0;
        active[1] = ratio > 1.0 + ONSET_TOL && b0 > 0.0;
        any_active = active[0] || active[1];
    }
    if (!any_active) {
        const double psi = surface(m, c, 0.0, 0.0, e_v, d).psi;
        const double db_deq = k_dev * (ex - e_q * ex * ds_v);
        return {a0, k_vol, 0.0, b0, 0.0, db_deq, lam_creep, 0.0, 0.0, 0.0, 0.0, psi, true};
    }
    // semi-smooth Newton on (Lambda_v, lambda_i) from the creep-only state; elastic estimate of
    // the active multipliers
    const int n_unknowns = nl + 1;
    double u[3] = {lam_creep, 0.0, 0.0};
    for (int i = 0; i < nl; ++i) {
        if (active[i]) {
            const Direction dir = direction(nl, i, e_v, s_q0);
            u[1 + i] = std::max(-drives[i] / (k_vol * dir.v * dir.v + k_dev * dir.q * dir.q), LAMBDA_COH_PROBE);
        }
    }
    System sys{}, trial_sys{};
    double trial[3] = {0.0, 0.0, 0.0};
    double step[3] = {0.0, 0.0, 0.0};
    const double stress_scale = std::max(std::max(d * strength, std::abs(a0)), std::abs(b0));
    system(m, c, u, e_v, e_q, d, sys);
    double current = merit(sys.R, n_unknowns, k_dev);
    bool converged = false;
    for (int it = 0; it < s.max_iter; ++it) {
        if (std::sqrt(current) <= s.tol * stress_scale) {
            converged = true;
            break;
        }
        for (int k = 0; k < n_unknowns; ++k)
            step[k] = -sys.R[k];
        if (!solve_small(sys.J, step, n_unknowns))
            break;
        double alpha = 1.0;
        bool accepted = false;
        double trial_merit = 0.0;
        for (int ls = 0; ls < LINE_SEARCH_STEPS; ++ls) {
            for (int k = 0; k < n_unknowns; ++k)
                trial[k] = u[k] + alpha * step[k];
            trial[0] = std::max(trial[0], 0.0);
            for (int i = 0; i < nl; ++i)
                trial[1 + i] = std::max(trial[1 + i], 0.0);
            system(m, c, trial, e_v, e_q, d, trial_sys);
            trial_merit = merit(trial_sys.R, n_unknowns, k_dev);
            if (trial_merit <= (1.0 - LINE_SEARCH_DECREASE * alpha) * current) {
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            // stagnation: converged only if already at round-off
            converged = std::sqrt(current) <= STAGNATION_FACTOR * s.tol * stress_scale;
            break;
        }
        for (int k = 0; k < n_unknowns; ++k) {
            u[k] = trial[k];
            sys.R[k] = trial_sys.R[k];
            for (int l = 0; l < n_unknowns; ++l)
                sys.J[k][l] = trial_sys.J[k][l];
        }
        current = trial_merit;
    }
    system(m, c, u, e_v, e_q, d, sys);
    if (!converged)
        converged = std::sqrt(merit(sys.R, n_unknowns, k_dev)) <= s.tol * stress_scale;
    // implicit differentiation: du/de = -J^-1 JE
    double du_dev[3] = {0.0, 0.0, 0.0};
    double du_deq[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < n_unknowns; ++k) {
        du_dev[k] = -sys.JE[k][0];
        du_deq[k] = -sys.JE[k][1];
    }
    const bool ok_v = solve_small(sys.J, du_dev, n_unknowns);
    const bool ok_q = solve_small(sys.J, du_deq, n_unknowns);
    if (!(ok_v && ok_q))
        converged = false;
    double da_v = sys.da_dev + sys.da_dL * du_dev[0];
    double da_q = sys.da_deq + sys.da_dL * du_deq[0];
    double db_v = sys.db_dev + sys.db_dL * du_dev[0];
    double db_q = sys.db_deq + sys.db_dL * du_deq[0];
    for (int j = 0; j < nl; ++j) {
        da_v += sys.da_dl[j] * du_dev[1 + j];
        da_q += sys.da_dl[j] * du_deq[1 + j];
        db_v += sys.db_dl[j] * du_dev[1 + j];
        db_q += sys.db_dl[j] * du_deq[1 + j];
    }
    const double lam2 = nl == 2 ? u[2] : 0.0;
    return {sys.a, da_v, da_q, sys.b, db_v, db_q, u[0], sys.eta_v, sys.eta_q, u[1], lam2, sys.psi, converged};
}

// ==========================================================================
//  Point update, plane stress and condensation
// ==========================================================================

bool update_point(const Material& m, const PointConstants& c, const CreepTable& table, const Settings& s,
                  const double* eps, const double* eps_v_old, double damage, const PointOutput& out) {
    const Geometry& g = geometry(m.nd);
    double e[6], nv[6];
    for (int k = 0; k < 6; ++k)
        e[k] = eps[k] - eps_v_old[k];
    double e_v, e_q;
    point_invariants(e, m.nd, nv, e_v, e_q);
    const double d = std::min(std::max(damage, m.kappa), 1.0);
    const PointState st = point_state(m, c, table, s, e_v, e_q, d);
    if (!st.converged)
        return false;
    const double ratio = e_q > DIRECTION_TOL ? st.b / e_q : c.k_dev;
    for (int r = 0; r < 6; ++r) {
        out.stress[r] = st.a * g.i_hat[r] + st.b * nv[r];
        out.strain_v[r] = eps_v_old[r] + c.gamma * st.lambda_v * nv[r];
        out.eta[r] = st.eta_v * g.i_hat[r] + st.eta_q * nv[r];
        for (int q = 0; q < 6; ++q)
            out.tangent[6 * r + q] = (g.i_hat[r] * (st.da_v * g.i_hat[q] + st.da_q * nv[q])
                                      + nv[r] * (st.db_v * g.i_hat[q] + st.db_q * nv[q])
                                      + ratio * (g.p_dev[r][q] - nv[r] * nv[q]));
    }
    // the kernel's elastic energy, K tr(e_el)^2 / 2 + mu |dev e_el|^2, tr(e_el) = sqrt(nd) a / k_vol
    const double tr = st.a / c.k_vol;
    *out.elastic_energy = 0.5 * (c.bulk * c.nd * (tr * tr) + st.b * st.b / c.k_dev);
    *out.psi = st.psi;
    *out.lambda_v = st.lambda_v;
    out.lambda_c[0] = st.lambda_1;
    out.lambda_c[1] = st.lambda_2;
    return true;
}

bool plane_stress_e_zz(const Material& m, const PointConstants& c, const CreepTable& table, const Settings& s,
                       const double* eps, const double* eps_v_old, double damage, double& e_zz) {
    const double i_hat = 1.0 / std::sqrt(3.0);
    const double k_dev = c.k_dev;
    const double lame = (c.k_vol - k_dev) / 3.0;
    const double shear = 0.5 * k_dev;
    const double youngs = shear * (3.0 * lame + 2.0 * shear) / (lame + shear);
    const double strength_scale = std::max(c.f_t, m.f_s);
    const double s0 = strength_scale / youngs;
    double e[6], nvec[6];
    for (int k = 0; k < 6; ++k)
        e[k] = eps[k] - eps_v_old[k];
    e[3] = -eps_v_old[3];
    e[4] = -eps_v_old[4];
    // elastic plane-stress strain
    double z = eps_v_old[2] - lame / (lame + 2.0 * shear) * (e[0] + e[1]);
    const double scale = std::max(std::max(std::abs(e[0]), std::abs(e[1])), 1.0e-6 * s0);
    const double d = std::min(std::max(damage, m.kappa), 1.0);
    const double strength = d * strength_scale;
    const bool done = solve_sigma_zz(z, scale, s.plane_stress_max_iter, [&](double trial) {
        e[2] = trial - eps_v_old[2];
        double ev, eq;
        point_invariants(e, 3, nvec, ev, eq);
        const PointState st = point_state(m, c, table, s, ev, eq, d);
        if (!st.converged)
            return PlaneStressStep{false, false, 0.0, 0.0};
        const double ratio = eq > DIRECTION_TOL ? st.b / eq : k_dev;
        const double slope = (i_hat * (st.da_v * i_hat + st.da_q * nvec[2])
                              + nvec[2] * (st.db_v * i_hat + st.db_q * nvec[2])
                              + ratio * (2.0 / 3.0 - nvec[2] * nvec[2]));
        const double in_plane = std::abs(st.a * i_hat + st.b * nvec[0]) + std::abs(st.a * i_hat + st.b * nvec[1]);
        const double residual = st.a * i_hat + st.b * nvec[2];
        return PlaneStressStep{true, std::abs(residual) < s.plane_stress_tol * std::max(strength, in_plane),
                               residual, slope};
    });
    if (done)
        e_zz = z;
    return done;
}

void condense_zz(double* tangent) {
    const double czz = tangent[14];
    for (int r = 0; r < 6; ++r)
        for (int q = 0; q < 6; ++q)
            if (r != 2 && q != 2)
                tangent[6 * r + q] -= tangent[6 * r + 2] * tangent[12 + q] / czz;
    for (int k = 0; k < 6; ++k) {
        tangent[6 * k + 2] = 0.0;
        tangent[12 + k] = 0.0;
    }
}

// ==========================================================================
//  Point loop
// ==========================================================================

std::ptrdiff_t update_points(const Material& m, const Settings& s, const CreepTable& table, bool plane_stress,
                             const PropertyArrays& properties, std::ptrdiff_t n, double* strain, double dt,
                             const double* damage, const double* strain_v_old, double* stress, double* eta,
                             double* strain_v, double* tangent, double* elastic_energy, double* psi,
                             double* lambda_v, double* lambda_c, bool* failed) {
    if (plane_stress && m.nd != 3)
        throw std::invalid_argument("Plane stress needs the 3-D (nd = 3) reduced material.");
    const bool uniform = properties.uniform();
    PointConstants c{};
    if (uniform && n > 0)
        c = point_constants(m, properties.at(0), dt);
    std::ptrdiff_t count = 0;
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        if (!uniform)
            c = point_constants(m, properties.at(i), dt);
        double* eps = strain + 6 * i;
        const double* old = strain_v_old + 6 * i;
        failed[i] = false;
        if (plane_stress && !plane_stress_e_zz(m, c, table, s, eps, old, damage[i], eps[2])) {
            failed[i] = true;    // keeps the input e_zz, the kernel's starting value
            ++count;
            continue;
        }
        const PointOutput out{stress + 6 * i, eta + 6 * i, strain_v + 6 * i, tangent + 36 * i,
                              elastic_energy + i, psi + i, lambda_v + i, lambda_c + 2 * i};
        if (!update_point(m, c, table, s, eps, old, damage[i], out)) {
            failed[i] = true;
            ++count;
            continue;
        }
        if (plane_stress)
            condense_zz(tangent + 36 * i);
    }
    return count;
}

} // namespace reduced
} // namespace cohesive_viscoelastic
