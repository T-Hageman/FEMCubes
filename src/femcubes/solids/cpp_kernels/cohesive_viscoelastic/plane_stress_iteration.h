#pragma once
// plane_stress_iteration.h
// Safeguarded scalar iteration for the out-of-plane strain of a plane-stress point update.

#include <algorithm>
#include <cmath>
#include <limits>

namespace cohesive_viscoelastic {

/// One evaluation of sigma_zz at a trial out-of-plane strain.
struct PlaneStressStep {
    bool   ok;          ///< false: the point update failed, the iteration stops
    bool   converged;   ///< sigma_zz is within the caller's tolerance, the iteration stops
    double residual;    ///< sigma_zz
    double slope;       ///< dsigma_zz / de_zz
};

/// Solves sigma_zz(z) = 0 from the start z: Newton steps with the slope inside the bracket of
/// known signs, bisection when a step leaves it or, once the bracket holds a sign change, when a
/// step is longer than half the step before the last (as rtsafe, Press et al.), the bracket grown
/// geometrically (scale 2^it) until it holds a sign change. ``evaluate(z)`` returns a
/// PlaneStressStep. Returns true when converged within max_iter evaluations, with z the point of
/// the last evaluation; otherwise z is the next iterate, or the point of a failed evaluation.
template <class Evaluate>
bool solve_sigma_zz(double& z, double scale, int max_iter, Evaluate&& evaluate) {
    const double inf = std::numeric_limits<double>::infinity();
    double lo = -inf, hi = inf;
    double last = inf, before = inf;   // lengths of the last two steps
    for (int it = 0; it < max_iter; ++it) {
        const PlaneStressStep step = evaluate(z);
        if (!step.ok)
            return false;
        if (step.converged)
            return true;
        const double r = step.residual;
        if (r < 0.0)
            lo = std::max(lo, z);
        else if (r > 0.0)
            hi = std::min(hi, z);
        const bool bracketed = std::isfinite(lo) && std::isfinite(hi);
        const double newton = step.slope > 0.0 ? z - r / step.slope : std::numeric_limits<double>::quiet_NaN();
        // sigma_zz is monotone but has kinks where the active set of the update changes. Across a kink,
        // Newton from either side can land near the other side, a two-cycle that stays inside the
        // bracket and shrinks it by a factor close to one; requiring the steps to halve rules it out.
        double next;
        if (std::isfinite(newton) && lo < newton && newton < hi && (!bracketed || std::abs(newton - z) <= 0.5 * before))
            next = newton;
        else if (bracketed)
            next = 0.5 * (lo + hi);
        else if (r > 0.0)
            next = z - scale * std::ldexp(1.0, it);
        else
            next = z + scale * std::ldexp(1.0, it);
        before = last;
        last = std::abs(next - z);
        z = next;
    }
    return false;
}

} // namespace cohesive_viscoelastic
