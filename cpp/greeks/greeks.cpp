// Step 9 Monte Carlo kernel for Greeks: one product per run, one path at a time.
//
// Same model and Euler scheme as the step 8 engine (cpp/lsv), with the leverage frozen:
//   X = log(S / F_t),  dX = -1/2 L(t,X)^2 V dt + L(t,X) sqrt(V) dW1,
//   dV = kappa (theta - V) dt + xi sqrt(V) dW2,  d<W1,W2> = rho dt.
// Full-truncation Euler when xi > 0; with xi = 0 the variance is deterministic (pure local
// volatility, as in step 8). Each antithetic pair of paths has its own random stream seeded by
// (seed, pair), so a bumped run sees the same draws (common random numbers).
//
// Over one step, X_{i+1} = X_i + a + b Z1 with Z1 standard normal, independent of the rest of
// the step. The smooth estimator uses this conditional Gaussian step:
// - continuous barriers: the path carries its survival weight, the product over steps of
//   (1 - p), p the Brownian-bridge crossing probability (1 once an end point is beyond),
//   instead of a uniform draw against p;
// - autocall observation dates before maturity (one-step survival): the call probability of
//   the step, 1 - Phi(c), is booked with the path's weight; the weight is multiplied by Phi(c)
//   and Z1 is drawn from the normal truncated to the not-called side, by inverse transform;
// - autocall maturity: the last step is integrated in closed form (call, capital barrier and
//   the loss below it).
// The raw estimator keeps uniform draws and indicators (as in step 8). Both are unbiased for
// the same discretized model; the smooth one is Lipschitz in the inputs, so pathwise and
// adjoint derivatives of it are valid.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace {

struct Heston {
    double v0, kappa, theta, xi, rho;
};

struct Grid {
    std::vector<double> times;     // step boundaries t_0 = 0 < ... < t_n
    std::vector<double> x_low;     // per step: first log-moneyness node
    std::vector<double> x_step;    // per step: node spacing
    int nodes = 0;                 // nodes per step
    std::vector<double> leverage;  // L at (step i, node j), row-major n x m
};

enum Kind { CALL = 0, DIP = 1, UOC = 2, DNT = 3, FS = 4, AC = 5 };

// All values in fractions of S_0, discounted; S_t / S_0 = fwd_ratio[t] exp(X_t).
struct Product {
    int kind = CALL;
    double strike = 1.0;          // CALL, DIP, UOC
    double low = 0.8, high = 1.2; // DIP barrier = low, UOC barrier = high, DNT both
    std::vector<int> steps;       // CALL/DIP/UOC/DNT: {maturity}; FS: {start, end}; AC: dates
    double call = 1.0, capital = 0.7;  // AC levels
};

struct Moments {
    double mean = 0.0, sum_sq = 0.0;
    long n = 0;
    void add(double x) {
        ++n;
        const double d = x - mean;
        mean += d / n;
        sum_sq += d * (x - mean);
    }
    double error() const { return n > 1 ? std::sqrt(sum_sq / (n - 1) / n) : 0.0; }
};

struct Result {
    std::vector<double> value, error;  // AC: {principal leg, coupon count}; else one value
};

// Forward-mode dual number with two tangent directions (spot x0 and leverage scale lambda),
// used for the pathwise estimator. Comparisons and branches use the value only.
struct D {
    double v = 0.0;
    double d[2] = {0.0, 0.0};
    D() = default;
    D(double x) : v(x) {}  // NOLINT: implicit constant
};
inline D operator+(D a, const D& b) { a.v += b.v; a.d[0] += b.d[0]; a.d[1] += b.d[1]; return a; }
inline D operator-(D a, const D& b) { a.v -= b.v; a.d[0] -= b.d[0]; a.d[1] -= b.d[1]; return a; }
inline D operator-(D a) { a.v = -a.v; a.d[0] = -a.d[0]; a.d[1] = -a.d[1]; return a; }
inline D operator*(const D& a, const D& b) {
    D r(a.v * b.v);
    for (int k = 0; k < 2; ++k) r.d[k] = a.d[k] * b.v + a.v * b.d[k];
    return r;
}
inline D operator/(const D& a, const D& b) {
    D r(a.v / b.v);
    for (int k = 0; k < 2; ++k) r.d[k] = (a.d[k] - r.v * b.d[k]) / b.v;
    return r;
}
inline D chain(double value, double slope, const D& a) {
    D r(value);
    r.d[0] = slope * a.d[0];
    r.d[1] = slope * a.d[1];
    return r;
}
inline D exp(const D& a) { const double e = std::exp(a.v); return chain(e, e, a); }
inline D log(const D& a) { return chain(std::log(a.v), 1 / a.v, a); }
inline D sqrt(const D& a) { const double s = std::sqrt(a.v); return chain(s, s > 0 ? 0.5 / s : 0.0, a); }
inline double exp(double a) { return std::exp(a); }
inline double log(double a) { return std::log(a); }
inline double sqrt(double a) { return std::sqrt(a); }
inline double val(double x) { return x; }
inline double val(const D& x) { return x.v; }

double norm_cdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }
double norm_pdf(double x) { return 0.3989422804014327 * std::exp(-0.5 * x * x); }

// Wichura's AS241 (PPND16), relative accuracy about 1e-16.
double norm_inv(double p) {
    const double q = p - 0.5;
    if (std::abs(q) <= 0.425) {
        const double r = 0.180625 - q * q;
        return q * (((((((2509.0809287301226727 * r + 33430.575583588128105) * r + 67265.770927008700853) * r
                       + 45921.953931549871457) * r + 13731.693765509461125) * r + 1971.5909503065514427) * r
                     + 133.14166789178437745) * r + 3.387132872796366608)
               / (((((((5226.495278852545925 * r + 28729.085735721942674) * r + 39307.89580009271061) * r
                      + 21213.794301586595867) * r + 5394.1960214247511077) * r + 687.1870074920579083) * r
                    + 42.313330701600911252) * r + 1.0);
    }
    double r = q < 0 ? p : 1 - p;
    r = std::sqrt(-std::log(r));
    double x;
    if (r <= 5) {
        r -= 1.6;
        x = (((((((7.7454501427834140764e-4 * r + 0.0227238449892691845833) * r + 0.24178072517745061177) * r
                + 1.27045825245236838258) * r + 3.64784832476320460504) * r + 5.7694972214606914055) * r
              + 4.6303378461565452959) * r + 1.42343711074968357734)
            / (((((((1.05075007164441684324e-9 * r + 5.475938084995344946e-4) * r + 0.0151986665636164571966) * r
                   + 0.14810397642748007459) * r + 0.68976733498510000455) * r + 1.6763848301838038494) * r
                 + 2.05319162663775882187) * r + 1.0);
    } else {
        r -= 5;
        x = (((((((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r + 0.0012426609473880784386) * r
                + 0.026532189526576123093) * r + 0.29656057182850489123) * r + 1.7848265399172913358) * r
              + 5.4637849111641143699) * r + 6.6579046435011037772)
            / (((((((2.04426310338993978564e-15 * r + 1.4215117583164458887e-7) * r + 1.8463183175100546818e-5) * r
                   + 7.868691311456132591e-4) * r + 0.0148753612908506148525) * r + 0.13692988092273580531) * r
                 + 0.59983220655588793769) * r + 1.0);
    }
    return q < 0 ? -x : x;
}

// Piecewise-linear interpolation with flat extrapolation; slope = dL/dx (0 outside).
template <class T>
T interp(double lo, double h, std::size_t m, const double* row, const T& x, double* slope = nullptr) {
    const T u = (x - lo) / h;
    const double uv = val(u), last = static_cast<double>(m - 1);
    if (uv <= 0 || uv >= last) {
        if (slope) *slope = 0.0;
        return T(uv <= 0 ? row[0] : row[m - 1]);
    }
    const auto j = static_cast<std::size_t>(uv);
    if (slope) *slope = (row[j + 1] - row[j]) / h;
    return row[j] + (row[j + 1] - row[j]) * (u - static_cast<double>(j));
}

inline D norm_cdf(const D& a) { return chain(norm_cdf(a.v), norm_pdf(a.v), a); }
inline D norm_inv(const D& a) { const double x = norm_inv(a.v); return chain(x, 1 / norm_pdf(x), a); }
template <class T> T floor_at(const T& a, double b) { return val(a) >= b ? a : T(b); }
template <class T> T positive(const T& a) { return val(a) > 0 ? a : T(0.0); }

void check(const Heston& h, const Grid& g, const Product& p, const std::vector<double>& ratio,
           const std::vector<double>& disc) {
    for (double x : {h.v0, h.kappa, h.theta})
        if (!(x > 0 && std::isfinite(x))) throw std::invalid_argument("Invalid Heston input");
    if (!(h.xi >= 0) || !(std::abs(h.rho) < 1)) throw std::invalid_argument("Invalid xi or rho");
    const std::size_t n = g.times.size() - 1, m = static_cast<std::size_t>(g.nodes);
    if (g.times.size() < 2 || g.nodes < 3 || g.leverage.size() != n * m || g.x_low.size() != n
        || g.x_step.size() != n || ratio.size() != n + 1 || disc.size() != n + 1)
        throw std::invalid_argument("Grid sizes do not match");
    if (p.steps.empty()) throw std::invalid_argument("Product has no observation step");
    for (std::size_t k = 0; k < p.steps.size(); ++k) {
        if (p.steps[k] < 1 || p.steps[k] > static_cast<int>(n)) throw std::invalid_argument("Step out of range");
        if (k && p.steps[k] <= p.steps[k - 1]) throw std::invalid_argument("Steps must increase");
    }
    if (p.kind == FS && p.steps.size() != 2) throw std::invalid_argument("Forward start needs two steps");
    if (p.kind == AC && !(p.capital < p.call)) throw std::invalid_argument("Capital barrier must be below the call");
    if (p.kind < CALL || p.kind > AC) throw std::invalid_argument("Unknown product");
}

enum Mode { RAW = 0, SMOOTH = 1, VIBRATO = 2 };

// Likelihood-ratio bookkeeping of a raw path: the lambda score summed over the transitions
// used, and what the first transition needs to be re-evaluated at a moved start point.
struct Scores {
    double lam = 0.0;
    double x1 = 0.0;
    int used[2] = {0, 0}, crossed[2] = {0, 0};  // first-step bridge draws: low, high barrier
};

class Path {
  public:
    Path(const Heston& h, const Grid& g, const Product& p, const std::vector<double>& ratio,
         const std::vector<double>& disc)
        : h_(h), g_(g), p_(p), ratio_(ratio), disc_(disc),
          m_(static_cast<std::size_t>(g.nodes)), sr_(std::sqrt(1 - h.rho * h.rho)) {}

    // One path for draws z1, z2 (n each) and uniforms u (3 n): out[0] (and out[1] for the
    // autocall coupon count). x0 is the log spot bump, lam scales the leverage. In RAW mode
    // with sc, the likelihood-ratio scores are recorded.
    template <class T>
    void run(const double* z1, const double* z2, const double* u, const T& x0, const T& lam,
             int mode, T* out, Scores* sc = nullptr) const {
        const int last = p_.steps.back();
        const bool smooth = mode != RAW;
        T x = x0, survive = 1.0, weight = 1.0, x_start = 0.0, principal = 0.0, coupons = 0.0;
        double v = h_.v0;
        bool hit = false;
        std::size_t next_ac = 0;
        out[0] = out[1] = T(0.0);
        for (int i = 0; i < last; ++i) {
            const auto si = static_cast<std::size_t>(i);
            const double dt = g_.times[si + 1] - g_.times[si];
            const T base = interp(g_.x_low[si], g_.x_step[si], m_, &g_.leverage[si * m_], x);
            const T l = lam * base;
            T a, b, s2;
            double v1, a_l, var;  // a_l = da/dl at fixed state; var = variance used in the step
            if (h_.xi > 0) {
                const double vp = std::max(v, 0.0), sq = std::sqrt(vp * dt);
                a = l * l * (-0.5 * vp * dt) + l * (sq * h_.rho * z2[si]);
                b = l * (sq * sr_);
                v1 = std::max(v + h_.kappa * (h_.theta - vp) * dt + h_.xi * sq * z2[si], 0.0);
                var = vp;
                a_l = -val(l) * vp * dt + sq * h_.rho * z2[si];
            } else {
                v1 = h_.theta + (v - h_.theta) * std::exp(-h_.kappa * dt);
                var = 0.5 * (v + v1);
                a = l * l * (-0.5 * var * dt);
                b = l * std::sqrt(var * dt);
                a_l = -val(l) * var * dt;
            }
            s2 = floor_at(l * l * (var * dt), 1e-300);  // truncated variance: no 0 / 0
            const int step = i + 1;
            const double r1 = ratio_[static_cast<std::size_t>(step)];
            const double d1 = disc_[static_cast<std::size_t>(step)];
            T z = T(z1[si]);
            // Gaussian part of the lambda score (dl/dlambda = base at a fixed state); a step
            // with zero variance (truncated V) has no density and adds nothing.
            if (sc && val(b) > 1e-14) {
                const double zz = z1[si], bv = val(b), lb = val(base);
                sc->lam += zz * a_l * lb / bv + (zz * zz - 1) * (bv / val(l)) * lb / bv;
            }
            if (p_.kind == AC && step == p_.steps[next_ac]) {
                const double obs = static_cast<double>(next_ac + 1);
                const bool final = next_ac + 1 == p_.steps.size();
                const T k_call = std::log(p_.call / r1) - x - a;  // called iff b Z >= k_call
                if (smooth && val(b) > 1e-14) {
                    if (final && mode == VIBRATO) {
                        vibrato(x + a, b, z1[si], r1, d1, obs, weight, principal, coupons, out);
                        return;
                    }
                    const T c = k_call / b, stay = norm_cdf(c);
                    if (final) {
                        const T c_cap = (std::log(p_.capital / r1) - x - a) / b;
                        const T below = r1 * exp(x + a + 0.5 * b * b) * norm_cdf(c_cap - b);
                        principal = principal + weight * d1 * ((1.0 - stay) + (stay - norm_cdf(c_cap)) + below);
                        coupons = coupons + weight * (d1 * obs) * (1.0 - stay);
                        out[0] = principal;
                        out[1] = coupons;
                        return;
                    }
                    principal = principal + weight * d1 * (1.0 - stay);
                    coupons = coupons + weight * (d1 * obs) * (1.0 - stay);
                    weight = weight * stay;
                    const double q = std::clamp(u[3 * si] * val(stay), 1e-300, 1.0 - 1e-16);
                    // z = Phi^-1(u * stay): its tangent follows from that of stay.
                    z = q > 1e-300 && q < 1.0 - 1e-16 ? norm_inv(T(u[3 * si]) * stay) : T(norm_inv(q));
                } else {
                    const T s = r1 * exp(x + a + b * z);
                    if (val(s) >= p_.call) {
                        out[0] = principal + weight * d1;
                        out[1] = coupons + weight * (d1 * obs);
                        if (sc && i == 0) sc->x1 = val(x + a + b * z);
                        return;
                    }
                    if (final) {
                        out[0] = principal + weight * d1 * (val(s) >= p_.capital ? T(1.0) : s);
                        out[1] = coupons;
                        if (sc && i == 0) sc->x1 = val(x + a + b * z);
                        return;
                    }
                }
                ++next_ac;
            }
            const T x1 = x + a + b * z;
            if (sc && i == 0) sc->x1 = val(x1);
            if (p_.kind == DIP || p_.kind == UOC || p_.kind == DNT) {
                const double r0 = ratio_[si];
                auto cross = [&](double level, bool below) {  // bridge crossing probability
                    const double b0 = std::log(level / r0), b1 = std::log(level / r1);
                    const T e0 = below ? x - b0 : b0 - x, e1 = below ? x1 - b1 : b1 - x1;
                    if (val(e0) <= 0 || val(e1) <= 0) return T(1.0);
                    return exp(-2.0 * e0 * e1 / s2);
                };
                // A raw draw against p: book its Bernoulli lambda score (p depends on lambda
                // through s2 only: d log p / d lambda = -2 log p / lambda).
                auto draw = [&](const T& pr, double uu, int side) {
                    const bool crossed = uu < val(pr);
                    if (sc) {
                        const double pv = val(pr);
                        if (pv < 1.0 && pv > 1e-300) {  // p = 0: never crosses, no score
                            const double dlp = -2 * std::log(pv) / val(lam);
                            sc->lam += crossed ? dlp : -pv * dlp / (1 - pv);
                        }
                        if (i == 0) { sc->used[side] = 1; sc->crossed[side] = crossed; }
                    }
                    return crossed;
                };
                if (p_.kind == DNT) {
                    const T plo = cross(p_.low, true), phi = cross(p_.high, false);
                    if (smooth) survive = survive * (1.0 - plo) * (1.0 - phi);
                    else if (!hit && (draw(plo, u[3 * si + 1], 0) || draw(phi, u[3 * si + 2], 1))) hit = true;
                } else {
                    const bool low = p_.kind == DIP;
                    const T pr = low ? cross(p_.low, true) : cross(p_.high, false);
                    if (smooth) survive = survive * (1.0 - pr);
                    else if (!hit && draw(pr, u[3 * si + 1], low ? 0 : 1)) hit = true;
                }
            }
            x = x1;
            v = v1;
            if (p_.kind == FS && step == p_.steps[0]) x_start = std::log(r1) + x;
            if (step != last) continue;
            const T s = r1 * exp(x);
            const T alive = smooth ? survive : T(hit ? 0.0 : 1.0);
            switch (p_.kind) {
                case CALL: out[0] = d1 * positive(s - p_.strike); break;
                case DIP: out[0] = d1 * positive(p_.strike - s) * (1.0 - alive); break;
                case UOC: out[0] = d1 * positive(s - p_.strike) * alive; break;
                case DNT: out[0] = d1 * alive; break;
                case FS: out[0] = d1 * positive(exp(std::log(r1) + x - x_start) - 1.0); break;
                default: break;
            }
        }
    }

    // Log density of the first raw transition at start x0 (value only), for the
    // likelihood-ratio delta and gamma by finite differences in x0 at a fixed end point.
    double first_log_density(double x0, double lam, const double* z2, const Scores& sc) const {
        const double dt = g_.times[1] - g_.times[0];
        const double l = lam * interp(g_.x_low[0], g_.x_step[0], m_, &g_.leverage[0], x0);
        double a, b, var;
        if (h_.xi > 0) {
            const double vp = std::max(h_.v0, 0.0), sq = std::sqrt(vp * dt);
            a = -0.5 * l * l * vp * dt + l * sq * h_.rho * z2[0];
            b = l * sq * sr_;
            var = vp;
        } else {
            const double v1 = h_.theta + (h_.v0 - h_.theta) * std::exp(-h_.kappa * dt);
            var = 0.5 * (h_.v0 + v1);
            a = -0.5 * l * l * var * dt;
            b = l * std::sqrt(var * dt);
        }
        const double r = sc.x1 - x0 - a, s2 = std::max(l * l * var * dt, 1e-300);
        double out = -0.5 * r * r / (b * b) - std::log(b);
        const double r0 = ratio_[0], r1 = ratio_[1];
        const double levels[2] = {p_.low, p_.high};
        for (int side = 0; side < 2; ++side) {
            if (!sc.used[side]) continue;
            const bool below = side == 0;
            const double b0 = std::log(levels[side] / r0), b1 = std::log(levels[side] / r1);
            const double e0 = below ? x0 - b0 : b0 - x0, e1 = below ? sc.x1 - b1 : b1 - sc.x1;
            if (e0 <= 0 || e1 <= 0) continue;
            const double pr = std::exp(-2 * e0 * e1 / s2);
            out += sc.crossed[side] ? std::log(pr) : std::log1p(-pr);
        }
        return out;
    }

  private:
    // Vibrato at the autocall maturity: pathwise up to the last step, likelihood ratio on it,
    // with the antithetic pair +-zt of the last step and f(mu) as control.
    template <class T>
    void vibrato(const T& mu, const T& b, double zt, double r1, double d1, double obs,
                 const T& weight, const T& principal, const T& coupons, T* out) const {
        auto leg = [&](double xx, bool coupon) {
            const double s = r1 * std::exp(xx);
            if (coupon) return s >= p_.call ? d1 * obs : 0.0;
            return d1 * (s >= p_.call || s >= p_.capital ? 1.0 : s);
        };
        for (int o = 0; o < 2; ++o) {
            const double up = leg(val(mu) + val(b) * zt, o == 1);
            const double down = leg(val(mu) - val(b) * zt, o == 1);
            const double mid = leg(val(mu), o == 1);
            T e = T(0.5 * (up + down));
            if constexpr (std::is_same_v<T, D>) {
                for (int k = 0; k < 2; ++k)
                    e.d[k] = 0.5 * (up - down) * zt * mu.d[k] / b.v
                             + (0.5 * (up + down) - mid) * (zt * zt - 1) * b.d[k] / b.v;
            }
            out[o] = (o == 0 ? principal : coupons) + weight * e;
        }
    }

    const Heston& h_;
    const Grid& g_;
    const Product& p_;
    const std::vector<double>& ratio_;
    const std::vector<double>& disc_;
    std::size_t m_;
    double sr_;
};

// Draws of pair `pair`: n normals for each driver and 3 n uniforms, from its own stream.
void draws(std::uint64_t seed, std::uint64_t pair, std::size_t n, std::vector<double>& z1,
           std::vector<double>& z2, std::vector<double>& u) {
    std::seed_seq seq{static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32),
                      static_cast<std::uint32_t>(pair), static_cast<std::uint32_t>(pair >> 32)};
    std::mt19937_64 rng(seq);
    std::normal_distribution<double> gauss;
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    for (std::size_t i = 0; i < n; ++i) {
        z1[i] = gauss(rng);
        z2[i] = gauss(rng);
    }
    for (std::size_t i = 0; i < 3 * n; ++i) u[i] = uniform(rng);
}

// Runs f(z1, z2, u, acc) on both paths of each antithetic pair, averaging the pair.
template <class F>
void pairs(long paths, std::uint64_t seed, std::size_t n, std::vector<Moments>& mo, F f) {
    if (paths < 2 || paths % 2) throw std::invalid_argument("Need an even number of paths");
    std::vector<double> z1(n), z2(n), u(3 * n), za(n), zb(n), ua(3 * n), acc(mo.size()), acc2(mo.size());
    for (long k = 0; k < paths / 2; ++k) {
        draws(seed, static_cast<std::uint64_t>(k), n, z1, z2, u);
        for (std::size_t i = 0; i < n; ++i) { za[i] = -z1[i]; zb[i] = -z2[i]; }
        for (std::size_t i = 0; i < 3 * n; ++i) ua[i] = 1 - u[i];
        f(z1.data(), z2.data(), u.data(), acc.data());
        f(za.data(), zb.data(), ua.data(), acc2.data());
        for (std::size_t o = 0; o < mo.size(); ++o) mo[o].add(0.5 * (acc[o] + acc2[o]));
    }
}

Result price(const Heston& h, const Grid& g, const std::vector<double>& fwd_ratio,
             const std::vector<double>& discount, const Product& p, long paths,
             std::uint64_t seed, bool smooth, double x0, double lam) {
    check(h, g, p, fwd_ratio, discount);
    const Path path(h, g, p, fwd_ratio, discount);
    std::vector<Moments> mo(p.kind == AC ? 2 : 1);
    pairs(paths, seed, static_cast<std::size_t>(p.steps.back()), mo,
          [&](const double* z1, const double* z2, const double* u, double* acc) {
              double out[2];
              path.run<double>(z1, z2, u, x0, lam, smooth ? SMOOTH : RAW, out);
              for (std::size_t o = 0; o < mo.size(); ++o) acc[o] = out[o];
          });
    Result r;
    for (const auto& m : mo) { r.value.push_back(m.mean); r.error.push_back(m.error()); }
    return r;
}

// Estimators at (x0, lam), per output o (autocall: principal, coupon count):
//   value, pathwise delta and vega (smooth estimator, dual numbers), likelihood-ratio
//   delta, d2V/dx0^2 and vega (raw estimator), and for the autocall the vibrato delta and
//   vega. Delta = dV/dx0, vega = dV/dlam; values in fractions of S_0.
// parts selects what runs (for timing): 1 pathwise, 2 likelihood ratio, 4 vibrato; the
// outputs of a part not run are 0.
struct Greeks {
    std::vector<std::string> names;
    std::vector<double> mean, error;
};

Greeks estimators(const Heston& h, const Grid& g, const std::vector<double>& fwd_ratio,
                  const std::vector<double>& discount, const Product& p, long paths,
                  std::uint64_t seed, double x0, double lam, double fd_step, int parts) {
    check(h, g, p, fwd_ratio, discount);
    const Path path(h, g, p, fwd_ratio, discount);
    const bool do_pw = parts & 1, do_lr = parts & 2, do_vib = (parts & 4) && p.kind == AC;
    const std::size_t outs = p.kind == AC ? 2 : 1;
    const bool ac = p.kind == AC;
    const std::vector<std::string> base = {"value", "delta_pw", "vega_pw", "value_raw",
                                           "delta_lr", "dxx_lr", "vega_lr"};
    std::vector<std::string> per = base;
    if (ac) { per.push_back("delta_vibrato"); per.push_back("vega_vibrato"); }
    const std::size_t k = per.size();
    std::vector<Moments> mo(k * outs);
    pairs(paths, seed, static_cast<std::size_t>(p.steps.back()), mo,
          [&](const double* z1, const double* z2, const double* u, double* acc) {
              D xd(x0), ld(lam);
              xd.d[0] = 1.0;
              ld.d[1] = 1.0;
              D out[2];
              if (do_pw) path.run<D>(z1, z2, u, xd, ld, SMOOTH, out);
              double raw[2] = {0.0, 0.0}, s = 0.0, s1 = 0.0;
              Scores sc;
              if (do_lr) {
                  path.run<double>(z1, z2, u, x0, lam, RAW, raw, &sc);
                  const double f0 = path.first_log_density(x0, lam, z2, sc);
                  const double fu = path.first_log_density(x0 + fd_step, lam, z2, sc);
                  const double fd = path.first_log_density(x0 - fd_step, lam, z2, sc);
                  s = (fu - fd) / (2 * fd_step);
                  s1 = (fu - 2 * f0 + fd) / (fd_step * fd_step);
              }
              D vib[2];
              if (do_vib) path.run<D>(z1, z2, u, xd, ld, VIBRATO, vib);
              for (std::size_t o = 0; o < outs; ++o) {
                  double* a = acc + o * k;
                  a[0] = out[o].v; a[1] = out[o].d[0]; a[2] = out[o].d[1];
                  a[3] = raw[o]; a[4] = raw[o] * s; a[5] = raw[o] * (s * s + s1); a[6] = raw[o] * sc.lam;
                  if (ac) { a[7] = vib[o].d[0]; a[8] = vib[o].d[1]; }
              }
          });
    Greeks r;
    for (std::size_t o = 0; o < outs; ++o)
        for (std::size_t j = 0; j < k; ++j) {
            r.names.push_back(ac ? per[j] + (o == 0 ? "_principal" : "_coupons") : per[j]);
            r.mean.push_back(mo[o * k + j].mean);
            r.error.push_back(mo[o * k + j].error());
        }
    return r;
}


// ------------------------------------------------------------------ adjoint (reverse mode)
//
// Hand-written adjoint of the smooth estimator. Each path is simulated forward with its step
// states on a tape, then swept backward: the adjoint of the output Y (for the autocall
// Y = w_principal * principal + w_coupons * coupons) is carried to the start point x0, the
// leverage scale lam, the Heston inputs (v0, kappa, theta, xi, rho) and every node of the
// leverage grid. One forward and one backward pass per path, whatever the number of inputs.
// The forward pass repeats Path::run in SMOOTH mode operation by operation.

struct Gradient {
    std::vector<std::string> names;  // value, x0, lam, v0, kappa, theta, xi, rho
    std::vector<double> mean, error;
    std::vector<double> leverage;    // dY/dL(i, j), row-major n x m like Grid::leverage
};

enum AcStep { AC_NONE = 0, AC_SMOOTH = 1, AC_FLAT = 2 };  // FLAT: zero variance, raw rule

struct Tape {
    double x, v, vp, sq, var, base, l, w, slope, a, b, z, vraw;
    double survive, weight;      // before the step
    double c, stay, u;           // autocall
    double e0[2], e1[2], p[2];   // barrier sides: 0 low, 1 high
    double factor;               // survival factor of the step
    std::size_t j;
    int where;                   // interpolation: -1 below the grid, 0 inside, 1 above
    int ac;                      // AcStep
    bool live[2];                // side with 0 < p < 1 (p = exp(g), differentiable)
    bool dead;                   // a side was already crossed at an end point: factor 0
    bool s2_floor, z_moves;
};

class Adjoint {
  public:
    Adjoint(const Heston& h, const Grid& g, const Product& p, const std::vector<double>& ratio,
            const std::vector<double>& disc, double wp, double wc,
            const std::vector<std::vector<double>>& proj)
        : h_(h), g_(g), p_(p), ratio_(ratio), disc_(disc), wp_(wp), wc_(wc), proj_(proj),
          m_(static_cast<std::size_t>(g.nodes)), sr_(std::sqrt(1 - h.rho * h.rho)),
          tape_(static_cast<std::size_t>(p.steps.back())) {}

    // One path: grad[0] = Y, grad[1..7] = dY/d(x0, lam, v0, kappa, theta, xi, rho),
    // grad[8 + q] = sum_ij dY/dL(i, j) P_q(i, j) for each projection P_q; lev += scale * dY/dL.
    void run(const double* z1, const double* z2, const double* u, double x0, double lam,
             double scale, double* grad, std::vector<double>& lev) {
        for (std::size_t q = 0; q < proj_.size(); ++q) grad[8 + q] = 0.0;
        const int last = p_.steps.back();
        double x = x0, v = h_.v0, survive = 1.0, weight = 1.0, y = 0.0;
        std::size_t next_ac = 0;
        int stop = last;
        int fs_step = -1;
        double bw_final = 0.0, bx_final = 0.0;  // autocall terminal adjoints
        // ---------------------------------------------------------------- forward
        for (int i = 0; i < last; ++i) {
            const auto si = static_cast<std::size_t>(i);
            Tape& t = tape_[si];
            const double dt = g_.times[si + 1] - g_.times[si];
            t.x = x; t.v = v; t.survive = survive; t.weight = weight;
            locate(si, x, t);
            t.l = lam * t.base;
            if (h_.xi > 0) {
                t.vp = std::max(v, 0.0); t.sq = std::sqrt(t.vp * dt); t.var = t.vp;
                t.a = t.l * t.l * (-0.5 * t.vp * dt) + t.l * (t.sq * h_.rho * z2[si]);
                t.b = t.l * (t.sq * sr_);
                t.vraw = v + h_.kappa * (h_.theta - t.vp) * dt + h_.xi * t.sq * z2[si];
                v = std::max(t.vraw, 0.0);
            } else {
                t.vraw = h_.theta + (v - h_.theta) * std::exp(-h_.kappa * dt);
                t.vp = v; t.sq = 0.0; t.var = 0.5 * (v + t.vraw);
                t.a = t.l * t.l * (-0.5 * t.var * dt);
                t.b = t.l * std::sqrt(t.var * dt);
                v = t.vraw;
            }
            const double s2_raw = t.l * t.l * (t.var * dt);
            t.s2_floor = !(s2_raw >= 1e-300);
            const double s2 = t.s2_floor ? 1e-300 : s2_raw;
            const int step = i + 1;
            const double r1 = ratio_[static_cast<std::size_t>(step)];
            const double d1 = disc_[static_cast<std::size_t>(step)];
            t.z = z1[si]; t.u = u[3 * si]; t.ac = AC_NONE; t.z_moves = false;
            t.live[0] = t.live[1] = false; t.dead = false; t.factor = 1.0;
            if (p_.kind == AC && step == p_.steps[next_ac]) {
                const double obs = static_cast<double>(next_ac + 1);
                const double k = d1 * (wp_ + wc_ * obs);  // value of a call at this date
                const bool final = next_ac + 1 == p_.steps.size();
                if (t.b > 1e-14) {
                    t.ac = AC_SMOOTH;
                    t.c = (std::log(p_.call / r1) - x - t.a) / t.b;
                    t.stay = norm_cdf(t.c);
                    if (final) {
                        const double cc = (std::log(p_.capital / r1) - x - t.a) / t.b;
                        const double e = r1 * std::exp(x + t.a + 0.5 * t.b * t.b);
                        const double below = e * norm_cdf(cc - t.b);
                        const double f = d1 * (wp_ * (1 - norm_cdf(cc) + below) + wc_ * obs * (1 - t.stay));
                        y += weight * f;
                        bw_final = f;
                        stop = step;
                        break;
                    }
                    y += weight * (1 - t.stay) * k;
                    weight *= t.stay;
                    const double q = std::clamp(t.u * t.stay, 1e-300, 1.0 - 1e-16);
                    t.z_moves = q > 1e-300 && q < 1.0 - 1e-16;
                    t.z = norm_inv(q);
                } else {
                    t.ac = AC_FLAT;
                    const double s = r1 * std::exp(x + t.a + t.b * t.z);
                    if (s >= p_.call) { y += weight * k; bw_final = k; stop = step; break; }
                    if (final) {
                        const double leg = s >= p_.capital ? 1.0 : s;
                        y += weight * d1 * wp_ * leg;
                        bw_final = d1 * wp_ * leg;
                        bx_final = s >= p_.capital ? 0.0 : weight * d1 * wp_ * s;
                        stop = step;
                        break;
                    }
                }
                ++next_ac;
            }
            const double x1 = x + t.a + t.b * t.z;
            if (p_.kind == DIP || p_.kind == UOC || p_.kind == DNT) {
                const double r0 = ratio_[si];
                for (int side = 0; side < 2; ++side) {
                    const bool on = p_.kind == DNT || (side == 0 ? p_.kind == DIP : p_.kind == UOC);
                    if (!on) continue;
                    const bool below = side == 0;
                    const double level = below ? p_.low : p_.high;
                    const double b0 = std::log(level / r0), b1 = std::log(level / r1);
                    t.e0[side] = below ? x - b0 : b0 - x;
                    t.e1[side] = below ? x1 - b1 : b1 - x1;
                    if (t.e0[side] <= 0 || t.e1[side] <= 0) { t.dead = true; t.p[side] = 1.0; continue; }
                    t.p[side] = std::exp(-2.0 * t.e0[side] * t.e1[side] / s2);
                    t.live[side] = true;
                    t.factor *= 1.0 - t.p[side];
                }
                if (t.dead) t.factor = 0.0;
            }
            survive *= t.factor;
            x = x1;
            if (p_.kind == FS && step == p_.steps[0]) fs_step = i;
        }
        // ---------------------------------------------------------------- payoff adjoint
        double bx = 0.0, bs = 0.0, bw = bw_final, bx_start = 0.0;
        if (p_.kind != AC) {
            const double rn = ratio_[static_cast<std::size_t>(last)];
            const double dn = disc_[static_cast<std::size_t>(last)];
            const double s = rn * std::exp(x);
            switch (p_.kind) {
                case CALL:
                    y = dn * std::max(s - p_.strike, 0.0);
                    bx = s - p_.strike > 0 ? dn * s : 0.0;
                    break;
                case DIP:
                    y = dn * std::max(p_.strike - s, 0.0) * (1.0 - survive);
                    bx = p_.strike - s > 0 ? -dn * s * (1.0 - survive) : 0.0;
                    bs = -dn * std::max(p_.strike - s, 0.0);
                    break;
                case UOC:
                    y = dn * std::max(s - p_.strike, 0.0) * survive;
                    bx = s - p_.strike > 0 ? dn * s * survive : 0.0;
                    bs = dn * std::max(s - p_.strike, 0.0);
                    break;
                case DNT: y = dn * survive; bs = dn; break;
                case FS: {
                    const double xs = tape_[static_cast<std::size_t>(fs_step + 1)].x;
                    const double q = std::exp(std::log(rn) + x - (std::log(ratio_[static_cast<std::size_t>(fs_step + 1)]) + xs));
                    y = dn * std::max(q - 1.0, 0.0);
                    bx = q - 1.0 > 0 ? dn * q : 0.0;
                    bx_start = -bx;
                    break;
                }
                default: break;
            }
        }
        // ---------------------------------------------------------------- backward sweep
        double bv = 0.0, g_lam = 0, g_k = 0, g_th = 0, g_xi = 0, g_rho = 0;
        std::size_t ac_index = 0;
        if (p_.kind == AC) {
            while (ac_index < p_.steps.size() && p_.steps[ac_index] < stop) ++ac_index;
        }
        for (int i = stop - 1; i >= 0; --i) {
            const auto si = static_cast<std::size_t>(i);
            const Tape& t = tape_[si];
            const double dt = g_.times[si + 1] - g_.times[si];
            const int step = i + 1;
            const double r1 = ratio_[static_cast<std::size_t>(step)];
            const double d1 = disc_[static_cast<std::size_t>(step)];
            if (i == fs_step) bx += bx_start;  // x_start = log r + x after this step
            double bxi = 0.0, ba = 0.0, bb = 0.0, bs2 = 0.0;  // adjoints of x_i, a, b, s2
            if (step == stop && p_.kind == AC) {
                // Terminal autocall step: Y += weight * F(x, a, b), adjoint of weight = F.
                const double obs = static_cast<double>(ac_index + 1);
                if (t.ac == AC_SMOOTH) {
                    const double cc = (std::log(p_.capital / r1) - t.x - t.a) / t.b;
                    const double e = r1 * std::exp(t.x + t.a + 0.5 * t.b * t.b);
                    const double below = e * norm_cdf(cc - t.b);
                    const double bc = t.weight * (-d1 * wc_ * obs * norm_pdf(t.c));
                    const double bcc = t.weight * d1 * wp_ * (-norm_pdf(cc) + e * norm_pdf(cc - t.b));
                    const double bbelow = t.weight * d1 * wp_;
                    bxi += -(bc + bcc) / t.b + bbelow * below;
                    ba += -(bc + bcc) / t.b + bbelow * below;
                    bb += -(bc * t.c + bcc * cc) / t.b + bbelow * (below * t.b - e * norm_pdf(cc - t.b));
                } else {  // flat step: s = r1 exp(x + a + b z), leg s below the capital
                    bxi += bx_final; ba += bx_final; bb += bx_final * t.z;
                }
            } else {
                // Barrier survival: S_{i+1} = S_i * F, F = prod (1 - p), p = exp(g).
                if (p_.kind == DIP || p_.kind == UOC || p_.kind == DNT) {
                    const double bf = bs * t.survive;
                    bs *= t.factor;
                    if (!t.dead) {
                        for (int side = 0; side < 2; ++side) {
                            if (!t.live[side]) continue;
                            const double other = t.live[1 - side] ? 1.0 - t.p[1 - side] : 1.0;
                            const double bg = -bf * other * t.p[side];
                            const double s2 = t.s2_floor ? 1e-300 : t.l * t.l * (t.var * dt);
                            const double sign = side == 0 ? 1.0 : -1.0;  // e = +-(x - level)
                            bxi += sign * bg * (-2.0 * t.e1[side] / s2);
                            bx += sign * bg * (-2.0 * t.e0[side] / s2);  // bx is d/dx_{i+1}
                            bs2 += bg * (2.0 * t.e0[side] * t.e1[side] / (s2 * s2));
                        }
                    }
                }
                // x_{i+1} = x + a + b z
                bxi += bx; ba += bx; bb += bx * t.z;
                if (t.ac != AC_NONE) {
                    --ac_index;
                    if (t.ac == AC_SMOOTH) {
                        // Y += weight (1 - stay) k; weight' = weight stay; z = Phi^-1(u stay);
                        // stay = Phi(c), c = (K - x - a) / b.
                        const double k = d1 * (wp_ + wc_ * static_cast<double>(ac_index + 1));
                        double bstay = bw * t.weight - t.weight * k;
                        if (t.z_moves) bstay += bx * t.b * t.u / norm_pdf(t.z);
                        bw = bw * t.stay + (1.0 - t.stay) * k;
                        const double bc = bstay * norm_pdf(t.c);
                        bxi -= bc / t.b; ba -= bc / t.b; bb -= bc * t.c / t.b;
                    }
                }
            }
            if (t.s2_floor) bs2 = 0.0;
            // a, b, s2 -> l and the variance inputs.
            double bl = 0.0;
            if (h_.xi > 0) {
                const double dsq = t.sq > 0 ? dt / (2.0 * t.sq) : 0.0;  // d sq / d vp
                bl = ba * (-t.l * t.vp * dt + t.sq * h_.rho * z2[si]) + bb * t.sq * sr_
                     + bs2 * 2.0 * t.l * t.vp * dt;
                g_rho += ba * t.l * t.sq * z2[si] - bb * t.l * t.sq * h_.rho / sr_;
                const double braw = t.vraw > 0 ? bv : 0.0;  // v_{i+1} = max(vraw, 0)
                g_k += braw * (h_.theta - t.vp) * dt;
                g_th += braw * h_.kappa * dt;
                g_xi += braw * t.sq * z2[si];
                const double bvp = ba * (-0.5 * t.l * t.l * dt + t.l * h_.rho * z2[si] * dsq)
                                   + bb * t.l * sr_ * dsq + bs2 * t.l * t.l * dt
                                   + braw * (-h_.kappa * dt + h_.xi * z2[si] * dsq);
                bv = braw + (t.v > 0 ? bvp : 0.0);
            } else {
                const double sv = std::sqrt(t.var * dt);
                bl = ba * (-t.l * t.var * dt) + bb * sv + bs2 * 2.0 * t.l * t.var * dt;
                const double bvar = ba * (-0.5 * t.l * t.l * dt)
                                    + bb * t.l * (sv > 0 ? dt / (2.0 * sv) : 0.0) + bs2 * t.l * t.l * dt;
                const double decay = std::exp(-h_.kappa * dt);
                const double bv1 = bv + 0.5 * bvar;  // v_{i+1} feeds the next step and var
                g_th += bv1 * (1.0 - decay);
                g_k += bv1 * (-(t.v - h_.theta) * dt * decay);
                bv = 0.5 * bvar + bv1 * decay;
            }
            // l = lam * base(x), base = linear interpolation of leverage row i.
            g_lam += bl * t.base;
            const double bbase = bl * lam;
            auto node = [&](std::size_t j, double b) {  // dY/dL(i, j) += b
                lev[si * m_ + j] += scale * b;
                for (std::size_t q = 0; q < proj_.size(); ++q) grad[8 + q] += b * proj_[q][si * m_ + j];
            };
            if (t.where < 0) node(0, bbase);
            else if (t.where > 0) node(m_ - 1, bbase);
            else {
                node(t.j, bbase * (1.0 - t.w));
                node(t.j + 1, bbase * t.w);
                bxi += bbase * t.slope;
            }
            bx = bxi;
        }
        grad[0] = y; grad[1] = bx; grad[2] = g_lam; grad[3] = bv;
        grad[4] = g_k; grad[5] = g_th; grad[6] = g_xi; grad[7] = g_rho;
    }

  private:
    void locate(std::size_t si, double x, Tape& t) const {
        const double lo = g_.x_low[si], h = g_.x_step[si];
        const double* row = &g_.leverage[si * m_];
        const double uv = (x - lo) / h, last = static_cast<double>(m_ - 1);
        t.slope = 0.0; t.w = 0.0; t.j = 0;
        if (uv <= 0) { t.where = -1; t.base = row[0]; return; }
        if (uv >= last) { t.where = 1; t.base = row[m_ - 1]; return; }
        t.where = 0;
        t.j = static_cast<std::size_t>(uv);
        t.w = uv - static_cast<double>(t.j);
        t.base = row[t.j] + (row[t.j + 1] - row[t.j]) * t.w;
        t.slope = (row[t.j + 1] - row[t.j]) / h;
    }

    const Heston& h_;
    const Grid& g_;
    const Product& p_;
    const std::vector<double>& ratio_;
    const std::vector<double>& disc_;
    double wp_, wc_;
    const std::vector<std::vector<double>>& proj_;
    std::size_t m_;
    double sr_;
    std::vector<Tape> tape_;
};

// Adjoint gradient of the smooth estimator (autocall: of w_principal * principal +
// w_coupons * coupons), averaged over antithetic pairs on the same draws as price().
// Each projection P (n x m, like the leverage) adds the output "p<q>" = sum dY/dL * P, with
// its standard error from the per-path values (used for the chain to the SSVI parameters).
Gradient adjoint(const Heston& h, const Grid& g, const std::vector<double>& fwd_ratio,
                 const std::vector<double>& discount, const Product& p, long paths,
                 std::uint64_t seed, double x0, double lam, double w_principal, double w_coupons,
                 const std::vector<std::vector<double>>& projections) {
    check(h, g, p, fwd_ratio, discount);
    for (const auto& pq : projections)
        if (pq.size() != g.leverage.size()) throw std::invalid_argument("Projection size does not match the grid");
    Adjoint adj(h, g, p, fwd_ratio, discount, w_principal, w_coupons, projections);
    std::vector<double> lev(g.leverage.size(), 0.0);
    std::vector<Moments> mo(8 + projections.size());
    const double scale = 0.5 / static_cast<double>(paths / 2);  // pair mean, then path mean
    pairs(paths, seed, static_cast<std::size_t>(p.steps.back()), mo,
          [&](const double* z1, const double* z2, const double* u, double* acc) {
              adj.run(z1, z2, u, x0, lam, scale, acc, lev);
          });
    Gradient r;
    r.names = {"value", "x0", "lam", "v0", "kappa", "theta", "xi", "rho"};
    for (std::size_t q = 0; q < projections.size(); ++q) r.names.push_back("p" + std::to_string(q));
    for (const auto& mm : mo) { r.mean.push_back(mm.mean); r.error.push_back(mm.error()); }
    r.leverage = std::move(lev);
    return r;
}

}  // namespace


PYBIND11_MODULE(_greeks, m) {
    m.doc() = "Step 9 Monte Carlo kernel: one product per run, smooth or raw estimator, adjoint";
    py::class_<Heston>(m, "Heston")
        .def(py::init<double, double, double, double, double>(), py::arg("v0"),
             py::arg("kappa"), py::arg("theta"), py::arg("xi"), py::arg("rho"));
    py::class_<Grid>(m, "Grid")
        .def(py::init<>())
        .def_readwrite("times", &Grid::times)
        .def_readwrite("x_low", &Grid::x_low)
        .def_readwrite("x_step", &Grid::x_step)
        .def_readwrite("nodes", &Grid::nodes)
        .def_readwrite("leverage", &Grid::leverage);
    py::class_<Product>(m, "Product")
        .def(py::init<>())
        .def_readwrite("kind", &Product::kind)
        .def_readwrite("strike", &Product::strike)
        .def_readwrite("low", &Product::low)
        .def_readwrite("high", &Product::high)
        .def_readwrite("steps", &Product::steps)
        .def_readwrite("call", &Product::call)
        .def_readwrite("capital", &Product::capital);
    py::class_<Result>(m, "Result")
        .def_readonly("value", &Result::value)
        .def_readonly("error", &Result::error);
    m.attr("CALL") = static_cast<int>(CALL);
    m.attr("DIP") = static_cast<int>(DIP);
    m.attr("UOC") = static_cast<int>(UOC);
    m.attr("DNT") = static_cast<int>(DNT);
    m.attr("FS") = static_cast<int>(FS);
    m.attr("AC") = static_cast<int>(AC);
    m.def("price", &price, py::arg("heston"), py::arg("grid"), py::arg("fwd_ratio"),
          py::arg("discount"), py::arg("product"), py::arg("paths"), py::arg("seed"),
          py::arg("smooth") = true, py::arg("x0") = 0.0, py::arg("lam") = 1.0);
    py::class_<Greeks>(m, "Greeks")
        .def_readonly("names", &Greeks::names)
        .def_readonly("mean", &Greeks::mean)
        .def_readonly("error", &Greeks::error);
    m.def("estimators", &estimators, py::arg("heston"), py::arg("grid"), py::arg("fwd_ratio"),
          py::arg("discount"), py::arg("product"), py::arg("paths"), py::arg("seed"),
          py::arg("x0") = 0.0, py::arg("lam") = 1.0, py::arg("fd_step") = 1e-5,
          py::arg("parts") = 7);
    m.def("norm_inv", static_cast<double (*)(double)>(&norm_inv));
    py::class_<Gradient>(m, "Gradient")
        .def_readonly("names", &Gradient::names)
        .def_readonly("mean", &Gradient::mean)
        .def_readonly("error", &Gradient::error)
        .def_readonly("leverage", &Gradient::leverage);
    m.def("adjoint", &adjoint, py::arg("heston"), py::arg("grid"), py::arg("fwd_ratio"),
          py::arg("discount"), py::arg("product"), py::arg("paths"), py::arg("seed"),
          py::arg("x0") = 0.0, py::arg("lam") = 1.0, py::arg("w_principal") = 1.0,
          py::arg("w_coupons") = 0.0,
          py::arg("projections") = std::vector<std::vector<double>>{});
}
