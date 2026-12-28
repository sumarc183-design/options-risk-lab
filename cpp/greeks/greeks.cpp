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

double norm_cdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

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

double interp(double lo, double h, std::size_t m, const double* row, double x) {
    double u = (x - lo) / h;
    if (u <= 0) return row[0];
    const auto last = static_cast<double>(m - 1);
    if (u >= last) return row[m - 1];
    const auto j = static_cast<std::size_t>(u);
    u -= static_cast<double>(j);
    return row[j] * (1 - u) + row[j + 1] * u;
}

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

class Path {
  public:
    Path(const Heston& h, const Grid& g, const Product& p, const std::vector<double>& ratio,
         const std::vector<double>& disc, bool smooth, double x0)
        : h_(h), g_(g), p_(p), ratio_(ratio), disc_(disc), smooth_(smooth), x0_(x0),
          m_(static_cast<std::size_t>(g.nodes)), sr_(std::sqrt(1 - h.rho * h.rho)) {}

    // Value of one path for draws z1, z2 (n each) and uniforms u (3 n). out: 1 or 2 values.
    void run(const double* z1, const double* z2, const double* u, double* out) const {
        const int last = p_.steps.back();
        double x = x0_, v = h_.v0, survive = 1.0, weight = 1.0, x_start = 0.0;
        double principal = 0.0, coupons = 0.0;
        bool hit = false;
        std::size_t next_ac = 0;
        out[0] = out[1] = 0.0;
        for (int i = 0; i < last; ++i) {
            const auto si = static_cast<std::size_t>(i);
            const double dt = g_.times[si + 1] - g_.times[si];
            const double l = interp(g_.x_low[si], g_.x_step[si], m_, &g_.leverage[si * m_], x);
            double a, b, v1, s2;
            if (h_.xi > 0) {
                const double vp = std::max(v, 0.0), sq = std::sqrt(vp * dt);
                a = -0.5 * l * l * vp * dt + l * sq * h_.rho * z2[si];
                b = l * sq * sr_;
                v1 = std::max(v + h_.kappa * (h_.theta - vp) * dt + h_.xi * sq * z2[si], 0.0);
                s2 = l * l * vp * dt;
            } else {
                v1 = h_.theta + (v - h_.theta) * std::exp(-h_.kappa * dt);
                const double vbar = 0.5 * (v + v1);
                a = -0.5 * l * l * vbar * dt;
                b = l * std::sqrt(vbar * dt);
                s2 = l * l * vbar * dt;
            }
            const int step = i + 1;
            const double r1 = ratio_[static_cast<std::size_t>(step)];
            const double d1 = disc_[static_cast<std::size_t>(step)];
            double z = z1[si];
            if (p_.kind == AC && step == p_.steps[next_ac]) {
                const double obs = static_cast<double>(next_ac + 1);
                const bool final = next_ac + 1 == p_.steps.size();
                const double k_call = std::log(p_.call / r1) - x - a;  // called iff b Z >= k_call
                if (smooth_ && b > 1e-14) {
                    const double c = k_call / b, stay = norm_cdf(c);
                    if (final) {
                        const double c_cap = (std::log(p_.capital / r1) - x - a) / b;
                        const double below = r1 * std::exp(x + a + 0.5 * b * b) * norm_cdf(c_cap - b);
                        principal += weight * d1 * ((1 - stay) + (stay - norm_cdf(c_cap)) + below);
                        coupons += weight * d1 * obs * (1 - stay);
                        out[0] = principal;
                        out[1] = coupons;
                        return;
                    }
                    principal += weight * d1 * (1 - stay);
                    coupons += weight * d1 * obs * (1 - stay);
                    weight *= stay;
                    z = norm_inv(std::clamp(u[3 * si] * stay, 1e-300, 1.0 - 1e-16));
                } else {
                    const double s = r1 * std::exp(x + a + b * z);
                    if (s >= p_.call) {
                        out[0] = principal + weight * d1;
                        out[1] = coupons + weight * d1 * obs;
                        return;
                    }
                    if (final) {
                        out[0] = principal + weight * d1 * (s >= p_.capital ? 1.0 : s);
                        out[1] = coupons;
                        return;
                    }
                }
                ++next_ac;
            }
            const double x1 = x + a + b * z;
            if (p_.kind == DIP || p_.kind == UOC || p_.kind == DNT) {
                const double r0 = ratio_[si];
                auto cross = [&](double level, bool below) {  // bridge crossing probability
                    const double b0 = std::log(level / r0), b1 = std::log(level / r1);
                    const double e0 = below ? x - b0 : b0 - x, e1 = below ? x1 - b1 : b1 - x1;
                    if (e0 <= 0 || e1 <= 0) return 1.0;
                    return std::exp(-2 * e0 * e1 / std::max(s2, 1e-300));
                };
                if (p_.kind == DNT) {
                    const double plo = cross(p_.low, true), phi = cross(p_.high, false);
                    if (smooth_) survive *= (1 - plo) * (1 - phi);
                    else if (!hit && (u[3 * si + 1] < plo || u[3 * si + 2] < phi)) hit = true;
                } else {
                    const double pr = p_.kind == DIP ? cross(p_.low, true) : cross(p_.high, false);
                    if (smooth_) survive *= 1 - pr;
                    else if (!hit && u[3 * si + 1] < pr) hit = true;
                }
            }
            x = x1;
            v = v1;
            if (p_.kind == FS && step == p_.steps[0]) x_start = std::log(r1) + x;
            if (step != last) continue;
            const double s = r1 * std::exp(x);
            const double alive = smooth_ ? survive : (hit ? 0.0 : 1.0);
            switch (p_.kind) {
                case CALL: out[0] = d1 * std::max(s - p_.strike, 0.0); break;
                case DIP: out[0] = d1 * std::max(p_.strike - s, 0.0) * (1 - alive); break;
                case UOC: out[0] = d1 * std::max(s - p_.strike, 0.0) * alive; break;
                case DNT: out[0] = d1 * alive; break;
                case FS: out[0] = d1 * std::max(std::exp(std::log(r1) + x - x_start) - 1.0, 0.0); break;
                default: break;
            }
        }
    }

  private:
    const Heston& h_;
    const Grid& g_;
    const Product& p_;
    const std::vector<double>& ratio_;
    const std::vector<double>& disc_;
    bool smooth_;
    double x0_;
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

Result price(const Heston& h, const Grid& g, const std::vector<double>& fwd_ratio,
             const std::vector<double>& discount, const Product& p, long paths,
             std::uint64_t seed, bool smooth, double x0) {
    check(h, g, p, fwd_ratio, discount);
    if (paths < 2 || paths % 2) throw std::invalid_argument("Need an even number of paths");
    const auto n = static_cast<std::size_t>(p.steps.back());
    const Path path(h, g, p, fwd_ratio, discount, smooth, x0);
    const std::size_t outs = p.kind == AC ? 2 : 1;
    std::vector<Moments> mo(outs);
    std::vector<double> z1(n), z2(n), u(3 * n), za(n), zb(n), ua(3 * n);
    double a[2], b[2];
    for (long k = 0; k < paths / 2; ++k) {
        draws(seed, static_cast<std::uint64_t>(k), n, z1, z2, u);
        for (std::size_t i = 0; i < n; ++i) { za[i] = -z1[i]; zb[i] = -z2[i]; }
        for (std::size_t i = 0; i < 3 * n; ++i) ua[i] = 1 - u[i];
        path.run(z1.data(), z2.data(), u.data(), a);
        path.run(za.data(), zb.data(), ua.data(), b);
        for (std::size_t o = 0; o < outs; ++o) mo[o].add(0.5 * (a[o] + b[o]));
    }
    Result r;
    for (const auto& m : mo) {
        r.value.push_back(m.mean);
        r.error.push_back(m.error());
    }
    return r;
}

}  // namespace

PYBIND11_MODULE(_greeks, m) {
    m.doc() = "Step 9 Monte Carlo kernel: one product per run, smooth or raw estimator";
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
          py::arg("smooth") = true, py::arg("x0") = 0.0);
    m.def("norm_inv", &norm_inv);
}
