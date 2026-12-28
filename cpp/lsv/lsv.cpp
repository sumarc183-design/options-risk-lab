// Step 8 Monte Carlo engine: local-stochastic volatility with a particle-calibrated leverage.
//
// State X = log(S / F_t) (F deterministic) and a CIR variance V:
//   dX = -1/2 L(t,X)^2 V dt + L(t,X) sqrt(V) dW1,   dV = kappa (theta - V) dt + xi sqrt(V) dW2,
//   d<W1,W2> = rho dt.
// Two schemes: full-truncation Euler (scheme 1), or Andersen's QE for V with X in the
// integrated-variance form of the same step (scheme 0); the leverage is frozen over the step. With xi = 0 the variance is deterministic and the model
// is pure local volatility, L = sigma_loc / sqrt(V).
//
// Calibration (Guyon & Henry-Labordere particle method): at each step,
//   L(t, x) = sigma_loc(t, x) / sqrt(E[V_t | X_t = x]),
// the conditional expectation being a Nadaraya-Watson kernel regression on the particles,
// evaluated on a fixed x grid and interpolated linearly. Pricing then reuses the calibrated
// leverage grid with fresh, antithetic paths. Continuous barriers use the Brownian-bridge
// crossing probability with the step's local variance.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace {

struct Heston {
    double v0, kappa, theta, xi, rho;
};

struct Grid {
    std::vector<double> times;  // step boundaries t_0 = 0 < ... < t_n
    std::vector<double> x_low;  // per step: first log-moneyness node
    std::vector<double> x_step; // per step: node spacing (uniform within the step)
    int nodes = 0;              // nodes per step
    std::vector<double> local;  // sigma_loc at (step mid-time i, x_j), row-major n x m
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

// Products, all on S_t / S_0 = fwd_ratio[t] * exp(X_t). Step indices refer to Grid::times.
struct Products {
    std::vector<int> vanilla_steps;            // observation step of each vanilla row
    std::vector<std::vector<double>> moneyness;  // strikes K / F_T per row
    int dip_step = -1;  double dip_strike = 1, dip_barrier = 0.8;     // down-and-in put
    int uoc_step = -1;  double uoc_strike = 1, uoc_barrier = 1.2;     // up-and-out call
    int dnt_step = -1;  double dnt_low = 0.85, dnt_high = 1.15;       // double no-touch
    int fs_start = -1, fs_end = -1;                                   // forward-start call
    std::vector<int> ac_steps; double ac_call = 1.0, ac_capital = 0.7;  // autocallable
};

struct Result {
    std::vector<std::vector<double>> vanilla, vanilla_error;  // undiscounted, in units of F_T
    std::vector<double> martingale;  // E[exp X] at each vanilla row (should be 1)
    double dip = 0, dip_error = 0, uoc = 0, uoc_error = 0, dnt = 0, dnt_error = 0;
    double fs = 0, fs_error = 0;
    double ac_principal = 0, ac_principal_error = 0, ac_coupons = 0, ac_coupons_error = 0;
    std::vector<double> leverage;  // calibrated L, n x m (empty when pricing)
};

double interp(double lo, double h, std::size_t m, const double* row, double x) {
    double u = (x - lo) / h;
    if (u <= 0) return row[0];
    const auto last = static_cast<double>(m - 1);
    if (u >= last) return row[m - 1];
    const auto j = static_cast<std::size_t>(u);
    u -= static_cast<double>(j);
    return row[j] * (1 - u) + row[j + 1] * u;
}

class Variance {
  public:
    Variance(const Heston& h, double dt) : h_(h) {
        decay_ = std::exp(-h.kappa * dt);
        lost_ = -std::expm1(-h.kappa * dt);
    }
    // One QE step from v with normal z and uniform u.
    double step(double v, double z, double u) const {
        if (h_.xi == 0) return h_.theta + (v - h_.theta) * decay_;
        const double m = decay_ * v + h_.theta * lost_;
        const double s2 = v * h_.xi * h_.xi * decay_ * lost_ / h_.kappa
                          + h_.theta * h_.xi * h_.xi * lost_ * lost_ / (2 * h_.kappa);
        const double psi = s2 / (m * m);
        if (psi <= 1.5) {
            const double b2 = 2 / psi - 1 + std::sqrt(2 / psi) * std::sqrt(2 / psi - 1);
            const double a = m / (1 + b2);
            const double y = std::sqrt(b2) + z;
            return a * y * y;
        }
        const double p = (psi - 1) / (psi + 1);
        const double beta = (1 - p) / m;
        return u <= p ? 0.0 : std::log((1 - p) / (1 - u)) / beta;
    }

  private:
    Heston h_;
    double decay_, lost_;
};

void check(const Heston& h, const Grid& g) {
    for (double x : {h.v0, h.kappa, h.theta})
        if (!(x > 0 && std::isfinite(x))) throw std::invalid_argument("Invalid Heston input");
    if (!(h.xi >= 0) || !(std::abs(h.rho) < 1)) throw std::invalid_argument("Invalid xi or rho");
    const std::size_t n = g.times.size() - 1, m = static_cast<std::size_t>(g.nodes);
    if (g.times.size() < 2 || g.nodes < 3 || g.local.size() != n * m || g.x_low.size() != n
        || g.x_step.size() != n) throw std::invalid_argument("Grid sizes do not match");
    for (double dx : g.x_step) if (!(dx > 0)) throw std::invalid_argument("Spacing must be positive");
    for (std::size_t i = 0; i < n; ++i)
        if (!(g.times[i + 1] > g.times[i])) throw std::invalid_argument("Times must increase");
}

constexpr double kVarianceFloor = 0.01;  // so L <= 10 sigma_loc / sqrt(mean V)

// Simulate `paths` particles. With calibrate = true, the leverage is estimated step by step
// from the particles themselves and returned; otherwise `leverage` (n x m) is used.
Result run(const Heston& h, const Grid& g, const std::vector<double>& fwd_ratio,
           const std::vector<double>& discount, const Products& p, int paths, std::uint64_t seed,
           bool calibrate, const std::vector<double>& leverage, double bandwidth, int scheme,
           double x_start0) {
    check(h, g);
    const std::size_t n = g.times.size() - 1, m = static_cast<std::size_t>(g.nodes);
    if (fwd_ratio.size() != n + 1 || discount.size() != n + 1)
        throw std::invalid_argument("Curves must have one value per time node");
    if (!calibrate && leverage.size() != n * m) throw std::invalid_argument("Leverage size");
    if (paths < 2 || paths % 2) throw std::invalid_argument("Need an even number of paths");

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> gauss;
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const auto np = static_cast<std::size_t>(paths);
    std::vector<double> x(np, x_start0), v(np, h.v0);  // x0 = log of a spot bump
    std::vector<double> lev_now(np), x_start(np, 0.0);
    std::vector<char> dip_hit(np, 0), uoc_hit(np, 0), dnt_hit(np, 0), alive(np, 1);
    std::vector<double> ac_paid(np, 0.0), ac_count(np, 0.0);
    Result r;
    if (calibrate) r.leverage.assign(n * m, 0.0);
    r.vanilla.resize(p.vanilla_steps.size());
    r.vanilla_error.resize(p.vanilla_steps.size());
    r.martingale.resize(p.vanilla_steps.size());
    std::vector<double> num(m), den(m), lev_row(m);
    std::vector<double> z1(np), z2(np), uu(np);

    for (std::size_t i = 0; i < n; ++i) {
        const double t0 = g.times[i], dt = g.times[i + 1] - t0;
        const double* local = &g.local[i * m];
        const double lo_x = g.x_low[i], dx = g.x_step[i];
        // Leverage for this step.
        if (calibrate) {
            if (i == 0 || h.xi == 0) {
                // All particles share V here (V_0, or a deterministic variance): E[V | X] = V.
                for (std::size_t j = 0; j < m; ++j) lev_row[j] = local[j] / std::sqrt(v[0]);
            } else {
                std::fill(num.begin(), num.end(), 0.0);
                std::fill(den.begin(), den.end(), 0.0);
                // Silverman-type bandwidth scaled by the cross-sectional spread of X.
                double mean = 0, sq = 0;
                for (double xi : x) { mean += xi; sq += xi * xi; }
                mean /= static_cast<double>(np);
                const double sd = std::sqrt(std::max(sq / static_cast<double>(np) - mean * mean, 1e-12));
                const double bw = bandwidth * sd * std::pow(static_cast<double>(np), -0.2);
                const double reach = 4 * bw;
                for (std::size_t k = 0; k < np; ++k) {
                    const double xk = x[k];
                    const auto lo = static_cast<long>(std::ceil((xk - reach - lo_x) / dx));
                    const auto hi = static_cast<long>(std::floor((xk + reach - lo_x) / dx));
                    for (long j = std::max(lo, 0L); j <= std::min(hi, static_cast<long>(m) - 1); ++j) {
                        const double d = (lo_x + static_cast<double>(j) * dx - xk) / bw;
                        const double w = std::exp(-0.5 * d * d);
                        num[static_cast<std::size_t>(j)] += w * v[k];
                        den[static_cast<std::size_t>(j)] += w;
                    }
                }
                // Nodes with too little kernel mass take the nearest valid estimate.
                double total = 0;
                for (double d : den) total += d;
                const double floor = 1e-6 * total;
                std::vector<double> ev(m, -1.0);
                for (std::size_t j = 0; j < m; ++j)
                    if (den[j] > floor) ev[j] = num[j] / den[j];
                double carry = -1.0;
                for (std::size_t j = 0; j < m; ++j) {
                    if (ev[j] >= 0) carry = ev[j]; else if (carry >= 0) ev[j] = carry;
                }
                carry = -1.0;
                for (std::size_t j = m; j-- > 0;) {
                    if (ev[j] >= 0) carry = ev[j]; else ev[j] = carry;
                }
                if (carry < 0) throw std::runtime_error("Kernel regression found no particles");
                // Floor E[V | X] at a fraction of the mean of V: where truncated variances sit
                // at zero (far wings, Feller violated) the raw ratio explodes (L ~ 1e4 seen).
                double vbar = 0;
                for (double vk : v) vbar += vk;
                const double v_floor = kVarianceFloor * vbar / static_cast<double>(np);
                for (std::size_t j = 0; j < m; ++j)
                    lev_row[j] = local[j] / std::sqrt(std::max(ev[j], std::max(v_floor, 1e-10)));
            }
            std::copy(lev_row.begin(), lev_row.end(), r.leverage.begin() + static_cast<long>(i * m));
        } else {
            std::copy(leverage.begin() + static_cast<long>(i * m),
                      leverage.begin() + static_cast<long>((i + 1) * m), lev_row.begin());
        }
        // Draws: antithetic pairs.
        for (std::size_t k = 0; k < np; k += 2) {
            const double a = gauss(rng), b = gauss(rng), u = uniform(rng);
            z1[k] = a; z1[k + 1] = -a; z2[k] = b; z2[k + 1] = -b; uu[k] = u; uu[k + 1] = 1 - u;
        }
        const Variance var(h, dt);
        const double sr = std::sqrt(1 - h.rho * h.rho);
        const double lb_dip = std::log(p.dip_barrier / fwd_ratio[i]),
                     lb_dip1 = std::log(p.dip_barrier / fwd_ratio[i + 1]);
        const double lb_uoc = std::log(p.uoc_barrier / fwd_ratio[i]),
                     lb_uoc1 = std::log(p.uoc_barrier / fwd_ratio[i + 1]);
        const double lb_lo = std::log(p.dnt_low / fwd_ratio[i]), lb_lo1 = std::log(p.dnt_low / fwd_ratio[i + 1]);
        const double lb_hi = std::log(p.dnt_high / fwd_ratio[i]), lb_hi1 = std::log(p.dnt_high / fwd_ratio[i + 1]);
        const bool watch_dip = static_cast<int>(i) < p.dip_step;
        const bool watch_uoc = static_cast<int>(i) < p.uoc_step;
        const bool watch_dnt = static_cast<int>(i) < p.dnt_step;
        for (std::size_t k = 0; k < np; ++k) {
            const double l = interp(lo_x, dx, m, lev_row.data(), x[k]);
            double v1, vbar, dxk;
            if (scheme == 1 && h.xi > 0) {  // full-truncation Euler, variance at the step start
                const double vp = std::max(v[k], 0.0), sq = std::sqrt(vp * dt);
                v1 = v[k] + h.kappa * (h.theta - vp) * dt + h.xi * sq * z2[k];
                vbar = vp;
                dxk = -0.5 * l * l * vp * dt + l * sq * (h.rho * z2[k] + sr * z1[k]);
                v1 = std::max(v1, 0.0);
            } else if (v1 = var.step(v[k], z2[k], uu[k]), vbar = 0.5 * (v[k] + v1); h.xi == 0) {
                dxk = -0.5 * l * l * vbar * dt + l * std::sqrt(vbar * dt) * z1[k];
            } else {
                const double shock = (v1 - v[k] - h.kappa * (h.theta - vbar) * dt) / h.xi;
                dxk = -0.5 * l * l * vbar * dt + l * h.rho * shock
                      + l * sr * std::sqrt(std::max(vbar, 0.0) * dt) * z1[k];
            }
            const double x0 = x[k], x1 = x0 + dxk;
            const double s2 = std::max(l * l * vbar * dt, 1e-300);
            // Brownian-bridge crossing: barrier b0 at the start, b1 at the end of the step.
            auto crossed = [&](double b0, double b1, bool below) {
                const double d0 = below ? x0 - b0 : b0 - x0, d1 = below ? x1 - b1 : b1 - x1;
                if (d0 <= 0 || d1 <= 0) return true;
                const double pr = std::exp(-2 * d0 * d1 / s2);
                const double u = uniform(rng);
                return u < pr;
            };
            if (watch_dip && !dip_hit[k] && crossed(lb_dip, lb_dip1, true)) dip_hit[k] = 1;
            if (watch_uoc && !uoc_hit[k] && crossed(lb_uoc, lb_uoc1, false)) uoc_hit[k] = 1;
            if (watch_dnt && !dnt_hit[k]
                && (crossed(lb_lo, lb_lo1, true) || crossed(lb_hi, lb_hi1, false))) dnt_hit[k] = 1;
            x[k] = x1;
            v[k] = v1;
        }
        const int step = static_cast<int>(i) + 1;
        // Observations at the end of this step.
        for (std::size_t row = 0; row < p.vanilla_steps.size(); ++row) {
            if (p.vanilla_steps[row] != step) continue;
            const auto& ks = p.moneyness[row];
            std::vector<Moments> mom(ks.size());
            Moments mart;
            for (std::size_t k = 0; k < np; k += 2) {
                const double e0 = std::exp(x[k]), e1 = std::exp(x[k + 1]);
                mart.add(0.5 * (e0 + e1));
                for (std::size_t j = 0; j < ks.size(); ++j)
                    mom[j].add(0.5 * (std::max(e0 - ks[j], 0.0) + std::max(e1 - ks[j], 0.0)));
            }
            for (const auto& mo : mom) {
                r.vanilla[row].push_back(mo.mean);
                r.vanilla_error[row].push_back(mo.error());
            }
            r.martingale[row] = mart.mean;
        }
        const double ratio = fwd_ratio[static_cast<std::size_t>(step)];
        const double disc = discount[static_cast<std::size_t>(step)];
        auto pair_mean = [&](auto f, double& value, double& error) {
            Moments mo;
            for (std::size_t k = 0; k < np; k += 2) mo.add(0.5 * (f(k) + f(k + 1)));
            value = mo.mean;
            error = mo.error();
        };
        if (step == p.dip_step)
            pair_mean([&](std::size_t k) { return dip_hit[k] ? disc * std::max(p.dip_strike - ratio * std::exp(x[k]), 0.0) : 0.0; }, r.dip, r.dip_error);
        if (step == p.uoc_step)
            pair_mean([&](std::size_t k) { return uoc_hit[k] ? 0.0 : disc * std::max(ratio * std::exp(x[k]) - p.uoc_strike, 0.0); }, r.uoc, r.uoc_error);
        if (step == p.dnt_step)
            pair_mean([&](std::size_t k) { return dnt_hit[k] ? 0.0 : disc; }, r.dnt, r.dnt_error);
        if (step == p.fs_start)
            for (std::size_t k = 0; k < np; ++k) x_start[k] = std::log(ratio) + x[k];
        if (step == p.fs_end)
            pair_mean([&](std::size_t k) { return disc * std::max(std::exp(std::log(ratio) + x[k] - x_start[k]) - 1.0, 0.0); }, r.fs, r.fs_error);
        const auto ac = std::find(p.ac_steps.begin(), p.ac_steps.end(), step);
        if (ac != p.ac_steps.end()) {
            const bool final = ac + 1 == p.ac_steps.end();
            const double obs = static_cast<double>(ac - p.ac_steps.begin()) + 1;
            for (std::size_t k = 0; k < np; ++k) {
                if (!alive[k]) continue;
                const double s = ratio * std::exp(x[k]);
                if (s >= p.ac_call) {  // called: principal plus accrued coupons
                    ac_paid[k] = disc; ac_count[k] = disc * obs; alive[k] = 0;
                } else if (final) {
                    ac_paid[k] = disc * (s >= p.ac_capital ? 1.0 : s);
                    alive[k] = 0;
                }
            }
            if (final) {
                pair_mean([&](std::size_t k) { return ac_paid[k]; }, r.ac_principal, r.ac_principal_error);
                pair_mean([&](std::size_t k) { return ac_count[k]; }, r.ac_coupons, r.ac_coupons_error);
            }
        }
    }
    return r;
}

}  // namespace

PYBIND11_MODULE(_lsv, m) {
    m.doc() = "Local-stochastic volatility Monte Carlo with particle calibration";
    py::class_<Heston>(m, "Heston")
        .def(py::init<double, double, double, double, double>(),
             py::arg("v0"), py::arg("kappa"), py::arg("theta"), py::arg("xi"), py::arg("rho"));
    py::class_<Grid>(m, "Grid")
        .def(py::init<>())
        .def_readwrite("times", &Grid::times)
        .def_readwrite("x_low", &Grid::x_low)
        .def_readwrite("x_step", &Grid::x_step)
        .def_readwrite("nodes", &Grid::nodes)
        .def_readwrite("local", &Grid::local);
    py::class_<Products>(m, "Products")
        .def(py::init<>())
        .def_readwrite("vanilla_steps", &Products::vanilla_steps)
        .def_readwrite("moneyness", &Products::moneyness)
        .def_readwrite("dip_step", &Products::dip_step)
        .def_readwrite("dip_strike", &Products::dip_strike)
        .def_readwrite("dip_barrier", &Products::dip_barrier)
        .def_readwrite("uoc_step", &Products::uoc_step)
        .def_readwrite("uoc_strike", &Products::uoc_strike)
        .def_readwrite("uoc_barrier", &Products::uoc_barrier)
        .def_readwrite("dnt_step", &Products::dnt_step)
        .def_readwrite("dnt_low", &Products::dnt_low)
        .def_readwrite("dnt_high", &Products::dnt_high)
        .def_readwrite("fs_start", &Products::fs_start)
        .def_readwrite("fs_end", &Products::fs_end)
        .def_readwrite("ac_steps", &Products::ac_steps)
        .def_readwrite("ac_call", &Products::ac_call)
        .def_readwrite("ac_capital", &Products::ac_capital);
    py::class_<Result>(m, "Result")
        .def_readonly("vanilla", &Result::vanilla)
        .def_readonly("vanilla_error", &Result::vanilla_error)
        .def_readonly("martingale", &Result::martingale)
        .def_readonly("dip", &Result::dip).def_readonly("dip_error", &Result::dip_error)
        .def_readonly("uoc", &Result::uoc).def_readonly("uoc_error", &Result::uoc_error)
        .def_readonly("dnt", &Result::dnt).def_readonly("dnt_error", &Result::dnt_error)
        .def_readonly("fs", &Result::fs).def_readonly("fs_error", &Result::fs_error)
        .def_readonly("ac_principal", &Result::ac_principal)
        .def_readonly("ac_principal_error", &Result::ac_principal_error)
        .def_readonly("ac_coupons", &Result::ac_coupons)
        .def_readonly("ac_coupons_error", &Result::ac_coupons_error)
        .def_readonly("leverage", &Result::leverage);
    m.def("run", &run, py::arg("heston"), py::arg("grid"), py::arg("fwd_ratio"),
          py::arg("discount"), py::arg("products"), py::arg("paths"), py::arg("seed"),
          py::arg("calibrate"), py::arg("leverage"), py::arg("bandwidth") = 1.5,
          py::arg("scheme") = 0, py::arg("x0") = 0.0,
          py::call_guard<py::gil_scoped_release>());
}
