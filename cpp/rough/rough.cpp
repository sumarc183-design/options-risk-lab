// Step 10: rough Bergomi simulator (Bayer, Friz and Gatheral, 2016).
//
//   v_t = xi_0(t) exp(eta Y_t - eta^2 Var(Y_t) / 2),   Y_t = sqrt(2H) int_0^t (t - s)^(H - 1/2) dW_s,
//   d log S_t = -v_t dt / 2 + sqrt(v_t) (rho dW_t + sqrt(1 - rho^2) dW'_t),
//
// with S the spot divided by its forward. Y is simulated by the hybrid scheme of Bennedsen,
// Lunde and Pakkanen (2017) with kappa = 1 on a uniform grid of step dt: the integral over the
// last cell is drawn exactly, jointly with the Brownian increment of that cell, and the earlier
// cells use the power kernel at the optimal points b_k. The convolution is computed directly
// (O(n^2) per path), faster than an FFT for the n <= a few hundred steps used here. The
// compensator uses the variance of the discrete Y, so E[v_i] = xi_0(t_i) exactly.
//
// Vanillas: conditional Monte Carlo (Romano and Touzi): given the path of W, log S_T is Gaussian
// with mean rho A - rho^2 Q / 2 and variance (1 - rho^2) Q, A = int sqrt(v) dW, Q = int v dt,
// so each path contributes a Black price. Antithetic pairs; each pair has its own random stream.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace {

struct Moments {
    double n = 0, mean = 0, m2 = 0;
    void add(double x) {
        n += 1;
        double d = x - mean;
        mean += d / n;
        m2 += d * (x - mean);
    }
    double error() const { return n > 1 ? std::sqrt(m2 / (n - 1) / n) : 0.0; }
};

double ncdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

// Forward Black call on a unit-forward-normalized spot f, log-strike k, total variance w.
double black(double f, double k, double w) {
    double strike = std::exp(k);
    if (w <= 1e-300) return std::max(f - strike, 0.0);
    double s = std::sqrt(w), d1 = (std::log(f) - k) / s + 0.5 * s;
    return f * ncdf(d1) - strike * ncdf(d1 - s);
}

class Scheme {
public:
    Scheme(double H, double eta, double rho, double dt, const std::vector<double>& xi)
        : H_(H), eta_(eta), rho_(rho), dt_(dt), xi_(xi), n_(xi.size() - 1) {
        if (!(H > 0 && H <= 0.5)) throw std::invalid_argument("H must be in (0, 1/2]");
        if (!(rho >= -1 && rho <= 1)) throw std::invalid_argument("rho must be in [-1, 1]");
        if (!(dt > 0) || n_ < 1) throw std::invalid_argument("Need dt > 0 and two grid points");
        for (double x : xi)
            if (!(x > 0)) throw std::invalid_argument("xi must be positive");
        const double a = H - 0.5;
        // Last cell: (dW, I) with I = int_{cell} (t_i - s)^a dW_s, jointly Gaussian.
        const double var_i = std::pow(dt, 2 * a + 1) / (2 * a + 1);
        const double cov = std::pow(dt, a + 1) / (a + 1);
        c1_ = cov / std::sqrt(dt);
        c2_ = std::sqrt(std::max(var_i - c1_ * c1_, 0.0));
        gamma_.assign(n_ + 1, 0.0);
        for (std::size_t k = 2; k <= n_; ++k) {
            const double kk = static_cast<double>(k);
            if (a == 0) {
                gamma_[k] = 1.0;
            } else {
                const double b = std::pow((std::pow(kk, a + 1) - std::pow(kk - 1, a + 1)) / (a + 1),
                                          1 / a);
                gamma_[k] = std::pow(b * dt, a);
            }
        }
        var_.assign(n_ + 1, 0.0);
        double acc = var_i;
        for (std::size_t i = 1; i <= n_; ++i) {
            if (i >= 2) acc += gamma_[i] * gamma_[i] * dt;
            var_[i] = 2 * H * acc;
        }
    }

    std::size_t steps() const { return n_; }

    // z: 3 n normals (W increment, cell integral, independent spot driver). Fills Y, V, X on
    // the n + 1 grid points and the running A = int sqrt(v) dW, Q = int v dt.
    void run(const double* z, double* y, double* v, double* x, double* A, double* Q) const {
        const double s = std::sqrt(2 * H_), sdt = std::sqrt(dt_), rb = std::sqrt(1 - rho_ * rho_);
        dw_.resize(n_ + 1);
        y[0] = 0;
        v[0] = xi_[0];
        x[0] = 0;
        A[0] = Q[0] = 0;
        for (std::size_t i = 1; i <= n_; ++i) {
            const double z1 = z[3 * (i - 1)], z2 = z[3 * (i - 1) + 1], z3 = z[3 * (i - 1) + 2];
            dw_[i] = sdt * z1;
            // sum_{k=2}^{i} gamma_k dW_(i-k+1), with four accumulators for instruction-level
            // parallelism (the order of the sum is fixed, so results are reproducible).
            double acc[4] = {0, 0, 0, 0};
            const double* g = gamma_.data();
            const double* w = dw_.data();
            std::size_t k = 2;
            for (; k + 3 <= i; k += 4) {
                acc[0] += g[k] * w[i - k + 1];
                acc[1] += g[k + 1] * w[i - k];
                acc[2] += g[k + 2] * w[i - k - 1];
                acc[3] += g[k + 3] * w[i - k - 2];
            }
            for (; k <= i; ++k) acc[0] += g[k] * w[i - k + 1];
            const double conv = c1_ * z1 + c2_ * z2 + ((acc[0] + acc[1]) + (acc[2] + acc[3]));
            const double vol = std::sqrt(v[i - 1]);
            x[i] = x[i - 1] - 0.5 * v[i - 1] * dt_ + vol * (rho_ * dw_[i] + rb * sdt * z3);
            A[i] = A[i - 1] + vol * dw_[i];
            Q[i] = Q[i - 1] + v[i - 1] * dt_;
            y[i] = s * conv;
            v[i] = xi_[i] * std::exp(eta_ * y[i] - 0.5 * eta_ * eta_ * var_[i]);
        }
    }

    double rho() const { return rho_; }

private:
    double H_, eta_, rho_, dt_;
    std::vector<double> xi_;
    std::size_t n_;
    double c1_ = 0, c2_ = 0;
    std::vector<double> gamma_, var_;
    mutable std::vector<double> dw_;
};

// Random stream of one antithetic pair: xoshiro256++ seeded through splitmix64 from (seed,
// pair), so every pair has its own stream at almost no set-up cost, and Gaussian draws by the
// Marsaglia polar method.
class Stream {
public:
    Stream(std::uint64_t seed, std::uint64_t pair) {
        std::uint64_t x = seed ^ (0x9E3779B97F4A7C15ULL * (pair + 1));
        for (auto& e : s_) e = splitmix(x);
    }
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
    double gauss() {
        if (has_) {
            has_ = false;
            return spare_;
        }
        double u, v, q;
        do {
            u = 2 * uniform() - 1;
            v = 2 * uniform() - 1;
            q = u * u + v * v;
        } while (q >= 1 || q == 0);
        const double f = std::sqrt(-2 * std::log(q) / q);
        spare_ = v * f;
        has_ = true;
        return u * f;
    }

private:
    static std::uint64_t splitmix(std::uint64_t& x) {
        std::uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    static std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    std::uint64_t next() {
        const std::uint64_t r = rotl(s_[0] + s_[3], 23) + s_[0];
        const std::uint64_t t = s_[1] << 17;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = rotl(s_[3], 45);
        return r;
    }
    std::uint64_t s_[4];
    double spare_ = 0;
    bool has_ = false;
};

void draws(std::uint64_t seed, std::uint64_t pair, std::vector<double>& z) {
    Stream rng(seed, pair);
    for (double& e : z) e = rng.gauss();
}

struct Paths {
    std::vector<double> y, v, x, a, q;
    explicit Paths(std::size_t n) : y(n + 1), v(n + 1), x(n + 1), a(n + 1), q(n + 1) {}
};

// Calls f(paths, pair_index) on both paths of each antithetic pair, after the model has run.
template <class F>
void pairs(const Scheme& s, long paths, std::uint64_t seed, F f) {
    if (paths < 2 || paths % 2) throw std::invalid_argument("Need an even number of paths");
    const std::size_t n = s.steps();
    std::vector<double> z(3 * n), za(3 * n);
    Paths p(n), q(n);
    for (long k = 0; k < paths / 2; ++k) {
        draws(seed, static_cast<std::uint64_t>(k), z);
        for (std::size_t i = 0; i < z.size(); ++i) za[i] = -z[i];
        s.run(z.data(), p.y.data(), p.v.data(), p.x.data(), p.a.data(), p.q.data());
        s.run(za.data(), q.y.data(), q.v.data(), q.x.data(), q.a.data(), q.q.data());
        f(p, q, k);
    }
}

struct Result {
    std::vector<double> price, error;
};

// Calls normalized by the forward, E[(S_T / F_T - e^k)^+], for every maturity step and its
// log-strikes. conditional: Romano-Touzi estimator; otherwise the raw payoff of the Euler spot.
Result vanillas(double H, double eta, double rho, double dt, const std::vector<double>& xi,
                const std::vector<int>& steps, const std::vector<std::vector<double>>& strikes,
                long paths, std::uint64_t seed, bool conditional) {
    const Scheme s(H, eta, rho, dt, xi);
    if (steps.size() != strikes.size()) throw std::invalid_argument("One strike list per step");
    for (int t : steps)
        if (t < 1 || static_cast<std::size_t>(t) > s.steps())
            throw std::invalid_argument("Maturity step outside the grid");
    std::size_t m = 0;
    for (const auto& ks : strikes) m += ks.size();
    std::vector<Moments> mo(m);
    std::vector<double> pa(m), pb(m);
    auto payoffs = [&](const Paths& p, std::vector<double>& out) {
        std::size_t o = 0;
        for (std::size_t j = 0; j < steps.size(); ++j) {
            const auto t = static_cast<std::size_t>(steps[j]);
            if (conditional) {
                const double f = std::exp(rho * p.a[t] - 0.5 * rho * rho * p.q[t]);
                const double w = (1 - rho * rho) * p.q[t];
                for (double k : strikes[j]) out[o++] = black(f, k, w);
            } else {
                const double st = std::exp(p.x[t]);
                for (double k : strikes[j]) out[o++] = std::max(st - std::exp(k), 0.0);
            }
        }
    };
    pairs(s, paths, seed, [&](const Paths& p, const Paths& q, long) {
        payoffs(p, pa);
        payoffs(q, pb);
        for (std::size_t o = 0; o < m; ++o) mo[o].add(0.5 * (pa[o] + pb[o]));
    });
    Result r;
    for (const auto& e : mo) {
        r.price.push_back(e.mean);
        r.error.push_back(e.error());
    }
    return r;
}

// Every path of a small run, for tests: arrays (paths x (n + 1)) of Y, V and log S / F, and the
// running Q = int v dt. Paths 2k and 2k + 1 are an antithetic pair.
py::tuple simulate(double H, double eta, double rho, double dt, const std::vector<double>& xi,
                   long paths, std::uint64_t seed) {
    const Scheme s(H, eta, rho, dt, xi);
    const auto n = static_cast<py::ssize_t>(s.steps() + 1);
    py::array_t<double> Y({static_cast<py::ssize_t>(paths), n}), V({static_cast<py::ssize_t>(paths), n}),
        X({static_cast<py::ssize_t>(paths), n}), Q({static_cast<py::ssize_t>(paths), n});
    auto y = Y.mutable_unchecked<2>(), v = V.mutable_unchecked<2>(), x = X.mutable_unchecked<2>(),
         q = Q.mutable_unchecked<2>();
    auto copy = [&](const Paths& p, py::ssize_t row) {
        for (py::ssize_t i = 0; i < n; ++i) {
            const auto u = static_cast<std::size_t>(i);
            y(row, i) = p.y[u];
            v(row, i) = p.v[u];
            x(row, i) = p.x[u];
            q(row, i) = p.q[u];
        }
    };
    pairs(s, paths, seed, [&](const Paths& p, const Paths& r, long k) {
        copy(p, 2 * k);
        copy(r, 2 * k + 1);
    });
    return py::make_tuple(Y, V, X, Q);
}

}  // namespace

PYBIND11_MODULE(_rough, m) {
    m.doc() = "Step 10: rough Bergomi by the hybrid scheme, vanillas by conditional Monte Carlo";
    py::class_<Result>(m, "Result")
        .def_readonly("price", &Result::price)
        .def_readonly("error", &Result::error);
    m.def("vanillas", &vanillas, py::arg("H"), py::arg("eta"), py::arg("rho"), py::arg("dt"),
          py::arg("xi"), py::arg("steps"), py::arg("strikes"), py::arg("paths"),
          py::arg("seed"), py::arg("conditional") = true);
    m.def("simulate", &simulate, py::arg("H"), py::arg("eta"), py::arg("rho"), py::arg("dt"),
          py::arg("xi"), py::arg("paths"), py::arg("seed"));
}
