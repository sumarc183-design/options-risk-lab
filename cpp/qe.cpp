#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <random>
#include <stdexcept>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace {
struct Moments {
    double mean = 0.0, sum_sq = 0.0;
    void update(double x, int n) {
        const double delta = x - mean;
        mean += delta / n;
        sum_sq += delta * (x - mean);
    }
    double error(int n) const {
        return std::sqrt(sum_sq / (n - 1) / n);
    }
};

struct Result {
    std::vector<double> prices, errors;
    double mean_ratio, ratio_error, mean_variance, variance_error, zero_share;
};

double cdf(double x) {
    return 0.5 * std::erfc(-x / std::numbers::sqrt2);
}

double conditional_otm(double f, double strike, double width, double sign) {
    if (width == 0) return std::max(sign * (f - strike), 0.0);
    const double d = std::log(f / strike) / width + 0.5 * width;
    const double value = sign * (f * cdf(sign*d) - strike * cdf(sign*(d-width)));
    return std::max(0.0, value);
}

Result simulate(double v0, double kappa, double theta, double xi, double rho,
                double forward, const std::vector<double>& strikes, double t, double discount,
                bool put, int paths, int steps, std::uint64_t seed) {
    for (double x : {v0, kappa, theta, forward, t, discount}) {
        if (!(x > 0 && std::isfinite(x))) throw std::invalid_argument("Invalid positive input");
    }
    if (!std::isfinite(xi) || xi < 0 || !(std::abs(rho) < 1) || paths < 2 || steps < 1
        || strikes.empty()) throw std::invalid_argument("Invalid QE simulation settings");
    for (double k : strikes) {
        if (!(k > 0 && std::isfinite(k))) throw std::invalid_argument("Invalid strike");
    }
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> gaussian;
    const double dt = t / steps;
    const double decay = std::exp(-kappa * dt);
    const double lost = -std::expm1(-kappa * dt);
    const double noise = xi*xi * lost / kappa;
    const double weight = 0.5 * dt * (1-rho*rho);
    const double A = xi == 0 ? 0 : (rho/xi)*(1+0.5*kappa*dt) - 0.25*dt*rho*rho;
    const double exact_var = theta*t + (v0-theta)*(-std::expm1(-kappa*t))/kappa;
    std::vector<Moments> payoffs(strikes.size());
    Moments ratio, variance;
    std::uint64_t zeros = 0;
    for (int path = 0; path < paths; ++path) {
        double v = v0, log_ratio = 0, independent_var = 0;
        if (xi == 0) {
            v = theta + (v0-theta)*std::exp(-kappa*t);
            independent_var = exact_var;
        } else {
            for (int step = 0; step < steps; ++step) {
                const double m = decay*v + theta*lost;
                const double psi = noise*(decay*v + 0.5*theta*lost)/(m*m);
                double next;
                // QE-M: add A*next minus the conditional log moment at A.
                if (psi <= 1.5) {
                    const double a = 0.5*m*psi/(1+std::sqrt(1-0.5*psi));
                    const double c = 2*A*a;
                    if (!(c < 1)) throw std::domain_error("Quadratic moment diverges");
                    const double z = gaussian(rng);
                    const double y = std::sqrt(m-a) + std::sqrt(a)*z;
                    next = y*y;
                    const double centered = a*z*z + 2*z*std::sqrt(a*(m-a));
                    log_ratio += A*(centered - (m-a)*c/(1-c)) + 0.5*std::log1p(-c);
                } else {
                    const double mass = 2/(1+psi);
                    const double rate = mass/m;
                    if (!(rate > A)) throw std::domain_error("Exponential moment diverges");
                    // Uniform on the open interval (0, 1).
                    const double u = (static_cast<double>(rng() >> 12)+0.5)*0x1p-52;
                    next = u < mass ? std::log(mass/u)/rate : 0;
                    log_ratio += A*next - std::log1p(mass*A/(rate-A));
                }
                zeros += next == 0;
                independent_var += weight*(v+next);
                v = next;
            }
        }
        const double multiplier = std::exp(log_ratio);
        const double f = forward*multiplier;
        const double width = std::sqrt(independent_var);
        if (!std::isfinite(f) || !std::isfinite(width) || !std::isfinite(v))
            throw std::overflow_error("Non-finite simulated state");
        ratio.update(multiplier, path+1);
        variance.update(v, path+1);
        // Integrate the independent shock, then use parity for ITM options.
        for (std::size_t j=0; j<strikes.size(); ++j) {
            const double k = strikes[j];
            const double sign = k >= forward ? 1 : -1;
            const double otm = conditional_otm(f,k,width,sign);
            payoffs[j].update(otm, path+1);
        }
    }
    Result result{};
    for (std::size_t j=0; j<strikes.size(); ++j) {
        const double intrinsic = std::max(0.0, (put ? -1 : 1)*(forward-strikes[j]));
        result.prices.push_back(discount*(payoffs[j].mean+intrinsic));
        result.errors.push_back(discount*payoffs[j].error(paths));
    }
    result.mean_ratio = ratio.mean;
    result.ratio_error = ratio.error(paths);
    result.mean_variance = variance.mean;
    result.variance_error = variance.error(paths);
    result.zero_share = static_cast<double>(zeros) / paths / steps;
    return result;
}
}  // namespace

PYBIND11_MODULE(_qe, m) {
    py::class_<Result>(m,"Estimate")
        .def_readonly("prices", &Result::prices)
        .def_readonly("errors", &Result::errors)
        .def_readonly("mean_ratio", &Result::mean_ratio)
        .def_readonly("ratio_error", &Result::ratio_error)
        .def_readonly("mean_variance", &Result::mean_variance)
        .def_readonly("variance_error", &Result::variance_error)
        .def_readonly("zero_share", &Result::zero_share);
    m.def("simulate", &simulate, py::call_guard<py::gil_scoped_release>());
}
