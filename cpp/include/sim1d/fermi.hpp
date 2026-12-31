// Estadística de Fermi-Dirac en bandas parabólicas.
//
// La densidad es n = Nc F(eta), con F la integral de Fermi de orden 1/2 y eta la
// distancia del cuasi-Fermi a la banda, en kT. El núcleo usa g(eta) = ln F(eta) - eta:
// cuánto se aparta de Boltzmann, que es el caso g = 0.
#pragma once

#include <cmath>
#include <vector>

#include "sim1d/constants.hpp"
#include "sim1d/dual.hpp"

namespace sim1d {

// ln F(eta) - eta y su derivada. La integral se calcula una sola vez, en una tabla de paso
// 1/32, y entre puntos se interpola con cúbicas de Hermite: el error relativo es ~1e-10.
class DegeneracyTable {
public:
    static const DegeneracyTable& get() {
        static const DegeneracyTable table;
        return table;
    }

    double value(double eta, double& slope) const {
        if (eta < kLow) {  // primer término de la serie: g = -e^eta / 2^(3/2)
            slope = -std::exp(eta) / std::sqrt(8.0);
            return slope;
        }
        if (eta >= kHigh) {  // desarrollo de Sommerfeld
            const double z = kPi * kPi / (eta * eta);
            const double s = 1.0 + z / 8.0 * (1.0 + z * 7.0 / 80.0 * (1.0 + z * 155.0 / 168.0));
            const double ds = -z / (4.0 * eta) * (1.0 + z * 7.0 / 40.0 * (1.0 + z * 155.0 / 112.0));
            slope = 1.5 / eta + ds / s - 1.0;
            return std::log(4.0 / (3.0 * std::sqrt(kPi)) * s) + 1.5 * std::log(eta) - eta;
        }
        const double r = (eta - kLow) * kPerUnit;
        const int i = int(r);
        const double t = r - i, h = 1.0 / kPerUnit;
        const double a = g_[i], b = g_[i + 1], da = dg_[i] * h, db = dg_[i + 1] * h;
        const double c2 = 3.0 * (b - a) - 2.0 * da - db, c3 = 2.0 * (a - b) + da + db;
        slope = (da + t * (2.0 * c2 + 3.0 * t * c3)) / h;
        return a + t * (da + t * (c2 + t * c3));
    }

private:
    static constexpr double kLow = -14.0, kHigh = 60.0;
    static constexpr int kPerUnit = 32;
    std::vector<double> g_, dg_;

    // F(eta) = (2/sqrt(pi)) int 2 x^2 / (1 + exp(x^2 - eta)) dx. El integrando es par y suave, así
    // que la regla del trapecio converge exponencialmente.
    DegeneracyTable() {
        const int count = int(kHigh - kLow) * kPerUnit + 2;
        g_.resize(count);
        dg_.resize(count);
        for (int i = 0; i < count; ++i) {
            const double eta = kLow + double(i) / kPerUnit, h = 0.03;
            double f = 0.0, df = 0.0;
            for (int k = 1;; ++k) {
                const double x2 = h * h * k * k, a = x2 - eta;
                if (a > 45.0) break;
                const double occupied = 1.0 / (1.0 + std::exp(a));
                f += x2 * occupied;
                df += x2 * occupied * (1.0 - occupied);
            }
            const double c = 4.0 * h / std::sqrt(kPi);
            g_[i] = std::log(c * f) - eta;
            dg_[i] = df / f - 1.0;
        }
    }
};

inline double log_degeneracy(double eta) {
    double slope;
    return DegeneracyTable::get().value(eta, slope);
}

// La inversa: la distancia eta a la que la banda tiene una densidad F(eta) = ratio.
inline double fermi_level(double ratio) {
    const double goal = std::log(ratio);  // la de Boltzmann, que nunca se pasa: desde ahí Newton solo sube
    double eta = goal, slope;
    for (int i = 0; i < 60; ++i) {
        const double g = DegeneracyTable::get().value(eta, slope), step = (goal - eta - g) / (1.0 + slope);
        eta += step;
        if (std::abs(step) < 1e-12 * (1.0 + std::abs(eta))) break;
    }
    return eta;
}

template <int N, class S>
Dual<N, S> log_degeneracy(const Dual<N, S>& eta) {
    double slope;
    const double g = DegeneracyTable::get().value(real_part(eta.v), slope);
    return chain(eta, g, slope);
}

}  // namespace sim1d
