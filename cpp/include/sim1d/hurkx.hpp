// Túnel hacia los defectos de una capa: el modelo de Hurkx, Klaassen y Knuvers (1992).
//
// Con un campo eléctrico, la banda queda cerca: un portador con energía menor que la del borde llega
// por túnel hasta el defecto y cae en él. La captura se multiplica por 1 + G, con
//   G = int_0^e exp(x - (2/3) x^(3/2) / s) dx,   s = q |F| hbar / (2 sqrt(2 m) (kT)^(3/2)),
// donde e es hasta dónde bajan esas energías desde el borde de la banda [kT] y F el campo.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include "sim1d/constants.hpp"
#include "sim1d/dual.hpp"

namespace sim1d {

// Puntos y pesos de Gauss-Legendre en (0, 1).
template <int N>
struct GaussLegendre {
    std::array<double, N> x, w;
    GaussLegendre() {
        for (int i = 0; i < N; ++i) {
            double z = std::cos(kPi * (i + 0.75) / (N + 0.5)), slope = 1.0;
            for (int it = 0; it < 50; ++it) {  // Newton sobre el polinomio de Legendre de grado N
                double p = 1.0, before = 0.0;
                for (int j = 1; j <= N; ++j) {
                    const double next = ((2 * j - 1) * z * p - (j - 1) * before) / j;
                    before = p;
                    p = next;
                }
                slope = N * (z * p - before) / (z * z - 1.0);
                const double step = p / slope;
                z -= step;
                if (std::abs(step) < 1e-15) break;
            }
            x[i] = 0.5 * (1.0 - z);
            w[i] = 1.0 / ((1.0 - z * z) * slope * slope);
        }
    }
};

struct HurkxIntegral {
    double value = 0.0, by_e = 0.0, by_slope = 0.0;  // G y sus derivadas
};

// `slope` es la pendiente de la banda [kT/cm] y `reach`, s para una pendiente de 1 kT/cm.
inline HurkxIntegral hurkx_integral(double e, double slope, double reach) {
    static const GaussLegendre<24> rule;
    // G crece como slope^(2/3), que en cero tiene pendiente infinita. Por debajo de unos 25 V/cm, donde ya
    // no se nota, se suaviza para no estorbarle a Newton en las zonas neutras.
    const double soft = 1e3, x2 = slope * slope, y2 = x2 + soft * soft;
    const double s = reach * x2 / std::sqrt(y2), ds = reach * slope * (x2 + 2.0 * soft * soft) / (y2 * std::sqrt(y2));
    HurkxIntegral g;
    if (!(e > 0.0) || !(s > 1e-15)) return g;
    // Más allá de `far` el integrando es menor que e^-40.
    const double far = std::max(9.0 * s * s, std::pow(120.0 * s, 2.0 / 3.0));
    const auto weight = [s](double t) { return std::exp(t * t - t * t * t / (1.5 * s)); };  // con x = t^2
    const double T = std::sqrt(std::min(e, far));
    double by_s = 0.0;
    for (size_t i = 0; i < rule.x.size(); ++i) {
        const double t = T * rule.x[i], f = 2.0 * t * weight(t) * T * rule.w[i];
        g.value += f;
        by_s += f * t * t * t;
    }
    g.by_e = e < far ? weight(T) : 0.0;
    g.by_slope = by_s / (1.5 * s * s) * ds;
    return g;
}

inline double tunnel_gain(double e, double slope, double reach) { return hurkx_integral(e, slope, reach).value; }

template <int N, class S>
Dual<N, S> tunnel_gain(const Dual<N, S>& e, const Dual<N, S>& slope, double reach) {
    const HurkxIntegral g = hurkx_integral(value(e), value(slope), reach);
    Dual<N, S> r(g.value);
    for (int i = 0; i < N; ++i) r.d[i] = g.by_e * e.d[i] + g.by_slope * slope.d[i];
    return r;
}

}  // namespace sim1d
