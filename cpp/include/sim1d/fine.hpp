// Números duales con el valor en 32 cifras, para el cálculo en 2D.
//
// En 1D las corrientes son incógnitas aparte y nunca se restan números casi iguales (physics.hpp). En 2D eso costaría
// unas doce veces más, y las incógnitas son solo u, v y w. A cambio se guardan en 32 cifras: así la diferencia entre
// los cuasi-Fermi de dos nodos vecinos, que puede ser 1e-20 veces cada uno, sale exacta. Esa resta es lo único que
// necesita tantas cifras. Los productos y las exponenciales van con 16, igual que las derivadas.
#pragma once

#include <array>
#include <cmath>

#include "sim1d/dual.hpp"
#include "sim1d/fermi.hpp"
#include "sim1d/grid_matrix.hpp"
#include "sim1d/hurkx.hpp"

namespace sim1d {

template <int N>
struct Fine {
    DoubleDouble v;
    std::array<double, N> d{};

    Fine() = default;
    Fine(double x) : v{x, 0.0} {}
    // Variable independiente número i. Sin derivadas (N = 0) es solo el valor.
    static Fine variable(DoubleDouble x, int i) {
        Fine r;
        r.v = x;
        if constexpr (N > 0) r.d[i] = 1.0;
        return r;
    }

    Fine& operator+=(const Fine& o) {
        v = v + o.v;
        for (int i = 0; i < N; ++i) d[i] += o.d[i];
        return *this;
    }
    Fine& operator-=(const Fine& o) {
        v = v - o.v;
        for (int i = 0; i < N; ++i) d[i] -= o.d[i];
        return *this;
    }
    friend Fine operator+(Fine a, const Fine& b) { return a += b; }
    friend Fine operator-(Fine a, const Fine& b) { return a -= b; }
    friend Fine operator-(const Fine& a) {
        Fine r;
        r.v = -a.v;
        for (int i = 0; i < N; ++i) r.d[i] = -a.d[i];
        return r;
    }
    friend Fine operator*(const Fine& a, const Fine& b) {
        Fine r(a.v.hi * b.v.hi);
        for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * b.v.hi + a.v.hi * b.d[i];
        return r;
    }
    friend Fine operator*(double a, const Fine& b) {
        Fine r(a * b.v.hi);
        for (int i = 0; i < N; ++i) r.d[i] = a * b.d[i];
        return r;
    }
    friend Fine operator/(const Fine& a, const Fine& b) {
        const double inv = 1.0 / b.v.hi;
        Fine r(a.v.hi * inv);
        for (int i = 0; i < N; ++i) r.d[i] = (a.d[i] - r.v.hi * b.d[i]) * inv;
        return r;
    }

    friend Fine chain(const Fine& a, double f, double df) {
        Fine r(f);
        for (int i = 0; i < N; ++i) r.d[i] = df * a.d[i];
        return r;
    }
    friend Fine exp(const Fine& a) {
        const double e = std::exp(a.v.hi);
        return chain(a, e, e);
    }
    friend Fine expm1(const Fine& a) { return chain(a, std::expm1(a.v.hi), N ? std::exp(a.v.hi) : 0.0); }
    friend Fine log1p(const Fine& a) { return chain(a, std::log1p(a.v.hi), 1.0 / (1.0 + a.v.hi)); }
    friend Fine bernoulli(const Fine& a) {
        const Dual<1> r = bernoulli(Dual<1>::variable(a.v.hi, 0));
        return chain(a, r.v, r.d[0]);
    }
    friend Fine log_degeneracy(const Fine& a) {
        double slope;
        const double g = DegeneracyTable::get().value(a.v.hi, slope);
        return chain(a, g, slope);
    }
    // El túnel no está en 2D, pero las fórmulas de physics.hpp lo mencionan y tienen que compilar.
    friend Fine tunnel_gain(const Fine& e, const Fine& slope, double reach) {
        const HurkxIntegral g = hurkx_integral(e.v.hi, slope.v.hi, reach);
        Fine r(g.value);
        for (int i = 0; i < N; ++i) r.d[i] = g.by_e * e.d[i] + g.by_slope * slope.d[i];
        return r;
    }
    friend double value(const Fine& a) { return a.v.hi; }
};

}  // namespace sim1d
