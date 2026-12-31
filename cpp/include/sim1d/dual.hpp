// Números duales: diferenciación automática hacia adelante.
//
// Un Dual<N> guarda un valor y sus N derivadas parciales. Las ecuaciones del
// dispositivo se escriben una sola vez, con su forma física, y el jacobiano
// exacto que necesita el método de Newton sale gratis. Para agregar un modelo
// nuevo (otra recombinación, otra movilidad...) no hay que derivar a mano.
//
// Con S = std::complex<double> da la respuesta a una perturbación senoidal. El
// estado alrededor del cual se perturba es real: solo las derivadas son complejas.
#pragma once

#include <array>
#include <cmath>
#include <complex>
#include <type_traits>

namespace sim1d {

inline double real_part(double x) { return x; }
inline double real_part(const std::complex<double>& x) { return x.real(); }

inline double bernoulli(double x) {
    if (std::abs(x) < 1e-3) return 1.0 - x / 2.0 + x * x / 12.0;
    return x > 700.0 ? 0.0 : x / std::expm1(x);
}

template <int N, class S = double>
struct Dual {
    S v{};
    std::array<S, N> d{};

    Dual() = default;
    // Conversión implícita a propósito: las constantes tienen derivada nula.
    template <class X, class = std::enable_if_t<std::is_convertible_v<X, S>>>
    Dual(const X& value) : v(value) {}

    // Variable independiente número i.
    static Dual variable(double value, int i) {
        Dual r(value);
        r.d[i] = 1.0;
        return r;
    }

    Dual& operator+=(const Dual& o) {
        v += o.v;
        for (int i = 0; i < N; ++i) d[i] += o.d[i];
        return *this;
    }
    Dual& operator-=(const Dual& o) {
        v -= o.v;
        for (int i = 0; i < N; ++i) d[i] -= o.d[i];
        return *this;
    }

    friend Dual operator+(Dual a, const Dual& b) { return a += b; }
    friend Dual operator-(Dual a, const Dual& b) { return a -= b; }
    friend Dual operator-(const Dual& a) {
        Dual r(-a.v);
        for (int i = 0; i < N; ++i) r.d[i] = -a.d[i];
        return r;
    }
    friend Dual operator*(const Dual& a, const Dual& b) {
        Dual r(a.v * b.v);
        for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * b.v + a.v * b.d[i];
        return r;
    }
    friend Dual operator*(double a, const Dual& b) {
        Dual r(a * b.v);
        for (int i = 0; i < N; ++i) r.d[i] = a * b.d[i];
        return r;
    }
    friend Dual operator/(const Dual& a, const Dual& b) {
        const S inv = 1.0 / b.v;
        Dual r(a.v * inv);
        for (int i = 0; i < N; ++i) r.d[i] = (a.d[i] - r.v * b.d[i]) * inv;
        return r;
    }

    // Regla de la cadena: f(a) con valor f y derivada df.
    friend Dual chain(const Dual& a, double f, double df) {
        Dual r(f);
        for (int i = 0; i < N; ++i) r.d[i] = df * a.d[i];
        return r;
    }
    friend Dual exp(const Dual& a) {
        const double e = std::exp(real_part(a.v));
        return chain(a, e, e);
    }
    friend Dual expm1(const Dual& a) {
        const double x = real_part(a.v);
        return chain(a, std::expm1(x), std::exp(x));
    }
    friend Dual log1p(const Dual& a) {
        const double x = real_part(a.v);
        return chain(a, std::log1p(x), 1.0 / (1.0 + x));
    }

    // Función de Bernoulli B(x) = x / (e^x - 1), base del esquema de Scharfetter-Gummel.
    friend Dual bernoulli(const Dual& a) {
        const double x = real_part(a.v);
        if (std::abs(x) < 1e-3) {  // serie de Taylor: evita 0/0
            return chain(a, 1.0 - x / 2.0 + x * x / 12.0, -0.5 + x / 6.0);
        }
        if (x > 700.0) return chain(a, 0.0, 0.0);
        const double em1 = std::expm1(x);
        const double b = x / em1;
        // B' = [1 - B e^x] / (e^x - 1), escrito para no desbordar.
        return chain(a, b, (1.0 - b * (em1 + 1.0)) / em1);
    }
};

// Valor sin derivadas, para comparar y decidir.
inline double value(double x) { return x; }
template <int N, class S>
double value(const Dual<N, S>& x) { return real_part(x.v); }

}  // namespace sim1d
