// Matriz banda con factorización LU y pivoteo parcial, en aritmética doble-doble.
//
// En 1D cada nodo solo se acopla con sus vecinos, así que el sistema de Newton
// (5 incógnitas por nodo) es una banda angosta y resolverlo cuesta O(N).
//
// Por qué doble-doble (32 cifras): el nivel de una capa entre barreras lo fijan
// fugas que pueden ser 1e-20 veces menores que la recombinación dentro de ella. Con
// 16 cifras esa fuga se pierde al eliminar, y Newton se queda oscilando en ruido.
// Cada capa agrega una ocasión de que pase, así que sin esto fallan los
// dispositivos de muchas capas.
#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace sim1d {

// Número doble-doble: vale hi + lo, con |lo| <= ulp(hi)/2.
struct DoubleDouble {
    double hi = 0.0, lo = 0.0;
};

// a + b exacto (Knuth).
inline DoubleDouble two_sum(double a, double b) {
    const double s = a + b, t = s - a;
    return {s, (a - (s - t)) + (b - t)};
}

// a + b exacto si |a| >= |b| (Dekker).
inline DoubleDouble quick_sum(double a, double b) {
    const double s = a + b;
    return {s, b - (s - a)};
}

// Error de redondeo de p = a*b: devuelve a*b - p, exacto.
inline double product_error(double a, double b, double p) {
#if defined(__FMA__) || defined(__aarch64__) || defined(_M_ARM64)
    return std::fma(a, b, -p);
#else
    // Sin instrucción FMA: se parte cada factor en dos mitades de 26 bits (Veltkamp).
    const double ca = 134217729.0 * a, cb = 134217729.0 * b;
    const double ah = ca - (ca - a), bh = cb - (cb - b), al = a - ah, bl = b - bh;
    return ((ah * bh - p) + ah * bl + al * bh) + al * bl;
#endif
}

// s - m*b
inline DoubleDouble subtract_product(DoubleDouble s, DoubleDouble m, DoubleDouble b) {
    const double p = m.hi * b.hi;
    const double e = product_error(m.hi, b.hi, p) + (m.hi * b.lo + m.lo * b.hi);
    const DoubleDouble x = two_sum(s.hi, -p), y = two_sum(s.lo, -e);
    const DoubleDouble z = quick_sum(x.hi, x.lo + y.hi);
    return quick_sum(z.hi, z.lo + y.lo);
}

// a / b por división larga: dos cocientes parciales y una corrección.
inline DoubleDouble operator/(DoubleDouble a, DoubleDouble b) {
    const double q1 = a.hi / b.hi;
    DoubleDouble r = subtract_product(a, b, {q1, 0.0});
    const double q2 = r.hi / b.hi;
    r = subtract_product(r, b, {q2, 0.0});
    const DoubleDouble q = quick_sum(q1, q2);
    return quick_sum(q.hi, q.lo + r.hi / b.hi);
}

class BandMatrix {
public:
    BandMatrix() = default;
    // n: tamaño; k: número de diagonales a cada lado de la principal.
    BandMatrix(int n, int k)
        : n_(n), k_(k), w_(3 * k + 1), a_(size_t(n) * w_), lo_(size_t(n) * w_), l_(size_t(n) * k), piv_(n), end_(n),
          scale_(n) {}

    int size() const { return n_; }
    void clear() { std::fill(a_.begin(), a_.end(), 0.0); }
    void clear_row(int r) { std::fill_n(a_.begin() + size_t(r) * w_, w_, 0.0); }
    double& operator()(int r, int c) { return a_[index(r, c)]; }
    double operator()(int r, int c) const { return a_[index(r, c)]; }

    // Factoriza en el sitio. Antes escala cada fila por su mayor elemento, porque
    // las ecuaciones tienen magnitudes muy distintas entre sí. El factor es una
    // potencia de 2: así el escalado no redondea nada.
    void factorize() {
        for (int r = 0; r < n_; ++r) {
            double m = 0.0;
            const int c0 = std::max(0, r - k_), c1 = std::min(n_ - 1, r + k_);
            for (int c = c0; c <= c1; ++c) m = std::max(m, std::abs(a_[index(r, c)]));
            if (!(m > 0.0) || !std::isfinite(m)) throw std::runtime_error("matriz singular");
            scale_[r] = std::ldexp(1.0, -std::ilogb(m));
            end_[r] = c0;
            for (int c = c0; c <= c1; ++c) {
                double& x = a_[index(r, c)];
                x *= scale_[r];
                if (x != 0.0) end_[r] = c;  // última columna ocupada de la fila
            }
        }
        std::fill(lo_.begin(), lo_.end(), 0.0);
        for (int j = 0; j < n_; ++j) {
            const int rmax = std::min(n_ - 1, j + k_);
            int p = j;
            for (int r = j + 1; r <= rmax; ++r)
                if (std::abs(a_[index(r, j)]) > std::abs(a_[index(p, j)])) p = r;
            piv_[j] = p;
            if (p != j) {
                const int c1 = std::max(end_[j], end_[p]);
                for (int c = j; c <= c1; ++c) {
                    std::swap(a_[index(j, c)], a_[index(p, c)]);
                    std::swap(lo_[index(j, c)], lo_[index(p, c)]);
                }
                std::swap(end_[j], end_[p]);
            }
            const DoubleDouble d = at(j, j);
            if (d.hi == 0.0 || !std::isfinite(d.hi)) throw std::runtime_error("matriz singular");
            const int count = end_[j] - j;
            const double* bh = &a_[index(j, j)] + 1;
            const double* bl = &lo_[index(j, j)] + 1;
            for (int r = j + 1; r <= rmax; ++r) {
                DoubleDouble& m = l_[size_t(j) * k_ + (r - j - 1)];
                m = at(r, j);
                if (m.hi == 0.0) continue;
                m = m / d;
                end_[r] = std::max(end_[r], end_[j]);
                double* __restrict sh = &a_[index(r, j)] + 1;
                double* __restrict sl = &lo_[index(r, j)] + 1;
                for (int c = 0; c < count; ++c) {
                    const DoubleDouble s = subtract_product({sh[c], sl[c]}, m, {bh[c], bl[c]});
                    sh[c] = s.hi;
                    sl[c] = s.lo;
                }
            }
        }
    }

    // Resuelve A x = b usando la factorización; b se reemplaza por x.
    void solve(std::vector<double>& b) const {
        std::vector<DoubleDouble> x(n_);
        for (int r = 0; r < n_; ++r) x[r] = {b[r] * scale_[r], 0.0};
        for (int j = 0; j < n_; ++j) {
            if (piv_[j] != j) std::swap(x[j], x[piv_[j]]);
            if (x[j].hi == 0.0) continue;
            const int rmax = std::min(n_ - 1, j + k_);
            for (int r = j + 1; r <= rmax; ++r) {
                const DoubleDouble& m = l_[size_t(j) * k_ + (r - j - 1)];
                if (m.hi != 0.0) x[r] = subtract_product(x[r], m, x[j]);
            }
        }
        for (int j = n_ - 1; j >= 0; --j) {
            DoubleDouble s = x[j];
            for (int c = j + 1; c <= end_[j]; ++c) s = subtract_product(s, at(j, c), x[c]);
            x[j] = s / at(j, j);
            b[j] = x[j].hi;
        }
    }

private:
    size_t index(int r, int c) const { return size_t(r) * w_ + size_t(c - r + k_); }
    DoubleDouble at(int r, int c) const { return {a_[index(r, c)], lo_[index(r, c)]}; }

    int n_ = 0, k_ = 0, w_ = 0;
    std::vector<double> a_, lo_;  // parte alta y baja de cada elemento
    std::vector<DoubleDouble> l_;
    std::vector<int> piv_, end_;
    std::vector<double> scale_;
};

}  // namespace sim1d
