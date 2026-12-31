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
//
// El túnel une nodos que no son vecinos y pone unos pocos elementos fuera de la banda.
// Se guardan aparte y se agregan a la solución con la fórmula de Woodbury, también en doble-doble:
// un canal de túnel puede ser 1e20 veces más fuerte que lo demás que llega a su nodo.
#pragma once

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>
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

// s + m*b
inline DoubleDouble add_product(DoubleDouble s, DoubleDouble m, DoubleDouble b) {
    return subtract_product(s, {-m.hi, -m.lo}, b);
}

inline DoubleDouble operator+(DoubleDouble s, double x) {
    const DoubleDouble t = two_sum(s.hi, x);
    return quick_sum(t.hi, t.lo + s.lo);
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
    void clear() {
        std::fill(a_.begin(), a_.end(), 0.0);
        std::fill(lo_.begin(), lo_.end(), 0.0);
        far_.clear();
    }
    void clear_row(int r) {
        std::fill_n(a_.begin() + size_t(r) * w_, w_, 0.0);
        std::fill_n(lo_.begin() + size_t(r) * w_, w_, 0.0);
        far_.erase(std::remove_if(far_.begin(), far_.end(), [r](const Entry& e) { return e.row == r; }), far_.end());
    }
    double& operator()(int r, int c) { return a_[index(r, c)]; }
    double operator()(int r, int c) const { return a_[index(r, c)]; }

    // Suma v al elemento (r, c), que puede estar fuera de la banda, sin perder lo que ya había en él.
    void add(int r, int c, double v) {
        if (std::abs(r - c) > k_) {
            if (v != 0.0) far_.push_back({r, c, {v, 0.0}});
            return;
        }
        const size_t i = index(r, c);
        const DoubleDouble s = DoubleDouble{a_[i], lo_[i]} + v;
        a_[i] = s.hi;
        lo_[i] = s.lo;
    }

    void factorize() {
        factorize_band();
        prepare_far();
    }

    // Resuelve A x = b usando la factorización; b se reemplaza por x.
    void solve(std::vector<double>& b) const {
        std::vector<DoubleDouble> x(n_);
        for (int r = 0; r < n_; ++r) x[r].hi = b[r];
        solve_band(x);
        const size_t m = left_.size();
        std::vector<DoubleDouble> y(m);
        for (size_t i = 0; i < m; ++i)
            for (const auto& [c, v] : right_[i]) y[i] = add_product(y[i], x[c], v);
        small_solve(y);
        for (size_t i = 0; i < m; ++i)
            for (int r = 0; r < n_; ++r) x[r] = subtract_product(x[r], left_[i][r], y[i]);
        for (int r = 0; r < n_; ++r) b[r] = x[r].hi;
    }

    // Signo del determinante de la matriz ya factorizada.
    int determinant_sign() const {
        int s = 1;
        for (int j = 0; j < n_; ++j) s *= (piv_[j] != j ? -1 : 1) * (a_[index(j, j)] < 0.0 ? -1 : 1);
        const size_t m = left_.size();
        for (size_t j = 0; j < m; ++j) s *= (small_piv_[j] != j ? -1 : 1) * (small_[j * m + j].hi < 0.0 ? -1 : 1);
        return s;
    }

private:
    struct Entry { int row, col; DoubleDouble v; };

    // Factoriza en el sitio. Antes escala cada fila por su mayor elemento, porque
    // las ecuaciones tienen magnitudes muy distintas entre sí. El factor es una
    // potencia de 2: así el escalado no redondea nada.
    void factorize_band() {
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
                lo_[index(r, c)] *= scale_[r];
                if (x != 0.0) end_[r] = c;  // última columna ocupada de la fila
            }
        }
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

    void solve_band(std::vector<DoubleDouble>& x) const {
        std::vector<double> hi(n_), lo(n_);
        for (int r = 0; r < n_; ++r) hi[r] = x[r].hi, lo[r] = x[r].lo;
        solve_band(hi.data(), lo.data(), 1);
        for (int r = 0; r < n_; ++r) x[r] = {hi[r], lo[r]};
    }

    // Lo mismo con `m` lados derechos a la vez, que cuestan poco más que uno. Cada fila guarda juntos los de su ecuación.
    void solve_band(double* hi, double* lo, size_t m) const {
        const auto subtract = [&](int r, DoubleDouble f, int from) {  // fila r menos f veces la fila `from`
            double *__restrict sh = hi + r * m, *__restrict sl = lo + r * m;
            const double *__restrict xh = hi + from * m, *__restrict xl = lo + from * m;
            for (size_t i = 0; i < m; ++i) {
                const DoubleDouble s = subtract_product({sh[i], sl[i]}, f, {xh[i], xl[i]});
                sh[i] = s.hi;
                sl[i] = s.lo;
            }
        };
        for (int r = 0; r < n_; ++r)
            for (size_t i = r * m; i < (r + 1) * m; ++i) hi[i] *= scale_[r], lo[i] *= scale_[r];
        for (int j = 0; j < n_; ++j) {
            if (piv_[j] != j) {
                std::swap_ranges(hi + j * m, hi + (j + 1) * m, hi + piv_[j] * m);
                std::swap_ranges(lo + j * m, lo + (j + 1) * m, lo + piv_[j] * m);
            }
            if (std::all_of(hi + j * m, hi + (j + 1) * m, [](double x) { return x == 0.0; })) continue;
            const int rmax = std::min(n_ - 1, j + k_);
            for (int r = j + 1; r <= rmax; ++r) {
                const DoubleDouble& f = l_[size_t(j) * k_ + (r - j - 1)];
                if (f.hi != 0.0) subtract(r, f, j);
            }
        }
        for (int j = n_ - 1; j >= 0; --j) {
            for (int c = j + 1; c <= end_[j]; ++c)
                if (const DoubleDouble f = at(j, c); f.hi != 0.0) subtract(j, f, c);
            for (size_t i = j * m; i < (j + 1) * m; ++i) {
                const DoubleDouble x = DoubleDouble{hi[i], lo[i]} / at(j, j);
                hi[i] = x.hi;
                lo[i] = x.lo;
            }
        }
    }

    // Los elementos lejanos se escriben como suma de m productos p q^T, cada uno con una fila
    // o una columna de la matriz. Entonces, con B la banda,
    //   (B + P Q^T)^-1 b = x - Z (I + Q^T Z)^-1 Q^T x,   x = B^-1 b,  Z = B^-1 P.
    void prepare_far() {
        left_.clear();
        right_.clear();
        if (far_.empty()) return;
        // Junta los que caen en el mismo sitio.
        std::stable_sort(far_.begin(), far_.end(), [](const Entry& a, const Entry& b) { return std::pair(a.row, a.col) < std::pair(b.row, b.col); });
        size_t kept = 0;
        for (size_t i = 1; i < far_.size(); ++i) {
            if (far_[i].row == far_[kept].row && far_[i].col == far_[kept].col) far_[kept].v = far_[kept].v + far_[i].v.hi;
            else far_[++kept] = far_[i];
        }
        far_.resize(kept + 1);
        std::map<int, int> in_row, in_col;
        for (const Entry& e : far_) ++in_row[e.row], ++in_col[e.col];
        std::map<std::pair<bool, int>, size_t> term;  // cada elemento va con su fila o con su columna, la que tenga más
        for (const Entry& e : far_) {
            const bool by_row = in_row[e.row] > in_col[e.col];
            const auto [it, fresh] = term.try_emplace({by_row, by_row ? e.row : e.col}, left_.size());
            if (fresh) {
                left_.emplace_back(n_);
                right_.emplace_back();
                if (by_row) left_.back()[e.row].hi = 1.0;
                else right_.back().push_back({e.col, {1.0, 0.0}});
            }
            if (by_row) right_[it->second].push_back({e.col, e.v});
            else left_[it->second][e.row] = e.v;
        }
        const size_t m = left_.size();
        std::vector<double> hi(n_ * m), lo(n_ * m);
        for (size_t j = 0; j < m; ++j)
            for (int r = 0; r < n_; ++r) hi[r * m + j] = left_[j][r].hi, lo[r * m + j] = left_[j][r].lo;
        solve_band(hi.data(), lo.data(), m);
        for (size_t j = 0; j < m; ++j)
            for (int r = 0; r < n_; ++r) left_[j][r] = {hi[r * m + j], lo[r * m + j]};
        small_.assign(m * m, {});
        for (size_t i = 0; i < m; ++i)
            for (size_t j = 0; j < m; ++j) {
                DoubleDouble& a = small_[i * m + j];
                a.hi = i == j;
                for (const auto& [c, v] : right_[i]) a = add_product(a, left_[j][c], v);
            }
        small_piv_.resize(m);
        for (size_t j = 0; j < m; ++j) {  // LU densa con pivoteo parcial
            size_t p = j;
            for (size_t r = j + 1; r < m; ++r)
                if (std::abs(small_[r * m + j].hi) > std::abs(small_[p * m + j].hi)) p = r;
            small_piv_[j] = p;
            if (p != j) std::swap_ranges(&small_[j * m], &small_[j * m] + m, &small_[p * m]);
            if (small_[j * m + j].hi == 0.0 || !std::isfinite(small_[j * m + j].hi)) throw std::runtime_error("matriz singular");
            for (size_t r = j + 1; r < m; ++r) {
                const DoubleDouble f = small_[r * m + j] = small_[r * m + j] / small_[j * m + j];
                for (size_t c = j + 1; c < m; ++c) small_[r * m + c] = subtract_product(small_[r * m + c], f, small_[j * m + c]);
            }
        }
    }

    void small_solve(std::vector<DoubleDouble>& y) const {
        const size_t m = y.size();
        for (size_t j = 0; j < m; ++j) std::swap(y[j], y[small_piv_[j]]);
        for (size_t r = 1; r < m; ++r)
            for (size_t c = 0; c < r; ++c) y[r] = subtract_product(y[r], small_[r * m + c], y[c]);
        for (size_t r = m; r-- > 0;) {
            for (size_t c = r + 1; c < m; ++c) y[r] = subtract_product(y[r], small_[r * m + c], y[c]);
            y[r] = y[r] / small_[r * m + r];
        }
    }

    size_t index(int r, int c) const { return size_t(r) * w_ + size_t(c - r + k_); }
    DoubleDouble at(int r, int c) const { return {a_[index(r, c)], lo_[index(r, c)]}; }

    int n_ = 0, k_ = 0, w_ = 0;
    std::vector<double> a_, lo_;  // parte alta y baja de cada elemento
    std::vector<DoubleDouble> l_;
    std::vector<int> piv_, end_;
    std::vector<double> scale_;

    std::vector<Entry> far_;
    std::vector<std::vector<DoubleDouble>> left_;                  // columnas de Z
    std::vector<std::vector<std::pair<int, DoubleDouble>>> right_;  // columnas de Q
    std::vector<DoubleDouble> small_;                              // I + Q^T Z, factorizada
    std::vector<size_t> small_piv_;
};

}  // namespace sim1d
