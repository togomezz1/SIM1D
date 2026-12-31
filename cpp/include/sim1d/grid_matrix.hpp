// Matriz de una malla rectangular y su factorización LU por disección anidada, en 16 o en 32 cifras.
//
// En 2D cada nodo se une con sus cuatro vecinos. Escrita como banda, la matriz es tan ancha como la malla y la LU de
// band_matrix.hpp tarda y ocupa demasiado. Aquí se quita una línea de nodos: el rectángulo queda en dos partes que no
// se ven entre sí. Se eliminan primero las partes, cada una partida igual, y al final la línea. Cada parte es una
// matriz densa pequeña, un frente, con sus propias incógnitas y las de los nodos que la rodean.
//
// Con 32 cifras cuesta unas siete veces más. GridSolver, al final, decide cuándo hacen falta.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <memory>
#include <stdexcept>
#include <vector>

#include "sim1d/band_matrix.hpp"

namespace sim1d {

inline DoubleDouble operator+(DoubleDouble a, DoubleDouble b) {
    const DoubleDouble s = two_sum(a.hi, b.hi), t = two_sum(a.lo, b.lo);
    const DoubleDouble z = quick_sum(s.hi, s.lo + t.hi);
    return quick_sum(z.hi, z.lo + t.lo);
}
inline DoubleDouble operator-(DoubleDouble a) { return {-a.hi, -a.lo}; }
inline DoubleDouble operator-(DoubleDouble a, DoubleDouble b) { return a + (-b); }
inline DoubleDouble operator*(DoubleDouble a, DoubleDouble b) {
    const double p = a.hi * b.hi;
    return quick_sum(p, product_error(a.hi, b.hi, p) + (a.hi * b.lo + a.lo * b.hi));
}

// a b + c. Sin la instrucción FMA, std::fma es una llamada lenta: ahí se redondea dos veces.
inline double multiply_add(double a, double b, double c) {
#if defined(__FMA__) || defined(__aarch64__) || defined(_M_ARM64)
    return std::fma(a, b, c);
#else
    return a * b + c;
#endif
}

using WideVector = std::vector<DoubleDouble>;

// Matriz por bloques de b x b: cada nodo con él mismo y con sus cuatro vecinos. Suma en 32 cifras.
// El nodo (i, j) tiene el número i ny + j.
class GridMatrix {
public:
    enum Side { kSelf, kLessX, kMoreX, kLessY, kMoreY, kSides };

    GridMatrix() = default;
    GridMatrix(int nx, int ny, int b) : nx_(nx), ny_(ny), b_(b), hi_(size_t(nx) * ny * kSides * b * b), lo_(hi_.size()) {}

    int nx() const { return nx_; }
    int ny() const { return ny_; }
    int block() const { return b_; }
    int nodes() const { return nx_ * ny_; }
    size_t size() const { return size_t(nodes()) * b_; }

    void clear() {
        std::fill(hi_.begin(), hi_.end(), 0.0);
        std::fill(lo_.begin(), lo_.end(), 0.0);
    }
    // El vecino de ese lado, o -1 si no hay.
    int neighbor(int node, int side) const {
        const int i = node / ny_, j = node % ny_;
        switch (side) {
            case kSelf: return node;
            case kLessX: return i > 0 ? node - ny_ : -1;
            case kMoreX: return i < nx_ - 1 ? node + ny_ : -1;
            case kLessY: return j > 0 ? node - 1 : -1;
            default: return j < ny_ - 1 ? node + 1 : -1;
        }
    }
    static int opposite(int side) {
        static constexpr int other[kSides] = {kSelf, kMoreX, kLessX, kMoreY, kLessY};
        return other[side];
    }
    // Elemento entre la ecuación r de un nodo y la incógnita c de su vecino.
    DoubleDouble get(int node, int side, int r, int c) const {
        const size_t k = at(node, side, r, c);
        return {hi_[k], lo_[k]};
    }
    void set(int node, int side, int r, int c, DoubleDouble v) {
        const size_t k = at(node, side, r, c);
        hi_[k] = v.hi;
        lo_[k] = v.lo;
    }
    void add(int node, int side, int r, int c, double v) { set(node, side, r, c, get(node, side, r, c) + v); }
    // Reemplaza una ecuación por la identidad: esa incógnita no cambia.
    void fix_row(int node, int r) {
        for (int side = 0; side < kSides; ++side)
            for (int c = 0; c < b_; ++c) set(node, side, r, c, {});
        set(node, kSelf, r, r, {1.0, 0.0});
    }
    // f - A x
    WideVector residual(const WideVector& f, const WideVector& x) const {
        WideVector r(f);
        for (int n = 0; n < nodes(); ++n)
            for (int side = 0; side < kSides; ++side) {
                const int m = neighbor(n, side);
                if (m < 0) continue;
                for (int e = 0; e < b_; ++e)
                    for (int c = 0; c < b_; ++c)
                        if (const DoubleDouble a = get(n, side, e, c); a.hi != 0.0)
                            r[size_t(n) * b_ + e] = subtract_product(r[size_t(n) * b_ + e], a, x[size_t(m) * b_ + c]);
            }
        return r;
    }

private:
    size_t at(int node, int side, int r, int c) const { return ((size_t(node) * kSides + side) * b_ + r) * b_ + c; }

    int nx_ = 0, ny_ = 0, b_ = 0;
    std::vector<double> hi_, lo_;
};

// Un pedazo de matriz densa, por filas. La parte baja de cada número solo se usa con 32 cifras.
template <bool Wide>
struct Block {
    double *hi, *lo;
    size_t row;  // elementos de una fila a la siguiente

    static Block of(std::vector<double>& a, size_t rows, size_t columns) { return {a.data(), Wide ? a.data() + rows * columns : nullptr, columns}; }
    double* high(size_t r, size_t c) const { return hi + r * row + c; }
    double* low(size_t r, size_t c) const { return Wide ? lo + r * row + c : nullptr; }
    Block from(size_t r, size_t c) const { return {high(r, c), low(r, c), row}; }
    DoubleDouble get(size_t r, size_t c) const { return {*high(r, c), Wide ? *low(r, c) : 0.0}; }
    void set(size_t r, size_t c, DoubleDouble v) const {
        *high(r, c) = v.hi;
        if constexpr (Wide) *low(r, c) = v.lo;
    }
    void add(size_t r, size_t c, DoubleDouble v) const {
        if constexpr (Wide) set(r, c, get(r, c) + v);
        else *high(r, c) += v.hi;
    }
    // Resta m veces una fila de n elementos de `from` a la que empieza en (r, c).
    void subtract_row(size_t r, size_t c, DoubleDouble m, const Block& from, size_t fr, size_t fc, int n) const {
        const double* __restrict xh = from.high(fr, fc);
        double* __restrict yh = high(r, c);
        if constexpr (!Wide) {
            for (int k = 0; k < n; ++k) yh[k] = multiply_add(-m.hi, xh[k], yh[k]);
        } else {
            const double* __restrict xl = from.low(fr, fc);
            double* __restrict yl = low(r, c);
            for (int k = 0; k < n; ++k) {
                const double p = m.hi * xh[k], e = product_error(m.hi, xh[k], p) + (m.hi * xl[k] + m.lo * xh[k]);
                const DoubleDouble s = two_sum(yh[k], -p), z = quick_sum(s.hi, yl[k] + (s.lo - e));
                yh[k] = z.hi;
                yl[k] = z.lo;
            }
        }
    }
};

// C -= A B. Es donde se va casi todo el tiempo: A y B se copian en franjas para que la memoria se lea seguida, y el
// centro del cálculo suma en un cuadro pequeño que cabe en los registros del procesador.
template <bool Wide>
void subtract_product(int m, int n, int inner, Block<Wide> A, Block<Wide> B, Block<Wide> C, std::vector<double>& work) {
    constexpr int kRows = Wide ? 3 : 4, kCols = Wide ? 4 : 8, kParts = Wide ? 2 : 1;
    if (m <= 0 || n <= 0 || inner <= 0) return;
    const size_t K = size_t(inner), strip = K * kRows * kParts;
    const size_t strips = size_t(m + kRows - 1) / kRows;
    if (work.size() < strips * strip + K * kCols * kParts) work.resize(strips * strip + K * kCols * kParts);
    double *const pa = work.data(), *const pb = pa + strips * strip;
    for (int i = 0; i < m; i += kRows)
        for (int part = 0; part < kParts; ++part) {
            double* q = pa + i / kRows * strip + part * K * kRows;
            for (int r = 0; r < kRows; ++r) {
                const double* from = i + r >= m ? nullptr : part ? A.low(i + r, 0) : A.high(i + r, 0);
                for (size_t k = 0; k < K; ++k) q[k * kRows + r] = from ? from[k] : 0.0;
            }
        }
    for (int j = 0; j < n; j += kCols) {
        const int nc = std::min(kCols, n - j);
        for (int part = 0; part < kParts; ++part)
            for (size_t k = 0; k < K; ++k) {
                const double* from = part ? B.low(k, j) : B.high(k, j);
                double* q = pb + (part * K + k) * kCols;
                for (int c = 0; c < kCols; ++c) q[c] = c < nc ? from[c] : 0.0;
            }
        for (int i = 0; i < m; i += kRows) {
            const int nr = std::min(kRows, m - i);
            const double *a = pa + i / kRows * strip, *b = pb;
            double H[kRows][kCols] = {}, L[kRows][kCols] = {};
            if constexpr (!Wide) {
                for (size_t k = 0; k < K; ++k, a += kRows, b += kCols)
                    for (int r = 0; r < kRows; ++r)
                        for (int c = 0; c < kCols; ++c) H[r][c] = multiply_add(a[r], b[c], H[r][c]);
            } else {
                const double *al = a + K * kRows, *bl = b + K * kCols;
                for (size_t k = 0; k < K; ++k, a += kRows, b += kCols, al += kRows, bl += kCols)
                    for (int r = 0; r < kRows; ++r)
                        for (int c = 0; c < kCols; ++c) {
                            const double p = a[r] * b[c], e = product_error(a[r], b[c], p);
                            const DoubleDouble s = two_sum(H[r][c], p);
                            H[r][c] = s.hi;
                            L[r][c] += s.lo + (e + multiply_add(a[r], bl[c], al[r] * b[c]));
                        }
            }
            for (int r = 0; r < nr; ++r)
                for (int c = 0; c < nc; ++c) C.add(i + r, j + c, -quick_sum(H[r][c], L[r][c]));
        }
    }
}

template <bool Wide>
class GridLU {
public:
    GridLU(int nx, int ny, int b) : nx_(nx), ny_(ny), b_(b) {
        root_ = split(0, nx, 0, ny);
        std::vector<int> place(size_t(nx) * ny, -1);  // en qué lugar del frente está cada nodo
        for (const Front& f : fronts_) {
            number(f, place);
            for (int c : f.child) {
                if (c < 0) continue;
                for (int node : fronts_[c].around) fronts_[c].map.push_back(place[node]);
            }
            forget(f, place);
        }
    }

    // levels: cuántas veces se reparte el trabajo en dos hilos.
    void factorize(const GridMatrix& A, int levels) {
        A_ = &A;
        // Se cambian las unidades de cada incógnita y de cada ecuación, con potencias de 2, que no redondean. Así el
        // pivote de cada incógnita sale de su propia ecuación: u, de Poisson, y los niveles v y w, de la continuidad.
        // Donde casi no hay portadores no da igual: con luz los niveles cambian muchísimo y u casi nada, y despejar uno
        // de la ecuación del otro es restar números enormes. En u, v, w sin escalar, la continuidad depende tanto de u
        // como de v, y Poisson casi no depende de v: su peso es n/N, con N la densidad que mueve el potencial 1 kT. Al
        // medir v en unidades de raíz(N/n), en las dos ecuaciones lo ajeno pesa raíz(n/N).
        unit_.assign(A.size(), 1.0);
        scale_.assign(A.size(), 0.0);
        for (int n = 0; n < A.nodes(); ++n)
            for (int c = 1; c < b_; ++c)
                if (const double ratio = std::abs(A.get(n, GridMatrix::kSelf, 0, 0).hi / A.get(n, GridMatrix::kSelf, 0, c).hi); ratio > 1.0 && ratio < 1e200)
                    unit_[size_t(n) * b_ + c] = std::ldexp(1.0, std::ilogb(ratio) / 2);
        for (int n = 0; n < A.nodes(); ++n)
            for (int r = 0; r < b_; ++r) {
                double m = 0.0;
                for (int side = 0; side < GridMatrix::kSides; ++side)
                    if (const int other = A.neighbor(n, side); other >= 0)
                        for (int c = 0; c < b_; ++c) m = std::max(m, std::abs(A.get(n, side, r, c).hi) * unit_[size_t(other) * b_ + c]);
                if (!(m > 0.0) || !std::isfinite(m)) throw std::runtime_error("matriz singular");
                scale_[size_t(n) * b_ + r] = std::ldexp(1.0, -std::ilogb(m));
            }
        eliminate(root_, levels);
    }

    // Reemplaza b por la solución. Con Wide = false solo valen sus primeras 16 cifras.
    void solve(WideVector& x) const {
        for (size_t i = 0; i < x.size(); ++i) x[i] = {x[i].hi * scale_[i], x[i].lo * scale_[i]};
        WideVector own, around;
        forward(root_, x, own);
        backward(root_, x, own, around);
        for (size_t i = 0; i < x.size(); ++i) x[i] = {x[i].hi * unit_[i], x[i].lo * unit_[i]};
    }

private:
    struct Front {
        std::vector<int> own, around;     // nodos que elimina, y los que quedan a su alrededor
        std::array<int, 2> child{-1, -1};
        std::vector<int> map;             // qué lugar tiene en el frente de arriba cada nodo de `around`
        std::vector<double> top, left;    // factores: las filas propias, y las de alrededor en las columnas propias
        std::vector<double> rest;         // lo que recibe el frente de arriba
        std::vector<int> pivot;
    };
    static constexpr int kLeaf = 16;   // nodos de un rectángulo que ya no se parte
    static constexpr int kPanel = 48;  // columnas que se eliminan juntas

    int split(int i0, int i1, int j0, int j1) {
        Front f;
        const int di = i1 - i0, dj = j1 - j0;
        for (int j = j0; j < j1; ++j) {
            if (i0 > 0) f.around.push_back((i0 - 1) * ny_ + j);
            if (i1 < nx_) f.around.push_back(i1 * ny_ + j);
        }
        for (int i = i0; i < i1; ++i) {
            if (j0 > 0) f.around.push_back(i * ny_ + j0 - 1);
            if (j1 < ny_) f.around.push_back(i * ny_ + j1);
        }
        if (di * dj <= kLeaf || (di < 3 && dj < 3)) {
            for (int i = i0; i < i1; ++i)
                for (int j = j0; j < j1; ++j) f.own.push_back(i * ny_ + j);
        } else if (di >= dj) {
            const int m = i0 + di / 2;
            for (int j = j0; j < j1; ++j) f.own.push_back(m * ny_ + j);
            f.child = {split(i0, m, j0, j1), split(m + 1, i1, j0, j1)};
        } else {
            const int m = j0 + dj / 2;
            for (int i = i0; i < i1; ++i) f.own.push_back(i * ny_ + m);
            f.child = {split(i0, i1, j0, m), split(i0, i1, m + 1, j1)};
        }
        fronts_.push_back(std::move(f));
        return int(fronts_.size()) - 1;
    }
    static void number(const Front& f, std::vector<int>& place) {
        int k = 0;
        for (int n : f.own) place[n] = k++;
        for (int n : f.around) place[n] = k++;
    }
    static void forget(const Front& f, std::vector<int>& place) {
        for (int n : f.own) place[n] = -1;
        for (int n : f.around) place[n] = -1;
    }

    void eliminate(int t, int levels) {
        Front& f = fronts_[t];
        if (levels > 0 && f.child[0] >= 0) {
            auto other = std::async(std::launch::async, [&] { eliminate(f.child[0], levels - 1); });
            eliminate(f.child[1], levels - 1);
            other.get();
        } else {
            for (int c : f.child)
                if (c >= 0) eliminate(c, 0);
        }
        assemble(f);
        factorize(f);
    }

    // Arma la matriz de un frente: las ecuaciones de sus nodos y lo que dejaron los dos rectángulos que separa.
    void assemble(Front& f) {
        const size_t np = f.own.size() * b_, nb = f.around.size() * b_, parts = Wide ? 2 : 1;
        f.top.assign(np * (np + nb) * parts, 0.0);
        f.left.assign(nb * np * parts, 0.0);
        f.rest.assign(nb * nb * parts, 0.0);
        const auto T = Block<Wide>::of(f.top, np, np + nb), L = Block<Wide>::of(f.left, nb, np), S = Block<Wide>::of(f.rest, nb, nb);
        const auto add = [&](size_t r, size_t c, DoubleDouble v) {
            if (r < np) T.add(r, c, v);
            else if (c < np) L.add(r - np, c, v);
            else S.add(r - np, c - np, v);
        };
        // Cada elemento de la matriz entra donde se elimina el primero de sus dos nodos.
        thread_local std::vector<int> place;
        if (place.size() < size_t(nx_) * ny_) place.assign(size_t(nx_) * ny_, -1);
        number(f, place);
        const auto entries = [&](int node, int side, int row, int column) {
            for (int r = 0; r < b_; ++r)
                for (int c = 0; c < b_; ++c) {
                    const DoubleDouble v = A_->get(node, side, r, c);
                    const double s = scale_[size_t(node) * b_ + r] * unit_[size_t(A_->neighbor(node, side)) * b_ + c];
                    if (v.hi != 0.0) add(size_t(row) * b_ + r, size_t(column) * b_ + c, {v.hi * s, v.lo * s});
                }
        };
        for (int node : f.own)
            for (int side = 0; side < GridMatrix::kSides; ++side) {
                const int other = A_->neighbor(node, side);
                if (other < 0 || place[other] < 0) continue;
                entries(node, side, place[node], place[other]);
                if (place[other] >= int(f.own.size())) entries(other, GridMatrix::opposite(side), place[other], place[node]);
            }
        forget(f, place);
        for (int c : f.child) {
            if (c < 0) continue;
            Front& g = fronts_[c];
            const size_t size = g.around.size() * b_;
            const auto G = Block<Wide>::of(g.rest, size, size);
            for (size_t r = 0; r < size; ++r)
                for (size_t k = 0; k < size; ++k)
                    add(size_t(g.map[r / b_]) * b_ + r % b_, size_t(g.map[k / b_]) * b_ + k % b_, G.get(r, k));
            std::vector<double>().swap(g.rest);
        }
    }

    // LU por bloques. El pivote se busca solo entre las filas propias, que son las que ya están completas.
    void factorize(Front& f) {
        const int np = int(f.own.size()) * b_, nb = int(f.around.size()) * b_, n = np + nb;
        const auto T = Block<Wide>::of(f.top, np, n), L = Block<Wide>::of(f.left, nb, np), S = Block<Wide>::of(f.rest, nb, nb);
        thread_local std::vector<double> work;
        const auto quotient = [](DoubleDouble a, DoubleDouble b) { return Wide ? a / b : DoubleDouble{a.hi / b.hi, 0.0}; };
        f.pivot.resize(np);
        for (int k0 = 0; k0 < np; k0 += kPanel) {
            const int k1 = std::min(k0 + kPanel, np);
            for (int k = k0; k < k1; ++k) {
                int p = k;
                for (int r = k + 1; r < np; ++r)
                    if (std::abs(*T.high(r, k)) > std::abs(*T.high(p, k))) p = r;
                f.pivot[k] = p;
                if (p != k) {
                    std::swap_ranges(T.high(k, 0), T.high(k, 0) + n, T.high(p, 0));
                    if constexpr (Wide) std::swap_ranges(T.low(k, 0), T.low(k, 0) + n, T.low(p, 0));
                }
                const DoubleDouble d = T.get(k, k);
                if (d.hi == 0.0 || !std::isfinite(d.hi)) throw std::runtime_error("matriz singular");
                for (int r = k + 1; r < np; ++r) {
                    if (*T.high(r, k) == 0.0) continue;
                    const DoubleDouble m = quotient(T.get(r, k), d);
                    T.set(r, k, m);
                    T.subtract_row(r, k + 1, m, T, k, k + 1, k1 - k - 1);
                }
            }
            for (int k = k0; k < k1; ++k)
                for (int r = k + 1; r < k1; ++r)
                    if (*T.high(r, k) != 0.0) T.subtract_row(r, k1, T.get(r, k), T, k, k1, n - k1);
            if (k1 < np) subtract_product<Wide>(np - k1, n - k1, k1 - k0, T.from(k1, k0), T.from(k0, k1), T.from(k1, k1), work);
            if (nb == 0) continue;
            for (int r = 0; r < nb; ++r)
                for (int k = k0; k < k1; ++k) {
                    if (*L.high(r, k) == 0.0) continue;
                    const DoubleDouble m = quotient(L.get(r, k), T.get(k, k));
                    L.set(r, k, m);
                    L.subtract_row(r, k + 1, m, T, k, k + 1, k1 - k - 1);
                }
            subtract_product<Wide>(nb, np - k1, k1 - k0, L.from(0, k0), T.from(k0, k1), L.from(0, k1), work);
            subtract_product<Wide>(nb, nb, k1 - k0, L.from(0, k0), T.from(k0, np), S, work);
        }
    }

    // s menos el producto de n elementos de una fila de los factores por x
    static DoubleDouble subtract_row_times(DoubleDouble s, const double* hi, const double* lo, const DoubleDouble* x, int n) {
        if constexpr (!Wide) {
            double sum = 0.0;
            for (int i = 0; i < n; ++i) sum = multiply_add(hi[i], x[i].hi, sum);
            return {s.hi - sum, 0.0};
        } else {
            double sum = 0.0, rest = 0.0;
            for (int i = 0; i < n; ++i) {
                const double p = hi[i] * x[i].hi, e = product_error(hi[i], x[i].hi, p) + (hi[i] * x[i].lo + lo[i] * x[i].hi);
                const DoubleDouble t = two_sum(sum, p);
                sum = t.hi;
                rest += t.lo + e;
            }
            return s - quick_sum(sum, rest);
        }
    }
    const double* low(const std::vector<double>& a) const { return Wide ? a.data() + a.size() / 2 : a.data(); }

    void forward(int t, WideVector& x, WideVector& own) const {
        const Front& f = fronts_[t];
        for (int c : f.child)
            if (c >= 0) forward(c, x, own);
        const int np = int(f.own.size()) * b_, nb = int(f.around.size()) * b_;
        const size_t n = size_t(np) + nb;
        const double *T = f.top.data(), *Tl = low(f.top), *L = f.left.data(), *Ll = low(f.left);
        own.resize(np);
        for (int k = 0; k < np; ++k) own[k] = x[size_t(f.own[k / b_]) * b_ + k % b_];
        for (int k = 0; k < np; ++k) std::swap(own[k], own[f.pivot[k]]);
        for (int k = 1; k < np; ++k) own[k] = subtract_row_times(own[k], T + k * n, Tl + k * n, own.data(), k);
        for (int k = 0; k < np; ++k) x[size_t(f.own[k / b_]) * b_ + k % b_] = own[k];
        for (int r = 0; r < nb; ++r) {
            DoubleDouble& y = x[size_t(f.around[r / b_]) * b_ + r % b_];
            y = subtract_row_times(y, L + size_t(r) * np, Ll + size_t(r) * np, own.data(), np);
        }
    }

    void backward(int t, WideVector& x, WideVector& own, WideVector& around) const {
        const Front& f = fronts_[t];
        const int np = int(f.own.size()) * b_, nb = int(f.around.size()) * b_;
        const size_t n = size_t(np) + nb;
        const double *T = f.top.data(), *Tl = low(f.top);
        own.resize(np);
        around.resize(nb);
        for (int k = 0; k < np; ++k) own[k] = x[size_t(f.own[k / b_]) * b_ + k % b_];
        for (int r = 0; r < nb; ++r) around[r] = x[size_t(f.around[r / b_]) * b_ + r % b_];
        for (int k = np - 1; k >= 0; --k) {
            const double *row = T + k * n, *rowl = Tl + k * n;
            DoubleDouble s = subtract_row_times(own[k], row + np, rowl + np, around.data(), nb);
            s = subtract_row_times(s, row + k + 1, rowl + k + 1, own.data() + k + 1, np - k - 1);
            own[k] = Wide ? s / DoubleDouble{row[k], rowl[k]} : DoubleDouble{s.hi / row[k], 0.0};
        }
        for (int k = 0; k < np; ++k) x[size_t(f.own[k / b_]) * b_ + k % b_] = own[k];
        for (int c : f.child)
            if (c >= 0) backward(c, x, own, around);
    }

    int nx_, ny_, b_, root_ = -1;
    std::vector<Front> fronts_;
    std::vector<double> scale_, unit_;  // por ecuación y por incógnita
    const GridMatrix* A_ = nullptr;
};

// Matriz densa y pequeña, factorizada en 32 cifras.
class SmallLU {
public:
    SmallLU() = default;
    SmallLU(int n, WideVector a) : n_(n), a_(std::move(a)), scale_(n), pivot_(n) {
        for (int r = 0; r < n_; ++r) {
            double m = 0.0;
            for (int c = 0; c < n_; ++c) m = std::max(m, std::abs(at(r, c).hi));
            if (!(m > 0.0) || !std::isfinite(m)) throw std::runtime_error("matriz singular");
            scale_[r] = std::ldexp(1.0, -std::ilogb(m));
            for (int c = 0; c < n_; ++c) at(r, c) = {at(r, c).hi * scale_[r], at(r, c).lo * scale_[r]};
        }
        for (int k = 0; k < n_; ++k) {
            int p = k;
            for (int r = k + 1; r < n_; ++r)
                if (std::abs(at(r, k).hi) > std::abs(at(p, k).hi)) p = r;
            pivot_[k] = p;
            if (p != k) std::swap_ranges(&at(k, 0), &at(k, 0) + n_, &at(p, 0));
            if (at(k, k).hi == 0.0 || !std::isfinite(at(k, k).hi)) throw std::runtime_error("matriz singular");
            for (int r = k + 1; r < n_; ++r) {
                const DoubleDouble m = at(r, k) = at(r, k) / at(k, k);
                for (int c = k + 1; c < n_; ++c) at(r, c) = subtract_product(at(r, c), m, at(k, c));
            }
        }
    }
    void solve(WideVector& x) const {
        for (int r = 0; r < n_; ++r) x[r] = {x[r].hi * scale_[r], x[r].lo * scale_[r]};
        for (int k = 0; k < n_; ++k) std::swap(x[k], x[pivot_[k]]);
        for (int r = 1; r < n_; ++r)
            for (int c = 0; c < r; ++c) x[r] = subtract_product(x[r], at(r, c), x[c]);
        for (int r = n_ - 1; r >= 0; --r) {
            for (int c = r + 1; c < n_; ++c) x[r] = subtract_product(x[r], at(r, c), x[c]);
            x[r] = x[r] / at(r, r);
        }
    }

private:
    DoubleDouble& at(int r, int c) { return a_[size_t(r) * n_ + c]; }
    const DoubleDouble& at(int r, int c) const { return a_[size_t(r) * n_ + c]; }
    int n_ = 0;
    WideVector a_;
    std::vector<double> scale_;
    std::vector<int> pivot_;
};

// Balances de portadores por capas, para lo que la factorización no puede ver.
//
// El nivel de una capa aislada por barreras altas depende de fugas que pueden ser 1e-35 veces menores que lo que circula
// por dentro. Buscarlas restando ecuaciones es imposible, aun con 32 cifras. Aquí esa resta se hace a mano. Los electrones
// de una capa son un compartimento y los huecos, otro. En la suma de todas las ecuaciones de un compartimento se cancela
// lo que va de un nodo a otro, y solo queda lo que pasa a los demás compartimentos: por los bordes de la capa, o al
// recombinarse. Si dos están muy unidos y juntos quedan aislados, la que hace falta es la suma de los dos.
//
// Los grupos se forman uniendo cada vez los dos compartimentos o grupos más conectados. De cada unión se usa la suma de
// uno de los dos: en ella manda la conexión más fuerte que le queda. Hay una suma por compartimento, y cada una reemplaza
// a una ecuación.
struct Balances {
    // Lo que pasa de un compartimento a otro.
    struct Link {
        int from, to;
        DoubleDouble flow{};
        double strength = 0.0;  // cuánto cambia con las incógnitas
        std::vector<std::pair<size_t, double>> slope{};  // incógnita y derivada

        void add(DoubleDouble f, double weight) { flow = add_product(flow, f, {weight, 0.0}); }
        void add_slope(size_t unknown, double d) {
            slope.push_back({unknown, d});
            strength += std::abs(d);
        }
        DoubleDouble change(const WideVector& x) const {
            DoubleDouble r{};
            for (const auto& [unknown, d] : slope) r = add_product(r, {d, 0.0}, x[unknown]);
            return r;
        }
    };
    // Primero van los compartimentos con ecuaciones; después, los puntos de paso, como los defectos de una interfaz; y al
    // final, el exterior.
    std::vector<size_t> row;  // la ecuación que se reemplaza en cada compartimento
    int points = 0;
    std::vector<Link> links;
    std::vector<std::vector<int>> sums;  // en cada suma, el signo de cada conexión: 1 si sale del grupo y -1 si entra
    std::vector<std::vector<int>> members;

    int outside() const { return int(row.size()) + points; }
    void clear() {
        for (Link& l : links) {
            l.flow = {};
            l.strength = 0.0;
            l.slope.clear();
        }
    }
    void group() {
        const int equations = int(row.size()), all = outside() + 1;
        std::vector<size_t> order(links.size());
        for (size_t k = 0; k < order.size(); ++k) order[k] = k;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return links[a].strength > links[b].strength; });
        std::vector<int> owner(all);
        for (int c = 0; c < all; ++c) owner[c] = c;
        const auto is_point = [&](int g) { return g >= equations && g < all - 1; };
        sums.clear();
        members.clear();
        for (size_t k : order) {
            // El grupo que queda toma el nombre del exterior si lo contiene; si no, el de un compartimento con ecuaciones.
            int a = owner[links[k].from], b = owner[links[k].to];
            if (a == b) continue;
            if (a == all - 1 || is_point(b)) std::swap(a, b);
            if (!is_point(a)) {
                std::vector<int> inside(equations), sign;
                for (int c = 0; c < equations; ++c) inside[c] = owner[c] == a;
                for (const Link& l : links) sign.push_back((owner[l.from] == a) - (owner[l.to] == a));
                sums.push_back(std::move(sign));
                members.push_back(std::move(inside));
            }
            for (int& g : owner)
                if (g == a) g = b;
        }
    }
    // Las sumas del residuo.
    WideVector totals() const {
        WideVector r;
        for (const auto& sign : sums) {
            r.push_back({});
            for (size_t k = 0; k < links.size(); ++k)
                if (sign[k]) r.back() = sign[k] > 0 ? r.back() + links[k].flow : r.back() - links[k].flow;
        }
        return r;
    }
    // Las de algo que solo entra o sale del exterior, dado por compartimento.
    WideVector totals(const WideVector& each) const {
        WideVector r;
        for (const auto& inside : members) {
            r.push_back({});
            for (size_t c = 0; c < each.size(); ++c)
                if (inside[c]) r.back() = r.back() + each[c];
        }
        return r;
    }
};

// Resuelve A x = b con el método más barato que alcance. Primero, en 16 cifras y corrigiendo con el residuo en 32. Si la
// corrección no funciona, con los balances por capas. Si tampoco, además en 32 cifras.
class GridSolver {
public:
    enum Method { kPlain, kBalances, kWide };
    int levels = 0;           // hilos: 2^levels
    Method first = kPlain;    // por dónde empieza
    std::array<int, 3> used{};  // cuántas factorizaciones se han hecho con cada uno

    // A y los balances no pueden cambiar mientras se resuelva con ellos. Usar los balances modifica algunas filas de A.
    void factorize(GridMatrix& A, const Balances* balances = nullptr) {
        A_ = &A;
        balances_ = balances;
        method_ = std::max(first, last_);
        replaced_ = false;
        prepare();
    }
    // El método que hizo falta para una matriz se usa de entrada en las que siguen, hasta que se llame a esto.
    void forget() { last_ = kPlain; }
    // Para matrices de otro tamaño.
    void reset() {
        lu16_.reset();
        lu32_.reset();
    }

    // totals: las sumas de b en cada grupo.
    WideVector solve(const WideVector& b, const WideVector& totals = {}) {
        for (;;) {
            WideVector x = b;
            for (size_t i = 0; replaced_ && i < balances_->row.size(); ++i) x[balances_->row[i]] = {};
            if (!apply(x)) {
                raise();
                prepare();
                continue;
            }
            if (!replaced_) return x;
            WideVector y = totals;
            for (size_t k = 0; k < balances_->links.size(); ++k) {
                const DoubleDouble change = balances_->links[k].change(x);
                for (size_t s = 0; s < y.size(); ++s)
                    if (const int sign = balances_->sums[s][k]) y[s] = sign > 0 ? y[s] - change : y[s] + change;
            }
            small_.solve(y);
            for (size_t i = 0; i < y.size(); ++i)
                for (size_t k = 0; k < x.size(); ++k) x[k] = add_product(x[k], y[i], shift_[i][k]);
            return x;
        }
    }

private:
    void raise() {
        if (method_ == kWide) throw std::runtime_error("matriz singular");
        method_ = method_ == kPlain && balances_ ? kBalances : kWide;
        last_ = method_;
    }
    void prepare() {
        for (;; raise()) {
            try {
                if (factorize_once()) return;
            } catch (const std::runtime_error&) {
                if (method_ == kWide) throw;
            }
        }
    }
    bool factorize_once() {
        GridMatrix& A = *A_;
        const int b = A.block();
        if (method_ != kPlain && balances_ && !replaced_) {
            for (size_t r : balances_->row) A.fix_row(int(r / b), int(r % b));
            replaced_ = true;
        }
        ++used[method_];
        if (method_ == kWide) {
            lu16_.reset();  // su memoria hace falta para la otra
            if (!lu32_) lu32_ = std::make_unique<GridLU<true>>(A.nx(), A.ny(), b);
            lu32_->factorize(A, levels);
        } else {
            if (!lu16_) lu16_ = std::make_unique<GridLU<false>>(A.nx(), A.ny(), b);
            lu16_->factorize(A, levels);
        }
        if (!replaced_) return true;
        // shift_[i]: cómo responde todo cuando el nivel del compartimento i sube en 1.
        const size_t m = balances_->row.size();
        shift_.assign(m, {});
        WideVector small(m * m);
        for (size_t i = 0; i < m; ++i) {
            shift_[i].assign(A.size(), {});
            shift_[i][balances_->row[i]] = {1.0, 0.0};
            if (!apply(shift_[i])) return false;
            for (size_t k = 0; k < balances_->links.size(); ++k) {
                const DoubleDouble change = balances_->links[k].change(shift_[i]);
                for (size_t s = 0; s < m; ++s)
                    if (const int sign = balances_->sums[s][k]) small[s * m + i] = small[s * m + i] + (sign > 0 ? change : -change);
            }
        }
        small_ = SmallLU(int(m), std::move(small));
        return true;
    }
    // Resuelve con la factorización que haya. En 16 cifras corrige con el residuo hasta que el error sea menor que 1e-12
    // veces la solución, por separado para cada tipo de incógnita. Cada corrección debe ser al menos diez veces menor que
    // la anterior: si no, a la factorización le faltan cifras y devuelve false.
    bool apply(WideVector& x) const {
        if (method_ == kWide) {
            lu32_->solve(x);
            return true;
        }
        const size_t kinds = A_->block();
        const auto size = [&](const WideVector& a) {
            std::array<double, 3> m{};
            for (size_t i = 0; i < a.size(); ++i) m[i % kinds] = std::isfinite(a[i].hi) ? std::max(m[i % kinds], std::abs(a[i].hi)) : INFINITY;
            return m;
        };
        const WideVector b = x;
        lu16_->solve(x);
        std::array<double, 3> before = size(x);
        for (bool first = true;; first = false) {
            WideVector r = A_->residual(b, x);
            lu16_->solve(r);
            for (size_t i = 0; i < x.size(); ++i) x[i] = x[i] + r[i];
            const std::array<double, 3> now = size(r), all = size(x);
            bool done = true;
            for (size_t c = 0; c < kinds; ++c) {
                if (!std::isfinite(all[c])) return false;
                // Si esta corrección fue k veces la anterior, la que sigue será unas k veces esta: es el error que queda.
                const double left = now[c] < before[c] ? now[c] * (now[c] / before[c]) : now[c];
                if (left <= 1e-12 * all[c]) continue;
                if (!first && now[c] > 0.1 * before[c]) return false;
                done = false;
            }
            if (done) return true;
            before = now;
        }
    }

    GridMatrix* A_ = nullptr;
    const Balances* balances_ = nullptr;
    std::unique_ptr<GridLU<false>> lu16_;
    std::unique_ptr<GridLU<true>> lu32_;
    Method method_ = kPlain, last_ = kPlain;
    bool replaced_ = false;  // los balances ya reemplazaron sus ecuaciones en A
    std::vector<WideVector> shift_;
    SmallLU small_;
};

}  // namespace sim1d
