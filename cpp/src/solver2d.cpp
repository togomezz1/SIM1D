// Dos dimensiones: malla, ecuaciones, métodos de Newton y de Gummel, y resultados.
#include "sim1d/solver2d.hpp"

#include <stdexcept>
#include <string>
#include <thread>

#include "sim1d/physics.hpp"

namespace sim1d {

namespace {

double overlap(double a0, double a1, double b0, double b1) { return std::max(0.0, std::min(a1, b1) - std::max(a0, b0)); }

WideVector negative(WideVector a) {
    for (DoubleDouble& x : a) x = -x;
    return a;
}

// Nodos laterales. Los pasos crecen desde cada punto donde algo cambia: el borde de un contacto o de un grano.
std::vector<double> lateral_mesh(double width, const std::vector<double>& focus, const MeshOptions& mesh) {
    const double same = 1e-9 * width;
    const auto fine = [&](double p) { return std::any_of(focus.begin(), focus.end(), [&](double f) { return std::abs(f - p) < same; }); };
    std::vector<double> stops{0.0, width};
    for (double f : focus)
        if (f > same && f < width - same) stops.push_back(f);
    std::sort(stops.begin(), stops.end());
    stops.erase(std::unique(stops.begin(), stops.end(), [&](double a, double b) { return b - a < same; }), stops.end());

    std::vector<double> y{0.0};
    for (size_t k = 0; k + 1 < stops.size(); ++k) {
        const bool here = fine(stops[k]), there = fine(stops[k + 1]);
        const double part = (stops[k + 1] - stops[k]) * (here && there ? 0.5 : 1.0);
        std::vector<double> h, all;
        double sum = 0.0, step = here || there ? mesh.h_min : width;
        while (sum < part) {
            h.push_back(std::min(step, mesh.h_max * width));
            sum += h.back();
            step *= mesh.growth;
        }
        if (here || !there) all = h;
        if (there) all.insert(all.end(), h.rbegin(), h.rend());
        for (double e : all) y.push_back(y.back() + e * part / sum);
        y.back() = stops[k + 1];
    }
    return y;
}

}  // namespace

// ---------------------------------------------------------------- construcción

// El dispositivo que se le da al 1D: con la malla de aquí, y un nodo en cada punta de un borde de grano.
Device Solver2D::prepared(Device d, const Lateral& lat) {
    bool missing = d.left.tunnel || d.right.tunnel;
    for (const Layer& L : d.layers) missing |= L.ions > 0 || L.trap_tunnel;
    for (const Interface& f : d.interfaces) missing |= f.tunnel || f.band_to_band || f.trap_tunnel;
    if (missing) throw std::invalid_argument("en dos dimensiones todavía no hay túnel ni iones móviles");
    d.mesh = lat.depth;
    double x0 = 0.0;
    for (Layer& L : d.layers) {
        for (const Grain& g : lat.grains)
            for (double end : {g.from, g.to})
                if (const double s = (end - x0) / L.thickness; s > 0.0 && s < 1.0) L.kinks.push_back(s);
        std::sort(L.kinks.begin(), L.kinks.end());
        x0 += L.thickness;
    }
    return d;
}

Solver2D::Solver2D(const Device& device, const Lateral& lateral) : lat_(lateral), line_(prepared(device, lateral)) {
    if (!(lat_.width > 0) || !std::isfinite(lat_.width)) throw std::invalid_argument("el ancho debe ser positivo");
    if (lat_.left.empty()) lat_.left = {{0.0, lat_.width, true, true}};
    if (lat_.right.empty()) lat_.right = {{0.0, lat_.width, false, true}};
    check();

    std::vector<double> focus;
    for (const auto* spans : {&lat_.left, &lat_.right})
        for (const Span& s : *spans)
            for (double end : {s.from, s.to})
                if (end > 1e-9 * lat_.width && end < (1.0 - 1e-9) * lat_.width) focus.push_back(end);
    for (const Grain& g : lat_.grains) focus.push_back(g.at);
    y_ = lateral_mesh(lat_.width, focus, lat_.across);
    set_threads(int(std::thread::hardware_concurrency()));
    allocate();

    // Como en 1D: la función de trabajo de un contacto de banda plana es la del semiconductor neutro que toca, y el
    // contacto que la tiene mayor es el lado "p".
    for (int face = 0; face < 2; ++face) {
        const double neutral = -line_.neutral_potential(face ? line_.mat_.back() : line_.mat_.front());
        for (int c = 0; c < 2; ++c) {
            const Contact& contact = c ? device.right : device.left;
            phi_[c][face] = contact.flat_band ? neutral : contact.work_function / line_.Vt_;
        }
    }
    forward_left_ = phi_[0][lat_.left[0].left_face ? 0 : 1] >= phi_[1][lat_.right[0].left_face ? 0 : 1];
    try {
        for (int pass = 0; pass < 5; ++pass) {
            solve_equilibrium();
            if (!split_intervals()) break;
        }
    } catch (const std::runtime_error&) {
        // solve_equilibrium() volverá a fallar, y avisará, cuando lo llame el usuario
    }
}

void Solver2D::check() const {
    const double W = lat_.width, same = 1e-9 * W;
    for (const auto* spans : {&lat_.left, &lat_.right})
        for (const Span& s : *spans)
            if (!(s.from >= -same && s.to <= W + same && s.from < s.to))
                throw std::invalid_argument("un tramo de contacto se sale del ancho o no tiene tamaño");
    for (const Span& a : lat_.left)
        for (const Span& b : lat_.right)
            if (a.left_face == b.left_face && a.from <= b.to + same && b.from <= a.to + same)
                throw std::invalid_argument("los dos contactos se tocan");
    for (const auto* spans : {&lat_.left, &lat_.right})
        for (size_t k = 0; k < spans->size(); ++k)
            for (size_t m = 0; m < k; ++m)
                if (const Span &a = (*spans)[k], &b = (*spans)[m]; a.left_face == b.left_face && a.from < b.to - same && b.from < a.to - same)
                    throw std::invalid_argument("dos tramos de un contacto se montan");
    for (const Grain& g : lat_.grains) {
        if (!(g.at >= 0.0 && g.at <= W && g.from < g.to)) throw std::invalid_argument("un borde de grano está fuera del dispositivo");
        for (const Defect& d : g.defects)
            if (!d.more.empty()) throw std::invalid_argument("los defectos de un borde de grano son de un solo nivel");
    }
}

void Solver2D::set_threads(int count) {
    linear_.levels = 0;
    while (2 << linear_.levels <= std::min(count, 4)) ++linear_.levels;  // con más de 4 casi no se gana
    one_.levels = linear_.levels;
}

// Todo lo que depende de la malla.
void Solver2D::allocate() {
    nx_ = line_.num_nodes();
    ny_ = int(y_.size());
    const size_t N = size_t(nx_) * ny_;
    std::vector<double> edge{0.0};  // bordes de las cajas
    for (int j = 1; j < ny_; ++j) edge.push_back(0.5 * (y_[j - 1] + y_[j]));
    edge.push_back(lat_.width);
    width_.assign(ny_, 0.0);
    for (int j = 0; j < ny_; ++j) width_[j] = edge[j + 1] - edge[j];

    layer_.assign(nx_, 0);
    pieces_.assign(nx_, {});
    for (size_t k = 0; k < line_.iv_.size(); ++k) {
        const Solver::Interval& iv = line_.iv_[k];
        layer_[k + 1] = layer_[k] + (iv.iface >= 0);
        for (int e = 0; e < 2 && iv.iface < 0; ++e) {
            const int mat = e ? iv.mat_r : iv.mat_l, half = int(2 * k) + e;
            std::vector<Piece>& at = pieces_[k + e];
            if (at.empty() || at.back().mat != mat) at.push_back({mat, 0.5 * iv.h, {half, half}, 1});
            else at.back().h += 0.5 * iv.h, at.back().half[1] = half, at.back().count = 2;
        }
    }

    const double same = 1e-9 * lat_.width;
    lit_ = width_;
    for (int face = 0; face < 2; ++face) {
        metal_[face].assign(ny_, -1);
        covered_[face].assign(ny_, 0.0);
        for (int c = 0; c < 2; ++c)
            for (const Span& s : c ? lat_.right : lat_.left) {
                if (s.left_face != (face == 0)) continue;
                for (int j = 0; j < ny_; ++j) {
                    if (y_[j] < s.from - same || y_[j] > s.to + same) continue;
                    const double part = overlap(edge[j], edge[j + 1], s.from, s.to);
                    metal_[face][j] = c;
                    covered_[face][j] += part;
                    if (!s.transparent && lat_.light_from_left == s.left_face) lit_[j] = std::max(0.0, lit_[j] - part);
                }
            }
    }

    traps_.clear();
    sheets_.clear();
    for (const Grain& g : lat_.grains) {
        const int j = int(std::min_element(y_.begin(), y_.end(), [&](double a, double b) { return std::abs(a - g.at) < std::abs(b - g.at); }) - y_.begin());
        const double part = j == 0 || j == ny_ - 1 ? 0.5 : 1.0;  // en un lado de simetría, la otra mitad es del vecino
        int last = -1;
        for (size_t k = 0; k < line_.iv_.size(); ++k) {
            const Solver::Interval& iv = line_.iv_[k];
            for (int e = 0; e < 2 && iv.iface < 0; ++e) {
                const double x0 = line_.x_[k] + 0.5 * e * iv.h, size = overlap(x0, x0 + 0.5 * iv.h, g.from, g.to);
                if (!(size > 0.0)) continue;
                const int mat = e ? iv.mat_r : iv.mat_l;
                if (mat != last) {
                    const Material& m = line_.mat_[mat];
                    traps_.emplace_back();
                    for (const Defect& d : g.defects) {
                        const double Et = d.Et / line_.Vt_;
                        if (d.Nt > 0) traps_.back().push_back({d.charge(0), d.charge(1), d.Nt, d.sigma_n * m.vth_n, d.sigma_p * m.vth_p, m.Nc * std::exp(Et - m.Eg), m.Nv * std::exp(-Et)});
                    }
                    last = mat;
                }
                sheets_.push_back({node(int(k) + e, j), mat, part * size, traps_.size() - 1});
            }
        }
    }
    for (int face = 0; face < 2; ++face) {
        const Surface& s = face ? lat_.right_surface : lat_.left_surface;
        if (!(s.Sn > 0 && s.Sp > 0)) continue;
        const int i = face ? nx_ - 1 : 0, mat = line_.node_mat_[i];
        const double ni = std::sqrt(line_.mat_[mat].ni2);
        traps_.push_back({{0.0, 0.0, 1.0, s.Sn, s.Sp, ni, ni}});
        for (int j = 0; j < ny_; ++j)
            if (const double bare = width_[j] - covered_[face][j]; bare > 1e-9 * width_[j]) sheets_.push_back({node(i, j), mat, bare, traps_.size() - 1});
    }

    u_.assign(N, {});
    v_.assign(N, {});
    w_.assign(N, {});
    rest_.clear();
    share_.assign(N, 0.0);
    G_.assign(2 * line_.iv_.size(), 0.0);
    A_ = GridMatrix(nx_, ny_, 3);
    F_.assign(3 * N, {});
    current_row_.assign(3 * N, 0.0);
    list_links();
    linear_.reset();
    one_.reset();
}

// Parte los intervalos, en las dos direcciones, donde una banda cambia más de max_drop kT en el estado actual. Dice si
// había alguno. El potencial pasa a la malla nueva como punto de partida.
bool Solver2D::split_intervals() {
    bool any = false;
    std::vector<Solver::Interval> iv;
    std::vector<double> x{0.0}, y{0.0};
    std::vector<double> from_i{0.0}, from_j{0.0};  // lugar de cada nodo nuevo en la malla vieja
    for (size_t k = 0; k < line_.iv_.size(); ++k) {
        Solver::Interval part = line_.iv_[k];
        const Material &a = line_.mat_[part.mat_l], &b = line_.mat_[part.mat_r];
        double drop = 0.0;
        for (int j = 0; j < ny_; ++j) {
            const double du = (u_[node(int(k) + 1, j)] - u_[node(int(k), j)]).hi, dc = du + (b.chi - a.chi), dv = dc + (b.Eg - a.Eg);
            drop = std::max({drop, std::abs(du), std::abs(dc), std::abs(dv)});
        }
        const double limit = lat_.depth.max_drop * (part.mat_l == part.mat_r ? 1.0 : 0.5);
        const int m = part.iface >= 0 ? 1 : std::max(1, int(std::ceil(drop / limit)));
        any |= m > 1;
        part.h /= m;
        for (int s = 1; s <= m; ++s) {
            iv.push_back(part);
            x.push_back(line_.x_[k] + (line_.x_[k + 1] - line_.x_[k]) * s / m);
            from_i.push_back(k + double(s) / m);
        }
    }
    for (int j = 0; j + 1 < ny_; ++j) {
        double drop = 0.0;
        for (int i = 0; i < nx_; ++i) drop = std::max(drop, std::abs((u_[node(i, j + 1)] - u_[node(i, j)]).hi));
        const int m = std::max(1, int(std::ceil(drop / lat_.across.max_drop)));
        any |= m > 1;
        for (int s = 1; s <= m; ++s) {
            y.push_back(y_[j] + (y_[j + 1] - y_[j]) * s / m);
            from_j.push_back(j + double(s) / m);
        }
    }
    if (!any) return false;
    WideVector u;
    for (double a : from_i)
        for (double b : from_j) {
            const int i = std::min(int(a), nx_ - 2), j = std::min(int(b), ny_ - 2);
            const double fi = a - i, fj = b - j;
            const auto along = [&](int row) { return u_[node(row, j)].hi * (1.0 - fj) + u_[node(row, j + 1)].hi * fj; };
            u.push_back({along(i) * (1.0 - fi) + along(i + 1) * fi, 0.0});
        }
    line_.iv_ = std::move(iv);
    line_.x_ = std::move(x);
    line_.allocate();
    y_ = std::move(y);
    allocate();
    u_ = std::move(u);
    guess_ = true;
    return true;
}

// ---------------------------------------------------------------- ecuaciones

// Recorre las aristas de la malla con sus flujos: edge(a, b, lado, P, Jn, Jp, peso, cruza), positivos de a hacia b.
// `cruza` dice si la arista pasa de una capa a otra. across(a, b, r, peso) recibe lo que capturan los defectos de una
// interfaz. El peso es el ancho de la arista [cm].
template <int N, class Edge, class Across>
void Solver2D::edges(Edge&& edge, Across&& across) const {
    using T = Fine<N>;
    T u[2], v[2], w[2], P, Jn, Jp;
    const auto load = [&](size_t a, size_t b) {
        const size_t at[2] = {a, b};
        for (int s = 0; s < 2; ++s) {
            u[s] = T::variable(u_[at[s]], 3 * s);
            v[s] = T::variable(v_[at[s]], 3 * s + 1);
            w[s] = T::variable(w_[at[s]], 3 * s + 2);
        }
    };
    for (size_t k = 0; k < line_.iv_.size(); ++k) {
        const Solver::Interval& iv = line_.iv_[k];
        for (int j = 0; j < ny_; ++j) {
            const size_t a = node(int(k), j), b = a + ny_;
            load(a, b);
            line_.fluxes(iv, u, v, w, P, Jn, Jp);
            edge(a, b, GridMatrix::kMoreX, P, Jn, Jp, width_[j], iv.iface >= 0);
            if (iv.iface >= 0 && !line_.iface_[iv.iface].empty()) across(a, b, line_.iface_rates(iv, u, v, w, TimeRule<double>()), width_[j]);
        }
    }
    for (int i = 0; i < nx_; ++i)
        for (const Piece& part : pieces_[i])
            for (int j = 0; j + 1 < ny_; ++j) {
                const Solver::Interval along{0, y_[j + 1] - y_[j], -1, part.mat, part.mat};
                const size_t a = node(i, j);
                load(a, a + 1);
                line_.fluxes(along, u, v, w, P, Jn, Jp);
                edge(a, a + 1, GridMatrix::kMoreY, P, Jn, Jp, part.h, false);
            }
}

// Defectos en un plano: lo que recombinan [1/(cm^2 s)] y su carga [q/cm^2]. Es la misma cuenta de Solver::bulk.
template <class T>
void Solver2D::sheet_rates(const Sheet& s, const T& u, const T& v, const T& w, T& rate, T& rho) const {
    using std::exp;
    using std::expm1;
    const Material& m = line_.mat_[s.mat];
    const T n = line_.electrons(m, u, v), p = line_.holes(m, u, w);
    T gn(1.0), gp(1.0);
    if (line_.dev_.fermi_dirac) {
        gn = exp(log_degeneracy(v + u + m.chi));
        gp = exp(log_degeneracy(-u - m.chi - m.Eg - w));
    }
    const T excess = m.ni2 * expm1(v - w) * gn * gp;
    rate = rho = T(0.0);
    for (const Trap& t : traps_[s.traps]) {
        const T p1 = t.p1 * gp, den = t.cn * (n + t.n1 * gn) + t.cp * (p + p1);
        rate += (t.Nt * t.cn * t.cp) * excess / den;
        if (t.q0 != t.q1) rho += t.Nt * (t.q0 + (t.q1 - t.q0) * (t.cn * n + t.cp * p1) / den);
    }
}

// Qué conexiones hay entre los compartimentos: electrones (2 l) y huecos (2 l + 1) de cada capa l, y los defectos de cada
// interfaz. En ese orden las usa assemble().
void Solver2D::list_links() {
    const int layers = layer_.back() + 1;
    balances_ = {};
    balances_.row.assign(2 * layers, 0);
    balances_.points = layers - 1;
    const auto add = [&](int from, int to) { balances_.links.push_back({from, to}); };
    for (int k = 0; k + 1 < layers; ++k)
        for (int c = 0; c < 2; ++c) add(2 * k + c, 2 * k + 2 + c);  // lo que cruza la interfaz k
    for (int k = 0; k + 1 < layers; ++k)
        for (int side = 0; side < 2; ++side) {  // lo que capturan sus defectos
            add(2 * layers + k, 2 * (k + side));
            add(2 * (k + side) + 1, 2 * layers + k);
        }
    for (int l = 0; l < layers; ++l) add(2 * l + 1, 2 * l);  // lo que se recombina en la capa: un hueco llena un electrón
    for (int c = 0; c < 2 * layers; ++c) add(c, balances_.outside());  // los contactos y, si evoluciona, el tiempo
}

// Sistema de Newton en volúmenes finitos. Las ecuaciones de cada nodo son las del 1D, ahora con cuatro vecinos:
//   U: flujo eléctrico que sale + carga = 0
//   V: Jn que sale - (Rn - G) = 0
//   W: Jp que sale + (Rp - G) = 0
// Se suma en 32 cifras, porque los flujos casi se cancelan. Al mismo tiempo se arman los balances por capas y, con
// `reading`, la corriente y sus derivadas.
void Solver2D::assemble(bool reading) {
    using F3 = Fine<3>;
    A_.clear();
    std::fill(F_.begin(), F_.end(), DoubleDouble{});
    balances_.clear();
    const int layers = layer_.back() + 1;
    const size_t captures = 2 * (layers - 1), pairs = captures + 4 * (layers - 1), outward = pairs + layers;  // ver list_links()
    DoubleDouble current{};
    if (reading) std::fill(current_row_.begin(), current_row_.end(), 0.0);

    // Suma `weight` f a la ecuación `row` del nodo n. Las derivadas de f son respecto a u, v, w de los vecinos `sides`.
    const auto put = [&](size_t n, int row, const auto& f, double weight, std::array<int, 2> sides) {
        F_[3 * n + row] = add_product(F_[3 * n + row], f.v, {weight, 0.0});
        for (int c = 0; c < int(f.d.size()); ++c) A_.add(int(n), sides[c / 3], row, c % 3, weight * f.d[c]);
    };
    // Suma `weight` f a lo que pasa por una conexión. Las derivadas son respecto a los nodos a y b.
    const auto pass = [&](size_t link, const auto& f, double weight, size_t a, size_t b) {
        Balances::Link& l = balances_.links[link];
        l.add(f.v, weight);
        for (int c = 0; c < int(f.d.size()); ++c)
            if (f.d[c] != 0.0) l.add_slope(3 * (c < 3 ? a : b) + c % 3, weight * f.d[c]);
    };
    // Lo mismo con una corriente que se lee en los terminales.
    const auto read = [&](size_t a, size_t b, const auto& f, double weight) {
        current = add_product(current, f.v, {weight, 0.0});
        for (int c = 0; c < 6; ++c) current_row_[3 * (c < 3 ? a : b) + c % 3] += weight * f.d[c];
    };

    edges<6>(
        [&](size_t a, size_t b, int side, const auto& P, const auto& Jn, const auto& Jp, double size, bool crosses) {
            const std::array<int, 2> from_a{GridMatrix::kSelf, side}, from_b{GridMatrix::opposite(side), GridMatrix::kSelf};
            const Fine<6>* f[3] = {&P, &Jn, &Jp};
            for (int row = 0; row < 3; ++row) {
                put(a, row, *f[row], size, from_a);
                put(b, row, *f[row], -size, from_b);
            }
            for (int c = 0; c < 2 && crosses; ++c) pass(2 * layer_[a / ny_] + c, *f[1 + c], size, a, b);
            if (reading) read(a, b, Jn + Jp, size * (share_[a] - share_[b]));
        },
        [&](size_t a, size_t b, const auto& r, double size) {
            const std::array<int, 2> from_a{GridMatrix::kSelf, GridMatrix::kMoreX}, from_b{GridMatrix::kLessX, GridMatrix::kSelf};
            put(a, kU, r.rho, 0.5 * size, from_a);
            put(b, kU, r.rho, 0.5 * size, from_b);
            put(a, kV, r.Un_l, -size, from_a);
            put(b, kV, r.Un_r, -size, from_b);
            put(a, kW, r.Up_l, size, from_a);
            put(b, kW, r.Up_r, size, from_b);
            const size_t first = captures + 4 * layer_[a / ny_];
            pass(first, r.Un_l, size, a, b);
            pass(first + 1, r.Up_l, size, a, b);
            pass(first + 2, r.Un_r, size, a, b);
            pass(first + 3, r.Up_r, size, a, b);
            if (reading) {
                read(a, b, r.Up_l - r.Un_l, size * share_[a]);
                read(a, b, r.Up_r - r.Un_r, size * share_[b]);
            }
        });

    const std::array<int, 2> self{GridMatrix::kSelf, GridMatrix::kSelf};
    std::vector<double> most(2 * layers, -1.0);  // la mayor densidad de cada portador en cada capa
    F3 u, v, w;
    const auto load = [&](size_t n) {
        u = F3::variable(u_[n], 0);
        v = F3::variable(v_[n], 1);
        w = F3::variable(w_[n], 2);
    };
    size_t place = 0;
    for (int i = 0; i < nx_; ++i)
        for (const Piece& part : pieces_[i])
            for (int j = 0; j < ny_; ++j) {
                const size_t n = node(i, j);
                const int layer = layer_[i];
                load(n);
                const auto b = line_.bulk<F3, double>(line_.mat_[part.mat], u, v, w, TimeRule<double>(), 0, nullptr);
                const double box = part.h * width_[j], light = lit_[j] * (G_[part.half[0]] + (part.count > 1 ? G_[part.half[1]] : 0.0));
                const F3 lost = box * (b.un + b.r_rad + b.r_aug) - F3(light);  // en estado estacionario, b.un = b.up
                put(n, kU, b.rho, box, self);
                put(n, kV, lost, -1.0, self);
                put(n, kW, lost, 1.0, self);
                pass(pairs + layer, lost, 1.0, n, n);
                if (pace_ > 0) {  // Euler hacia atrás
                    const F3 dn = b.n - F3(before_[place][0]), dp = b.p - F3(before_[place][1]);
                    put(n, kV, dn, -pace_ * box, self);
                    put(n, kW, dp, pace_ * box, self);
                    pass(outward + 2 * layer, dn, -pace_ * box, n, n);
                    pass(outward + 2 * layer + 1, dp, pace_ * box, n, n);
                    ++place;
                }
                for (int c = 0; c < 2; ++c)
                    if (const double density = (c ? b.p : b.n).v.hi; density > most[2 * layer + c]) {
                        most[2 * layer + c] = density;
                        balances_.row[2 * layer + c] = 3 * n + kV + c;
                    }
            }
    for (const Sheet& s : sheets_) {
        F3 rate, rho;
        load(s.node);
        sheet_rates(s, u, v, w, rate, rho);
        put(s.node, kU, rho, s.size, self);
        put(s.node, kV, rate, -s.size, self);
        put(s.node, kW, rate, s.size, self);
        pass(pairs + layer_[s.node / ny_], rate, s.size, s.node, s.node);
    }
    // Contactos: potencial fijo y recombinación superficial para los portadores, como en 1D.
    for (int face = 0; face < 2; ++face)
        for (int j = 0; j < ny_; ++j) {
            const int c = metal_[face][j], i = face ? nx_ - 1 : 0;
            if (c < 0) continue;
            const size_t n = node(i, j);
            const Contact& contact = c ? line_.dev_.right : line_.dev_.left;
            load(n);
            const F3 out[2] = {contact.Sn * line_.electrons(line_.at(i), u, v) * expm1(efm_[c] - v), -(contact.Sp * line_.holes(line_.at(i), u, w) * expm1(w - efm_[c]))};
            for (int e = 0; e < 2; ++e) {
                put(n, kV + e, out[e], covered_[face][j], self);
                pass(outward + 2 * layer_[i] + e, out[e], covered_[face][j], n, n);
            }
            A_.fix_row(int(n), kU);
            F_[3 * n + kU] = u_[n] + efm_[c] + phi_[c][face];
        }
    balances_.group();
    current_now_ = current.hi;
}

// ---------------------------------------------------------------- corriente

// Una función que vale 1 en el contacto izquierdo, 0 en el derecho y cambia donde hay más resistencia: el voltaje de una
// red de resistencias con la conductividad que tiene ahora cada punto. Sirve para dos cosas:
// - repartir un cambio de voltaje, igual que el 1D reparte el suyo según dx / (Dn n + Dp p);
// - leer la corriente. En estado estacionario la corriente total no tiene fuentes, y la suma de J (s_a - s_b) en todas
//   las aristas da la del contacto con cualquier función que valga 1 en él y 0 en el otro. Con esta pesan las aristas
//   de más resistencia, donde la resta de los niveles tiene menos redondeo.
void Solver2D::update_share() {
    const size_t N = u_.size();
    std::vector<double> s(N);  // Dn n + Dp p, con el material de cada lado
    const auto conductivity = [&](int mat, size_t n) {
        const Material& m = line_.mat_[mat];
        return m.Dn * line_.electrons(m, u_[n].hi, v_[n].hi) + m.Dp * line_.holes(m, u_[n].hi, w_[n].hi);
    };
    const auto link = [](double size, double h, double a, double b) { return size / (0.5 * h / a + 0.5 * h / b); };
    std::vector<double> down(N, 0.0), along(N, 0.0);  // conductancia hacia el nodo siguiente en x y en y
    double largest = 0.0;
    for (size_t k = 0; k < line_.iv_.size(); ++k) {
        const Solver::Interval& iv = line_.iv_[k];
        for (int j = 0; j < ny_ && iv.iface < 0; ++j) {
            const size_t a = node(int(k), j), b = a + ny_;
            down[a] = link(width_[j], iv.h, conductivity(iv.mat_l, a), conductivity(iv.mat_r, b));
            largest = std::max(largest, down[a]);
        }
    }
    for (int i = 0; i < nx_; ++i)
        for (const Piece& part : pieces_[i]) {
            for (int j = 0; j < ny_; ++j) s[j] = conductivity(part.mat, node(i, j));
            for (int j = 0; j + 1 < ny_; ++j) {
                along[node(i, j)] += link(part.h, y_[j + 1] - y_[j], s[j], s[j + 1]);
                largest = std::max(largest, along[node(i, j)]);
            }
        }
    // Entre los dos lados de una interfaz el potencial no puede saltar: ahí la resistencia es casi cero.
    for (size_t k = 0; k < line_.iv_.size(); ++k)
        for (int j = 0; j < ny_ && line_.iv_[k].iface >= 0; ++j) {
            const size_t a = node(int(k), j);
            down[a] = 1e3 * (down[a - ny_] + down[a + ny_]);
        }

    // Una capa sin portadores aísla del todo. Con esta conductancia mínima lo hace, y el sistema todavía se puede resolver.
    const double least = 1e-24 * largest;
    GridMatrix M(nx_, ny_, 1);
    WideVector x(N);
    for (size_t a = 0; a < N; ++a)
        for (const int side : {GridMatrix::kMoreX, GridMatrix::kMoreY}) {
            const int b = M.neighbor(int(a), side);
            if (b < 0) continue;
            const double g = std::max(least, side == GridMatrix::kMoreX ? down[a] : along[a]);
            M.add(int(a), GridMatrix::kSelf, 0, 0, g);
            M.add(b, GridMatrix::kSelf, 0, 0, g);
            M.add(int(a), side, 0, 0, -g);
            M.add(b, GridMatrix::opposite(side), 0, 0, -g);
        }
    for (int face = 0; face < 2; ++face)
        for (int j = 0; j < ny_; ++j)
            if (const int c = metal_[face][j]; c >= 0) {
                const size_t n = node(face ? nx_ - 1 : 0, j);
                M.fix_row(int(n), 0);
                x[n] = {c ? 0.0 : 1.0, 0.0};
            }
    GridLU<true> lu(nx_, ny_, 1);
    lu.factorize(M, linear_.levels);
    lu.solve(x);
    for (size_t n = 0; n < N; ++n) share_[n] = std::clamp(x[n].hi, 0.0, 1.0);
}

// Corriente/q que entra por el contacto izquierdo y sale por el derecho, por unidad de largo [1/(cm s)].
double Solver2D::terminal_current() const {
    DoubleDouble I{};
    edges<0>([&](size_t a, size_t b, int, const auto&, const auto& Jn, const auto& Jp, double size, bool) { I = add_product(I, Jn.v + Jp.v, {size * (share_[a] - share_[b]), 0.0}); },
             [&](size_t a, size_t b, const auto& r, double size) {
                 I = add_product(I, r.Up_l.v - r.Un_l.v, {size * share_[a], 0.0});
                 I = add_product(I, r.Up_r.v - r.Un_r.v, {size * share_[b], 0.0});
             });
    return I.hi;
}

double Solver2D::current() const { return (forward_left_ ? kQ : -kQ) * terminal_current() / lat_.width + Gsh_ * V_; }

double Solver2D::current_nonuniformity() const {
    WideVector out(u_.size());  // corriente total que sale de cada nodo: cero, salvo en los contactos
    edges<0>([&](size_t a, size_t b, int, const auto&, const auto& Jn, const auto& Jp, double size, bool) {
                 out[a] = add_product(out[a], Jn.v + Jp.v, {size, 0.0});
                 out[b] = add_product(out[b], Jn.v + Jp.v, {-size, 0.0});
             },
             [&](size_t a, size_t b, const auto& r, double size) {
                 out[a] = add_product(out[a], r.Up_l.v - r.Un_l.v, {size, 0.0});
                 out[b] = add_product(out[b], r.Up_r.v - r.Un_r.v, {size, 0.0});
             });
    double sum = 0.0;
    for (int i = 0; i < nx_; ++i)
        for (int j = 0; j < ny_; ++j) {
            const bool metal = (i == 0 && metal_[0][j] >= 0) || (i == nx_ - 1 && metal_[1][j] >= 0);
            if (!metal) sum += std::abs(out[node(i, j)].hi);
        }
    return kQ * sum / lat_.width;
}

double Solver2D::photogenerated_current() const {
    double pairs = 0.0, lit = 0.0;
    for (double g : G_) pairs += g;
    for (double w : lit_) lit += w;
    return kQ * pairs * lit / lat_.width;
}

double Solver2D::built_in_voltage() const {
    return std::abs(phi_[0][lat_.left[0].left_face ? 0 : 1] - phi_[1][lat_.right[0].left_face ? 0 : 1]) * line_.Vt_;
}

// ---------------------------------------------------------------- iteraciones

// Resuelve una sola de las tres ecuaciones, con lo demás fijo: los pasos del método de Gummel. Devuelve el mayor cambio.
double Solver2D::step_one(int variable) {
    assemble();
    const size_t N = u_.size();
    GridMatrix M(nx_, ny_, 1);
    WideVector b(N);
    for (size_t n = 0; n < N; ++n) {
        for (int side = 0; side < GridMatrix::kSides; ++side) M.set(int(n), side, 0, 0, A_.get(int(n), side, variable, variable));
        b[n] = -F_[3 * n + variable];
    }
    if (variable == kU) {
        one_.factorize(M);
        b = one_.solve(b);
    } else {
        // Un solo portador: los demás compartimentos son el exterior.
        Balances own;
        const int layers = layer_.back() + 1, carrier = variable - kV;
        const auto place = [&](int c) { return c < 2 * layers && c % 2 == carrier ? c / 2 : layers; };
        for (int l = 0; l < layers; ++l) own.row.push_back(balances_.row[2 * l + carrier] / 3);
        for (const Balances::Link& l : balances_.links) {
            if (place(l.from) == place(l.to)) continue;
            own.links.push_back({place(l.from), place(l.to), l.flow});
            for (const auto& [unknown, d] : l.slope)
                if (int(unknown % 3) == variable) own.links.back().add_slope(unknown / 3, d);
        }
        own.group();
        one_.factorize(M, &own);
        b = one_.solve(b, negative(own.totals()));
    }
    double change = 0.0;
    for (size_t n = 0; n < N; ++n) {
        if (variable == kU) {
            const double step = std::clamp(b[n].hi, -2.0, 2.0);
            if (!std::isfinite(step)) throw std::runtime_error("Poisson produjo valores no finitos");
            u_[n] = u_[n] + step;
            change = std::max(change, std::abs(step));
        } else {  // la continuidad es lineal en la densidad: n_nuevo = n (1 + dv)
            const double sign = variable == kV ? 1.0 : -1.0, rel = sign * b[n].hi;
            const double ln = rel > -0.99 ? std::log1p(rel) : std::log(0.01);
            if (!std::isfinite(ln)) throw std::runtime_error("la continuidad produjo valores no finitos");
            DoubleDouble& level = (variable == kV ? v_ : w_)[n];
            level = level + sign * ln;
            change = std::max(change, std::abs(ln));
        }
    }
    return change;
}

void Solver2D::gummel(int iterations) {
    for (int it = 0; it < iterations; ++it) {
        for (int k = 0; k < 20 && step_one(kU) >= 1e-3; ++k) {
        }
        const double dn = step_one(kV), dp = step_one(kW);
        if (std::max(dn, dp) < 1e-2) break;
    }
}

// Menos la derivada del residuo respecto al voltaje del dispositivo [1/V].
WideVector Solver2D::voltage_column() const {
    WideVector e(F_.size());
    const int c = forward_left_ ? 0 : 1;
    const Contact& contact = c ? line_.dev_.right : line_.dev_.left;
    for (int face = 0; face < 2; ++face)
        for (int j = 0; j < ny_; ++j) {
            if (metal_[face][j] != c) continue;
            const int i = face ? nx_ - 1 : 0;
            const size_t n = node(i, j);
            const double size = covered_[face][j] / line_.Vt_;
            e[3 * n + kU].hi = 1.0 / line_.Vt_;
            e[3 * n + kV].hi = size * contact.Sn * line_.electrons(line_.at(i), u_[n].hi, v_[n].hi) * std::exp(efm_[c] - v_[n].hi);
            e[3 * n + kW].hi = size * contact.Sp * line_.holes(line_.at(i), u_[n].hi, w_[n].hi) * std::exp(w_[n].hi - efm_[c]);
        }
    return e;
}

// Newton acoplado, con el mismo paso amortiguado del 1D. Sin `insist` se rinde si da vueltas lejos de la solución: es más
// rápido cuando todavía queda otro punto de partida por probar.
bool Solver2D::newton(int max_it, bool insist) {
    constexpr double tol = 1e-7;
    const size_t N = u_.size();
    double before = 1e300;  // cambio en la iteración anterior
    double least = 1e300;   // el menor cambio del potencial hasta ahora
    int lost = 0;           // cuántas veces no ha bajado de ese, estando lejos
    for (int it = 0; it < max_it; ++it) {
        ++iterations_;
        assemble(circuit_.on);
        linear_.factorize(A_, &balances_);
        WideVector d = linear_.solve(negative(F_), negative(balances_.totals()));

        double dV = 0.0;
        if (circuit_.on) {  // con una resistencia en serie, el voltaje del dispositivo es una incógnita más
            const auto response = [&](const WideVector& x) {
                double I = 0.0;
                for (size_t i = 0; i < x.size(); ++i) I += current_row_[i] * x[i].hi;
                return (forward_left_ ? kQ : -kQ) * I / lat_.width;
            };
            WideVector e = voltage_column(), each(balances_.row.size());
            for (size_t i = 0; i < e.size(); ++i)
                if (i % 3 != kU && e[i].hi != 0.0) {
                    DoubleDouble& s = each[2 * layer_[i / 3 / ny_] + i % 3 - kV];
                    s = s + e[i];
                }
            e = linear_.solve(e, balances_.totals(each));
            const double J = (forward_left_ ? kQ : -kQ) * current_now_ / lat_.width + response(d);
            dV = (circuit_.gamma - circuit_.alpha * V_ - circuit_.beta * J) / (circuit_.alpha + circuit_.beta * response(e));
            for (size_t i = 0; i < d.size(); ++i) d[i] = add_product(d[i], {dV, 0.0}, e[i]);
        }

        double du = 0.0;
        for (size_t n = 0; n < N; ++n) du = std::max(du, std::isfinite(d[3 * n].hi) ? std::abs(d[3 * n].hi) : 1e300);
        if (du > 1e4) return false;  // divergió: no insistir
        if (du < least) least = du;
        else if (du > 4.0 && ++lost > 4 && !insist) return false;
        const double t = du > 4.0 ? 4.0 / du : 1.0;
        // Paso en densidades, siempre positivas. Los pasos muy pequeños ya son lineales, y así conservan las 32 cifras.
        const auto step = [&](DoubleDouble su, DoubleDouble q, double sign) {
            const double r = sign * (su.hi + t * q.hi);
            if (t == 1.0 && std::abs(r) < 1e-6 && std::abs(su.hi) < 1e-6) return q;
            return DoubleDouble{sign * (r > -0.95 ? std::log1p(r) : std::log(0.05)), 0.0} - su;
        };
        double change = du;
        for (size_t n = 0; n < N; ++n) {
            const DoubleDouble su = t == 1.0 ? d[3 * n + kU] : DoubleDouble{t * d[3 * n + kU].hi, 0.0};
            const DoubleDouble sv = step(su, d[3 * n + kV], 1.0), sw = step(su, d[3 * n + kW], -1.0);
            if (!std::isfinite(sv.hi) || !std::isfinite(sw.hi)) return false;
            u_[n] = u_[n] + su;
            v_[n] = v_[n] + sv;
            w_[n] = w_[n] + sw;
            change = std::max({change, std::abs(sv.hi), std::abs(sw.hi)});
        }
        if (dV != 0.0) set_contacts(V_ + t * dV);
        const bool rounding = change < 1e-5 && change > 0.5 * before;  // como en 1D: ya no baja más
        before = change;
        if (t < 1.0 || !(change < tol || rounding)) continue;
        // Para que la corriente se conserve pueden hacer falta más cifras: con voltajes pequeños la mueven diferencias
        // diminutas entre los niveles.
        if (rounding || change < 1e-12 || pace_ > 0 || current_nonuniformity() < 1e-7 * kQ * std::abs(terminal_current()) / lat_.width) return true;
    }
    return false;
}

void Solver2D::restore(const State& s) {
    u_ = s.u;
    v_ = s.v;
    w_ = s.w;
    set_contacts(s.V);
}

bool Solver2D::attempt() {
    const State start = state();
    for (bool prepare : {false, true}) {
        try {
            if (prepare) gummel(30);
            if (newton(prepare ? 60 : 40, prepare)) {
                update_share();
                return true;
            }
        } catch (const std::runtime_error&) {
        }
        restore(start);
    }
    return false;
}

std::vector<std::array<double, 2>> Solver2D::densities() const {
    std::vector<std::array<double, 2>> r;
    for (int i = 0; i < nx_; ++i)
        for (const Piece& part : pieces_[i])
            for (int j = 0; j < ny_; ++j) {
                const Material& m = line_.mat_[part.mat];
                const size_t n = node(i, j);
                r.push_back({line_.electrons(m, u_[n].hi, v_[n].hi), line_.holes(m, u_[n].hi, w_[n].hi)});
            }
    return r;
}

// Deja evolucionar el dispositivo, con los contactos como están, hasta que casi no cambie. Es lo que hace el 1D: pasos
// de Euler hacia atrás cada vez más largos. Los defectos siguen a las densidades sin demora, porque importa a dónde
// llega y no el camino.
void Solver2D::relax() {
    double dt = 1e-13;
    for (int step = 0; step < 100 && dt > 1e-20 && dt < 1e3; ++step) {
        const State here = state();
        before_ = densities();
        pace_ = 1.0 / dt;
        bool ok = false;
        try {
            ok = newton(20);
        } catch (const std::runtime_error&) {
        }
        if (!ok) restore(here);
        dt *= ok ? 5.0 : 0.1;
    }
    pace_ = 0.0;
}

// El potencial de cada punto cambia entre lo que cambian los dos contactos. Si en alguno se sale más de 1 kT, Newton
// cayó en otra solución.
bool Solver2D::jumped(const State& from) const {
    const double change = (V_ - from.V) / line_.Vt_, least = std::min(change, 0.0) - 1.0, most = std::max(change, 0.0) + 1.0;
    for (size_t n = 0; n < u_.size(); ++n)
        if (const double du = (u_[n] - from.u[n]).hi; du < least || du > most) return true;
    return false;
}

// ---------------------------------------------------------------- operación

void Solver2D::set_contacts(double V) {
    V_ = V;
    efm_ = forward_left_ ? std::array<double, 2>{-V / line_.Vt_, 0.0} : std::array<double, 2>{0.0, -V / line_.Vt_};
}

// Cambia el voltaje y da el punto de partida para Newton: el cambio cae donde hay más resistencia.
void Solver2D::apply_bias(double V) {
    const std::array<double, 2> old = efm_;
    set_contacts(V);
    const double left = efm_[0] - old[0], right = efm_[1] - old[1];
    for (size_t n = 0; n < u_.size(); ++n) {
        const double shift = right + (left - right) * share_[n];
        u_[n] = u_[n] + -shift;
        v_[n] = v_[n] + shift;
        w_[n] = w_[n] + shift;
    }
}

void Solver2D::connect(double V) {
    circuit_.on = Rs_ > 0;
    if (!circuit_.on) return apply_bias(V);
    circuit_.alpha = 1.0 + Rs_ * Gsh_;
    circuit_.beta = Rs_;
    circuit_.gamma = V;
}

void Solver2D::set_generation(const std::vector<double>& per_half_box) {
    if (per_half_box.size() != G_.size()) throw std::invalid_argument("la generación va por media caja");
    G_ = per_half_box;
    settled_ = false;
}

void Solver2D::solve_equilibrium() {
    iterations_ = 0;
    set_dark();
    set_contacts(0.0);
    circuit_.on = false;
    std::fill(v_.begin(), v_.end(), DoubleDouble{});
    std::fill(w_.begin(), w_.end(), DoubleDouble{});
    if (rest_.empty()) {
        if (!guess_) {
            line_.solve_equilibrium();
            for (size_t n = 0; n < u_.size(); ++n) u_[n] = {line_.u_[n / ny_], 0.0};
        }
        guess_ = false;
        bool done = false;
        for (int it = 0; it < 400 && !done; ++it) done = step_one(kU) < 1e-10;
        if (!done) throw std::runtime_error("Poisson no convergió en equilibrio");
        rest_ = u_;
    }
    u_ = rest_;
    update_share();
    settled_ = true;
}

bool Solver2D::reach(double V) {
    constexpr double max_step = 0.1;  // [V]
    double done = voltage(), step = max_step;
    if (!settled_) {  // cambió la luz o el circuito: primero se resuelve en el voltaje donde está
        connect(done);
        if (!attempt()) {
            relax();
            if (!attempt()) return false;
        }
        settled_ = true;
    }
    while (done != V) {
        const State start = state();
        const auto advance = [&](double limit) { return std::abs(V - done) <= limit ? V : done + std::copysign(limit, V - done); };
        double next = advance(step);
        connect(next);
        bool ok = attempt() && !jumped(start);
        if (!ok) {
            restore(start);
            step *= 0.5;
            if (step >= 1e-4) continue;
            // No hay solución vecina: se deja que el dispositivo evolucione hasta la otra.
            step = 0.01;
            next = advance(step);
            connect(next);
            relax();
            ok = attempt();
        }
        if (!ok) {
            restore(start);
            return false;
        }
        done = next;
        step = std::min(2.0 * step, max_step);
    }
    return true;
}

void Solver2D::solve(double V) {
    iterations_ = 0;
    linear_.forget();
    one_.forget();
    if (!reach(V)) throw std::runtime_error("no se logró convergencia cerca de V = " + std::to_string(voltage()) + " V");
}

// ---------------------------------------------------------------- resultados

std::vector<double> Solver2D::quantum_efficiency(const std::vector<double>& absorbed) {
    const size_t M = G_.size();
    if (absorbed.size() % M) throw std::invalid_argument("la absorción va por media caja");
    if (!settled_) throw std::runtime_error("la eficiencia cuántica se calcula sobre un estado estacionario");
    assemble(true);
    linear_.factorize(A_, &balances_);
    std::vector<double> qe(absorbed.size() / M);
    for (size_t k = 0; k < qe.size(); ++k) {
        // F(x, G) = 0  =>  A dx = -dF/dG dG
        WideVector b(F_.size()), each(balances_.row.size());
        for (int i = 0; i < nx_; ++i)
            for (const Piece& part : pieces_[i]) {
                const double pairs = absorbed[k * M + part.half[0]] + (part.count > 1 ? absorbed[k * M + part.half[1]] : 0.0);
                for (int j = 0; j < ny_; ++j)
                    for (int c = 0; c < 2; ++c) {
                        const double light = (c ? 1.0 : -1.0) * lit_[j] * pairs;
                        DoubleDouble &at = b[3 * node(i, j) + kV + c], &all = each[2 * layer_[i] + c];
                        at = at + light;
                        all = all + light;
                    }
            }
        b = linear_.solve(b, balances_.totals(each));
        DoubleDouble I{};
        for (size_t i = 0; i < b.size(); ++i) I = add_product(I, {current_row_[i], 0.0}, b[i]);
        qe[k] = (forward_left_ ? -1.0 : 1.0) * I.hi / lat_.width;
    }
    return qe;
}

Map Solver2D::profile() const {
    const size_t N = u_.size();
    const double Vt = line_.Vt_;
    Map r;
    r.x = line_.x_;
    r.y = y_;
    for (auto* a : {&r.Ec, &r.Ev, &r.EFn, &r.EFp, &r.n, &r.p, &r.rho, &r.R_srh, &r.R_rad, &r.R_aug, &r.G, &r.field, &r.field_y, &r.Jn, &r.Jp, &r.Jn_y, &r.Jp_y})
        a->assign(N, 0.0);
    // En un nodo con dos materiales, el promedio según el tamaño de cada parte.
    for (int i = 0; i < nx_; ++i) {
        double total = 0.0;
        for (const Piece& part : pieces_[i]) total += part.h;
        for (const Piece& part : pieces_[i])
            for (int j = 0; j < ny_; ++j) {
                const size_t n = node(i, j);
                const Material& m = line_.mat_[part.mat];
                const auto b = line_.bulk<double, double>(m, u_[n].hi, v_[n].hi, w_[n].hi, TimeRule<double>(), 0, nullptr);
                const double f = part.h / total;
                r.Ec[n] += f * (-u_[n].hi - m.chi) * Vt;
                r.Ev[n] += f * (-u_[n].hi - m.chi - m.Eg) * Vt;
                r.n[n] += f * b.n;
                r.p[n] += f * b.p;
                r.rho[n] += f * b.rho;
                r.R_srh[n] += f * b.un;
                r.R_rad[n] += f * b.r_rad;
                r.R_aug[n] += f * b.r_aug;
                r.G[n] += lit_[j] / width_[j] * (G_[part.half[0]] + (part.count > 1 ? G_[part.half[1]] : 0.0)) / total;
            }
    }
    // Las corrientes y el campo están en las aristas: en cada nodo, el promedio de las que llegan de cada lado. Las
    // que cruzan una interfaz no cuentan, porque cada cara debe mostrar lo de su propia capa.
    std::vector<double> size_x(N, 0.0), size_y(N, 0.0);
    std::vector<double> through(N, 0.0), out(N, 0.0);  // corriente que pasa al nodo que sigue en x, y la que sale de cada uno
    edges<0>([&](size_t a, size_t b, int side, const auto&, const auto& Jn, const auto& Jp, double size, bool crosses) {
                 if (crosses) return;
                 const bool x = side == GridMatrix::kMoreX;
                 const double total = size * kQ * (Jn.v + Jp.v).hi;
                 if (x) through[a] = total;
                 out[a] += total;
                 out[b] -= total;
                 const size_t i = a / ny_, j = a % ny_;
                 const double h = x ? line_.iv_[i].h : y_[j + 1] - y_[j], F = -(u_[b] - u_[a]).hi / h * Vt;
                 for (size_t n : {a, b}) {
                     (x ? r.field : r.field_y)[n] += size * F;
                     (x ? r.Jn : r.Jn_y)[n] += size * kQ * Jn.v.hi;
                     (x ? r.Jp : r.Jp_y)[n] += size * kQ * Jp.v.hi;
                     (x ? size_x : size_y)[n] += size;
                 }
             },
             [](size_t, size_t, const auto&, double) {});
    for (size_t n = 0; n < N; ++n) {
        r.EFn[n] = v_[n].hi * Vt;
        r.EFp[n] = w_[n].hi * Vt;
        for (auto* a : {&r.field, &r.Jn, &r.Jp})
            if (size_x[n] > 0) (*a)[n] /= size_x[n];
        const size_t j = n % ny_;
        const bool side = j == 0 || int(j) == ny_ - 1;  // nada cruza un lado de simetría
        for (auto* a : {&r.field_y, &r.Jn_y, &r.Jp_y}) (*a)[n] = side ? 0.0 : (*a)[n] / size_y[n];
    }
    // Las líneas de corriente: a lo ancho se suma lo que cruza un plano. Entre dos nodos hay un plano, y a cada nodo le
    // toca el promedio de los dos vecinos que estén en su capa. En las caras se suma lo que entra o sale por el metal.
    r.flow.assign(N, 0.0);
    for (int i = 0; i < nx_; ++i) {
        const bool face = i == 0 || i == nx_ - 1;
        const double behind = i > 0 && line_.iv_[i - 1].iface < 0 ? line_.iv_[i - 1].h : 0.0, ahead = !face && line_.iv_[i].iface < 0 ? line_.iv_[i].h : 0.0;
        const double f = behind > 0 && ahead > 0 ? ahead / (behind + ahead) : double(behind > 0);  // el más cercano pesa más
        double before = 0.0;
        for (int j = 0; j < ny_; ++j) {
            const size_t n = node(i, j);
            const double metal = metal_[i ? 1 : 0][j] >= 0 ? (i ? -out[n] : out[n]) : 0.0;
            const double here = face ? metal : f * through[n - ny_] + (1.0 - f) * through[n];
            const double start = j ? 0.5 * (y_[j - 1] + y_[j]) : 0.0;  // donde empieza la caja del nodo
            r.flow[n] = before + here * (y_[j] - start) / width_[j];
            before += here;
        }
    }
    return r;
}

}  // namespace sim1d
