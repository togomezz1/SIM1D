// Túnel en la aproximación WKB: portadores que cruzan una barrera sin pasar por encima.
//
// Un portador de energía E desaparece donde la barrera empieza y reaparece en el nodo donde la
// banda vuelve a bajar hasta E. Cada pareja de puntos es un canal, y su intensidad sale de
// sumar sobre energías la probabilidad de paso
//   exp(-2 int k dx),  k = sqrt(2 m (B - E)) / hbar,
// con B el borde de la banda, recto entre nodos. Las intensidades se recalculan en cada
// iteración de Newton con el potencial de ese momento, y follow_barriers() añade a la solución
// de cada sistema lineal cómo cambian con él.
#include "sim1d/physics.hpp"

#include <limits>

namespace sim1d {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

// Integra f entre a y b en tramos de medio kT, con tres puntos de Gauss en cada uno.
template <class F>
double integrate(double a, double b, F f) {
    const int n = std::max(1, int(std::ceil(2.0 * (b - a))));
    const double h = (b - a) / n, s = std::sqrt(0.15) * h;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double mid = a + (i + 0.5) * h;
        sum += 5.0 * f(mid - s) + 8.0 * f(mid) + 5.0 * f(mid + s);
    }
    return sum * h / 18.0;
}

}  // namespace

// Altura de la banda para el portador [kT]: Ec para electrones y -Ev para huecos.
double Solver::band_edge(int node, int band) const {
    const Material& m = at(node);
    return band == kV ? -u_[node] - m.chi : u_[node] + m.chi + m.Eg;
}

// Nodos por donde puede salir a la banda un portador que está justo antes de `start`, y las
// energías con que sale por cada uno, de mayor a menor.
std::vector<Solver::Exit> Solver::exits(int start, int dir, int band, bool cross_marked) const {
    double lowest = band_edge(start, band);
    std::vector<Exit> r{{start, lowest, kInf}};
    for (int i = start + dir; i >= 0 && i < num_nodes(); i += dir) {
        const Interval& iv = iv_[std::min(i, i - dir)];
        if (iv.iface >= 0 && !cross_marked && dev_.interfaces[iv.iface].tunnel) break;
        const double edge = band_edge(i, band);
        if (edge >= lowest) continue;
        r.push_back({i, edge, lowest});
        lowest = edge;
    }
    return r;
}

// Bordes de la banda desde el nodo `start` hasta el nodo `end`.
std::vector<double> Solver::path(int start, int dir, int band, int end) const {
    std::vector<double> r;
    for (int i = start; i != end + dir; i += dir) r.push_back(band_edge(i, band));
    return r;
}

// Integral de sqrt(B - E) dx desde `start` hasta donde la banda, de bordes `edges`, baja a E [cm kT^(1/2)].
double Solver::barrier(int start, int dir, const std::vector<double>& edges, double E) const {
    double sum = 0.0, b0 = edges[0] - E;
    for (size_t k = 1; b0 > 0 && k < edges.size(); ++k) {
        const int i = start + dir * int(k);
        const Interval& iv = iv_[std::min(i, i - dir)];
        const double b1 = edges[k] - E, h = iv.iface >= 0 ? 0.0 : iv.h;
        const double r0 = std::sqrt(b0), r1 = b1 > 0 ? std::sqrt(b1) : 0.0;
        sum += b1 > 0 ? h * (b0 + r0 * r1 + b1) / (r0 + r1) : h * b0 * r0 / (b0 - b1);
        b0 = b1;
    }
    return sum * 2.0 / 3.0;
}

// Túnel dentro de una banda a través de la barrera que hay entre los nodos `left` y `right`.
// Uno de los dos puede ser un metal (-1 o num_nodes()), que tiene estados a cualquier energía.
void Solver::add_intraband(int left, int right, int band, double prefactor, double mass) {
    const int N = num_nodes();
    const bool metal = left < 0 || right >= N;
    // Una barrera formada por una capa entera toca dos interfaces: solo se cuenta desde la izquierda.
    const auto L = left < 0 ? std::vector<Exit>{{left, -kInf, kInf}} : exits(left, -1, band, metal);
    const auto R = right >= N ? std::vector<Exit>{{right, -kInf, kInf}} : exits(right, +1, band, true);
    const double top = std::max(L[0].low, R[0].low);
    const double scale = 2.0 * kWave * std::sqrt(mass * Vt_);
    const std::vector<double> to_left = left < 0 ? std::vector<double>() : path(left, -1, band, L.back().node);
    const std::vector<double> to_right = right >= N ? std::vector<double>() : path(right, +1, band, R.back().node);
    const auto action = [&](double E) {
        return scale * ((left < 0 ? 0.0 : barrier(left, -1, to_left, E)) + (right >= N ? 0.0 : barrier(right, +1, to_right, E)));
    };
    // A menos de 2 kT de la cima el portador no salta: llega por deriva y difusión hasta la
    // interfaz, y el túnel solo le facilita cruzarla. Es el mínimo de SCAPS-1D, con un paso gradual.
    const auto far = [&](const Exit& e) { return std::clamp(2.0 * (top - e.low - 2.0), 0.0, 1.0); };
    const auto edge = [&](int node) { return node < 0 || node >= N ? -kInf : band_edge(node, band); };

    for (const Exit& l : L)
        for (const Exit& r : R) {
            const double low = std::max(l.low, r.low), high = std::min({l.high, r.high, top});
            if (!(high - low > 1e-9)) continue;
            if (action(high) > top - high + 40.0) break;  // despreciable frente a pasar por encima
            const auto join = [&](int from, int to, double share) {
                if (share <= 0.0) return;
                // Las energías se miden desde la banda más alta de las dos.
                Channel c{from, to, band, band, 0.0, 0.0};
                if (edge(to) > edge(from)) std::swap(c.a, c.b);
                const double zero = edge(c.a);
                if (!dev_.fermi_dirac) {
                    c.K = share * prefactor * integrate(low, high, [&](double E) { return std::exp(zero - E - action(E)); });
                    channels_.push_back(c);
                    return;
                }
                // Un canal por energía: con esta estadística, quien ocupa cada una no se puede sacar de la integral.
                const int n = std::max(1, int(std::ceil(high - low)));
                const double h = (high - low) / n;
                for (int i = 0; i < 2 * n; ++i) {
                    const double E = low + (i / 2 + 0.5 + (i % 2 ? 0.5 : -0.5) / std::sqrt(3.0)) * h;
                    c.E = E - zero;
                    c.K = share * prefactor * 0.5 * h * std::exp(-action(E));
                    channels_.push_back(c);
                }
            };
            const double fl = l.node == left ? 1.0 : far(l), fr = r.node == right ? 1.0 : far(r);
            join(l.node, r.node, fl * fr);
            join(left, r.node, (1.0 - fl) * fr);
            join(l.node, right, fl * (1.0 - fr));
            join(left, right, (1.0 - fl) * (1.0 - fr));
        }
}

// Túnel directo entre la banda de valencia del lado p de una unión y la de conducción del lado
// n, con la relación de dispersión de dos bandas de Kane:
//   k^2 = (Ec - E)(E - Ev) 4 mr / (hbar^2 Eg).
void Solver::add_band_to_band(const Junction& j, double reduced_mass) {
    const auto Ec = [&](int i) { return band_edge(i, kV); };
    const auto Ev = [&](int i) { return -band_edge(i, kW); };
    const bool p_left = j.p <= j.left;
    double low = kInf, high = -kInf;
    for (int i = j.first; i <= j.last; ++i) {
        if ((i <= j.left) == p_left || j.left == j.right) high = std::max(high, Ev(i));
        if ((i <= j.left) != p_left || j.left == j.right) low = std::min(low, Ec(i));
    }
    if (!(high > low)) return;  // las bandas no se traslapan: no hay túnel directo

    const auto rate = [&](double E) {  // portadores por cm^2, por segundo y por eV
        double action = 0.0, spread = 0.0;
        // De la unión hacia afuera, hasta donde el portador vuelve a tener estados.
        const auto walk = [&](int i, int end, int dir, bool to_valence) {
            for (; i != end && (to_valence ? Ev(i) < E : Ec(i) > E); i += dir) {
                const double Eg = 0.5 * (Ec(i) - Ev(i) + Ec(i + dir) - Ev(i + dir)), h = iv_[std::min(i, i + dir)].h;
                const double a0 = Ec(i) - E, b0 = Ec(i + dir) - E;
                const double a = std::clamp(a0, 0.0, Eg), b = std::clamp(b0, 0.0, Eg);
                if (a == b && (a == 0.0 || a == Eg)) continue;  // fuera de la banda prohibida
                const double inside = a0 == b0 ? h : h * (b - a) / (b0 - a0);  // tramo dentro de ella
                // Integrales de sqrt(e (Eg - e)) y de su inverso con e recta entre a y b. Con el ángulo
                // e = Eg (1 - cos phi) / 2 quedan sin restas de números casi iguales, aun con la banda plana.
                const auto angle = [&](double e) { return 2.0 * e < Eg ? 2.0 * std::asin(std::sqrt(e / Eg)) : kPi - 2.0 * std::asin(std::sqrt((Eg - e) / Eg)); };
                const double s = std::sin(0.5 * (angle(a) + angle(b)));
                const double t = std::clamp((b - a) / (Eg * s), -1.0, 1.0), c = std::sqrt(1.0 - t * t);
                const double arc = std::abs(t) > 1e-8 ? std::asin(t) / t : 1.0;
                action += inside * std::sqrt(Eg) * 0.25 * ((arc - c) / s + 2.0 * c * s);
                spread += inside * 2.0 * arc / (s * std::sqrt(Eg));
            }
        };
        walk(j.left, j.first, -1, p_left);
        walk(j.right, j.last, +1, !p_left);
        const double k = kWave * std::sqrt(2.0 * reduced_mass * Vt_);
        // WKB con todos los movimientos paralelos al plano. El factor pi^2/9 lleva el resultado
        // al de Kane, que resuelve el campo uniforme sin esa aproximación.
        return kPi * kPi / 9.0 * std::exp(-2.0 * k * action) * k /
               (4.0 * kPi * kPi * kHbarEV * std::max(spread, 1e-10));
    };
    // Tramos de 1 kT sobre una rejilla fija, con dos puntos de Gauss en cada uno: al moverse las
    // bandas, los tramos de los extremos entran y salen poco a poco.
    for (double m = std::floor(low); m < high; ++m) {
        const double a = std::max(low, m), h = std::min(high, m + 1.0) - a;
        if (h < 1e-12) continue;
        for (const double at : {0.5 - 0.5 / std::sqrt(3.0), 0.5 + 0.5 / std::sqrt(3.0)})
            channels_.push_back({j.n, j.p, kV, kW, a + at * h, rate(a + at * h) * Vt_ * 0.5 * h});
    }
}

// Interfaces con túnel. Los portadores que pasan de banda a banda aparecen donde termina la zona
// de carga en equilibrio, y ahí se siguen poniendo con cualquier voltaje.
void Solver::find_junctions() {
    junctions_.clear();
    int first = 0;  // primer nodo de la capa de la izquierda
    for (int k = 0; k < int(iv_.size()); ++k) {
        const bool wall = iv_[k].iface >= 0;
        if (!wall && (k == 0 || iv_[k - 1].iface >= 0 || iv_[k - 1].layer == iv_[k].layer)) continue;
        Junction j{wall ? iv_[k].layer : iv_[k - 1].layer, first, k, wall ? k + 1 : k, 0, 0, 0};
        first = j.last = j.right;
        while (j.last < num_nodes() - 1 && iv_[j.last].iface < 0 && iv_[j.last].layer == iv_[j.right].layer) ++j.last;
        if (!dev_.interfaces[j.iface].tunnel && !dev_.interfaces[j.iface].band_to_band) continue;
        // Hasta dónde llega la unión: la mitad de la primera zona casi plana, con menos del 1 % de la
        // pendiente máxima, o el borde de la capa si no hay ninguna. Más allá la banda puede volver a
        // bajar, por ejemplo contra una capa de bloqueo, pero esos estados ya no son de la unión.
        const auto reach = [&](int from, int end, int dir, int band) {
            double steepest = 0.0;
            const auto flat = [&](int i) {
                const double h = iv_[std::min(i, i + dir)].h, slope = std::abs(band_edge(i + dir, band) - band_edge(i, band)) / h;
                steepest = std::max(steepest, slope);
                return slope < 0.01 * steepest;
            };
            int i = from;
            while (i != end && !flat(i)) i += dir;
            if (i == end) return end;
            int stop = i;
            while (stop != end && flat(stop)) stop += dir;
            const double middle = 0.5 * (x_[i] + x_[stop]);
            while (i != stop && dir * (middle - x_[i]) > 0) i += dir;
            return i;
        };
        // El primer nodo, desde la unión, donde la banda ya casi llegó a su extremo.
        const auto settle = [&](int from, int end, int dir, int band) {
            double lowest = kInf;
            for (int i = from; i != end + dir; i += dir) lowest = std::min(lowest, band_edge(i, band));
            int i = from;
            while (band_edge(i, band) > lowest + 0.1) i += dir;
            return i;
        };
        const bool p_left = band_edge(j.first, kW) < band_edge(j.last, kW);
        j.first = reach(j.left, j.first, -1, p_left ? kW : kV);
        j.last = reach(j.right, j.last, +1, p_left ? kV : kW);
        j.p = p_left ? settle(j.left, j.first, -1, kW) : settle(j.right, j.last, +1, kW);
        j.n = p_left ? settle(j.right, j.last, +1, kV) : settle(j.left, j.first, -1, kV);
        junctions_.push_back(j);
    }
}

void Solver::update_channels() {
    channels_.clear();
    const int N = num_nodes();
    const auto contact = [&](const Contact& c, int left, int right, const Material& m) {
        if (!c.tunnel) return;
        add_intraband(left, right, kV, c.Sn * m.Nc, c.mass_n);
        add_intraband(left, right, kW, c.Sp * m.Nv, c.mass_p);
    };
    contact(dev_.left, -1, 0, mat_.front());
    contact(dev_.right, N - 1, N, mat_.back());
    for (const Junction& j : junctions_) {
        const Interface& f = dev_.interfaces[j.iface];
        if (f.tunnel && j.left != j.right) {
            const Material &a = at(j.left), &b = at(j.right);
            add_intraband(j.left, j.right, kV, std::min(a.vth_n * a.Nc, b.vth_n * b.Nc), f.mass_n);
            add_intraband(j.left, j.right, kW, std::min(a.vth_p * a.Nv, b.vth_p * b.Nv), f.mass_p);
        }
        if (f.band_to_band) add_band_to_band(j, f.mass_n * f.mass_p / (f.mass_n + f.mass_p));
    }
    for (Link& l : links_) update_tails(l);
}

// ---------------------------------------------------------------- túnel hacia los defectos de una interfaz

// Nodo del lado que tiene la banda de valencia más alta, desde donde se mide la energía del defecto, y esa energía [kT].
std::pair<int, double> Solver::link_level(const Link& l) const {
    const double a = -band_edge(l.interval, kW), b = -band_edge(l.interval + 1, kW);
    const double Et = iface_[iv_[l.interval].iface][l.trap].Et;
    return a > b ? std::pair(l.interval, a + Et) : std::pair(l.interval + 1, b + Et);
}

// Portadores con menos energía que el borde de la banda en la interfaz: no llegan a ella por la banda, pero sí por
// túnel hasta el defecto. Cuentan los que tienen más energía que él. Después de llegar pierden la que les sobra.
void Solver::update_tails(Link& l) {
    l.tails.clear();
    const Interface& f = dev_.interfaces[iv_[l.interval].iface];
    const double Et = link_level(l).second;
    for (const int band : {kV, kW})
        for (const int dir : {-1, 1}) {
            const int start = l.interval + (dir > 0);
            const double level = band == kV ? Et : -Et, top = band_edge(start, band);
            const double scale = 2.0 * kWave * std::sqrt((band == kV ? f.mass_n : f.mass_p) * Vt_);
            const std::vector<Exit> out = exits(start, dir, band, true);
            const std::vector<double> edges = path(start, dir, band, out.back().node);
            const auto action = [&](double E) { return scale * barrier(start, dir, edges, E); };
            for (const Exit& e : out) {
                const double low = std::max(e.low, level), high = std::min(e.high, top);
                if (!(high > low)) continue;
                if (action(high) > top - high + 30.0) break;  // despreciable frente a los que llegan por la banda
                const double N = band == kV ? at(e.node).Nc : at(e.node).Nv;
                const auto density = [&](double E) { return N * std::exp(-E - action(E)); };
                const auto put = [&](double states, double E) {
                    if (states > 0.0) l.tails.push_back({e.node, band, states, E});
                };
                if (!dev_.fermi_dirac) {
                    put(integrate(low, high, density), 0.0);
                    continue;
                }
                const int n = std::max(1, int(std::ceil(high - low)));
                const double h = (high - low) / n;
                for (int i = 0; i < 2 * n; ++i) {
                    const double E = low + (i / 2 + 0.5 + (i % 2 ? 0.5 : -0.5) / std::sqrt(3.0)) * h;
                    put(0.5 * h * density(E), E);
                }
            }
        }
}

// De dónde puede capturar portadores: de los dos lados de la interfaz y de las fuentes lejanas.
std::vector<Solver::Source> Solver::sources(const Link& l) const {
    std::vector<Source> r = l.tails;
    for (const int node : {l.interval, l.interval + 1})
        for (const int band : {kV, kW}) r.push_back({node, band, 0.0, 0.0});
    return r;
}

// Ocupación del defecto con las fuentes `from`, y lo que le quita entonces a cada una de las fuentes `to`. Es la
// fórmula de Pauwels y Vanhoutte con cualquier número de fuentes. Las capturas netas van como diferencias de
// cuasi-Fermi, exactas cerca del equilibrio.
Solver::Captures Solver::captures(const Link& l, const std::vector<Source>& from, const std::vector<Source>& to) const {
    const IfaceTrap& t = iface_[iv_[l.interval].iface][l.trap];
    const double E = link_level(l).second;
    struct Rates { bool n; double q, in, out; };  // captura y emisión por cada defecto [1/s]
    const auto arrive = [&](const Source& s) { return states<double>(s, u_[s.node], (s.band == kV ? v_ : w_)[s.node]); };
    const auto rates = [&](const Source& s, double states) {
        const bool n = s.band == kV;
        const double q = (n ? v_ : w_)[s.node], c = (n ? t.cn : t.cp) * states;
        return Rates{n, q, c * std::exp(n ? q : -q), c * std::exp(n ? E : -E)};
    };
    const auto together = [](const Source* a, const Source& b) { return a && a->node == b.node && a->band == b.band; };
    std::vector<Rates> all;
    double fill = 0.0, drain = 0.0;
    const Source* before = nullptr;
    for (const Source& s : from) {
        const Rates b = rates(s, arrive(s));
        fill += b.n ? b.in : b.out;
        drain += b.n ? b.out : b.in;
        if (together(before, s)) {  // otra energía del mismo nodo
            all.back().in += b.in;
            all.back().out += b.out;
        } else {
            all.push_back(b);
        }
        before = &s;
    }
    const bool timed = l.slot >= 0 && rule_.on();
    const double Hf = timed ? remaining(rule_, &Stored::sheet, l.slot) : 0.0;
    const double He = timed ? remaining(rule_, &Stored::sheet, l.slot + 1) : 0.0;
    const double den = fill + drain + (timed ? rule_.a : 0.0);
    Captures r{(fill - Hf) / den, (drain - He) / den, {}};
    double each = 0.0;  // lo que captura por cada estado de ese nodo, que no depende de la energía
    before = nullptr;
    for (const Source& s : to) {
        if (!together(before, s)) {
            const Rates a = rates(s, 1.0);
            double sum = a.n ? a.out * Hf - a.in * He : a.out * He - a.in * Hf;
            for (const Rates& b : all) sum += a.out * (a.n == b.n ? b.in : b.out) * std::expm1(a.n ? a.q - b.q : b.q - a.q);
            each = t.Nt * sum / den;
        }
        before = &s;
        r.flow.push_back(each * arrive(s));
    }
    return r;
}

// Signo con que suma a la corriente en el intervalo `cut` lo que el defecto captura de una fuente, o cero si
// los portadores no pasan por ahí. En el propio intervalo de la interfaz se cuentan los que vienen de la izquierda.
double Solver::crossing(const Link& l, const Source& s, int cut) const {
    const double charge = s.band == kV ? -1.0 : 1.0;
    if (s.node <= l.interval) return s.node <= cut && cut <= l.interval ? charge : 0.0;
    return l.interval < cut && cut < s.node ? -charge : 0.0;
}

std::vector<Solver::Source> Solver::crossing_tails(const Link& l, int cut) const {
    std::vector<Source> r;
    std::copy_if(l.tails.begin(), l.tails.end(), std::back_inserter(r), [&](const Source& s) { return crossing(l, s, cut) != 0.0; });
    return r;
}

// ---------------------------------------------------------------- respuesta de las barreras

// Lo que cambian los flujos de túnel si el potencial se mueve en la dirección y, por el solo
// cambio de las barreras: lo que depende de los cuasi-Fermi ya está en el jacobiano. Lo suma a
// las filas de `out` y devuelve el cambio de la corriente en el corte. Con `parts` = 2 los
// números son complejos y `part` dice si se toma la parte real o la imaginaria.
double Solver::barrier_change(const std::vector<double>& y, int parts, int part, std::vector<double>& out) {
    const int N = num_nodes();
    double largest = 0.0, J = 0.0;
    for (int i = 0; i < N; ++i) largest = std::max(largest, std::abs(y[parts * i + part]));
    if (largest == 0.0) return 0.0;
    const double h = 0.01 / largest;
    const std::vector<double> u = u_;
    const std::vector<Channel> now = channels_;
    const std::vector<Link> links = links_;
    for (const double side : {h, -h}) {
        for (int i = 0; i < N; ++i) u_[i] = u[i] + side * y[parts * i + part];
        update_channels();
        u_ = u;
        for (const Channel& c : channels_) {
            const double flow = channel_flow(c) / (2.0 * side);
            const auto take = [&](int node, int band, double taken) {
                out[parts * (nv_ * node + band) + part] += (band == kV ? -taken : taken) * flow;
            };
            take(c.a, c.from, 1.0);
            if (c.b >= 0 && c.b < N) take(c.b, c.to, c.from == c.to ? -1.0 : 1.0);
            J += crossing(c) * flow;
        }
        for (size_t l = 0; l < links.size(); ++l)
            for (const Source& s : links_[l].tails) {
                // Con la ocupación de ahora: cómo cambia ella lo dice su propia ecuación.
                const double arrive = states<double>(s, u_[s.node], (s.band == kV ? v_ : w_)[s.node]);
                const double flow = links[l].rate[2 * s.node + (s.band == kW)] * arrive / (2.0 * side), sign = s.band == kV ? 1.0 : -1.0;
                out[parts * (nv_ * s.node + s.band) + part] -= sign * flow;
                out[parts * link_row(l) + part] += sign * flow;
                J += crossing(links[l], s, cut_) * flow;
            }
    }
    channels_ = now;
    links_ = links;
    return J;
}

// Completa la solución x = J^-1 b de un sistema lineal con la respuesta T de las barreras, que
// une cada canal con el potencial de todos los nodos que atraviesa: (J + T) x = b. Como T solo
// mira el potencial, se itera sobre él con el método BiCGStab hasta un error relativo `tol`.
// Devuelve lo que se le suma por eso a la corriente en el corte.
std::array<double, 2> Solver::follow_barriers(const BandMatrix& J, std::vector<double>& x, int parts, double tol) {
    std::array<double, 2> extra{0.0, 0.0};
    if (channels_.empty() && std::all_of(links_.begin(), links_.end(), [](const Link& l) { return l.tails.empty(); })) return extra;
    for (Link& l : links_) {  // lo que captura de los nodos de alrededor, hasta un poco más allá de donde llega el túnel
        int first = l.interval, last = l.interval + 1;
        for (const Source& s : l.tails) first = std::min(first, s.node), last = std::max(last, s.node);
        std::vector<Source> each;
        for (int node = std::max(first - 5, 0); node <= std::min(last + 5, num_nodes() - 1); ++node)
            for (const int band : {kV, kW}) each.push_back({node, band, 1.0, kInf});
        const Captures r = captures(l, sources(l), each);
        l.rate.assign(2 * num_nodes(), 0.0);
        for (size_t s = 0; s < each.size(); ++s) l.rate[2 * each[s].node + (each[s].band == kW)] = r.flow[s];
    }
    using Vector = std::vector<double>;
    const size_t n = size_t(num_nodes()) * parts;
    const auto potential = [&](const Vector& all) {
        Vector y(n);
        for (size_t i = 0; i < n; ++i) y[i] = all[(i / parts) * nv_ * parts + i % parts];
        return y;
    };
    const auto respond = [&](const Vector& y) {  // J^-1 T y
        Vector r(x.size(), 0.0);
        for (int part = 0; part < parts; ++part) extra[part] = barrier_change(y, parts, part, r);
        J.solve(r);
        return r;
    };
    const auto apply = [&](const Vector& y) {  // (1 + J^-1 T) y, solo el potencial
        Vector r = potential(respond(y));
        for (size_t i = 0; i < n; ++i) r[i] += y[i];
        return r;
    };
    const auto dot = [](const Vector& a, const Vector& b) {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
        return s;
    };
    const Vector b = potential(x);
    Vector y = b, r = apply(y), p(n, 0.0), v(n, 0.0);
    for (size_t i = 0; i < n; ++i) r[i] = b[i] - r[i];
    const Vector r0 = r;
    const double goal = tol * tol * dot(b, b);
    double rho = 1.0, alpha = 1.0, omega = 1.0;
    for (int it = 0; it < 30 && dot(r, r) > goal; ++it) {
        const double next = dot(r0, r), beta = next / rho * alpha / omega;
        rho = next;
        for (size_t i = 0; i < n; ++i) p[i] = r[i] + beta * (p[i] - omega * v[i]);
        v = apply(p);
        alpha = rho / dot(r0, v);
        for (size_t i = 0; i < n; ++i) r[i] -= alpha * v[i];
        for (size_t i = 0; i < n; ++i) y[i] += alpha * p[i];
        if (dot(r, r) <= goal) break;
        const Vector t = apply(r);
        omega = dot(t, r) / dot(t, t);
        for (size_t i = 0; i < n; ++i) y[i] += omega * r[i];
        for (size_t i = 0; i < n; ++i) r[i] -= omega * t[i];
    }
    const Vector change = respond(y);
    for (size_t i = 0; i < x.size(); ++i) x[i] -= change[i];
    return extra;
}

// Dice si el dispositivo se quedaría en el estado estacionario actual. Con una unión túnel puede haber
// una solución intermedia de la que se aleja con cualquier perturbación, y Newton no las distingue. Si M
// es la acumulación de carga, las perturbaciones crecen como exp(a t) con det(J + a M) = 0: basta ver si
// el determinante cambia de signo entre a = 0 y un valor mayor que cualquier rapidez física.
bool Solver::stable() {
    const Stored before = past_[0];
    past_[0] = store();
    past_[0].ions = before.ions;
    if (has_ions() && ions_follow_) ion_rule_ = {1e-8 / ion_time(), -1e-8 / ion_time(), 0.0};
    const auto sign = [&](double a) {
        rule_ = a > 0 ? TimeRule<double>{a, -a, 0.0} : TimeRule<double>();
        assemble_newton();
        sys_.J.factorize();
        return sys_.J.determinant_sign();
    };
    update_channels();
    const int moving = sign(1e18);
    int still = sign(0.0);

    if (Rs_ > 0) {  // el circuito externo lo multiplica por 1 + Rs (Gsh + dJ/dV)
        std::vector<double> e = voltage_column();
        sys_.J.solve(e);
        const double slope = follow_barriers(sys_.J, e, 1, 1e-6)[0] + current_response(e, 0.0);
        if (1.0 + Rs_ * (Gsh_ + (forward_left_ ? kQ : -kQ) * slope) < 0.0) still = -still;
    }

    // A J le falta cómo cambia el traslape de las bandas de cada unión con el potencial: una fila por
    // unión, así que el determinante queda multiplicado por el de una matriz de ese tamaño.
    std::vector<Junction> tunnels;
    for (const Junction& j : junctions_)
        if (dev_.interfaces[j.iface].band_to_band) tunnels.push_back(j);
    const size_t m = tunnels.size();
    std::vector<double> M(m * m, 0.0);
    const std::vector<double> u = u_;
    for (size_t c = 0; c < m; ++c) {
        std::vector<double> d(sys_.F.size(), 0.0);
        d[nv_ * tunnels[c].n + kV] = -1.0;
        d[nv_ * tunnels[c].p + kW] = 1.0;
        sys_.J.solve(d);
        double largest = 1e-300;
        for (int i = 0; i < num_nodes(); ++i) largest = std::max(largest, std::abs(d[nv_ * i + kU]));
        M[c * m + c] = 1.0;
        for (const double side : {0.01 / largest, -0.01 / largest}) {
            for (int i = 0; i < num_nodes(); ++i) u_[i] = u[i] + side * d[nv_ * i + kU];
            update_channels();
            u_ = u;
            for (const Channel& f : channels_)
                for (size_t r = 0; r < m; ++r)
                    if (f.from != f.to && f.a == tunnels[r].n && f.b == tunnels[r].p) M[r * m + c] += channel_flow(f) / (2.0 * side);
        }
    }
    for (size_t j = 0; j < m; ++j) {  // signo del determinante por eliminación con pivoteo
        size_t p = j;
        for (size_t r = j + 1; r < m; ++r)
            if (std::abs(M[r * m + j]) > std::abs(M[p * m + j])) p = r;
        if (p != j) std::swap_ranges(&M[j * m], &M[j * m] + m, &M[p * m]), still = -still;
        if (M[j * m + j] < 0.0) still = -still;
        for (size_t r = j + 1; r < m; ++r)
            for (size_t c = m; c-- > j;) M[r * m + c] -= M[r * m + j] / M[j * m + j] * M[j * m + c];
    }
    update_channels();
    rule_ = ion_rule_ = {};
    past_[0] = before;
    return still == moving;
}

}  // namespace sim1d
