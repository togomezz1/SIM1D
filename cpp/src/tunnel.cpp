// Túnel en la aproximación WKB: portadores que cruzan una barrera sin pasar por encima.
//
// Un portador de energía E desaparece donde la barrera empieza y reaparece en el nodo donde la
// banda vuelve a bajar hasta E. Cada pareja de puntos es un canal, y su intensidad sale de
// sumar sobre energías la probabilidad de paso
//   exp(-2 int k dx),  k = sqrt(2 m (B - E)) / hbar,
// con B el borde de la banda, recto entre nodos. Las intensidades se recalculan en cada
// iteración de Newton con el potencial de ese momento.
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

// Integral de sqrt(B - E) dx desde `start` hasta donde la banda baja a E [cm kT^(1/2)].
double Solver::barrier(int start, int dir, int band, double E) const {
    double sum = 0.0, b0 = band_edge(start, band) - E;
    for (int i = start + dir; b0 > 0 && i >= 0 && i < num_nodes(); i += dir) {
        const Interval& iv = iv_[std::min(i, i - dir)];
        const double b1 = band_edge(i, band) - E, h = iv.iface >= 0 ? 0.0 : iv.h;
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
    const double top = std::max(left < 0 ? -kInf : L[0].low, right >= N ? -kInf : R[0].low);
    const double scale = 2.0 * kWave * std::sqrt(mass * Vt_);
    const auto action = [&](double E) {
        return scale * ((left < 0 ? 0.0 : barrier(left, -1, band, E)) + (right >= N ? 0.0 : barrier(right, +1, band, E)));
    };
    for (const Exit& l : L)
        for (const Exit& r : R) {
            const double low = std::max(l.low, r.low), high = std::min({l.high, r.high, top});
            if (!(high - low > 1e-9)) continue;
            if (action(high) > top - high + 40.0) break;  // despreciable frente a pasar por encima
            const bool from_left = l.low >= r.low;  // las energías se miden desde la banda más alta
            Channel c{from_left ? l.node : r.node, from_left ? r.node : l.node, band, band, 0.0, 0.0};
            if (!dev_.fermi_dirac) {
                c.K = prefactor * integrate(low, high, [&](double E) { return std::exp(low - E - action(E)); });
                channels_.push_back(c);
                continue;
            }
            const int bins = std::max(1, int(std::ceil(2.0 * (high - low))));
            for (int i = 0; i < bins; ++i) {
                const double a = low + (high - low) * i / bins, b = low + (high - low) * (i + 1) / bins;
                c.E = 0.5 * (a + b) - low;
                c.K = prefactor * integrate(a, b, [&](double E) { return std::exp(-action(E)); });
                channels_.push_back(c);
            }
        }
}

// Túnel directo entre la banda de valencia del lado p de una unión y la de conducción del lado
// n, con la relación de dispersión de dos bandas de Kane:
//   k^2 = (Ec - E)(E - Ev) 4 mr / (hbar^2 Eg).
// Los nodos van de `first` a `last` y la unión está entre `left` y `right`.
void Solver::add_band_to_band(int first, int left, int right, int last, double reduced_mass) {
    const auto Ec = [&](int i) { return band_edge(i, kV); };
    const auto Ev = [&](int i) { return -band_edge(i, kW); };
    const bool p_left = Ev(first) > Ev(last);
    const int p_end = p_left ? first : last, n_end = p_left ? last : first, dir = p_left ? 1 : -1;
    // Los portadores aparecen donde cada banda llega a su extremo, ya fuera de la barrera.
    int p = p_left ? left : right, n = p_left ? right : left;
    for (int i = p; i != p_end - dir; i -= dir)
        if (Ev(i) > Ev(p) + 0.1) p = i;
    for (int i = n; i != n_end + dir; i += dir)
        if (Ec(i) < Ec(n) - 0.1) n = i;
    const double low = Ec(n), high = Ev(p);
    if (!(high > low)) return;  // las bandas no se traslapan: no hay túnel directo

    // Primitivas de sqrt(e (Eg - e)) y de 1/sqrt(e (Eg - e)).
    const auto inner = [](double e, double Eg) { return std::asin(std::clamp(2.0 * e / Eg - 1.0, -1.0, 1.0)); };
    const auto outer = [&](double e, double Eg) {
        return 0.25 * (2.0 * e - Eg) * std::sqrt(std::max(0.0, e * (Eg - e))) + 0.125 * Eg * Eg * inner(e, Eg);
    };
    const auto rate = [&](double E) {  // portadores por cm^2, por segundo y por eV
        double action = 0.0, spread = 0.0;
        for (int i = p; i != n; i += dir) {
            const Interval& iv = iv_[std::min(i, i + dir)];
            if (iv.iface >= 0) continue;
            const double Eg = 0.5 * (Ec(i) - Ev(i) + Ec(i + dir) - Ev(i + dir));
            double a = Ec(i) - E, b = Ec(i + dir) - E;
            const double slope = (b - a) / iv.h;
            a = std::clamp(a, 0.0, Eg);
            b = std::clamp(b, 0.0, Eg);
            if (a == b && (a == 0.0 || a == Eg)) continue;  // fuera de la banda prohibida
            if (std::abs(b - a) > 1e-6 * Eg) {
                action += (outer(b, Eg) - outer(a, Eg)) / slope / std::sqrt(Eg);
                spread += (inner(b, Eg) - inner(a, Eg)) / slope * std::sqrt(Eg);
            } else {
                action += iv.h * std::sqrt(a * (Eg - a) / Eg);
                spread += iv.h * std::sqrt(Eg / (a * (Eg - a)));
            }
        }
        const double k = kWave * std::sqrt(2.0 * reduced_mass * Vt_);
        // WKB con todos los movimientos paralelos al plano. El factor pi^2/9 lleva el resultado
        // al de Kane, que resuelve el campo uniforme sin esa aproximación.
        return kPi * kPi / 9.0 * std::exp(-2.0 * k * action) * k /
               (4.0 * kPi * kPi * kHbarEV * std::max(spread, 1e-10));
    };
    const int bins = std::max(1, int(std::ceil(2.0 * (high - low))));
    for (int i = 0; i < bins; ++i) {
        const double E = low + (high - low) * (i + 0.5) / bins;
        channels_.push_back({n, p, kV, kW, E, rate(E) * Vt_ * (high - low) / bins});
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

    int first = 0;  // primer nodo de la capa de la izquierda
    for (size_t k = 0; k < iv_.size(); ++k) {
        const bool wall = iv_[k].iface >= 0;
        const bool border = wall || (k > 0 && iv_[k - 1].iface < 0 && iv_[k - 1].layer != iv_[k].layer);
        if (!border) continue;
        const int left = int(k), right = wall ? left + 1 : left;
        const Interface& f = dev_.interfaces[wall ? iv_[k].layer : iv_[k - 1].layer];
        if (f.tunnel && wall) {
            const Material &a = mat_[iv_[k].mat_l], &b = mat_[iv_[k].mat_r];
            add_intraband(left, right, kV, std::min(a.vth_n * a.Nc, b.vth_n * b.Nc), f.mass_n);
            add_intraband(left, right, kW, std::min(a.vth_p * a.Nv, b.vth_p * b.Nv), f.mass_p);
        }
        if (f.band_to_band) {
            int last = right;
            while (last < N - 1 && iv_[last].iface < 0 && iv_[last].layer == iv_[right].layer) ++last;
            add_band_to_band(first, left, right, last, f.mass_n * f.mass_p / (f.mass_n + f.mass_p));
        }
        first = right;
    }
}

}  // namespace sim1d
