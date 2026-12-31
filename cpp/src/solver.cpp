#include "sim1d/solver.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "sim1d/constants.hpp"
#include "sim1d/dual.hpp"

namespace sim1d {

namespace {

using std::exp;
using std::expm1;

double bernoulli(double x) {
    if (std::abs(x) < 1e-3) return 1.0 - x / 2.0 + x * x / 12.0;
    return x > 700.0 ? 0.0 : x / std::expm1(x);
}

double value(double x) { return x; }
template <int N>
double value(const Dual<N>& x) { return x.v; }

// Reparte nodos en [0, d] con pasos que crecen en progresión geométrica desde
// ambos extremos: ahí es donde el potencial y las densidades cambian rápido.
std::vector<double> graded_steps(double d, double h0, double growth, double h_max) {
    const double half = d / 2.0;
    std::vector<double> s;
    double sum = 0.0, h = std::min(h0, h_max);
    while (sum < half) {
        s.push_back(h);
        sum += h;
        h = std::min(h * growth, h_max);
    }
    for (double& e : s) e *= half / sum;  // ajuste exacto al espesor
    std::vector<double> all(s);
    all.insert(all.end(), s.rbegin(), s.rend());
    return all;
}

}  // namespace

// ---------------------------------------------------------------- construcción

Solver::Solver(const Device& dev) : Vt_(kBoltzmannEV * dev.T), left_(dev.left), right_(dev.right) {
    if (dev.layers.empty()) throw std::invalid_argument("el dispositivo no tiene capas");
    if (!(dev.T > 0)) throw std::invalid_argument("la temperatura debe ser positiva");

    const double t = dev.T / kTRef;
    for (const Layer& L : dev.layers) {
        if (!(L.thickness > 0) || !(L.Eg > 0) || !(L.eps > 0) || !(L.Nc > 0) || !(L.Nv > 0) ||
            !(L.mu_n > 0) || !(L.mu_p > 0))
            throw std::invalid_argument("parámetros no positivos en la capa '" + L.name + "'");
        Material m;
        m.chi = L.chi / Vt_;
        m.Eg = L.Eg / Vt_;
        m.Nc = L.Nc * std::pow(t, 1.5);
        m.Nv = L.Nv * std::pow(t, 1.5);
        m.ni2 = m.Nc * m.Nv * std::exp(-m.Eg);
        m.eps = L.eps * kEps0;
        m.Dn = L.mu_n * Vt_;  // relación de Einstein
        m.Dp = L.mu_p * Vt_;
        m.doping = L.Nd - L.Na;
        m.B = L.B_rad;
        m.Cn = L.Cn_auger;
        m.Cp = L.Cp_auger;
        m.vth_n = L.vth_n * std::sqrt(t);
        m.vth_p = L.vth_p * std::sqrt(t);
        if (L.tau_n > 0 && L.tau_p > 0) {
            // Tiempos de vida: equivalen a un defecto neutro a mitad de gap con Nt*cn = 1/tau.
            const double ni = std::sqrt(m.ni2);
            m.traps.push_back({0, 0, 1.0, 1.0 / L.tau_n, 1.0 / L.tau_p, ni, ni});
        }
        for (const Defect& D : L.defects) {
            if (!(D.Nt > 0)) continue;
            m.traps.push_back({D.type == Charge::Donor ? 1.0 : 0.0,
                               D.type == Charge::Acceptor ? -1.0 : 0.0, D.Nt,
                               D.sigma_n * m.vth_n, D.sigma_p * m.vth_p,
                               m.Nc * std::exp(-(L.Eg - D.Et) / Vt_), m.Nv * std::exp(-D.Et / Vt_)});
        }
        mat_.push_back(m);
    }

    iface_.resize(mat_.size() - 1);
    for (size_t k = 0; k < iface_.size() && k < dev.interfaces.size(); ++k) {
        const double vn = std::min(mat_[k].vth_n, mat_[k + 1].vth_n);
        const double vp = std::min(mat_[k].vth_p, mat_[k + 1].vth_p);
        for (const Defect& D : dev.interfaces[k].defects) {
            if (!(D.Nt > 0)) continue;
            iface_[k].push_back({D.type == Charge::Donor ? 1.0 : 0.0,
                                 D.type == Charge::Acceptor ? -1.0 : 0.0, D.Nt,
                                 D.sigma_n * vn, D.sigma_p * vp, D.Et / Vt_});
        }
    }

    build_mesh(dev);

    // En banda plana, Phi = -(potencial neutro), porque Ec - EF = -u - chi con EF = 0.
    phi_l_ = left_.flat_band ? -neutral_potential(mat_.front()) : left_.work_function / Vt_;
    phi_r_ = right_.flat_band ? -neutral_potential(mat_.back()) : right_.work_function / Vt_;
    // El contacto de mayor función de trabajo es el lado "p": ahí el voltaje positivo es directo.
    forward_left_ = phi_l_ >= phi_r_;

    allocate();
    refine_mesh(dev.mesh.max_drop);
}

void Solver::allocate() {
    const int N = num_nodes();
    u_.assign(N, 0.0);
    v_.assign(N, 0.0);
    w_.assign(N, 0.0);
    G_.assign(2 * iv_.size(), 0.0);
    J_ = BandMatrix(kVars * N, 7);
    F_.assign(kVars * N, 0.0);
}

// Parte los intervalos donde el potencial de equilibrio cambia más de max_drop kT. El
// pico de recombinación de una unión mide unos pocos kT: una malla que solo mira el
// espesor de la capa puede saltárselo.
void Solver::refine_mesh(double max_drop) {
    for (int pass = 0; pass < 5; ++pass) {
        try {
            solve_equilibrium();
        } catch (const std::runtime_error&) {
            return;  // solve_equilibrium() volverá a fallar, y avisará, cuando lo llame el usuario
        }
        std::vector<Interval> iv;
        std::vector<double> x{0.0};
        for (size_t k = 0; k < iv_.size(); ++k) {
            Interval part = iv_[k];
            const int m = part.iface >= 0 ? 1 : std::max(1, int(std::ceil(std::abs(u_[k + 1] - u_[k]) / max_drop)));
            part.h /= m;
            for (int j = 1; j <= m; ++j) {
                iv.push_back(part);
                x.push_back(x_[k] + (x_[k + 1] - x_[k]) * j / m);
            }
        }
        if (iv.size() == iv_.size()) return;
        iv_ = std::move(iv);
        x_ = std::move(x);
        allocate();
    }
}

void Solver::build_mesh(const Device& dev) {
    x_.push_back(0.0);
    for (size_t k = 0; k < dev.layers.size(); ++k) {
        const int m = int(k);
        const double x0 = x_.back();
        double s = 0.0;
        const double d = dev.layers[k].thickness;
        for (double h : graded_steps(d, dev.mesh.h_min, dev.mesh.growth, d * dev.mesh.h_max)) {
            iv_.push_back({m, m, h, -1});
            s += h;
            x_.push_back(x0 + s);
        }
        x_.back() = x0 + dev.layers[k].thickness;
        if (k + 1 == dev.layers.size()) break;
        // Si hay salto de bandas o defectos, la interfaz lleva dos nodos en la misma
        // posición, unidos por emisión termoiónica. Si no (homounión), basta uno.
        const bool same = std::abs(mat_[k].chi - mat_[k + 1].chi) < 1e-9 &&
                          std::abs(mat_[k].Eg - mat_[k + 1].Eg) < 1e-9;
        if (!same || !iface_[k].empty()) {
            iv_.push_back({m, m + 1, 1e-12, m});
            x_.push_back(x_.back());
        }
    }
}

// Potencial que anula la carga con EF = 0 (bisección: la carga es monótona en u).
double Solver::neutral_potential(const Material& m) const {
    double lo = -m.chi - m.Eg - 40.0, hi = -m.chi + 40.0;
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        (bulk<double>(m, mid, 0.0, 0.0).rho > 0 ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

double Solver::built_in_voltage() const { return std::abs(phi_l_ - phi_r_) * Vt_; }

// ---------------------------------------------------------------- modelos físicos

// Convenciones (energías en kT): Ec = -u - chi, Ev = Ec - Eg,
//   n = Nc exp(EFn - Ec),  p = Nv exp(Ev - EFp).
template <class T>
Solver::Bulk<T> Solver::bulk(const Material& m, const T& u, const T& v, const T& w) const {
    Bulk<T> b;
    b.n = m.Nc * exp(v + u + m.chi);
    b.p = m.Nv * exp(-u - m.chi - m.Eg - w);
    b.rho = b.p - b.n + m.doping;
    const T excess = m.ni2 * expm1(v - w);  // np - ni^2, sin cancelación numérica
    b.r_srh = T(0.0);
    for (const Trap& t : m.traps) {
        const T den = t.cn * (b.n + t.n1) + t.cp * (b.p + t.p1);
        b.r_srh += t.Nt * t.cn * t.cp * excess / den;
        if (t.q0 != t.q1) {
            const T f = (t.cn * b.n + t.cp * t.p1) / den;  // ocupación por electrones
            b.rho += t.Nt * (t.q0 + (t.q1 - t.q0) * f);
        }
    }
    b.r_rad = m.B * excess;
    b.r_aug = (m.Cn * b.n + m.Cp * b.p) * excess;
    return b;
}

// Flujos en un intervalo, divididos por q. P es eps*dV/dx.
template <class T>
void Solver::fluxes(const Interval& iv, const T* u, const T* v, const T* w, T& P, T& Jn, T& Jp) const {
    const Material& a = mat_[iv.mat_l];
    const Material& b = mat_[iv.mat_r];
    const T du = u[1] - u[0];
    P = (0.5 * (a.eps + b.eps) * Vt_ / (kQ * iv.h)) * du;

    if (iv.iface < 0) {
        // Scharfetter-Gummel escrito con cuasi-Fermi: el factor expm1 conserva la
        // precisión cuando la corriente es una diferencia minúscula de densidades.
        const T B = bernoulli(du);
        const T n1 = a.Nc * exp(v[1] + u[1] + a.chi);
        const T p0 = a.Nv * exp(-u[0] - a.chi - a.Eg - w[0]);
        Jn = (-a.Dn / iv.h) * B * n1 * expm1(v[0] - v[1]);
        Jp = (-a.Dp / iv.h) * B * p0 * expm1(w[0] - w[1]);
        return;
    }
    // Emisión termoiónica sobre la barrera más alta de las dos. La velocidad es la vth de
    // la capa más lenta, como en SCAPS-1D: así valen los parámetros publicados para ese
    // programa. (La teoría cinética daría vth/4; solo importa si una barrera frena la corriente.)
    const T Ec0 = -u[0] - a.chi, Ec1 = -u[1] - b.chi;
    const T Ev0 = Ec0 - a.Eg, Ev1 = Ec1 - b.Eg;
    const T Ec_max = value(Ec0) > value(Ec1) ? Ec0 : Ec1;
    const T Ev_min = value(Ev0) < value(Ev1) ? Ev0 : Ev1;
    const double An = std::min(a.vth_n * a.Nc, b.vth_n * b.Nc);
    const double Ap = std::min(a.vth_p * a.Nv, b.vth_p * b.Nv);
    Jn = -An * exp(v[1] - Ec_max) * expm1(v[0] - v[1]);
    Jp = -Ap * exp(Ev_min - w[0]) * expm1(w[0] - w[1]);
}

// Recombinación por defectos de interfaz según Pauwels y Vanhoutte (1978): un
// mismo defecto intercambia portadores con las bandas de los dos lados.
template <class T>
Solver::IfaceRates<T> Solver::iface_rates(const Interval& iv, const T* u, const T* v, const T* w) const {
    IfaceRates<T> r{};
    const Material& a = mat_[iv.mat_l];
    const Material& b = mat_[iv.mat_r];
    const T Ec0 = -u[0] - a.chi, Ec1 = -u[1] - b.chi;
    const T Ev0 = Ec0 - a.Eg, Ev1 = Ec1 - b.Eg;
    const T nl = a.Nc * exp(v[0] - Ec0), nr = b.Nc * exp(v[1] - Ec1);
    const T pl = a.Nv * exp(Ev0 - w[0]), pr = b.Nv * exp(Ev1 - w[1]);
    for (const IfaceTrap& t : iface_[iv.iface]) {
        const T Et = (value(Ev0) > value(Ev1) ? Ev0 : Ev1) + t.Et;
        const T n1l = a.Nc * exp(Et - Ec0), n1r = b.Nc * exp(Et - Ec1);
        const T p1l = a.Nv * exp(Ev0 - Et), p1r = b.Nv * exp(Ev1 - Et);
        const T den = t.cn * (nl + nr + n1l + n1r) + t.cp * (pl + pr + p1l + p1r);
        // Capturas netas escritas como diferencias de cuasi-Fermi, exactas cerca del equilibrio.
        const T ll = n1l * p1l * expm1(v[0] - w[0]), lr = n1l * p1r * expm1(v[0] - w[1]);
        const T rl = n1r * p1l * expm1(v[1] - w[0]), rr = n1r * p1r * expm1(v[1] - w[1]);
        const T nx = -nl * n1r * expm1(v[1] - v[0]);  // paso de electrones izq -> der vía el defecto
        const T px = -pl * p1r * expm1(w[0] - w[1]);  // paso de huecos izq -> der vía el defecto
        r.Un_l += t.Nt * t.cn * (t.cn * nx + t.cp * (ll + lr)) / den;
        r.Un_r += t.Nt * t.cn * (t.cp * (rl + rr) - t.cn * nx) / den;
        r.Up_l += t.Nt * t.cp * (t.cp * px + t.cn * (ll + rl)) / den;
        r.Up_r += t.Nt * t.cp * (t.cn * (lr + rr) - t.cp * px) / den;
        if (t.q0 != t.q1) {
            const T f = (t.cn * (nl + nr) + t.cp * (p1l + p1r)) / den;
            r.rho += t.Nt * (t.q0 + (t.q1 - t.q0) * f);
        }
    }
    return r;
}

// ---------------------------------------------------------------- ensamblaje

// Sistema lineal de un paso de Newton, en volúmenes finitos y forma mixta.
//
// Cada nodo i aporta cinco incógnitas: los cambios de u, v, w en el nodo y las
// corrientes Jn, Jp del intervalo que va de i a i+1. Las ecuaciones son
//   0: P(i+1/2) - P(i-1/2) + rho = 0
//   1: Jn(i+1/2) - Jn(i-1/2) - (R - G) = 0
//   2: Jp(i+1/2) - Jp(i-1/2) + (R - G) = 0
//   3, 4: Jn y Jp del intervalo = Scharfetter-Gummel (o emisión termoiónica)
//
// Se podrían eliminar las corrientes y dejar tres incógnitas, pero en una capa
// aislada por barreras altas el nivel de cuasi-Fermi lo fijan fugas ~1e-27 veces
// menores que las conductancias internas, y se perderían al restarlas. Con las
// corrientes como incógnitas esa resta nunca ocurre.
void Solver::assemble() {
    using D6 = Dual<6>;
    using D3 = Dual<3>;
    J_.clear();
    std::fill(F_.begin(), F_.end(), 0.0);

    // Suma a la fila r una cantidad que depende de los nodos i e i+1.
    auto add6 = [&](int r, const D6& f, double sign, int i) {
        F_[r] += sign * f.v;
        for (int c = 0; c < 3; ++c) {
            J_(r, kVars * i + c) += sign * f.d[c];
            J_(r, kVars * (i + 1) + c) += sign * f.d[3 + c];
        }
    };
    // Suma a la ecuación eq del nodo una cantidad que solo depende de ese nodo.
    auto add3 = [&](int node, int eq, const D3& f, double sign) {
        const int r = kVars * node + eq;
        F_[r] += sign * f.v;
        for (int c = 0; c < 3; ++c) J_(r, kVars * node + c) += sign * f.d[c];
    };

    for (size_t k = 0; k < iv_.size(); ++k) {
        const Interval& iv = iv_[k];
        const int i = int(k), here = kVars * i, next = here + kVars;
        D6 u[2], v[2], w[2];
        for (int s = 0; s < 2; ++s) {
            u[s] = D6::variable(u_[i + s], 3 * s);
            v[s] = D6::variable(v_[i + s], 3 * s + 1);
            w[s] = D6::variable(w_[i + s], 3 * s + 2);
        }
        D6 P, Jn, Jp;
        fluxes(iv, u, v, w, P, Jn, Jp);
        add6(here, P, +1.0, i);
        add6(next, P, -1.0, i);
        add6(here + 3, Jn, -1.0, i);
        add6(here + 4, Jp, -1.0, i);
        for (int c = 0; c < 2; ++c) {  // c = 0 electrones, 1 huecos
            const int col = here + 3 + c;
            J_(col, col) = 1.0;
            J_(here + 1 + c, col) = 1.0;
            J_(next + 1 + c, col) = -1.0;
        }

        if (iv.iface >= 0) {
            if (iface_[iv.iface].empty()) continue;
            const auto r = iface_rates(iv, u, v, w);
            add6(here, r.rho, 0.5, i);
            add6(next, r.rho, 0.5, i);
            add6(here + 1, r.Un_l, -1.0, i);
            add6(next + 1, r.Un_r, -1.0, i);
            add6(here + 2, r.Up_l, +1.0, i);
            add6(next + 2, r.Up_r, +1.0, i);
            continue;
        }
        for (int s = 0; s < 2; ++s) {  // media caja a cada lado del intervalo
            const int node = i + s;
            const auto b = bulk(mat_[iv.mat_l], D3::variable(u_[node], 0), D3::variable(v_[node], 1),
                                D3::variable(w_[node], 2));
            const D3 net = 0.5 * iv.h * (b.r_srh + b.r_rad + b.r_aug) - G_[2 * k + s];
            add3(node, 0, 0.5 * iv.h * b.rho, +1.0);
            add3(node, 1, net, -1.0);
            add3(node, 2, net, +1.0);
        }
    }

    // Contactos: potencial fijo y recombinación superficial para los portadores.
    const int last = num_nodes() - 1;
    auto contact = [&](int node, const Material& m, const Contact& c, double efm, double phi) {
        const D3 u = D3::variable(u_[node], 0), v = D3::variable(v_[node], 1), w = D3::variable(w_[node], 2);
        const D3 n = m.Nc * exp(v + u + m.chi);
        const D3 p = m.Nv * exp(-u - m.chi - m.Eg - w);
        // En ambos contactos la recombinación saca portadores del semiconductor.
        add3(node, 1, c.Sn * n * expm1(efm - v), +1.0);
        add3(node, 2, c.Sp * p * expm1(w - efm), -1.0);
        fix_row(kVars * node);
        F_[kVars * node] = u_[node] - (-efm - phi);
    };
    contact(0, mat_.front(), left_, efm_l_, phi_l_);
    contact(last, mat_.back(), right_, efm_r_, phi_r_);
    // Después del último nodo no hay intervalo: sus dos corrientes sobran.
    fix_row(kVars * last + 3);
    fix_row(kVars * last + 4);
}

// Reemplaza una fila por la identidad: esa incógnita no cambia.
void Solver::fix_row(int r) {
    J_.clear_row(r);
    J_(r, r) = 1.0;
    F_[r] = 0.0;
}

// ---------------------------------------------------------------- iteraciones

// Un paso de Poisson con los cuasi-Fermi fijos (sistema tridiagonal, algoritmo de
// Thomas). Devuelve el mayor cambio del potencial.
double Solver::step_poisson() {
    assemble();
    const int N = num_nodes();
    std::vector<double> c(N), d(N);
    for (int i = 0; i < N; ++i) {
        const int r = kVars * i;
        const double a = i > 0 ? J_(r, r - kVars) : 0.0;
        const double b = J_(r, r) - (i > 0 ? a * c[i - 1] : 0.0);
        c[i] = (i < N - 1 ? J_(r, r + kVars) : 0.0) / b;
        d[i] = (-F_[r] - (i > 0 ? a * d[i - 1] : 0.0)) / b;
    }
    for (int i = N - 2; i >= 0; --i) d[i] -= c[i] * d[i + 1];
    double change = 0.0;
    for (int i = 0; i < N; ++i) {
        const double step = std::clamp(d[i], -2.0, 2.0);
        if (!std::isfinite(step)) throw std::runtime_error("Poisson produjo valores no finitos");
        u_[i] += step;
        change = std::max(change, std::abs(step));
    }
    return change;
}

// Un paso de la ecuación de continuidad de un solo portador, con todo lo demás fijo.
// Es lineal en la densidad: n_nuevo = n (1 + dv).
double Solver::step_carrier(bool electrons) {
    assemble();
    const int N = num_nodes(), other = electrons ? 1 : 0;
    for (int i = 0; i < N; ++i)
        for (int row : {0, 1 + other, 3 + other}) fix_row(kVars * i + row);
    J_.factorize();
    std::vector<double> d(F_.size());
    for (size_t i = 0; i < d.size(); ++i) d[i] = -F_[i];
    J_.solve(d);
    double change = 0.0;
    for (int i = 0; i < N; ++i) {
        const double rel = electrons ? d[kVars * i + 1] : -d[kVars * i + 2];
        const double ln = rel > -0.99 ? std::log1p(rel) : std::log(0.01);
        if (!std::isfinite(ln)) throw std::runtime_error("la continuidad produjo valores no finitos");
        (electrons ? v_ : w_)[i] += electrons ? ln : -ln;
        change = std::max(change, std::abs(ln));
    }
    return change;
}

bool Solver::solve_poisson_only(int max_it, double tol) {
    for (int it = 0; it < max_it; ++it)
        if (step_poisson() < tol) return true;
    return false;
}

// Método de Gummel: Poisson, electrones y huecos por turnos. Converge despacio,
// pero acepta malos puntos de partida; aquí solo prepara el terreno para Newton.
void Solver::gummel(int iterations) {
    for (int it = 0; it < iterations; ++it) {
        solve_poisson_only(20, 1e-3);
        const double dn = step_carrier(true);
        const double dp = step_carrier(false);
        if (std::max(dn, dp) < 1e-2) break;
    }
}

// Newton acoplado sobre las tres ecuaciones: convergencia cuadrática cerca de la solución.
bool Solver::newton(int max_it, double tol) {
    const int N = num_nodes();
    std::vector<double> d(kVars * N);
    for (int it = 0; it < max_it; ++it) {
        ++newton_its_;
        assemble();
        for (double f : F_)
            if (!std::isfinite(f)) return false;
        J_.factorize();
        for (int i = 0; i < kVars * N; ++i) d[i] = -F_[i];
        J_.solve(d);

        double du = 0.0;
        for (int i = 0; i < N; ++i) du = std::max(du, std::abs(d[kVars * i]));
        if (!std::isfinite(du) || du > 1e4) return false;  // divergió: no insistir
        const double t = du > 4.0 ? 4.0 / du : 1.0;  // amortiguamiento

        double change = du;
        for (int i = 0; i < N; ++i) {
            const double su = t * d[kVars * i];
            // Paso en densidades (n y p siempre positivas), guardado como cuasi-Fermi.
            const double rn = t * (d[kVars * i] + d[kVars * i + 1]);
            const double rp = -t * (d[kVars * i] + d[kVars * i + 2]);
            const double sv = (rn > -0.95 ? std::log1p(rn) : std::log(0.05)) - su;
            const double sw = -(rp > -0.95 ? std::log1p(rp) : std::log(0.05)) - su;
            if (!std::isfinite(sv) || !std::isfinite(sw)) return false;
            u_[i] += su;
            v_[i] += sv;
            w_[i] += sw;
            change = std::max({change, std::abs(sv), std::abs(sw)});
        }
        if (t == 1.0 && change < tol) return true;
    }
    return false;
}

bool Solver::try_solve() {
    constexpr double tol = 1e-7;
    const auto u0 = u_, v0 = v_, w0 = w_;
    auto restore = [&] { u_ = u0; v_ = v0; w_ = w0; };
    try {
        if (newton(40, tol)) return true;
    } catch (const std::runtime_error&) {
    }
    restore();
    try {
        gummel(30);
        if (newton(60, tol)) return true;
    } catch (const std::runtime_error&) {
    }
    restore();
    return false;
}

// ---------------------------------------------------------------- operación

void Solver::apply_bias(double V) {
    V_ = V;
    const double old_l = efm_l_, old_r = efm_r_;
    efm_l_ = forward_left_ ? -V / Vt_ : 0.0;
    efm_r_ = forward_left_ ? 0.0 : -V / Vt_;

    // Punto de partida para Newton: repartir el cambio de voltaje según la
    // resistencia local, dx / (Dn n + Dp p). Así cae casi todo en la región de
    // agotamiento, como en el dispositivo real, y las zonas neutras se desplazan
    // rígidamente con su contacto.
    const double dl = efm_l_ - old_l, dr = efm_r_ - old_r;
    if (dl == 0.0 && dr == 0.0) return;
    const int N = num_nodes();
    std::vector<double> r(N, 0.0);
    for (size_t k = 0; k < iv_.size(); ++k) {
        const Interval& iv = iv_[k];
        double res = 0.0;
        if (iv.iface < 0) {
            const Material& m = mat_[iv.mat_l];
            for (int s = 0; s < 2; ++s) {
                const auto b = bulk<double>(m, u_[k + s], v_[k + s], w_[k + s]);
                res += 0.5 * iv.h / (m.Dn * b.n + m.Dp * b.p);
            }
        }
        r[k + 1] = r[k] + res;
    }
    for (int i = 0; i < N; ++i) {
        const double shift = dl + (dr - dl) * r[i] / r[N - 1];
        u_[i] -= shift;
        v_[i] += shift;
        w_[i] += shift;
    }
}

void Solver::solve_equilibrium() {
    newton_its_ = 0;
    set_dark();
    apply_bias(0.0);
    std::fill(v_.begin(), v_.end(), 0.0);
    std::fill(w_.begin(), w_.end(), 0.0);
    // Punto de partida: cada capa neutra por separado.
    for (size_t k = 0; k < iv_.size(); ++k) {
        if (iv_[k].iface >= 0) continue;
        u_[k] = u_[k + 1] = neutral_potential(mat_[iv_[k].mat_l]);
    }
    if (!solve_poisson_only(500, 1e-10)) throw std::runtime_error("Poisson no convergió en equilibrio");
}

void Solver::solve(double V) {
    newton_its_ = 0;
    double done = V_, step = V - V_;
    const double max_step = 0.1;  // [V]
    if (std::abs(step) > max_step) step = std::copysign(max_step, step);
    const std::vector<double> G_target = G_;

    for (int guard = 0; guard < 10000; ++guard) {
        const double next = std::abs(V - done) <= std::abs(step) ? V : done + step;
        const auto u0 = u_, v0 = v_, w0 = w_;
        apply_bias(next);
        if (try_solve()) {
            done = next;
            if (done == V) return;
            step = std::copysign(std::min(std::abs(step) * 2.0, max_step), V - done);
            continue;
        }
        apply_bias(done);  // volver al último estado bueno
        u_ = u0;
        v_ = v0;
        w_ = w0;
        step *= 0.5;
        if (std::abs(step) < 1e-4) break;
    }

    // Último recurso: encender la luz poco a poco desde el estado actual.
    if (done == V || std::abs(V - done) < 1e-3) {
        apply_bias(V);
        bool ok = true;
        for (double s = 1e-8; ok && s < 1.0001; s *= 10.0) {
            for (size_t i = 0; i < G_.size(); ++i) G_[i] = G_target[i] * std::min(s, 1.0);
            ok = try_solve();
        }
        G_ = G_target;
        if (ok) return;
    }
    throw std::runtime_error("no se logró convergencia cerca de V = " + std::to_string(done) + " V");
}

// ---------------------------------------------------------------- óptica

// Absorción de Beer-Lambert. Integra de forma exacta en cada media caja, así que
// el número de fotones absorbidos no depende de la malla.
std::vector<double> Solver::half_box_generation(const Illumination& L, int k0, int k1) const {
    std::vector<double> g(2 * iv_.size(), 0.0);
    const int M = int(iv_.size());
    for (int k = k0; k < k1; ++k) {
        double flux = L.flux[k] * (1.0 - (L.reflectance.empty() ? 0.0 : L.reflectance[k]));
        for (int j = 0; j < 2 * M && flux > 0; ++j) {
            const int half = L.from_left ? j : 2 * M - 1 - j;
            const Interval& iv = iv_[half / 2];
            if (iv.iface >= 0) continue;
            const double absorbed = -flux * std::expm1(-L.alpha[iv.mat_l][k] * 0.5 * iv.h);
            g[half] += absorbed;
            flux -= absorbed;
        }
    }
    return g;
}

static void check_light(const Illumination& L, size_t layers) {
    if (L.alpha.size() != layers) throw std::invalid_argument("alpha debe tener una fila por capa");
    for (const auto& a : L.alpha)
        if (a.size() != L.flux.size()) throw std::invalid_argument("alpha y flux deben tener el mismo largo");
    if (!L.reflectance.empty() && L.reflectance.size() != L.flux.size())
        throw std::invalid_argument("reflectance y flux deben tener el mismo largo");
}

void Solver::set_illumination(const Illumination& L) {
    check_light(L, mat_.size());
    G_ = half_box_generation(L, 0, int(L.flux.size()));
}

void Solver::set_dark() { std::fill(G_.begin(), G_.end(), 0.0); }

double Solver::photogenerated_current() const {
    double s = 0.0;
    for (double g : G_) s += g;
    return kQ * s;
}

// ---------------------------------------------------------------- resultados

// En estado estacionario la corriente total es la misma en todo x, así que cada portador
// se evalúa donde menos conduce: ahí su cuasi-Fermi cambia más y el redondeo pesa menos.
// En una unión ese punto está junto al contacto donde es minoritario; en un dispositivo de un
// solo portador, en el interior. La recombinación neta entre los dos puntos completa la suma.
//
// Las posiciones van de contacto a contacto: -1 es el izquierdo, k el intervalo entre los
// nodos k y k+1, y num_nodes()-1 el derecho.
double Solver::current_functional(std::vector<double>* grad, std::vector<double>* node_weight) const {
    using D6 = Dual<6>;
    using D3 = Dual<3>;
    const int N = num_nodes(), last = N - 1;
    const auto first_node = [&](int pos) { return std::clamp(pos, 0, last - 1); };

    // Corrientes de electrones y huecos hacia +x en una posición, con sus derivadas.
    const auto currents = [&](int pos, D6& Jn, D6& Jp) {
        const int i = first_node(pos);
        D6 u[2], v[2], w[2];
        for (int t = 0; t < 2; ++t) {
            u[t] = D6::variable(u_[i + t], 3 * t);
            v[t] = D6::variable(v_[i + t], 3 * t + 1);
            w[t] = D6::variable(w_[i + t], 3 * t + 2);
        }
        if (pos >= 0 && pos < last) {
            D6 P;
            fluxes(iv_[pos], u, v, w, P, Jn, Jp);
            return;
        }
        const bool left = pos < 0;
        const int t = left ? 0 : 1;
        const Material& m = left ? mat_.front() : mat_.back();
        const Contact& c = left ? left_ : right_;
        const double efm = left ? efm_l_ : efm_r_, out = left ? -1.0 : 1.0;
        Jn = out * c.Sn * m.Nc * exp(v[t] + u[t] + m.chi) * expm1(efm - v[t]);
        Jp = -out * c.Sp * m.Nv * exp(-u[t] - m.chi - m.Eg - w[t]) * expm1(w[t] - efm);
    };

    int at_n = -1, at_p = -1;
    double g_n = 1e300, g_p = 1e300;
    for (int pos = -1; pos <= last; ++pos) {
        D6 Jn, Jp;
        currents(pos, Jn, Jp);
        const int t = pos == last ? 3 : 0;
        const double gn = std::abs(Jn.d[t + 1]) + std::abs(Jn.v), gp = std::abs(Jp.d[t + 2]) + std::abs(Jp.v);
        if (gn < g_n) g_n = gn, at_n = pos;
        if (gp < g_p) g_p = gp, at_p = pos;
    }

    const double sign = forward_left_ ? 1.0 : -1.0;  // J > 0 es corriente directa
    double J = 0.0;
    if (grad) grad->assign(kVars * N, 0.0);
    const auto add6 = [&](const D6& f, double s, int i) {
        J += s * f.v;
        if (grad)
            for (int c = 0; c < 6; ++c) (*grad)[kVars * (i + c / 3) + c % 3] += s * f.d[c];
    };
    D6 Jn, Jp, other;
    currents(at_n, Jn, other);
    currents(at_p, other, Jp);
    add6(Jn, sign, first_node(at_n));
    add6(Jp, sign, first_node(at_p));

    // Peso de la recombinación de cada nodo al llevar las dos corrientes a la misma posición.
    // Dentro de una interfaz parte de la corriente va por los defectos: se usa el intervalo anterior.
    std::vector<double> wn(N, 0.0), wp(N, 0.0);
    int meet = at_p;
    if (at_p >= 0 && at_p < last && iv_[at_p].iface >= 0) wp[meet--] = sign;
    for (int i = meet + 1; i <= at_n; ++i) wn[i] = -sign;
    for (int i = at_n + 1; i <= meet; ++i) wn[i] = sign;

    for (int i = 0; i < last; ++i) {
        const Interval& iv = iv_[i];
        if (wn[i] == 0.0 && wn[i + 1] == 0.0 && wp[i] == 0.0 && wp[i + 1] == 0.0) continue;
        if (iv.iface >= 0) {
            if (iface_[iv.iface].empty()) continue;
            D6 u[2], v[2], w[2];
            for (int t = 0; t < 2; ++t) {
                u[t] = D6::variable(u_[i + t], 3 * t);
                v[t] = D6::variable(v_[i + t], 3 * t + 1);
                w[t] = D6::variable(w_[i + t], 3 * t + 2);
            }
            const auto r = iface_rates(iv, u, v, w);
            add6(wn[i] * r.Un_l + wn[i + 1] * r.Un_r + wp[i] * r.Up_l + wp[i + 1] * r.Up_r, 1.0, i);
            continue;
        }
        for (int t = 0; t < 2; ++t) {
            const int node = i + t;
            const auto b = bulk(mat_[iv.mat_l], D3::variable(u_[node], 0), D3::variable(v_[node], 1),
                                D3::variable(w_[node], 2));
            const D3 net = 0.5 * iv.h * (b.r_srh + b.r_rad + b.r_aug) - G_[2 * i + t];
            const double weight = wn[node] + wp[node];
            J += weight * net.v;
            if (grad)
                for (int c = 0; c < 3; ++c) (*grad)[kVars * node + c] += weight * net.d[c];
        }
    }
    if (node_weight) {
        node_weight->resize(N);
        for (int i = 0; i < N; ++i) (*node_weight)[i] = wn[i] + wp[i];
    }
    return J;
}

double Solver::current() const { return kQ * current_functional(); }

std::vector<double> Solver::quantum_efficiency(const Illumination& probe) {
    check_light(probe, mat_.size());
    std::vector<double> grad, weight;
    current_functional(&grad, &weight);
    assemble();
    J_.factorize();

    const int K = int(probe.flux.size());
    std::vector<double> qe(K), d(kVars * num_nodes());
    for (int k = 0; k < K; ++k) {
        const auto g = half_box_generation(probe, k, k + 1);
        // F(x, G) = 0  =>  A dx = -dF/dG dG
        std::fill(d.begin(), d.end(), 0.0);
        double dJ = 0.0;
        for (size_t j = 0; j < g.size(); ++j) {
            const int node = int(j / 2 + j % 2);
            d[kVars * node + 1] -= g[j];
            d[kVars * node + 2] += g[j];
            dJ -= weight[node] * g[j];
        }
        J_.solve(d);
        for (size_t i = 0; i < d.size(); ++i) dJ += grad[i] * d[i];
        qe[k] = -dJ / probe.flux[k];
    }
    return qe;
}

double Solver::current_nonuniformity() const {
    double lo = 1e300, hi = -1e300;
    for (size_t k = 0; k < iv_.size(); ++k) {
        double P, Jn, Jp;
        fluxes<double>(iv_[k], &u_[k], &v_[k], &w_[k], P, Jn, Jp);
        double total = Jn + Jp;
        if (iv_[k].iface >= 0) {
            // Corriente que cruza por los defectos: capturan un electrón de un lado y un hueco del otro.
            const auto r = iface_rates<double>(iv_[k], &u_[k], &v_[k], &w_[k]);
            total += r.Up_l - r.Un_l;
        }
        lo = std::min(lo, total);
        hi = std::max(hi, total);
    }
    return kQ * (hi - lo);
}

Profile Solver::profile() const {
    const int N = num_nodes();
    Profile r;
    r.x = x_;
    for (auto* a : {&r.Ec, &r.Ev, &r.EFn, &r.EFp, &r.n, &r.p, &r.rho, &r.R_srh, &r.R_rad, &r.R_aug, &r.G,
                    &r.field, &r.Jn, &r.Jp})
        a->assign(N, 0.0);
    std::vector<double> vol(N, 0.0), cnt(N, 0.0);
    const double total = (forward_left_ ? 1.0 : -1.0) * current_functional();
    for (size_t k = 0; k < iv_.size(); ++k) {
        const Interval& iv = iv_[k];
        // Una interfaz no aporta: ahí parte de la corriente cambia de banda en los defectos,
        // y cada cara debe mostrar la corriente de su propia capa.
        if (iv.iface >= 0) continue;
        const Material& m = mat_[iv.mat_l];
        const Bulk<double> end[2] = {bulk<double>(m, u_[k], v_[k], w_[k]),
                                     bulk<double>(m, u_[k + 1], v_[k + 1], w_[k + 1])};
        double P, Jn, Jp;
        fluxes<double>(iv, &u_[k], &v_[k], &w_[k], P, Jn, Jp);
        // El cuasi-Fermi del portador que más conduce es casi plano, y su corriente saldría
        // llena de ruido de redondeo: se obtiene restando la otra de la total.
        if (m.Dn * (end[0].n + end[1].n) > m.Dp * (end[0].p + end[1].p)) Jn = total - Jp;
        else Jp = total - Jn;
        for (int s = 0; s < 2; ++s) {
            const int i = int(k) + s;
            const auto& b = end[s];
            r.Jn[i] += kQ * Jn;
            r.Jp[i] += kQ * Jp;
            cnt[i] += 1.0;
            const double h = 0.5 * iv.h;
            vol[i] += h;
            r.Ec[i] += h * (-u_[i] - m.chi) * Vt_;
            r.Ev[i] += h * (-u_[i] - m.chi - m.Eg) * Vt_;
            r.n[i] += h * b.n;
            r.p[i] += h * b.p;
            r.rho[i] += h * b.rho;
            r.R_srh[i] += h * b.r_srh;
            r.R_rad[i] += h * b.r_rad;
            r.R_aug[i] += h * b.r_aug;
            r.G[i] += G_[2 * k + s];
            r.field[i] += -h * (u_[k + 1] - u_[k]) * Vt_ / iv.h;
        }
    }
    for (int i = 0; i < N; ++i) {
        for (auto* a : {&r.Ec, &r.Ev, &r.n, &r.p, &r.rho, &r.R_srh, &r.R_rad, &r.R_aug, &r.G, &r.field})
            (*a)[i] /= vol[i];
        r.Jn[i] /= cnt[i];
        r.Jp[i] /= cnt[i];
        r.EFn[i] = v_[i] * Vt_;
        r.EFp[i] = w_[i] * Vt_;
    }
    return r;
}

}  // namespace sim1d
