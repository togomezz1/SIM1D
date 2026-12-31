// Estado estacionario: malla, contactos, métodos de Newton y de Gummel, resultados.
#include "sim1d/physics.hpp"

#include <stdexcept>
#include <string>

namespace sim1d {

namespace {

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

void check(const Layer& L) {
    if (!(L.Eg > 0) || !(L.eps > 0) || !(L.Nc > 0) || !(L.Nv > 0) || !(L.mu_n > 0) || !(L.mu_p > 0))
        throw std::invalid_argument("parámetros no positivos en la capa '" + L.name + "'");
}

}  // namespace

// ---------------------------------------------------------------- construcción

Solver::Solver(const Device& dev) : dev_(dev), Vt_(kBoltzmannEV * dev.T) {
    if (dev.layers.empty()) throw std::invalid_argument("el dispositivo no tiene capas");
    if (!(dev.T > 0)) throw std::invalid_argument("la temperatura debe ser positiva");
    for (const Layer& L : dev.layers) {
        if (!(L.thickness > 0)) throw std::invalid_argument("la capa '" + L.name + "' no tiene espesor");
        check(L);
        if (L.at.size() != L.samples.size() || L.at.size() == 1 || !std::is_sorted(L.at.begin(), L.at.end()))
            throw std::invalid_argument("composición gradual mal definida en la capa '" + L.name + "'");
        for (const Layer& s : L.samples) {
            check(s);
            if (!std::equal(s.defects.begin(), s.defects.end(), L.samples[0].defects.begin(), L.samples[0].defects.end(),
                            [](const Defect& a, const Defect& b) { return a.more.size() == b.more.size(); }))
                throw std::invalid_argument("los defectos de la capa '" + L.name + "' cambian de número");
        }
        if (L.ions > 0) nv_ = 7;
    }
    for (const Interface& f : dev.interfaces)
        for (const Defect& D : f.defects)
            if (!D.more.empty()) throw std::invalid_argument("los defectos de una interfaz son de un solo nivel");
    dev_.interfaces.resize(dev.layers.size() - 1);

    build_mesh();
    allocate();

    // En banda plana, Phi = -(potencial neutro), porque Ec - EF = -u - chi con EF = 0.
    phi_l_ = dev.left.flat_band ? -neutral_potential(mat_.front()) : dev.left.work_function / Vt_;
    phi_r_ = dev.right.flat_band ? -neutral_potential(mat_.back()) : dev.right.work_function / Vt_;
    // El contacto de mayor función de trabajo es el lado "p": ahí el voltaje positivo es directo.
    forward_left_ = phi_l_ >= phi_r_;
    try {
        refine(0.0);
    } catch (const std::runtime_error&) {
        // solve_equilibrium() volverá a fallar, y avisará, cuando lo llame el usuario
    }
}

// Propiedades de una capa a una distancia x de su borde izquierdo. Las que suelen variar en
// órdenes de magnitud se interpolan en escala logarítmica.
Layer Solver::sample(int layer, double x) const {
    const Layer& L = dev_.layers[layer];
    if (L.at.empty()) return L;
    const double s = std::clamp(x / L.thickness, L.at.front(), L.at.back());
    size_t j = std::upper_bound(L.at.begin(), L.at.end(), s) - L.at.begin();
    j = std::clamp<size_t>(j, 1, L.at.size() - 1);
    const Layer &a = L.samples[j - 1], &b = L.samples[j];
    const double t = L.at[j] > L.at[j - 1] ? (s - L.at[j - 1]) / (L.at[j] - L.at[j - 1]) : 1.0;
    const auto line = [t](double p, double q) { return p + t * (q - p); };
    const auto log = [&](double p, double q) { return p > 0 && q > 0 ? p * std::pow(q / p, t) : line(p, q); };
    Layer r = a;
    for (double Layer::*f : {&Layer::Eg, &Layer::chi, &Layer::eps, &Layer::mu_n, &Layer::mu_p}) r.*f = line(a.*f, b.*f);
    for (double Layer::*f : {&Layer::Nc, &Layer::Nv, &Layer::vth_n, &Layer::vth_p, &Layer::Nd, &Layer::Na, &Layer::tau_n,
                             &Layer::tau_p, &Layer::B_rad, &Layer::Cn_auger, &Layer::Cp_auger})
        r.*f = log(a.*f, b.*f);
    const auto move = [&](Level& p, const Level& q) {
        p.Et = line(p.Et, q.Et);
        p.sigma_n = log(p.sigma_n, q.sigma_n);
        p.sigma_p = log(p.sigma_p, q.sigma_p);
    };
    for (size_t i = 0; i < r.defects.size(); ++i) {
        Defect& p = r.defects[i];
        const Defect& q = b.defects[i];
        p.Nt = log(p.Nt, q.Nt);
        move(p, q);
        for (size_t s = 0; s < p.more.size(); ++s) move(p.more[s], q.more[s]);
    }
    r.ions = L.ions;
    r.ion_diffusion = L.ion_diffusion;
    r.trap_tunnel = L.trap_tunnel;
    r.mass_n = L.mass_n;
    r.mass_p = L.mass_p;
    return r;
}

Solver::Material Solver::material(const Layer& L) const {
    const double t = dev_.T / kTRef;
    Material m;
    m.chi = L.chi / Vt_;
    m.Eg = L.Eg / Vt_;
    m.Nc = L.Nc * std::pow(t, 1.5);
    m.Nv = L.Nv * std::pow(t, 1.5);
    m.ln_Nc = std::log(m.Nc);
    m.ln_Nv = std::log(m.Nv);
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
    m.ions = L.ions;
    m.D_ion = L.ion_diffusion;
    if (L.tau_n > 0 && L.tau_p > 0) {
        // Tiempos de vida: equivalen a un defecto neutro a mitad de gap con Nt*cn = 1/tau.
        const double ni = std::sqrt(m.ni2);
        m.traps.push_back({0, 0, 1.0, 1.0 / L.tau_n, 1.0 / L.tau_p, ni, ni});
    }
    for (const Defect& D : L.defects) {
        if (!(D.Nt > 0)) continue;
        if (D.more.size() >= kMaxLevels) throw std::invalid_argument("un defecto de la capa '" + L.name + "' tiene demasiados niveles");
        const auto trap = [&](const Level& e, size_t s) {  // s: electrones que ya tenía
            return Trap{D.charge(s), D.charge(s + 1), D.Nt, e.sigma_n * m.vth_n, e.sigma_p * m.vth_p,
                        m.Nc * std::exp(-(L.Eg - e.Et) / Vt_), m.Nv * std::exp(-e.Et / Vt_)};
        };
        if (D.more.empty()) {
            m.traps.push_back(trap(D, 0));
            continue;
        }
        std::vector<Trap> chain{trap(D, 0)};
        for (const Level& e : D.more) chain.push_back(trap(e, chain.size()));
        m.chains.push_back(std::move(chain));
    }
    if (L.trap_tunnel) {
        // Alcance del túnel para una pendiente de 1 kT/cm: 1 / (2 k), con k el número de onda a 1 kT del borde.
        m.reach_n = 0.5 / (kWave * std::sqrt(L.mass_n * Vt_));
        m.reach_p = 0.5 / (kWave * std::sqrt(L.mass_p * Vt_));
    }
    return m;
}

void Solver::build_mesh() {
    x_.push_back(0.0);
    for (size_t k = 0; k < dev_.layers.size(); ++k) {
        const Layer& L = dev_.layers[k];
        const double x0 = x_.back();
        double s = 0.0;
        x0_.push_back(x0);
        for (double h : graded_steps(L.thickness, dev_.mesh.h_min, dev_.mesh.growth, L.thickness * dev_.mesh.h_max)) {
            for (double kink : L.kinks) {
                const double part = kink * L.thickness - s;
                if (part < 1e-3 * h || h - part < 1e-3 * h) continue;
                iv_.push_back({int(k), part, -1, 0, 0});
                s += part;
                x_.push_back(x0 + s);
                h -= part;
            }
            iv_.push_back({int(k), h, -1, 0, 0});
            s += h;
            x_.push_back(x0 + s);
        }
        x_.back() = x0 + L.thickness;
        if (k + 1 == dev_.layers.size()) break;
        // Si hay salto de bandas, defectos o iones, la interfaz lleva dos nodos en la misma
        // posición, unidos por emisión termoiónica. Si no (homounión), basta uno.
        const Layer a = sample(int(k), L.thickness), b = sample(int(k) + 1, 0.0);
        const bool same = std::abs(a.chi - b.chi) < 1e-9 * Vt_ && std::abs(a.Eg - b.Eg) < 1e-9 * Vt_;
        const auto& traps = dev_.interfaces[k].defects;
        const bool defects = std::any_of(traps.begin(), traps.end(), [](const Defect& D) { return D.Nt > 0; });
        if (!same || defects || a.ions > 0 || b.ions > 0) {
            iv_.push_back({int(k), 1e-12, int(k), 0, 0});
            x_.push_back(x_.back());
        }
    }
}

// Da un material a cada extremo de cada intervalo: uno solo por capa si es uniforme, y uno por
// nodo si su composición cambia.
void Solver::assign_materials() {
    mat_.clear();
    slots_ = 0;
    for (size_t k = 0; k < iv_.size(); ++k) {
        Interval& iv = iv_[k];
        if (iv.iface >= 0) continue;
        const double x0 = x0_[iv.layer];
        if (k == 0 || iv_[k - 1].iface >= 0 || iv_[k - 1].layer != iv.layer)
            mat_.push_back(material(sample(iv.layer, x_[k] - x0)));
        iv.mat_l = int(mat_.size()) - 1;
        if (!dev_.layers[iv.layer].at.empty()) mat_.push_back(material(sample(iv.layer, x_[k + 1] - x0)));
        iv.mat_r = int(mat_.size()) - 1;
    }
    for (const Material& m : mat_) {
        size_t count = 0;
        for (const Trap& t : m.traps) count += t.q0 != t.q1 ? 2 : 0;
        for (const auto& c : m.chains) count += c[0].q0 != c[0].q1 ? c.size() + 1 : 0;
        slots_ = std::max(slots_, count);
    }

    iface_.assign(dev_.interfaces.size(), {});
    max_sheet_ = 0;
    for (size_t k = 0; k < iv_.size(); ++k) {
        Interval& iv = iv_[k];
        if (iv.iface < 0) continue;
        iv.mat_l = iv_[k - 1].mat_r;
        iv.mat_r = iv_[k + 1].mat_l;
        const Material &a = mat_[iv.mat_l], &b = mat_[iv.mat_r];
        size_t charged = 0;
        for (const Defect& D : dev_.interfaces[iv.iface].defects) {
            if (!(D.Nt > 0)) continue;
            iface_[iv.iface].push_back({D.charge(0), D.charge(1), D.Nt, D.sigma_n * std::min(a.vth_n, b.vth_n),
                                        D.sigma_p * std::min(a.vth_p, b.vth_p), D.Et / Vt_});
            charged += D.charged;
        }
        max_sheet_ = std::max(max_sheet_, charged);
    }

    // Material de cada nodo. En una interfaz de un solo nodo las bandas de los dos lados coinciden.
    node_mat_.resize(iv_.size() + 1);
    for (size_t i = 0; i < node_mat_.size(); ++i)
        node_mat_[i] = i < iv_.size() && iv_[i].iface < 0 ? iv_[i].mat_l : iv_[i - 1].mat_r;

    links_.clear();
    for (size_t k = 0; k < iv_.size(); ++k) {
        const int f = iv_[k].iface;
        if (f < 0 || !dev_.interfaces[f].trap_tunnel) continue;
        int slot = 2 * f * int(max_sheet_);
        for (size_t j = 0; j < iface_[f].size(); ++j) {
            const bool charged = iface_[f][j].q0 != iface_[f][j].q1;
            links_.push_back({int(k), j, charged ? slot : -1, {}, {}});
            if (charged) slot += 2;
        }
    }
}

void Solver::allocate() {
    assign_materials();
    const int N = num_nodes(), size = nv_ * N + int(links_.size());
    for (auto* a : {&u_, &v_, &w_, &z_}) a->assign(N, 0.0);
    G_.assign(2 * iv_.size(), 0.0);
    Jn_.assign(iv_.size(), 0.0);
    Jp_.assign(iv_.size(), 0.0);
    sys_.J = BandMatrix(size, nv_ + 2);
    sys_.F.assign(size, 0.0);
    // La corriente se lee en el intervalo más ancho: ahí pesa menos el redondeo del campo eléctrico.
    cut_ = 0;
    for (size_t k = 0; k < iv_.size(); ++k)
        if (iv_[k].iface < 0 && iv_[k].h > iv_[cut_].h) cut_ = int(k);
}

// Parte los intervalos donde una banda cambia más de max_drop kT en el estado actual, que se
// pierde. Dice si había alguno. El pico de recombinación de una unión mide unos pocos kT: una
// malla que solo mira el espesor de la capa puede saltárselo. En una capa graduada las densidades
// siguen al gap y se pide el doble.
bool Solver::split_intervals() {
    std::vector<Interval> iv;
    std::vector<double> x{0.0};
    for (size_t k = 0; k < iv_.size(); ++k) {
        Interval part = iv_[k];
        const Material &a = mat_[part.mat_l], &b = mat_[part.mat_r];
        const double du = u_[k + 1] - u_[k], dc = du + (b.chi - a.chi), dv = dc + (b.Eg - a.Eg);
        const double drop = std::max({std::abs(du), std::abs(dc), std::abs(dv)});
        const double limit = dev_.mesh.max_drop * (part.mat_l == part.mat_r ? 1.0 : 0.5);
        const int m = part.iface >= 0 ? 1 : std::max(1, int(std::ceil(drop / limit)));
        part.h /= m;
        for (int j = 1; j <= m; ++j) {
            iv.push_back(part);
            x.push_back(x_[k] + (x_[k + 1] - x_[k]) * j / m);
        }
    }
    if (iv.size() == iv_.size()) return false;
    iv_ = std::move(iv);
    x_ = std::move(x);
    allocate();
    return true;
}

void Solver::refine(double V) {
    // El borde de la zona de carga con el voltaje V también debe quedar en la parte fina.
    if (V != 0.0) V -= 0.3 + 0.2 * std::abs(V);
    for (int pass = 0; pass < 5; ++pass) {
        solve_equilibrium();
        if (V != 0.0) solve(V);
        if (!split_intervals()) break;
    }
    solve_equilibrium();
}

std::vector<HalfBox> Solver::half_boxes() const {
    std::vector<HalfBox> r;
    for (size_t k = 0; k < iv_.size(); ++k) {
        const Interval& iv = iv_[k];
        const double a = x_[k] - x0_[iv.layer], b = a + iv.h, mid = a + 0.5 * iv.h;
        if (iv.iface >= 0) r.insert(r.end(), 2, {-1, 0.0, 0.0});
        else r.push_back({iv.layer, a, mid}), r.push_back({iv.layer, mid, b});
    }
    return r;
}

// Potencial que anula la carga con EF = 0 (bisección: la carga es monótona en u).
double Solver::neutral_potential(const Material& m) const {
    double lo = -m.chi - m.Eg - 40.0, hi = -m.chi + 40.0;
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (mid <= lo || mid >= hi) break;
        (bulk<double>(m, mid, 0.0, 0.0, TimeRule<double>(), 0, nullptr).rho > 0 ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

double Solver::built_in_voltage() const { return std::abs(phi_l_ - phi_r_) * Vt_; }

// ---------------------------------------------------------------- iteraciones

void Solver::RealSystem::clear() {
    J.clear();
    std::fill(F.begin(), F.end(), 0.0);
}

// Reemplaza una fila por la identidad: esa incógnita no cambia.
void Solver::RealSystem::fix_row(int r) {
    J.clear_row(r);
    J(r, r) = 1.0;
    F[r] = 0.0;
}

void Solver::assemble_newton() {
    sys_.clear();
    assemble(sys_, rule_, ion_rule_);
}

// Parte de la corriente total/q en el corte que no depende de la solución del sistema lineal.
double Solver::current_now() const {
    double J = 0.0;
    if (rule_.on()) {
        double P, Jn, Jp;
        fluxes<double>(iv_[cut_], &u_[cut_], &v_[cut_], &w_[cut_], P, Jn, Jp);
        J -= rule_.a * P + history(rule_, &Stored::P, cut_);
    }
    for (const Channel& c : channels_)
        if (const double sign = crossing(c)) J += sign * channel_flow(c);
    for (const Link& l : links_) {
        const std::vector<Source> over = crossing_tails(l, cut_);
        if (over.empty()) continue;
        const Captures r = captures(l, sources(l), over);
        for (size_t s = 0; s < over.size(); ++s) J += crossing(l, over[s], cut_) * r.flow[s];
    }
    return J;
}

double Solver::channel_flow(const Channel& c) const {
    const std::vector<double>&qa = c.from == kV ? v_ : w_, &qb = c.to == kV ? v_ : w_;
    return channel_flow<double>(c, u_[c.a], qa[c.a], c.b < 0 ? efm_l_ : c.b >= num_nodes() ? efm_r_ : qb[c.b]);
}

double Solver::crossing(const Channel& c) const {
    if (cut_ < std::min(c.a, c.b) || cut_ >= std::max(c.a, c.b)) return 0.0;
    return (c.to == kW && c.from == kW ? 1.0 : -1.0) * (c.b > c.a ? 1.0 : -1.0);
}

// Menos la derivada del residuo respecto al voltaje [1/V]: lo que mueve al sistema un cambio en
// el nivel de Fermi del contacto donde se aplica.
std::vector<double> Solver::voltage_column() const {
    std::vector<double> e(sys_.F.size(), 0.0);
    const int node = forward_left_ ? 0 : num_nodes() - 1, r = nv_ * node;
    const Contact& c = forward_left_ ? dev_.left : dev_.right;
    const double efm = forward_left_ ? efm_l_ : efm_r_;
    e[r + kU] = 1.0;
    e[r + kV] = c.Sn * electrons(at(node), u_[node], v_[node]) * std::exp(efm - v_[node]);
    e[r + kW] = c.Sp * holes(at(node), u_[node], w_[node]) * std::exp(w_[node] - efm);
    for (const Channel& ch : channels_) {
        if (ch.b != (forward_left_ ? -1 : num_nodes())) continue;
        using D1 = Dual<1>;
        const D1 flow = channel_flow<D1>(ch, u_[ch.a], (ch.from == kV ? v_ : w_)[ch.a], D1::variable(efm, 0));
        e[nv_ * ch.a + ch.from] += (ch.from == kV ? -1.0 : 1.0) * flow.d[0];
    }
    for (double& x : e) x /= Vt_;
    return e;
}

// Un paso de Poisson con los cuasi-Fermi fijos (sistema tridiagonal, algoritmo de
// Thomas). Devuelve el mayor cambio del potencial.
double Solver::step_poisson() {
    assemble_newton();
    const int N = num_nodes();
    std::vector<double> c(N), d(N);
    for (int i = 0; i < N; ++i) {
        const int r = nv_ * i;
        const double a = i > 0 ? sys_.J(r, r - nv_) : 0.0;
        const double b = sys_.J(r, r) - (i > 0 ? a * c[i - 1] : 0.0);
        c[i] = (i < N - 1 ? sys_.J(r, r + nv_) : 0.0) / b;
        d[i] = (-sys_.F[r] - (i > 0 ? a * d[i - 1] : 0.0)) / b;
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
double Solver::step_carrier(int variable) {
    assemble_newton();
    const int N = num_nodes(), flux = variable == kV ? kJn : kJp;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < nv_; ++j)
            if (j != variable && j != flux) sys_.fix_row(nv_ * i + j);
    sys_.J.factorize();
    std::vector<double> d(sys_.F.size());
    for (size_t i = 0; i < d.size(); ++i) d[i] = -sys_.F[i];
    sys_.J.solve(d);
    double change = 0.0;
    const double sign = variable == kV ? 1.0 : -1.0;
    for (int i = 0; i < N; ++i) {
        const double rel = sign * d[nv_ * i + variable];
        const double ln = rel > -0.99 ? std::log1p(rel) : std::log(0.01);
        if (!std::isfinite(ln)) throw std::runtime_error("la continuidad produjo valores no finitos");
        (variable == kV ? v_ : w_)[i] += sign * ln;
        change = std::max(change, std::abs(ln));
    }
    return change;
}

bool Solver::solve_poisson_only(int max_it, double tol) {
    preparing_ = true;
    bool ok = false;
    for (int it = 0; it < max_it && !ok; ++it) ok = step_poisson() < tol;
    preparing_ = false;
    return ok;
}

// Método de Gummel: Poisson, electrones y huecos por turnos. Converge despacio,
// pero acepta malos puntos de partida; aquí solo prepara el terreno para Newton.
void Solver::gummel(int iterations) {
    for (int it = 0; it < iterations; ++it) {
        solve_poisson_only(20, 1e-3);
        preparing_ = true;
        const double dn = step_carrier(kV);
        const double dp = step_carrier(kW);
        preparing_ = false;
        if (std::max(dn, dp) < 1e-2) break;
    }
}

// Newton acoplado sobre todas las ecuaciones: convergencia cuadrática cerca de la solución.
bool Solver::newton(int max_it, double tol) {
    const int N = num_nodes(), size = int(sys_.F.size());
    std::vector<double> d(size);
    double before = 1e300;  // cambio en la iteración anterior
    for (int it = 0; it < max_it; ++it) {
        ++newton_its_;
        update_channels();
        assemble_newton();
        for (double f : sys_.F)
            if (!std::isfinite(f)) return false;
        sys_.J.factorize();
        for (int i = 0; i < size; ++i) d[i] = -sys_.F[i];
        sys_.J.solve(d);

        // Si va despacio, que el paso tenga en cuenta que las barreras de túnel cambian con él.
        const auto barriers = [&](std::vector<double>& x) { return it < 3 ? 0.0 : follow_barriers(sys_.J, x, 1, 1e-3)[0]; };

        double J = current_now() + barriers(d), dV = 0.0;
        J += current_response(d, rule_.a);
        if (circuit_.on) {  // el voltaje del dispositivo es una incógnita más
            std::vector<double> e = voltage_column();
            sys_.J.solve(e);
            const double extra = barriers(e), slope = extra + current_response(e, rule_.a);
            const double unit = forward_left_ ? kQ : -kQ;
            dV = (circuit_.gamma - circuit_.alpha * V_ - circuit_.beta * unit * J) /
                 (circuit_.alpha + circuit_.beta * unit * slope);
            for (int i = 0; i < size; ++i) d[i] += dV * e[i];
            J += dV * slope;
        }

        double du = 0.0;
        for (int i = 0; i < N; ++i) du = std::max(du, std::abs(d[nv_ * i]));
        if (!std::isfinite(du) || du > 1e4) return false;  // divergió: no insistir
        const double t = du > 4.0 ? 4.0 / du : 1.0;  // amortiguamiento

        // Paso en densidades (siempre positivas), guardado como cuasi-Fermi.
        const auto log_step = [](double r) { return r > -0.95 ? std::log1p(r) : std::log(0.05); };
        double change = du;
        for (int i = 0; i < N; ++i) {
            const double* di = &d[nv_ * i];
            const double su = t * di[kU];
            const double sv = log_step(t * (di[kU] + di[kV])) - su;
            const double sw = -log_step(-t * (di[kU] + di[kW])) - su;
            const double sz = has_ions() && di[kZ] != 0.0 ? -log_step(-t * (di[kU] + di[kZ])) - su : 0.0;
            if (!std::isfinite(sv) || !std::isfinite(sw) || !std::isfinite(sz)) return false;
            u_[i] += su;
            v_[i] += sv;
            w_[i] += sw;
            z_[i] += sz;
            change = std::max({change, std::abs(sv), std::abs(sw), std::abs(sz)});
        }
        if (dV != 0.0) set_contacts(V_ + t * dV);
        // Cerca de la solución cada cambio es el cuadrado del anterior. Si ya no baja, es que llegó al
        // error de redondeo, que se nota en portadores casi ausentes (menos de uno por cm^3).
        const bool rounding = change < 1e-5 && change > 0.5 * before;
        before = change;
        if (t == 1.0 && (change < tol || rounding)) {
            for (size_t k = 0; k < iv_.size(); ++k) {
                Jn_[k] = d[nv_ * k + kJn];
                Jp_[k] = d[nv_ * k + kJp];
            }
            J_ = J;
            return true;
        }
    }
    return false;
}

void Solver::restore(const State& s) {
    u_ = s[0];
    v_ = s[1];
    w_ = s[2];
    z_ = s[3];
}

bool Solver::try_solve() {
    constexpr double tol = 1e-7;
    const State start = state();
    const double V = V_;
    for (bool prepare : {false, true}) {
        try {
            if (prepare) gummel(30);
            if (newton(prepare ? 60 : 40, tol)) return true;
        } catch (const std::runtime_error&) {
            preparing_ = false;
        }
        restore(start);
        set_contacts(V);
    }
    return false;
}

// ---------------------------------------------------------------- operación

void Solver::set_contacts(double V) {
    V_ = V;
    efm_l_ = forward_left_ ? -V / Vt_ : 0.0;
    efm_r_ = forward_left_ ? 0.0 : -V / Vt_;
}

// Cambia el voltaje y da el punto de partida para Newton: reparte el cambio según la
// resistencia local, dx / (Dn n + Dp p). Así cae casi todo en la región de agotamiento, como en
// el dispositivo real, y las zonas neutras se desplazan rígidamente con su contacto.
void Solver::apply_bias(double V) {
    const double old_l = efm_l_, old_r = efm_r_;
    set_contacts(V);
    const double dl = efm_l_ - old_l, dr = efm_r_ - old_r;
    if (dl == 0.0 && dr == 0.0) return;
    const int N = num_nodes();
    std::vector<double> r(N, 0.0);
    for (size_t k = 0; k < iv_.size(); ++k) {
        const Interval& iv = iv_[k];
        double res = 0.0;
        for (int s = 0; s < 2 && iv.iface < 0; ++s) {
            const Material& m = mat_[s ? iv.mat_r : iv.mat_l];
            res += 0.5 * iv.h / (m.Dn * electrons(m, u_[k + s], v_[k + s]) + m.Dp * holes(m, u_[k + s], w_[k + s]));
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

// Pone el voltaje V en los terminales. Con una resistencia en serie no se sabe cuánto queda sobre
// el dispositivo, y pasa a ser una incógnita más: V = V_int + Rs (J + Gsh V_int).
void Solver::connect(double V) {
    circuit_.on = Rs_ > 0;
    if (!circuit_.on) return apply_bias(V);
    circuit_.alpha = 1.0 + Rs_ * Gsh_;
    circuit_.beta = Rs_;
    circuit_.gamma = V;
}

// Vuelve al estado estacionario: ninguna cantidad cambia con el tiempo.
void Solver::stand_still() {
    rule_ = ion_rule_ = {};
    circuit_.on = moving_ = false;
    still_ = true;
}

void Solver::solve_equilibrium() {
    newton_its_ = 0;
    set_dark();
    set_contacts(0.0);
    stand_still();
    J_ = 0.0;
    for (auto* a : {&v_, &w_, &Jn_, &Jp_}) std::fill(a->begin(), a->end(), 0.0);
    // Punto de partida: cada capa neutra por separado, con sus iones repartidos por igual.
    past_[0].ions.assign(num_nodes(), 0.0);
    for (size_t k = 0; k < iv_.size(); ++k) {
        const Interval& iv = iv_[k];
        if (iv.iface >= 0) continue;
        if (k == 0 || iv_[k - 1].iface >= 0 || iv_[k - 1].mat_r != iv.mat_l) u_[k] = neutral_potential(mat_[iv.mat_l]);
        u_[k + 1] = iv.mat_r == iv.mat_l ? u_[k] : neutral_potential(mat_[iv.mat_r]);
        past_[0].ions[k] = past_[0].ions[k + 1] = mat_[iv.mat_l].ions;
    }
    if (!solve_poisson_only(500, 1e-10)) throw std::runtime_error("Poisson no convergió en equilibrio");
    find_junctions();
    if (has_ions()) {
        settle_ions();
        find_junctions();
    }
    update_channels();
    settled_ = true;
}

void Solver::solve(double V) {
    newton_its_ = 0;
    stand_still();
    double done = voltage(), step = V - done;
    // Con túnel de banda a banda puede haber más de una solución: pasos cortos para seguir la misma, y
    // solo se acepta si es estable.
    const bool several = std::any_of(dev_.interfaces.begin(), dev_.interfaces.end(), [](const Interface& f) { return f.band_to_band; });
    const double max_step = several ? 0.05 : 0.1;  // [V]
    if (std::abs(step) > max_step) step = std::copysign(max_step, step);
    const std::vector<double> G_target = G_;
    // Con iones, seguirlos equivale a dar un paso de tiempo larguísimo: así conservan su número.
    const auto attempt = [&] { return has_ions() && ions_follow_ ? step_ions(1e8 * ion_time()) : try_solve(); };
    // Al cambiar el voltaje, la caída en cada parte del dispositivo cambia en el mismo sentido que la
    // total. Si alguna va más de 1 kT en contra, Newton cayó en otra solución.
    const auto jumped = [&](const State& from, double change) {
        double moved = 0.0;
        for (int i = 1; i < num_nodes(); ++i) moved += std::abs(u_[i] - from[0][i] - u_[i - 1] + from[0][i - 1]);
        return settled_ && moved > std::abs(change) / Vt_ + 1.0;
    };

    for (int guard = 0; guard < 10000; ++guard) {
        const double next = std::abs(V - done) <= std::abs(step) ? V : done + step;
        const State start = state();
        const double inside = V_;
        connect(next);
        if (attempt() && !jumped(start, next - done) && (!several || stable())) {
            settled_ = true;
            done = next;
            if (done == V) return;
            step = std::copysign(std::min(std::abs(step) * 2.0, max_step), V - done);
            continue;
        }
        set_contacts(inside);  // volver al último estado bueno
        restore(start);
        step *= 0.5;
        if (std::abs(step) >= 1e-4) continue;
        // No hay solución vecina, como en el valle de un diodo túnel, donde la curva se dobla: se
        // deja que el dispositivo evolucione hasta la otra.
        step = std::copysign(std::min(0.01, std::abs(V - done)), V - done);
        connect(done + step);
        relax();
        if (!attempt()) {
            set_contacts(inside);
            restore(start);
            break;
        }
        settled_ = true;
        done = std::abs(V - done) <= std::abs(step) ? V : done + step;
        if (done == V) return;
    }

    // Último recurso: encender la luz poco a poco desde el estado actual.
    if (done == V || std::abs(V - done) < 1e-3) {
        connect(V);
        bool ok = true;
        for (double s = 1e-8; ok && s < 1.0001; s *= 10.0) {
            for (size_t i = 0; i < G_.size(); ++i) G_[i] = G_target[i] * std::min(s, 1.0);
            ok = attempt();
        }
        G_ = G_target;
        settled_ = ok;
        if (ok) return;
    }
    throw std::runtime_error("no se logró convergencia cerca de V = " + std::to_string(done) + " V");
}

void Solver::set_generation(const std::vector<double>& per_half_box) {
    if (per_half_box.size() != G_.size()) throw std::invalid_argument("la generación va por media caja");
    G_ = per_half_box;
    settled_ = false;
    moving_ = false;  // un salto en la luz: la evolución en el tiempo vuelve a empezar con pasos cortos
}

void Solver::set_dark() { set_generation(std::vector<double>(G_.size(), 0.0)); }

double Solver::photogenerated_current() const {
    double s = 0.0;
    for (double g : G_) s += g;
    return kQ * s;
}

// ---------------------------------------------------------------- resultados

double Solver::current() const { return (forward_left_ ? kQ : -kQ) * J_ + Gsh_ * V_; }

std::vector<double> Solver::quantum_efficiency(const std::vector<double>& absorbed) {
    const size_t M = G_.size();
    if (absorbed.size() % M) throw std::invalid_argument("la absorción va por media caja");
    if (!still_) throw std::runtime_error("la eficiencia cuántica se calcula sobre un estado estacionario");
    assemble_newton();
    sys_.J.factorize();
    std::vector<double> qe(absorbed.size() / M), d(sys_.F.size());
    for (size_t k = 0; k < qe.size(); ++k) {
        // F(x, G) = 0  =>  A dx = -dF/dG dG
        std::fill(d.begin(), d.end(), 0.0);
        for (size_t j = 0; j < M; ++j) {
            const size_t row = nv_ * (j / 2 + j % 2);
            d[row + kV] -= absorbed[k * M + j];
            d[row + kW] += absorbed[k * M + j];
        }
        sys_.J.solve(d);
        const double extra = follow_barriers(sys_.J, d, 1, 1e-8)[0];
        qe[k] = (forward_left_ ? -1.0 : 1.0) * (extra + current_response(d, 0.0));
    }
    return qe;
}

double Solver::current_nonuniformity() const {
    double lo = 1e300, hi = -1e300;
    for (size_t k = 0; k < iv_.size(); ++k) {
        double P, Jn, Jp;
        fluxes<double>(iv_[k], &u_[k], &v_[k], &w_[k], P, Jn, Jp);
        double total = Jn + Jp;
        if (iv_[k].iface >= 0 && !dev_.interfaces[iv_[k].iface].trap_tunnel) {
            // Corriente que cruza por los defectos: capturan un electrón de un lado y un hueco del otro.
            const auto r = iface_rates<double>(iv_[k], &u_[k], &v_[k], &w_[k], TimeRule<double>());
            total += r.Up_l - r.Un_l;
        }
        for (const Link& l : links_) {
            const std::vector<Source> from = sources(l);
            const Captures r = captures(l, from, from);
            for (size_t s = 0; s < from.size(); ++s) total += crossing(l, from[s], int(k)) * r.flow[s];
        }
        for (const Channel& c : channels_) {
            if (int(k) < std::min(c.a, c.b) || int(k) >= std::max(c.a, c.b)) continue;
            total += (c.to == kW && c.from == kW ? 1.0 : -1.0) * (c.b > c.a ? 1.0 : -1.0) * channel_flow(c);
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
    for (auto* a : {&r.Ec, &r.Ev, &r.EFn, &r.EFp, &r.n, &r.p, &r.ions, &r.rho, &r.R_srh, &r.R_rad, &r.R_aug, &r.G,
                    &r.field, &r.Jn, &r.Jp})
        a->assign(N, 0.0);
    std::vector<double> vol(N, 0.0), count(N, 0.0);
    // Durante una evolución los defectos tienen la ocupación guardada, no la estacionaria: es lo
    // que da la regla de tiempo cuando el paso tiende a cero.
    const TimeRule<double> rule = still_ ? TimeRule<double>() : TimeRule<double>{1e30, -1e30, 0.0};
    for (size_t k = 0; k < iv_.size(); ++k) {
        const Interval& iv = iv_[k];
        // Una interfaz no aporta: ahí parte de la corriente cambia de banda en los defectos,
        // y cada cara debe mostrar la corriente de su propia capa.
        if (iv.iface >= 0) continue;
        for (int s = 0; s < 2; ++s) {
            const int i = int(k) + s;
            const Material& m = mat_[s ? iv.mat_r : iv.mat_l];
            const double slope = (u_[k + 1] - u_[k]) / iv.h;
            const auto b = bulk<double>(m, u_[i], v_[i], w_[i], rule, 2 * k + s, m.trap_tunnel() ? &slope : nullptr);
            const double h = 0.5 * iv.h, ions = m.ions > 0 ? past_[0].ions[i] : 0.0;
            r.Jn[i] += kQ * Jn_[k];
            r.Jp[i] += kQ * Jp_[k];
            count[i] += 1.0;
            vol[i] += h;
            r.Ec[i] += h * (-u_[i] - m.chi) * Vt_;
            r.Ev[i] += h * (-u_[i] - m.chi - m.Eg) * Vt_;
            r.n[i] += h * b.n;
            r.p[i] += h * b.p;
            r.ions[i] += h * ions;
            r.rho[i] += h * (b.rho + ions - m.ions);
            r.R_srh[i] += h * 0.5 * (b.un + b.up);
            r.R_rad[i] += h * b.r_rad;
            r.R_aug[i] += h * b.r_aug;
            r.G[i] += G_[2 * k + s];
            r.field[i] += -h * slope * Vt_;
        }
    }
    for (int i = 0; i < N; ++i) {
        for (auto* a : {&r.Ec, &r.Ev, &r.n, &r.p, &r.ions, &r.rho, &r.R_srh, &r.R_rad, &r.R_aug, &r.G, &r.field})
            (*a)[i] /= vol[i];
        r.Jn[i] /= count[i];
        r.Jp[i] /= count[i];
        r.EFn[i] = v_[i] * Vt_;
        r.EFp[i] = w_[i] * Vt_;
    }
    return r;
}

}  // namespace sim1d
