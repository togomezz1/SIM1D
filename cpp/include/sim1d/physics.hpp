// Las ecuaciones físicas del dispositivo, escritas una sola vez. Con números duales dan
// también el jacobiano de Newton; con duales complejos, la respuesta en frecuencia.
//
// Convenciones (energías en kT): Ec = -u - chi, Ev = Ec - Eg,
//   n = Nc exp(EFn - Ec),  p = Nv exp(Ev - EFp),  con u = phi/Vt, v = EFn, w = EFp.
// Las corrientes van divididas por q y son positivas hacia +x.
#pragma once

#include <algorithm>
#include <cmath>
#include <utility>

#include "sim1d/constants.hpp"
#include "sim1d/dual.hpp"
#include "sim1d/fermi.hpp"
#include "sim1d/solver.hpp"

namespace sim1d {

template <class T>
T Solver::electrons(const Material& m, const T& u, const T& v) const {
    using std::exp;
    const T eta = v + u + m.chi;
    return dev_.fermi_dirac ? m.Nc * exp(eta + log_degeneracy(eta)) : m.Nc * exp(eta);
}

template <class T>
T Solver::holes(const Material& m, const T& u, const T& w) const {
    using std::exp;
    const T eta = -u - m.chi - m.Eg - w;
    return dev_.fermi_dirac ? m.Nv * exp(eta + log_degeneracy(eta)) : m.Nv * exp(eta);
}

// Lo que aportan los instantes anteriores a la derivada en el tiempo de una cantidad guardada.
template <class S>
S Solver::history(const TimeRule<S>& rule, std::vector<double> Stored::*what, size_t i) const {
    if (!rule.on()) return S{};
    const S last = rule.b * (past_[0].*what)[i];
    return rule.c == S{} ? last : last + rule.c * (past_[1].*what)[i];
}

// Densidades, carga y recombinación en un punto de una capa.
//
// La ocupación f de un defecto con carga cumple df/dt = capturas - emisiones. Con la regla de
// tiempo, df/dt = a f + H y f se despeja: por eso los defectos no agregan incógnitas. La parte
// vacía, e = 1 - f, se lleva aparte porque restarla borra sus cifras cuando el defecto está casi
// lleno. Los neutros no guardan carga, y se toma siempre su valor estacionario.
template <class T, class S>
Solver::Bulk<T> Solver::bulk(const Material& m, const T& u, const T& v, const T& w, const TimeRule<S>& rule,
                             size_t half, double* occupation) const {
    using std::exp;
    using std::expm1;
    Bulk<T> b;
    b.n = m.Nc * exp(v + u + m.chi);
    b.p = m.Nv * exp(-u - m.chi - m.Eg - w);
    T excess = m.ni2 * expm1(v - w);  // np menos su valor de equilibrio, sin cancelación numérica
    T gn(1.0), gp(1.0);  // Fermi-Dirac: factores que corrigen las densidades de Boltzmann
    if (dev_.fermi_dirac) {
        gn = exp(log_degeneracy(v + u + m.chi));
        gp = exp(log_degeneracy(-u - m.chi - m.Eg - w));
        b.n = b.n * gn;
        b.p = b.p * gp;
        excess = excess * gn * gp;
    }
    b.rho = b.p - b.n + m.doping;
    b.un = b.up = T(0.0);
    size_t j = 0;  // número de orden entre los defectos con carga
    for (const Trap& t : m.traps) {
        const T n1 = t.n1 * gn, p1 = t.p1 * gp;
        T den = t.cn * (b.n + n1) + t.cp * (b.p + p1);
        const bool charged = t.q0 != t.q1;
        if (charged && rule.on()) den += T(rule.a);
        const T rate = (t.Nt * t.cn * t.cp) * excess / den;
        b.un += rate;
        b.up += rate;
        if (!charged) continue;
        const size_t past = 2 * (half * max_traps_ + j);
        const T Hf = history(rule, &Stored::f, past), He = history(rule, &Stored::f, past + 1);
        if (rule.on()) {
            b.un += (t.Nt * t.cn) * (n1 * Hf - b.n * He) / den;
            b.up += (t.Nt * t.cp) * (p1 * He - b.p * Hf) / den;
        }
        const T f = (t.cn * b.n + t.cp * p1 - Hf) / den;
        b.rho += t.Nt * (t.q0 + (t.q1 - t.q0) * f);
        if (occupation) {
            occupation[2 * j] = value(f);
            occupation[2 * j + 1] = value(T((t.cn * n1 + t.cp * b.p - He) / den));
        }
        ++j;
    }
    b.r_rad = m.B * excess;
    b.r_aug = (m.Cn * b.n + m.Cp * b.p) * excess;
    return b;
}

// Flujos en un intervalo. P es eps dphi/dx / q.
template <class T>
void Solver::fluxes(const Interval& iv, const T* u, const T* v, const T* w, T& P, T& Jn, T& Jp) const {
    using std::exp;
    using std::expm1;
    const Material& a = mat_[iv.mat_l];
    const Material& b = mat_[iv.mat_r];
    const T du = u[1] - u[0];
    P = (0.5 * (a.eps + b.eps) * Vt_ / (kQ * iv.h)) * du;

    if (iv.iface < 0) {
        // Scharfetter-Gummel escrito con cuasi-Fermi: el factor expm1 conserva la precisión cuando
        // la corriente es una diferencia minúscula de densidades. A cada portador lo empujan el
        // campo eléctrico y los cambios de su banda y de su densidad de estados.
        T push_n = du + ((b.chi + b.ln_Nc) - (a.chi + a.ln_Nc));
        T push_p = du + ((b.chi + b.Eg - b.ln_Nv) - (a.chi + a.Eg - a.ln_Nv));
        if (dev_.fermi_dirac) {
            push_n += log_degeneracy(v[1] + u[1] + b.chi) - log_degeneracy(v[0] + u[0] + a.chi);
            push_p -= log_degeneracy(-u[1] - b.chi - b.Eg - w[1]) - log_degeneracy(-u[0] - a.chi - a.Eg - w[0]);
        }
        Jn = (-0.5 * (a.Dn + b.Dn) / iv.h) * bernoulli(push_n) * electrons(b, u[1], v[1]) * expm1(v[0] - v[1]);
        Jp = (-0.5 * (a.Dp + b.Dp) / iv.h) * bernoulli(push_p) * holes(a, u[0], w[0]) * expm1(w[0] - w[1]);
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
template <class T, class S>
Solver::IfaceRates<T> Solver::iface_rates(const Interval& iv, const T* u, const T* v, const T* w,
                                          const TimeRule<S>& rule, double* occupation) const {
    using std::exp;
    using std::expm1;
    IfaceRates<T> r{};
    const Material& a = mat_[iv.mat_l];
    const Material& b = mat_[iv.mat_r];
    const T Ec0 = -u[0] - a.chi, Ec1 = -u[1] - b.chi;
    const T Ev0 = Ec0 - a.Eg, Ev1 = Ec1 - b.Eg;
    T cl = a.Nc * exp(-Ec0), cr = b.Nc * exp(-Ec1), vl = a.Nv * exp(Ev0), vr = b.Nv * exp(Ev1);
    if (dev_.fermi_dirac) {
        cl = cl * exp(log_degeneracy(v[0] - Ec0));
        cr = cr * exp(log_degeneracy(v[1] - Ec1));
        vl = vl * exp(log_degeneracy(Ev0 - w[0]));
        vr = vr * exp(log_degeneracy(Ev1 - w[1]));
    }
    const T nl = cl * exp(v[0]), nr = cr * exp(v[1]), pl = vl * exp(-w[0]), pr = vr * exp(-w[1]);
    size_t j = 0;
    for (const IfaceTrap& t : iface_[iv.iface]) {
        const T Et = (value(Ev0) > value(Ev1) ? Ev0 : Ev1) + t.Et;
        const T n1l = cl * exp(Et), n1r = cr * exp(Et), p1l = vl * exp(-Et), p1r = vr * exp(-Et);
        const bool charged = t.q0 != t.q1, timed = charged && rule.on();
        T den = t.cn * (nl + nr + n1l + n1r) + t.cp * (pl + pr + p1l + p1r);
        if (timed) den += T(rule.a);
        // Capturas netas escritas como diferencias de cuasi-Fermi, exactas cerca del equilibrio.
        const T ll = n1l * p1l * expm1(v[0] - w[0]), lr = n1l * p1r * expm1(v[0] - w[1]);
        const T rl = n1r * p1l * expm1(v[1] - w[0]), rr = n1r * p1r * expm1(v[1] - w[1]);
        const T nx = -nl * n1r * expm1(v[1] - v[0]);  // paso de electrones izq -> der vía el defecto
        const T px = -pl * p1r * expm1(w[0] - w[1]);  // paso de huecos izq -> der vía el defecto
        T Unl = t.cn * nx + t.cp * (ll + lr), Unr = t.cp * (rl + rr) - t.cn * nx;
        T Upl = t.cp * px + t.cn * (ll + rl), Upr = t.cn * (lr + rr) - t.cp * px;
        const size_t past = 2 * (iv.iface * max_sheet_ + j);
        const T Hf = timed ? T(history(rule, &Stored::sheet, past)) : T(0.0);
        const T He = timed ? T(history(rule, &Stored::sheet, past + 1)) : T(0.0);
        if (timed) {
            Unl += n1l * Hf - nl * He;
            Unr += n1r * Hf - nr * He;
            Upl += p1l * He - pl * Hf;
            Upr += p1r * He - pr * Hf;
        }
        r.Un_l += (t.Nt * t.cn) * Unl / den;
        r.Un_r += (t.Nt * t.cn) * Unr / den;
        r.Up_l += (t.Nt * t.cp) * Upl / den;
        r.Up_r += (t.Nt * t.cp) * Upr / den;
        if (!charged) continue;
        const T f = (t.cn * (nl + nr) + t.cp * (p1l + p1r) - Hf) / den;
        r.rho += t.Nt * (t.q0 + (t.q1 - t.q0) * f);
        if (occupation) {
            occupation[2 * j] = value(f);
            occupation[2 * j + 1] = value(T((t.cn * (n1l + n1r) + t.cp * (pl + pr) - He) / den));
        }
        ++j;
    }
    return r;
}

// Portadores que pasan de a hacia b por un canal de túnel. Dentro de una misma banda, quien
// ocupa cada estado se cuenta sumando los movimientos paralelos al plano: ln(1 + e^x), o e^x
// con la estadística de Boltzmann. De banda a banda son probabilidades de ocupación.
template <class T>
T Solver::channel_flow(const Channel& c, const T& ua, const T& qa, const T& qb) const {
    using std::exp;
    using std::expm1;
    using std::log1p;
    if (c.from != c.to) {
        const double xa = value(qa) - c.E, xb = value(qb) - c.E;
        // f(xa) - f(xb), escrito para que no se cancele cuando son casi iguales.
        const T top = xa > xb ? T(-expm1(qb - qa)) : T(expm1(qa - qb));
        const T bottom = xa > xb ? T((exp(c.E - qa) + 1.0) * (1.0 + exp(qb - c.E)))
                                 : T((exp(c.E - qb) + 1.0) * (1.0 + exp(qa - c.E)));
        return c.K * top / bottom;
    }
    const Material& m = at(c.a);
    const double s = c.from == kV ? 1.0 : -1.0;
    const T edge = c.from == kV ? T(-ua - m.chi) : T(ua + m.chi + m.Eg);
    const T xa = s * qa - edge - c.E, gap = s * (qb - qa);
    if (!dev_.fermi_dirac) return -c.K * exp(xa) * expm1(gap);
    // ln(1 + e^xa) - ln(1 + e^xb)
    const T ratio = -expm1(gap) / (exp(-xa) + exp(gap));
    return c.K * log1p(ratio);
}

// ---------------------------------------------------------------- ensamblaje

// Sistema lineal de un paso de Newton, en volúmenes finitos y forma mixta.
//
// Cada nodo i aporta cinco incógnitas: los cambios de u, v, w en el nodo y las
// corrientes Jn, Jp del intervalo que va de i a i+1. Las ecuaciones son
//   U: P(i+1/2) - P(i-1/2) + rho = 0
//   V: Jn(i+1/2) - Jn(i-1/2) - (Rn - G + dn/dt) = 0
//   W: Jp(i+1/2) - Jp(i-1/2) + (Rp - G + dp/dt) = 0
//   Jn, Jp: la corriente del intervalo = Scharfetter-Gummel (o emisión termoiónica)
//
// Se podrían eliminar las corrientes y dejar tres incógnitas, pero en una capa
// aislada por barreras altas el nivel de cuasi-Fermi lo fijan fugas ~1e-27 veces
// menores que las conductancias internas, y se perderían al restarlas. Con las
// corrientes como incógnitas esa resta nunca ocurre.
template <class S, class Sink>
void Solver::assemble(Sink& out, const TimeRule<S>& rule, const TimeRule<S>& ion_rule) const {
    using std::expm1;
    using D3 = Dual<3, S>;
    using D6 = Dual<6, S>;
    const int last = num_nodes() - 1;

    // Suma a la fila r la cantidad f; sus derivadas son respecto a las incógnitas `cols`.
    const auto add = [&](int r, const auto& f, double sign, const auto& cols) {
        out.residual(r, sign * f.v);
        for (size_t c = 0; c < cols.size(); ++c) out.add(r, cols[c], sign * f.d[c]);
    };
    const auto own = [&](int node) {
        const int r = nv_ * node;
        return std::array<int, 3>{r + kU, r + kV, r + kW};
    };

    for (size_t k = 0; k < iv_.size(); ++k) {
        const Interval& iv = iv_[k];
        const int i = int(k), here = nv_ * i, next = here + nv_;
        const std::array<int, 6> both{here + kU, here + kV, here + kW, next + kU, next + kV, next + kW};
        D6 u[2], v[2], w[2];
        for (int s = 0; s < 2; ++s) {
            u[s] = D6::variable(u_[i + s], 3 * s);
            v[s] = D6::variable(v_[i + s], 3 * s + 1);
            w[s] = D6::variable(w_[i + s], 3 * s + 2);
        }
        D6 P, Jn, Jp;
        fluxes(iv, u, v, w, P, Jn, Jp);
        add(here + kU, P, +1.0, both);
        add(next + kU, P, -1.0, both);
        add(here + kJn, Jn, -1.0, both);
        add(here + kJp, Jp, -1.0, both);
        for (const auto& [eq, j] : {std::pair<int, int>{kV, kJn}, {kW, kJp}}) {
            out.add(here + j, here + j, 1.0);
            out.add(here + eq, here + j, 1.0);
            out.add(next + eq, here + j, -1.0);
        }

        if (iv.iface >= 0) {
            if (iface_[iv.iface].empty()) continue;
            const auto r = iface_rates(iv, u, v, w, rule);
            add(here + kU, r.rho, 0.5, both);
            add(next + kU, r.rho, 0.5, both);
            add(here + kV, r.Un_l, -1.0, both);
            add(next + kV, r.Un_r, -1.0, both);
            add(here + kW, r.Up_l, +1.0, both);
            add(next + kW, r.Up_r, +1.0, both);
            continue;
        }
        for (int s = 0; s < 2; ++s) {  // media caja a cada lado del intervalo
            const int node = i + s;
            const size_t half = 2 * k + s;
            const auto b = bulk(mat_[s ? iv.mat_r : iv.mat_l], D3::variable(u_[node], 0), D3::variable(v_[node], 1),
                                D3::variable(w_[node], 2), rule, half);
            const D3 pairs = b.r_rad + b.r_aug;
            D3 net_n = b.un + pairs, net_p = b.up + pairs;
            if (rule.on()) {
                net_n += rule.a * b.n + history(rule, &Stored::n, half);
                net_p += rule.a * b.p + history(rule, &Stored::p, half);
            }
            add(nv_ * node + kU, 0.5 * iv.h * b.rho, +1.0, own(node));
            add(nv_ * node + kV, 0.5 * iv.h * net_n - G_[half], -1.0, own(node));
            add(nv_ * node + kW, 0.5 * iv.h * net_p - G_[half], +1.0, own(node));
        }
    }
    if (has_ions()) assemble_ions(out, ion_rule);

    // Contactos: potencial fijo y recombinación superficial para los portadores.
    const auto contact = [&](int node, const Contact& c, double efm, double phi) {
        const int r = nv_ * node;
        const D3 u = D3::variable(u_[node], 0), v = D3::variable(v_[node], 1), w = D3::variable(w_[node], 2);
        // En ambos contactos la recombinación saca portadores del semiconductor.
        add(r + kV, c.Sn * electrons(at(node), u, v) * expm1(efm - v), +1.0, own(node));
        add(r + kW, c.Sp * holes(at(node), u, w) * expm1(w - efm), -1.0, own(node));
        out.fix_row(r + kU);
        out.residual(r + kU, u_[node] - (-efm - phi));
    };
    contact(0, dev_.left, efm_l_, phi_l_);
    contact(last, dev_.right, efm_r_, phi_r_);
    // Después del último nodo no hay intervalo: sus dos corrientes sobran.
    out.fix_row(nv_ * last + kJn);
    out.fix_row(nv_ * last + kJp);

    for (const Channel& c : channels_) {
        const bool metal = c.b < 0 || c.b > last;
        const std::vector<double>&qa = c.from == kV ? v_ : w_, &qb = c.to == kV ? v_ : w_;
        const D3 flow = channel_flow(c, D3::variable(u_[c.a], 0), D3::variable(qa[c.a], 1),
                                     metal ? D3(c.b < 0 ? efm_l_ : efm_r_) : D3::variable(qb[c.b], 2));
        const std::array<int, 3> cols{nv_ * c.a + kU, nv_ * c.a + c.from, metal ? -1 : nv_ * c.b + c.to};
        // `taken`: portadores que el canal le quita a esa banda en ese nodo.
        const auto take = [&](int node, int band, double taken) {
            const int r = nv_ * node + band;
            const double sign = band == kV ? -taken : taken;
            out.residual(r, sign * flow.v);
            for (int j = 0; j < 3; ++j)
                if (cols[j] >= 0) out.add_far(r, cols[j], sign * flow.d[j]);
        };
        take(c.a, c.from, 1.0);
        if (!metal) take(c.b, c.to, c.from == c.to ? -1.0 : 1.0);
    }
}

// Iones positivos que se mueven dentro de su capa y no cruzan sus bordes, sobre un fondo fijo
// que los compensa. Con la regla estacionaria están quietos donde diga past_[0].ions.
template <class S, class Sink>
void Solver::assemble_ions(Sink& out, const TimeRule<S>& rule) const {
    using std::exp;
    using std::expm1;
    using D2 = Dual<2, S>;
    using D4 = Dual<4, S>;
    const int N = num_nodes();
    std::vector<char> moves(N, 0);
    for (size_t k = 0; k < iv_.size(); ++k) {
        const Interval& iv = iv_[k];
        const int i = int(k), here = nv_ * i, next = here + nv_;
        const Material& m = mat_[iv.mat_l];
        const bool inside = iv.iface < 0 && m.ions > 0;
        if (!inside || !rule.on()) {
            if (inside)
                for (int node : {i, i + 1})
                    out.residual(nv_ * node + kU, 0.5 * iv.h * (past_[0].ions[node] - m.ions));
            out.fix_row(here + kJz);
            continue;
        }
        for (int node : {i, i + 1}) {
            moves[node] = 1;
            const int r = nv_ * node;
            const D2 c = m.ions * exp(-D2::variable(u_[node], 0) - D2::variable(z_[node], 1));
            const D2 charge = 0.5 * iv.h * (c - m.ions);
            const D2 change = 0.5 * iv.h * (rule.a * c + history(rule, &Stored::ions, node));
            out.residual(r + kU, charge.v);
            out.residual(r + kZ, change.v);
            for (int j = 0; j < 2; ++j) {
                out.add(r + kU, r + (j ? kZ : kU), charge.d[j]);
                out.add(r + kZ, r + (j ? kZ : kU), change.d[j]);
            }
        }
        const D4 u0 = D4::variable(u_[i], 0), z0 = D4::variable(z_[i], 1);
        const D4 u1 = D4::variable(u_[i + 1], 2), z1 = D4::variable(z_[i + 1], 3);
        const D4 J = (-m.D_ion * m.ions / iv.h) * bernoulli(u1 - u0) * exp(-u0 - z0) * expm1(z0 - z1);
        const int cols[4] = {here + kU, here + kZ, next + kU, next + kZ};
        out.residual(here + kJz, -J.v);
        for (int j = 0; j < 4; ++j) out.add(here + kJz, cols[j], -J.d[j]);
        out.add(here + kJz, here + kJz, 1.0);
        out.add(here + kZ, here + kJz, 1.0);
        out.add(next + kZ, here + kJz, -1.0);
    }
    for (int i = 0; i < N; ++i)
        if (!moves[i]) out.fix_row(nv_ * i + kZ);
    out.fix_row(nv_ * (N - 1) + kJz);
}

// Corriente total/q en el intervalo cut_ que corresponde a la solución d del sistema lineal:
// portadores, iones, desplazamiento eléctrico y túnel que pase por encima del corte.
template <class S>
S Solver::current_response(const std::vector<S>& d, S a) const {
    const int r = nv_ * cut_;
    const Interval& iv = iv_[cut_];
    S J = d[r + kJn] + d[r + kJp];
    if (has_ions()) J += d[r + kJz];
    J -= a * (0.5 * (mat_[iv.mat_l].eps + mat_[iv.mat_r].eps) * Vt_ / (kQ * iv.h)) * (d[r + nv_ + kU] - d[r + kU]);
    using D3 = Dual<3>;
    for (const Channel& c : channels_) {
        if (cut_ < std::min(c.a, c.b) || cut_ >= std::max(c.a, c.b)) continue;
        const bool metal = c.b < 0 || c.b >= num_nodes();
        const std::vector<double>&qa = c.from == kV ? v_ : w_, &qb = c.to == kV ? v_ : w_;
        const D3 flow = channel_flow(c, D3::variable(u_[c.a], 0), D3::variable(qa[c.a], 1),
                                     metal ? D3(c.b < 0 ? efm_l_ : efm_r_) : D3::variable(qb[c.b], 2));
        const double sign = (c.to == kW && c.from == kW ? 1.0 : -1.0) * (c.b > c.a ? 1.0 : -1.0);
        J += sign * (flow.d[0] * d[nv_ * c.a + kU] + flow.d[1] * d[nv_ * c.a + c.from]);
        if (!metal) J += sign * flow.d[2] * d[nv_ * c.b + c.to];
    }
    return J;
}

}  // namespace sim1d
