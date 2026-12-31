// Las ecuaciones físicas del dispositivo, escritas una sola vez. Con números duales dan
// también el jacobiano de Newton; con duales complejos, la respuesta en frecuencia.
//
// Convenciones (energías en kT): Ec = -u - chi, Ev = Ec - Eg,
//   n = Nc exp(EFn - Ec),  p = Nv exp(Ev - EFp),  con u = phi/Vt, v = EFn, w = EFp.
// Las corrientes van divididas por q y son positivas hacia +x.
#pragma once

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <utility>

#include "sim1d/constants.hpp"
#include "sim1d/dual.hpp"
#include "sim1d/fermi.hpp"
#include "sim1d/hurkx.hpp"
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

// Lo mismo para la ocupación de un defecto. Es la parte que ya tenía, con signo menos, y no puede pasar de cero. Con
// la fórmula de segundo orden pasaría si venía cayendo muy rápido: la ocupación saldría negativa y, donde casi no hay
// portadores, el defecto capturaría más de los que hay. Al recortarla se pierde carga en la misma proporción, por eso
// solo se recortan ocupaciones minúsculas; de las demás se encarga second_order().
template <class S>
S Solver::occupied(const TimeRule<S>& rule, std::vector<double> Stored::*what, size_t i) const {
    const S past = history(rule, what, i);
    if constexpr (std::is_same_v<S, double>) return std::min(past, 0.0);
    else return past;
}

// Densidades, carga y recombinación en un punto de una capa.
//
// La ocupación f de un defecto con carga cumple df/dt = capturas - emisiones. Con la regla de
// tiempo, df/dt = a f + H y f se despeja: por eso los defectos no agregan incógnitas. La parte
// vacía, e = 1 - f, se lleva aparte porque restarla borra sus cifras cuando el defecto está casi
// lleno. Los neutros no guardan carga, y se toma siempre su valor estacionario.
//
// Con túnel hacia los defectos, `slope` es la pendiente de las bandas [kT/cm] en ese punto. Si no, es nulo.
template <class T, class S>
Solver::Bulk<T> Solver::bulk(const Material& m, const T& u, const T& v, const T& w, const TimeRule<S>& rule,
                             size_t half, const T* slope, double* occupation) const {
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
    size_t j = 0;  // dónde se guarda la ocupación del defecto
    const auto level = [&](const Trap& t, const auto& cn, const auto& cp) {
        const T n1 = t.n1 * gn, p1 = t.p1 * gp;
        T den = cn * (b.n + n1) + cp * (b.p + p1);
        const bool charged = t.q0 != t.q1;
        if (charged && rule.on()) den += T(rule.a);
        const T rate = (t.Nt * cn * cp) * excess / den;
        b.un += rate;
        b.up += rate;
        if (!charged) return;
        const size_t past = half * slots_ + j;
        const T Hf = occupied(rule, &Stored::f, past), He = occupied(rule, &Stored::f, past + 1);
        if (rule.on()) {
            b.un += (t.Nt * cn) * (n1 * Hf - b.n * He) / den;
            b.up += (t.Nt * cp) * (p1 * He - b.p * Hf) / den;
        }
        const T f = (cn * b.n + cp * p1 - Hf) / den;
        b.rho += t.Nt * (t.q0 + (t.q1 - t.q0) * f);
        if (occupation) {
            occupation[j] = value(f);
            occupation[j + 1] = value(T((cn * n1 + cp * b.p - He) / den));
        }
        j += 2;
    };
    // Lo que gana la captura con el túnel. Las energías que cuentan van del borde de la banda al defecto, o
    // al cuasi-Fermi si está más arriba: ahí es más o menos donde la banda termina de bajar.
    const auto gain = [&](double depth, const T& below, double reach) {
        const T e = value(below) < depth ? below : T(depth);
        return 1.0 + tunnel_gain(e, *slope, reach);
    };
    const auto cn = [&](const Trap& t) { return t.cn * gain(std::log(m.Nc / t.n1), -(v + u + m.chi), m.reach_n); };
    const auto cp = [&](const Trap& t) { return t.cp * gain(std::log(m.Nv / t.p1), u + m.chi + m.Eg + w, m.reach_p); };
    for (const Trap& t : m.traps) {
        if (slope) level(t, cn(t), cp(t));
        else level(t, t.cn, t.cp);
    }
    for (const std::vector<Trap>& chain : m.chains) {
        std::array<T, kMaxLevels> n, p;
        for (size_t s = 0; s < chain.size(); ++s) {
            n[s] = slope ? T(cn(chain[s])) : T(chain[s].cn);
            p[s] = slope ? T(cp(chain[s])) : T(chain[s].cp);
        }
        const bool charged = chain[0].q0 != chain[0].q1;
        add_chain(chain, n.data(), p.data(), excess, gn, gp, charged ? rule : TimeRule<S>(), half * slots_ + j,
                  occupation && charged ? occupation + j : nullptr, b);
        if (charged) j += chain.size() + 1;
    }
    b.r_rad = m.B * excess;
    b.r_aug = (m.Cn * b.n + m.Cp * b.p) * excess;
    return b;
}

// Defecto con más de dos estados de carga. El nivel s lleva del estado con s electrones al que tiene uno más:
//   dP_s/dt = U_(s-1) - U_s,   U_s = up_s P_s - down_s P_(s+1),
// con up = cn n + cp p1 y down = cp p + cn n1. Este sistema tridiagonal se elimina desde el último estado sin
// restar dos números: cada P_s sale con todas sus cifras aunque sea minúsculo al lado de los demás. De ahí sale
// también lo que captura cada nivel, igual que en un defecto de un solo nivel.
template <class T, class S>
void Solver::add_chain(const std::vector<Trap>& chain, const T* cn, const T* cp, const T& excess, const T& gn,
                       const T& gp, const TimeRule<S>& rule, size_t past, double* occupation, Bulk<T>& b) const {
    const size_t H = chain.size();
    // P_(s+1) = (up_s P_s + arrive_s) / out_s, con out_s = down_s + leave_s: lo que al estado s+1 le llega de los de
    // arriba o tenía de antes, y a qué ritmo se va hacia ellos o cambia con el tiempo.
    std::array<T, kMaxLevels> ratio, out, leave, arrive;
    std::array<T, kMaxLevels + 1> P;
    const auto before = [&](size_t s) { return rule.on() ? T(occupied(rule, &Stored::f, past + s)) : T(0.0); };
    T going(rule.a), coming = -before(H);
    for (size_t s = H; s-- > 0;) {
        const T up = cn[s] * b.n + cp[s] * chain[s].p1 * gp, down = cp[s] * b.p + cn[s] * chain[s].n1 * gn;
        leave[s] = going;
        arrive[s] = coming;
        out[s] = down + going;
        ratio[s] = up / out[s];
        going = rule.a + going * ratio[s];
        coming = down * coming / out[s] - before(s);
    }
    if (rule.on()) {
        P[0] = coming / going;
        for (size_t s = 0; s < H; ++s) P[s + 1] = ratio[s] * P[s] + arrive[s] / out[s];
    } else {  // en estado estacionario solo se conocen las proporciones
        P[0] = T(1.0);
        for (size_t s = 0; s < H; ++s) {
            P[s + 1] = ratio[s] * P[s];
            if (const double big = value(P[s + 1]); big > 1.0)
                for (size_t x = 0; x <= s + 1; ++x) P[x] = (1.0 / big) * P[x];
        }
        T total(0.0);
        for (size_t s = 0; s <= H; ++s) total += P[s];
        for (size_t s = 0; s <= H; ++s) P[s] = P[s] / total;
    }
    const double Nt = chain[0].Nt;
    for (size_t s = 0; s < H; ++s) {
        const T rate = Nt * cn[s] * cp[s] * P[s] * excess / out[s];
        b.un += rate;
        b.up += rate;
        if (!rule.on()) continue;
        const T gone = leave[s] * P[s];
        b.un += Nt * cn[s] * (b.n * gone - chain[s].n1 * gn * arrive[s]) / out[s];
        b.up += Nt * cp[s] * (b.p * arrive[s] - chain[s].p1 * gp * gone) / out[s];
    }
    for (size_t s = 0; s <= H; ++s) {
        b.rho += Nt * (s < H ? chain[s].q0 : chain[H - 1].q1) * P[s];
        if (occupation) occupation[s] = value(P[s]);
    }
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
        const T Hf = timed ? T(occupied(rule, &Stored::sheet, past)) : T(0.0);
        const T He = timed ? T(occupied(rule, &Stored::sheet, past + 1)) : T(0.0);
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
            if (iface_[iv.iface].empty() || (dev_.interfaces[iv.iface].trap_tunnel && !preparing_)) continue;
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
            const Material& m = mat_[s ? iv.mat_r : iv.mat_l];
            const auto box = [&](const auto& un, const auto& vn, const auto& wn, const auto* slope, const auto& cols) {
                const auto b = bulk(m, un, vn, wn, rule, half, slope);
                const auto pairs = b.r_rad + b.r_aug;
                auto net_n = b.un + pairs, net_p = b.up + pairs;
                if (rule.on()) {
                    net_n += rule.a * b.n + history(rule, &Stored::n, half);
                    net_p += rule.a * b.p + history(rule, &Stored::p, half);
                }
                add(nv_ * node + kU, 0.5 * iv.h * b.rho, +1.0, cols);
                add(nv_ * node + kV, 0.5 * iv.h * net_n - G_[half], -1.0, cols);
                add(nv_ * node + kW, 0.5 * iv.h * net_p - G_[half], +1.0, cols);
            };
            if (!m.trap_tunnel()) {
                box(D3::variable(u_[node], 0), D3::variable(v_[node], 1), D3::variable(w_[node], 2), static_cast<const D3*>(nullptr), own(node));
                continue;
            }
            using D4 = Dual<4, S>;  // la captura depende del campo, y este del potencial en el otro extremo
            const int other = i + 1 - s;
            const D4 here_u = D4::variable(u_[node], 0), other_u = D4::variable(u_[other], 3);
            const D4 slope = (1.0 / iv.h) * (s ? here_u - other_u : other_u - here_u);
            box(here_u, D4::variable(v_[node], 1), D4::variable(w_[node], 2), &slope,
                std::array<int, 4>{nv_ * node + kU, nv_ * node + kV, nv_ * node + kW, nv_ * other + kU});
        }
    }
    for (size_t l = 0; l < links_.size(); ++l) {
        if (preparing_) out.fix_row(link_row(l));
        else assemble_link(out, rule, l);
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

// Densidad de portadores que el defecto ve en una fuente, dividida por exp(cuasi-Fermi) [cm^-3].
template <class T>
T Solver::states(const Source& s, const T& u, const T& q) const {
    using std::exp;
    using std::log1p;
    if (s.states > 0.0) {  // fuente lejana: la barrera queda fija y follow_barriers() dice cómo cambia
        const T x = (s.band == kV ? 1.0 : -1.0) * q - s.E;
        if (!dev_.fermi_dirac || value(x) < -36.0) return T(s.states);
        return s.states * log1p(exp(x)) * exp(-x);
    }
    const Material& m = at(s.node);
    if (s.band == kV) return electrons(m, u, q) * exp(-q);
    return holes(m, u, q) * exp(q);
}

// Lo que un defecto de interfaz con túnel le quita a una fuente. Las derivadas son respecto a las incógnitas
// `cols`: el potencial y el cuasi-Fermi de la fuente, el potencial del nodo que fija la energía del defecto y su
// ocupación, que está en `row`. El valor solo sirve lejos del equilibrio: captures() lo da con todas sus cifras.
inline Dual<4> Solver::link_flow(const Link& l, const Source& s, double full, double empty, int row, std::array<int, 4>& cols) const {
    using D = Dual<4>;
    const IfaceTrap& t = iface_[iv_[l.interval].iface][l.trap];
    const auto [top, Et] = link_level(l);
    const double sign = s.band == kV ? 1.0 : -1.0;
    const D u = D::variable(u_[s.node], 0), q = D::variable((s.band == kV ? v_ : w_)[s.node], 1);
    D E(Et), f = D::variable(full, 3), e = D::variable(empty, 3);
    E.d[2] = -1.0;
    e.d[3] = -1.0;
    if (s.band != kV) std::swap(f, e);  // para un hueco, el defecto está vacío cuando tiene el electrón
    cols = {nv_ * s.node + kU, nv_ * s.node + s.band, nv_ * top + kU, row};
    return (t.Nt * (s.band == kV ? t.cn : t.cp)) * states(s, u, q) * (exp(sign * q) * e - exp(sign * E) * f);
}

// Defecto de interfaz al que llegan por túnel portadores de otros nodos. Su ocupación depende de todos ellos:
// como incógnita aparte deja la matriz casi vacía.
template <class S, class Sink>
void Solver::assemble_link(Sink& out, const TimeRule<S>& rule, size_t l) const {
    const Link& link = links_[l];
    const IfaceTrap& t = iface_[iv_[link.interval].iface][link.trap];
    const std::vector<Source> from = sources(link);
    const Captures now = captures(link, from, from);
    const int row = link_row(l);
    for (size_t s = 0; s < from.size(); ++s) {
        const double sign = from[s].band == kV ? 1.0 : -1.0;
        std::array<int, 4> cols;
        const Dual<4> flow = link_flow(link, from[s], now.full, now.empty, row, cols);
        out.residual(cols[1], -sign * now.flow[s]);
        for (int j = 0; j < 4; ++j) {
            out.add_far(cols[1], cols[j], -sign * flow.d[j]);
            out.add_far(row, cols[j], sign * flow.d[j]);
        }
    }
    if (link.slot < 0) return;
    if (rule.on()) out.add_far(row, row, -t.Nt * rule.a);
    for (int node : {link.interval, link.interval + 1}) {
        out.residual(nv_ * node + kU, 0.5 * t.Nt * (t.q0 * now.empty + t.q1 * now.full));
        out.add_far(nv_ * node + kU, row, 0.5 * t.Nt * (t.q1 - t.q0));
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
    for (size_t l = 0; l < links_.size(); ++l) {
        const Link& link = links_[l];
        const std::vector<Source> over = crossing_tails(link, cut_);
        if (over.empty()) continue;
        const Captures now = captures(link, sources(link), {});
        for (const Source& s : over) {
            std::array<int, 4> cols;
            const Dual<4> flow = link_flow(link, s, now.full, now.empty, link_row(l), cols);
            for (int j = 0; j < 4; ++j) J += crossing(link, s, cut_) * flow.d[j] * d[cols[j]];
        }
    }
    return J;
}

}  // namespace sim1d
