// Lo que cambia con el tiempo: respuesta a una señal alterna, transitorios e iones móviles.
#include "sim1d/physics.hpp"

#include <stdexcept>

namespace sim1d {

// Lo que guarda el dispositivo en este momento.
Solver::Stored Solver::store() const {
    Stored s;
    const size_t M = iv_.size();
    s.n.assign(2 * M, 0.0);
    s.p.assign(2 * M, 0.0);
    s.f.assign(2 * M * slots_, 0.0);
    s.sheet.assign(2 * iface_.size() * max_sheet_, 0.0);
    s.P.resize(M);
    for (size_t k = 0; k < M; ++k) {
        const Interval& iv = iv_[k];
        double Jn, Jp;
        fluxes<double>(iv, &u_[k], &v_[k], &w_[k], s.P[k], Jn, Jp);
        if (iv.iface >= 0) {
            if (max_sheet_ && !dev_.interfaces[iv.iface].trap_tunnel)
                iface_rates<double>(iv, &u_[k], &v_[k], &w_[k], rule_, &s.sheet[2 * iv.iface * max_sheet_]);
            continue;
        }
        const double slope = (u_[k + 1] - u_[k]) / iv.h;
        for (size_t half = 2 * k; half < 2 * k + 2; ++half) {
            const size_t i = k + half % 2;
            const Material& m = mat_[half % 2 ? iv.mat_r : iv.mat_l];
            const auto b = bulk<double>(m, u_[i], v_[i], w_[i], rule_, half, m.trap_tunnel() ? &slope : nullptr,
                                        slots_ ? &s.f[half * slots_] : nullptr);
            s.n[half] = b.n;
            s.p[half] = b.p;
        }
    }
    for (const Link& l : links_) {
        if (l.slot < 0) continue;
        const Captures r = captures(l, sources(l), {});
        s.sheet[l.slot] = r.full;
        s.sheet[l.slot + 1] = r.empty;
    }
    s.ions = past_[0].ions;
    if (ion_rule_.on())
        for (int i = 0; i < num_nodes(); ++i)
            if (at(i).ions > 0) s.ions[i] = at(i).ions * std::exp(-u_[i] - z_[i]);
    return s;
}

// ---------------------------------------------------------------- señal alterna

// El elemento a + ib de un sistema complejo es el bloque [a -b; b a] de uno real.
void Solver::ComplexSystem::add(int r, int c, std::complex<double> v) {
    J.add(2 * r, 2 * c, v.real());
    J.add(2 * r + 1, 2 * c + 1, v.real());
    if (v.imag() == 0.0) return;
    J.add(2 * r, 2 * c + 1, -v.imag());
    J.add(2 * r + 1, 2 * c, v.imag());
}

void Solver::ComplexSystem::fix_row(int r) {
    for (int i : {2 * r, 2 * r + 1}) {
        J.clear_row(i);
        J(i, i) = 1.0;
    }
}

// Una perturbación e^(i w t) convierte cada derivada en el tiempo en un producto por i w. El
// jacobiano sale de las mismas ecuaciones del estado estacionario, con números complejos.
std::complex<double> Solver::admittance(double omega) {
    using C = std::complex<double>;
    if (!(omega > 0)) throw std::invalid_argument("la frecuencia debe ser positiva");
    if (!still_) throw std::runtime_error("la admitancia se calcula sobre un estado estacionario");
    past_[0] = store();
    read_ions();
    const TimeRule<C> rule{C(0.0, omega), C(0.0, -omega), C(0.0)};
    const int n = int(sys_.F.size());
    ComplexSystem sys{BandMatrix(2 * n, 2 * (nv_ + 2) + 1)};
    assemble(sys, rule, rule);
    sys.J.factorize();

    const std::vector<double> e = voltage_column();
    std::vector<double> d(2 * n, 0.0);
    for (int i = 0; i < n; ++i) d[2 * i] = e[i];
    sys.J.solve(d);
    const std::array<double, 2> extra = follow_barriers(sys.J, d, 2, 1e-8);
    std::vector<C> x(n);
    for (int i = 0; i < n; ++i) x[i] = C(d[2 * i], d[2 * i + 1]);
    const C y = (forward_left_ ? kQ : -kQ) * (current_response(x, rule.a) + C(extra[0], extra[1])) + Gsh_;
    return y / (1.0 + Rs_ * y);  // visto desde los terminales
}

// ---------------------------------------------------------------- transitorios

// Cuánto se apartó el último paso de una línea recta, en proporción a lo que cambió en él. Se
// mide en los electrones, los huecos y el campo eléctrico, y se devuelve la mayor.
double Solver::curvature(const Stored& now, double ratio) const {
    double worst = 0.0;
    // Lo que cambia menos de una millonésima del total no cuenta, ni con una tolerancia muy estricta lo que
    // ya es error de redondeo. Para el campo, `total` es por lo menos el de una diferencia de 1 kT.
    const double least = std::max(1e-6, 1e-8 / time_tol_);
    const auto measure = [&](std::vector<double> Stored::*what, size_t per_interval, double total) {
        double bend = 0.0, change = 0.0;
        for (size_t i = 0; i < (now.*what).size(); ++i) {
            const double h = iv_[i / per_interval].h;
            const double q = (now.*what)[i], q1 = (past_[0].*what)[i], q2 = (past_[1].*what)[i];
            bend += h * std::abs(q - q1 - ratio * (q1 - q2));
            change += h * std::abs(q - q1);
            total += h * std::abs(q);
        }
        const double scale = change + least * total;
        if (scale > 0) worst = std::max(worst, bend / scale);
    };
    measure(&Stored::n, 2, 0.0);
    measure(&Stored::p, 2, 0.0);
    measure(&Stored::P, 1, mat_.front().eps * Vt_ / kQ);
    return worst;
}

// Cuánto usar de la fórmula de segundo orden: 1, toda; 0, nada, que es Euler hacia atrás. Es lo más que se puede sin
// que pida una ocupación o una densidad negativa, que Newton no encontraría. Las que no llegan a una millonésima, del
// total de defectos o de la densidad promedio, no cuentan: remaining() las recorta.
double Solver::second_order(double ratio) const {
    double most = 1.0;
    const auto limit = [&](std::vector<double> Stored::*what, bool density) {
        const std::vector<double>&q1 = past_[0].*what, &q2 = past_[1].*what;
        double mean = 1.0;
        if (density) {
            double sum = 0.0;
            for (size_t i = 0; i < q2.size(); ++i) sum += 0.5 * iv_[i / 2].h * q2[i];
            mean = sum / (x_.back() - x_.front());
        }
        for (size_t i = 0; i < q1.size(); ++i) {
            const double drop = ratio * (ratio / (1 + ratio) * q2[i] - q1[i]);
            if (drop > q1[i] && q2[i] > 1e-6 * mean) most = std::min(most, std::max(q1[i], 0.0) / drop);
        }
    };
    limit(&Stored::f, false);
    limit(&Stored::sheet, false);
    limit(&Stored::n, true);
    limit(&Stored::p, true);
    return most;
}

// Integra en el tiempo con la fórmula de diferencias hacia atrás de segundo orden (BDF2) y paso
// variable. Después de un salto empieza con pasos cortos de Euler hacia atrás.
void Solver::march(double duration, double V, bool open) {
    if (!(duration > 0)) throw std::invalid_argument("la duración debe ser positiva");
    newton_its_ = 0;
    const double from = voltage();
    if (still_) past_[0] = store();
    still_ = settled_ = false;
    read_ions();
    if (!moving_) next_dt_ = 1e-9 * duration;

    double t = 0.0;
    while (t < duration) {
        const double left = duration - t;
        // Los dos últimos pasos se reparten lo que falta, para no acabar con uno diminuto.
        const double dt = next_dt_ >= left ? left : std::min(next_dt_, 0.5 * left);
        const double r = moving_ ? dt / dt_ : 0.0;
        const double part = moving_ ? second_order(r) * r : 0.0;
        rule_ = {(1 + part / (1 + r)) / dt, -(1 + part) / dt, part * r / ((1 + r) * dt)};
        ion_rule_ = rule_;

        const State here = state();
        const double V_here = V_, applied = dt == left ? V : from + (V - from) * (t + dt) / duration;
        if (moving_) {  // punto de partida: seguir en línea recta
            std::vector<double>* x[4] = {&u_, &v_, &w_, &z_};
            for (int j = 0; j < 4; ++j)
                for (size_t i = 0; i < u_.size(); ++i) (*x[j])[i] += r * (here[j][i] - before_[j][i]);
        }
        if (open) circuit_ = {true, Gsh_, 1.0, 0.0};
        else if (Rs_ > 0) connect(applied);
        else set_contacts(applied);

        bool ok = false;
        try {
            ok = newton(20, 1e-7);
        } catch (const std::runtime_error&) {
        }
        Stored now;
        double bend = 0.0;
        if (ok) {
            now = store();
            if (moving_) bend = curvature(now, r) / time_tol_;
        }
        if (!ok || bend > 2.0) {
            restore(here);
            set_contacts(V_here);
            next_dt_ = dt * (ok ? std::max(0.2, 0.8 / bend) : 0.25);
            if (next_dt_ < 1e-16 * duration || next_dt_ < 1e-20)
                throw std::runtime_error("la evolución en el tiempo no converge");
            continue;
        }
        before_ = here;
        past_[1] = std::move(past_[0]);
        past_[0] = std::move(now);
        moving_ = true;
        dt_ = dt;
        t = dt == left ? duration : t + dt;
        ++time_steps_;
        next_dt_ = dt * std::clamp(0.8 / std::max(bend, 1e-9), 0.3, 2.0);  // BDF2 es estable hasta 1 + sqrt(2)
    }
    circuit_.on = false;
}

// Deja evolucionar el dispositivo, con los contactos como están, hasta que casi no cambie. Son
// pasos de Euler hacia atrás cada vez más largos: importa a dónde llega y no el camino.
void Solver::relax() {
    const std::vector<double> ions = past_[0].ions;
    past_[0] = store();
    double dt = 1e-13;
    for (int step = 0; step < 100 && dt > 1e-20 && dt < 1e3; ++step) {
        rule_ = {1 / dt, -1 / dt, 0.0};
        const State here = state();
        const double V = V_;
        bool ok = false;
        try {
            ok = newton(20, 1e-7);
        } catch (const std::runtime_error&) {
        }
        if (ok) {
            past_[0] = store();
        } else {
            restore(here);
            set_contacts(V);
        }
        dt *= ok ? 5.0 : 0.1;
    }
    rule_ = {};
    past_[0].ions = ions;
}

// ---------------------------------------------------------------- iones

// Pone los cuasi-Fermi de los iones de acuerdo con dónde están y con el potencial actual.
void Solver::read_ions() {
    if (!has_ions()) return;
    for (int i = 0; i < num_nodes(); ++i)
        if (at(i).ions > 0) z_[i] = -u_[i] - std::log(past_[0].ions[i] / at(i).ions);
}

// Tiempo que tarda un ion en difundir de lado a lado de su capa; el mayor, si hay varias.
double Solver::ion_time() const {
    double t = 0.0;
    for (const Layer& L : dev_.layers)
        if (L.ions > 0 && L.ion_diffusion > 0) t = std::max(t, L.thickness * L.thickness / L.ion_diffusion);
    return t > 0 ? t : 1.0;
}

// Mueve los iones durante dt con los electrones y los huecos siempre en estado estacionario.
bool Solver::step_ions(double dt) {
    ion_rule_ = {1 / dt, -1 / dt, 0.0};
    read_ions();
    const bool ok = try_solve();
    if (ok) past_[0].ions = store().ions;
    ion_rule_ = {};
    return ok;
}

// Deja que los iones lleguen a su estado estacionario. Con pasos de tiempo cada vez más largos
// siempre converge, y a diferencia de quitar la derivada conserva cuántos hay.
void Solver::settle_ions() {
    const double end = 1e8 * ion_time();
    for (double dt = end; dt > 1e-20 * end;) {
        if (!step_ions(dt)) dt *= 1e-2;
        else if (dt >= end) return;
        else dt = std::min(10.0 * dt, end);
    }
    throw std::runtime_error("los iones no llegan a un estado estacionario");
}

}  // namespace sim1d
