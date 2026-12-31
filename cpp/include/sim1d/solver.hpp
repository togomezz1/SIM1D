// Solver de Poisson + deriva-difusión en 1D: estado estacionario, evolución en el
// tiempo y respuesta a una señal alterna pequeña.
#pragma once

#include <array>
#include <complex>
#include <vector>

#include "sim1d/band_matrix.hpp"
#include "sim1d/device.hpp"

namespace sim1d {

// Magnitudes en cada nodo de la malla para un punto de operación.
struct Profile {
    std::vector<double> x;                   // [cm]
    std::vector<double> Ec, Ev, EFn, EFp;    // [eV], referidas al nivel de Fermi del contacto derecho
    std::vector<double> n, p, ions, rho;     // [cm^-3], rho en unidades de q
    std::vector<double> R_srh, R_rad, R_aug, G;  // [cm^-3 s^-1]
    std::vector<double> field;               // [V/cm]
    std::vector<double> Jn, Jp;              // [A/cm^2], positivo hacia +x
};

// Media caja de un nodo: la malla que necesita el cálculo óptico.
struct HalfBox {
    int layer;      // -1 en una interfaz, que no tiene espesor
    double x0, x1;  // [cm], desde el borde izquierdo de la capa
};

// Cómo entra el tiempo en las ecuaciones: dq/dt = a q + b q1 + c q2, con q1 y q2 los valores
// en los dos instantes anteriores. Con a = 0 no hay derivada: estado estacionario.
template <class S>
struct TimeRule {
    S a{}, b{}, c{};
    bool on() const { return a != S{}; }
};

class Solver {
public:
    explicit Solver(const Device& device);

    // ---- estado estacionario

    // Equilibrio termodinámico: V = 0, sin luz y con los iones ya acomodados.
    void solve_equilibrium();

    // Afina la malla donde las bandas cambian rápido con cualquier voltaje de V en adelante, en la
    // oscuridad, y vuelve al equilibrio. El constructor ya lo hace para V = 0; en una curva C-V
    // conviene hacerlo con el más negativo: la capacitancia depende del borde de la zona de carga.
    void refine(double V);

    // Pares electrón-hueco creados en cada media caja [1/(cm^2 s)].
    void set_generation(const std::vector<double>& per_half_box);
    void set_dark();

    // Resistencia en serie [ohm cm^2] y conductancia en paralelo [S/cm^2] entre el dispositivo y
    // sus terminales. Los voltajes que se piden y las corrientes que se leen son los de afuera.
    void set_external(double Rs, double Gsh) { Rs_ = Rs, Gsh_ = Gsh, settled_ = false; }

    // Lleva el dispositivo al voltaje V [V]. Subdivide el paso si no converge
    // y lanza std::runtime_error si aun así no hay solución.
    void solve(double V);

    // Con iones móviles: true, solve() espera a que se acomoden en cada voltaje;
    // false, se quedan donde estaban (barrido mucho más rápido que ellos).
    void set_ions_follow(bool follow) { ions_follow_ = follow, settled_ = false; }

    // Densidad de corriente [A/cm^2]. V > 0 es polarización directa y J > 0 es
    // corriente de diodo; la fotocorriente resulta negativa.
    double current() const;
    double voltage() const { return V_ + Rs_ * current(); }
    double internal_voltage() const { return V_; }  // el que queda sobre el dispositivo

    // Eficiencia cuántica externa: corriente adicional por cada fotón adicional. Cada fila
    // de `absorbed` da la fracción absorbida en cada media caja a una longitud de onda.
    std::vector<double> quantum_efficiency(const std::vector<double>& absorbed);

    // Respuesta a un voltaje alterno pequeño de frecuencia angular omega [rad/s]:
    // admitancia [S/cm^2]. La conductancia es su parte real; la capacitancia, la imaginaria / omega.
    std::complex<double> admittance(double omega);

    // ---- evolución en el tiempo, desde el estado actual

    // Avanza `duration` segundos mientras el voltaje aplicado va en línea recta hasta V.
    void evolve(double duration, double V) { march(duration, V, false); }
    // Lo mismo sin conectar nada: el voltaje es el que mantiene la corriente en cero.
    void evolve_open_circuit(double duration) { march(duration, 0.0, true); }
    // Cuánto se puede apartar de una recta lo que cambia en un paso de tiempo.
    void set_time_tolerance(double tol) { time_tol_ = tol; }

    // ---- resultados y diagnóstico

    Profile profile() const;
    std::vector<HalfBox> half_boxes() const;
    int num_nodes() const { return int(x_.size()); }
    int newton_iterations() const { return newton_its_; }
    int time_steps() const { return time_steps_; }
    double built_in_voltage() const;
    bool forward_on_left() const { return forward_left_; }
    double photogenerated_current() const;  // q * integral de G [A/cm^2]
    // Diferencia entre la mayor y la menor corriente total a lo largo del dispositivo
    // [A/cm^2], calculada con el estado final. En estado estacionario debe ser cero.
    double current_nonuniformity() const;

private:
    // Incógnitas de cada nodo: potencial y cuasi-Fermi de electrones y huecos [kT], y las
    // corrientes/q del intervalo que sigue. Con iones, además su cuasi-Fermi y su corriente.
    enum { kU, kV, kW, kJn, kJp, kZ, kJz };
    using State = std::array<std::vector<double>, 4>;  // u, v, w, z

    struct Trap {
        double q0, q1;  // carga (en q) vacío y ocupado
        double Nt, cn, cp, n1, p1;
    };
    struct Material {
        double chi, Eg;  // en unidades de kT
        double Nc, Nv, ln_Nc, ln_Nv, ni2, eps, Dn, Dp, doping, B, Cn, Cp, vth_n, vth_p, ions, D_ion;
        std::vector<Trap> traps;
    };
    struct IfaceTrap {
        double q0, q1, Nt, cn, cp, Et;  // Et en kT desde el Ev más alto
    };
    struct Interval {
        int layer;         // capa a la que pertenece; en una interfaz, la de la izquierda
        double h;
        int iface;         // -1 dentro de una capa; si no, índice de la interfaz
        int mat_l, mat_r;  // materiales en sus dos extremos; el mismo si la capa es uniforme
    };
    // Lo que está guardado en el dispositivo en un instante.
    struct Stored {
        std::vector<double> n, p, f;  // por media caja; f es la parte llena y la vacía de cada defecto con carga
        std::vector<double> sheet;    // lo mismo para los defectos de interfaz
        std::vector<double> ions;     // por nodo
        std::vector<double> P;        // por intervalo: eps dphi/dx / q
    };
    // Paso de portadores por túnel entre dos puntos que no son vecinos (tunnel.cpp).
    struct Channel {
        int a, b;      // nodos; b = -1 o num_nodes() es el metal de ese lado
        int from, to;  // banda en cada extremo: kV, la de conducción; kW, la de valencia
        double E;      // energía [kT]: sobre el borde de banda en a o, de banda a banda, absoluta
        double K;      // [1/(cm^2 s)]
    };

    // physics.hpp
    template <class T>
    struct Bulk { T n, p, rho, un, up, r_rad, r_aug; };  // un, up: captura neta por defectos
    template <class T, class S>
    Bulk<T> bulk(const Material& m, const T& u, const T& v, const T& w, const TimeRule<S>& rule, size_t half,
                 double* occupation = nullptr) const;
    template <class T>
    struct IfaceRates { T Un_l, Un_r, Up_l, Up_r, rho; };
    template <class T, class S>
    IfaceRates<T> iface_rates(const Interval& iv, const T* u, const T* v, const T* w, const TimeRule<S>& rule,
                              double* occupation = nullptr) const;
    template <class T>
    T electrons(const Material& m, const T& u, const T& v) const;
    template <class T>
    T holes(const Material& m, const T& u, const T& w) const;
    template <class T>
    void fluxes(const Interval& iv, const T* u, const T* v, const T* w, T& P, T& Jn, T& Jp) const;
    template <class T>
    T channel_flow(const Channel& c, const T& ua, const T& qa, const T& qb) const;
    double channel_flow(const Channel& c) const;  // en el estado actual
    double crossing(const Channel& c) const;      // signo con que suma a la corriente en el corte, o cero
    template <class S>
    S history(const TimeRule<S>& rule, std::vector<double> Stored::*what, size_t i) const;
    template <class S, class Sink>
    void assemble(Sink& out, const TimeRule<S>& rule, const TimeRule<S>& ion_rule) const;
    template <class S, class Sink>
    void assemble_ions(Sink& out, const TimeRule<S>& rule) const;
    template <class S>
    S current_response(const std::vector<S>& d, S a) const;

    // El sistema lineal de Newton: matriz J y residuo F.
    struct RealSystem {
        BandMatrix J;
        std::vector<double> F;
        void clear();
        void add(int r, int c, double v) { J(r, c) += v; }
        void add_far(int r, int c, double v) { J.add(r, c, v); }
        void residual(int r, double v) { F[r] += v; }
        void fix_row(int r);  // esa incógnita no cambia
    };
    // El de la señal alterna: complejo, escrito como uno real con el doble de filas.
    struct ComplexSystem {
        BandMatrix J;
        void add(int r, int c, std::complex<double> v);
        void add_far(int r, int c, std::complex<double> v) { add(r, c, v); }
        void residual(int, std::complex<double>) {}
        void fix_row(int r);
    };

    // solver.cpp
    Layer sample(int layer, double x) const;  // propiedades de una capa a una distancia x de su borde izquierdo
    Material material(const Layer& L) const;
    void build_mesh();
    bool split_intervals();
    void assign_materials();
    void allocate();
    double neutral_potential(const Material& m) const;
    const Material& at(int node) const;
    void set_contacts(double V);
    void apply_bias(double V);
    void connect(double V);
    void stand_still();
    State state() const { return {u_, v_, w_, z_}; }
    void restore(const State& s);
    void assemble_newton();
    double current_now() const;
    std::vector<double> voltage_column() const;
    double step_poisson();
    double step_carrier(int variable);
    bool solve_poisson_only(int max_it, double tol);
    void gummel(int iterations);
    bool newton(int max_it, double tol);
    bool try_solve();

    // dynamics.cpp
    void march(double duration, double V, bool open);
    Stored store() const;
    double curvature(const Stored& now, double ratio) const;
    bool has_ions() const { return nv_ == 7; }
    void read_ions();
    bool step_ions(double dt);
    void settle_ions();
    double ion_time() const;
    void relax();

    // tunnel.cpp
    struct Exit { int node; double low, high; };  // por dónde sale un portador según su energía
    // Interfaz con túnel: sus nodos, los extremos de sus dos capas y dónde aparecen los portadores
    // que pasan de banda a banda, el hueco en p y el electrón en n.
    struct Junction { int iface, first, left, right, last, p, n; };
    double band_edge(int node, int band) const;
    std::vector<Exit> exits(int start, int dir, int band, bool cross_marked) const;
    double barrier(int start, int dir, int band, double E) const;
    void add_intraband(int left, int right, int band, double prefactor, double mass);
    void add_band_to_band(const Junction& j, double reduced_mass);
    void find_junctions();
    void update_channels();
    double barrier_change(const std::vector<double>& y, int parts, int part, std::vector<double>& out);
    std::array<double, 2> follow_barriers(const BandMatrix& J, std::vector<double>& x, int parts, double tol);
    bool stable();

    Device dev_;
    double Vt_;
    std::vector<Material> mat_;
    std::vector<std::vector<IfaceTrap>> iface_;
    std::vector<Interval> iv_;
    std::vector<double> x_, x0_;  // nodos y borde izquierdo de cada capa [cm]
    int nv_ = 5;                  // incógnitas por nodo
    size_t max_traps_ = 0;        // mayor número de defectos con carga en un punto de una capa
    size_t max_sheet_ = 0;        // lo mismo en una interfaz
    int cut_ = 0;                 // intervalo donde se lee la corriente total

    std::vector<double> u_, v_, w_, z_;
    std::vector<double> G_;        // generación por media caja [cm^-2 s^-1], 2 por intervalo
    std::vector<double> Jn_, Jp_;  // corrientes/q de la última solución, por intervalo
    double J_ = 0.0;               // corriente total/q hacia +x

    double phi_l_, phi_r_;          // funciones de trabajo de los contactos [kT]
    double efm_l_ = 0, efm_r_ = 0;  // niveles de Fermi de los metales [kT]
    bool forward_left_ = true;
    double V_ = 0.0;
    int newton_its_ = 0;

    bool ions_follow_ = false;
    TimeRule<double> rule_, ion_rule_;
    std::array<Stored, 2> past_;  // los dos instantes anteriores; past_[0].ions dice dónde están los iones
    State before_;                // incógnitas en el instante anterior
    double dt_ = 0.0, next_dt_ = 0.0, time_tol_ = 0.05;
    int time_steps_ = 0;
    bool moving_ = false;  // hay dos instantes anteriores con los que continuar
    bool still_ = true;    // el estado actual es estacionario
    bool settled_ = false;  // y además es solución con la luz y el circuito de ahora
    double Rs_ = 0.0, Gsh_ = 0.0;
    // Circuito externo, alpha V + beta J = gamma, cuando el voltaje también es incógnita.
    struct Circuit { bool on; double alpha, beta, gamma; };
    Circuit circuit_{false, 1.0, 0.0, 0.0};

    std::vector<Junction> junctions_;
    std::vector<Channel> channels_;
    RealSystem sys_;
};

}  // namespace sim1d
