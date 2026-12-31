// Solver de Poisson + deriva-difusión en estado estacionario, 1D.
#pragma once

#include <vector>

#include "sim1d/band_matrix.hpp"
#include "sim1d/device.hpp"

namespace sim1d {

// Iluminación espectral. alpha[capa][k] es el coeficiente de absorción [1/cm]
// de cada capa en la longitud de onda k; flux[k] es el flujo de fotones que
// cae en ese intervalo espectral [fotones/(cm^2 s)].
struct Illumination {
    std::vector<double> flux;
    std::vector<std::vector<double>> alpha;
    std::vector<double> reflectance;  // reflectancia de la cara iluminada en cada k (0..1)
    bool from_left = true;
};

// Magnitudes en cada nodo de la malla para un punto de operación.
struct Profile {
    std::vector<double> x;                   // [cm]
    std::vector<double> Ec, Ev, EFn, EFp;    // [eV], referidas al nivel de Fermi del contacto derecho
    std::vector<double> n, p, rho;           // [cm^-3], rho en unidades de q
    std::vector<double> R_srh, R_rad, R_aug, G;  // [cm^-3 s^-1]
    std::vector<double> field;               // [V/cm]
    std::vector<double> Jn, Jp;              // [A/cm^2], positivo hacia +x
};

class Solver {
public:
    explicit Solver(const Device& device);

    // Resuelve el equilibrio termodinámico (V = 0, oscuridad).
    void solve_equilibrium();

    void set_illumination(const Illumination& light);
    void set_dark();

    // Lleva el dispositivo al voltaje V [V]. Subdivide el paso si no converge
    // y lanza std::runtime_error si aun así no hay solución.
    void solve(double V);

    // Densidad de corriente [A/cm^2]. V > 0 es polarización directa y J > 0 es
    // corriente de diodo; la fotocorriente resulta negativa.
    double current() const;
    double voltage() const { return V_; }

    // Eficiencia cuántica externa: respuesta lineal del punto de operación
    // actual a un flujo monocromático pequeño en cada longitud de onda.
    std::vector<double> quantum_efficiency(const Illumination& probe);

    Profile profile() const;

    // Diagnóstico
    int num_nodes() const { return int(x_.size()); }
    int newton_iterations() const { return newton_its_; }
    double built_in_voltage() const;
    bool forward_on_left() const { return forward_left_; }
    double photogenerated_current() const;  // q * integral de G [A/cm^2]
    // Diferencia entre la mayor y la menor corriente total a lo largo del dispositivo
    // [A/cm^2]. En estado estacionario debe ser cero.
    double current_nonuniformity() const;

private:
    struct Trap {
        double q0, q1;  // carga (en q) vacío y ocupado
        double Nt, cn, cp, n1, p1;
    };
    struct Material {
        double chi, Eg;  // en unidades de kT
        double Nc, Nv, ni2, eps, Dn, Dp, doping, B, Cn, Cp, vth_n, vth_p;
        std::vector<Trap> traps;
    };
    struct IfaceTrap {
        double q0, q1, Nt, cn, cp, Et;  // Et en kT desde el Ev más alto
    };
    struct Interval {
        int mat_l, mat_r;  // iguales dentro de una capa
        double h;
        int iface;         // -1 dentro de una capa; si no, índice de la interfaz
    };

    template <class T>
    struct Bulk { T n, p, rho, r_srh, r_rad, r_aug; };
    template <class T>
    Bulk<T> bulk(const Material& m, const T& u, const T& v, const T& w) const;

    template <class T>
    struct IfaceRates { T Un_l, Un_r, Up_l, Up_r, rho; };
    template <class T>
    IfaceRates<T> iface_rates(const Interval& iv, const T* u, const T* v, const T* w) const;

    template <class T>
    void fluxes(const Interval& iv, const T* u, const T* v, const T* w, T& P, T& Jn, T& Jp) const;

    void build_mesh(const Device& device);
    void refine_mesh(double max_drop);
    void allocate();
    double neutral_potential(const Material& m) const;
    void apply_bias(double V);
    std::vector<double> half_box_generation(const Illumination& light, int k0, int k1) const;

    void assemble();
    bool solve_poisson_only(int max_it, double tol);
    bool newton(int max_it, double tol);
    void gummel(int iterations);
    void fix_row(int r);
    double step_poisson();
    double step_carrier(bool electrons);
    bool try_solve();
    // Corriente total/q. Si se piden, también su gradiente respecto a las incógnitas y el peso
    // con que entra en ella la recombinación neta de cada nodo.
    double current_functional(std::vector<double>* grad = nullptr, std::vector<double>* node_weight = nullptr) const;

    static constexpr int kVars = 5;  // incógnitas por nodo: u, v, w, Jn, Jp

    double Vt_;
    std::vector<Material> mat_;
    std::vector<std::vector<IfaceTrap>> iface_;
    std::vector<Interval> iv_;
    std::vector<double> x_;

    // Incógnitas en unidades de kT: potencial y niveles de cuasi-Fermi.
    std::vector<double> u_, v_, w_;
    std::vector<double> G_;  // generación por media caja [cm^-2 s^-1], 2 por intervalo

    Contact left_, right_;
    double phi_l_, phi_r_;    // funciones de trabajo de los contactos [kT]
    double efm_l_ = 0, efm_r_ = 0;  // niveles de Fermi de los metales [kT]
    bool forward_left_ = true;
    double V_ = 0.0;
    int newton_its_ = 0;

    BandMatrix J_;
    std::vector<double> F_;
};

}  // namespace sim1d
