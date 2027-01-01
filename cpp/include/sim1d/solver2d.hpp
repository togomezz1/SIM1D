// Poisson y deriva-difusión en dos dimensiones, en estado estacionario: la profundidad x, igual que en 1D, y una
// dirección lateral y.
//
// Las capas son las mismas del 1D y no cambian a lo ancho. Lo que cambia son los contactos, que pueden cubrir solo una
// parte de una cara, y los bordes de grano, planos perpendiculares a la dirección lateral. Los dos lados son de
// simetría: nada los cruza, y basta describir medio periodo del dispositivo.
#pragma once

#include <array>
#include <vector>

#include "sim1d/fine.hpp"
#include "sim1d/grid_matrix.hpp"
#include "sim1d/solver.hpp"

namespace sim1d {

// Tramo de una cara cubierto por un contacto [cm].
struct Span {
    double from = 0.0, to = 0.0;
    bool left_face = true;     // en qué cara está
    bool transparent = false;  // deja pasar la luz; si no, debajo hay sombra
};

// Recombinación donde no hay metal: velocidades de un nivel neutro a mitad de gap [cm/s]. En cero no hay.
struct Surface {
    double Sn = 0.0, Sp = 0.0;
};

// Borde de grano. Sus defectos son como los de una interfaz: Nt en cm^-2 y Et desde el Ev de la capa.
struct Grain {
    double at = 0.0;              // posición lateral [cm]
    double from = 0.0, to = 0.0;  // entre qué profundidades va, desde la cara izquierda [cm]
    std::vector<Defect> defects;
};

// Lo que el 2D agrega a un dispositivo.
struct Lateral {
    double width = 1e-4;            // [cm]
    std::vector<Span> left, right;  // tramos de cada contacto. Vacío: como en 1D, cubre toda su cara y es transparente
    Surface left_surface, right_surface;
    std::vector<Grain> grains;
    bool light_from_left = true;
    // La malla. En la profundidad reemplaza a la del dispositivo, que aquí tendría más nodos de los necesarios. En la
    // otra dirección, h_min es el paso junto al borde de un contacto o de un grano y h_max, una fracción del ancho.
    MeshOptions depth{1e-8, 1.5, 1.0 / 20, 1.0};
    MeshOptions across{1e-7, 1.5, 1.0 / 20, 2.0};
};

// Magnitudes en cada nodo para un punto de operación. El nodo (i, j) está en la posición i y.size() + j.
struct Map {
    std::vector<double> x, y;                // [cm]
    std::vector<double> Ec, Ev, EFn, EFp;    // [eV], referidas al nivel de Fermi del contacto derecho
    std::vector<double> n, p, rho;           // [cm^-3], rho en unidades de q. Sin la carga de los bordes de grano
    std::vector<double> R_srh, R_rad, R_aug, G;  // [cm^-3 s^-1]. Sin la recombinación de los bordes de grano
    std::vector<double> field, field_y;      // [V/cm]
    std::vector<double> Jn, Jp, Jn_y, Jp_y;  // [A/cm^2], positivo hacia +x o hacia +y
    // Corriente que pasa hacia +x entre el lado y = 0 y cada nodo, por cada cm de largo [A/cm]. La corriente total no tiene
    // fuentes: entre dos curvas donde esto es constante siempre pasa la misma, y esas curvas son las líneas de corriente.
    std::vector<double> flow;
};

class Solver2D {
public:
    Solver2D(const Device& device, const Lateral& lateral);

    // Equilibrio termodinámico: V = 0 y sin luz.
    void solve_equilibrium();

    // Pares electrón-hueco creados en cada media caja de la profundidad [1/(cm^2 s)] donde llega la luz. La sombra de
    // los contactos se descuenta aquí.
    void set_generation(const std::vector<double>& per_half_box);
    void set_dark() { set_generation(std::vector<double>(G_.size(), 0.0)); }

    // Resistencia en serie [ohm cm^2] y conductancia en paralelo [S/cm^2], como en 1D.
    void set_external(double Rs, double Gsh) { Rs_ = Rs, Gsh_ = Gsh, settled_ = false; }

    // Lleva el dispositivo al voltaje V [V]. Lanza std::runtime_error si no hay solución.
    void solve(double V);

    // Densidad de corriente [A/cm^2]: la del contacto, repartida en todo el ancho. V > 0 es polarización directa.
    double current() const;
    double voltage() const { return V_ + Rs_ * current(); }
    double internal_voltage() const { return V_; }

    // Eficiencia cuántica: portadores que salen por los contactos por cada fotón que llega, si al estado actual se le
    // agrega muy poca luz. `absorbed` trae, para cada longitud de onda, la fracción que absorbe cada media caja de la
    // profundidad donde llega la luz. Como en 1D, el voltaje del dispositivo no cambia.
    std::vector<double> quantum_efficiency(const std::vector<double>& absorbed);

    Map profile() const;
    std::vector<HalfBox> half_boxes() const { return line_.half_boxes(); }
    double photogenerated_current() const;  // [A/cm^2]
    // Cuánto pueden diferir, como máximo, las corrientes que cruzan dos cortes cualesquiera entre los contactos [A/cm^2].
    double current_nonuniformity() const;
    double built_in_voltage() const;
    bool forward_on_left() const { return forward_left_; }

    int num_nodes() const { return nx_ * ny_; }
    int depth_nodes() const { return nx_; }
    int lateral_nodes() const { return ny_; }
    int newton_iterations() const { return iterations_; }
    std::array<int, 3> factorizations() const { return linear_.used; }  // ver GridSolver::Method
    void set_threads(int count);
    void set_linear_method(int method) { linear_.first = one_.first = GridSolver::Method(method); }

private:
    enum { kU, kV, kW };
    using Side = GridMatrix::Side;
    using Trap = Solver::Trap;
    using Material = Solver::Material;

    // Parte de la caja de un nodo que está en un mismo material: los dos medios intervalos vecinos, si son iguales.
    struct Piece {
        int mat;
        double h;
        int half[2];  // sus medias cajas; la misma dos veces si solo tiene una
        int count;
    };
    // Defectos repartidos en un plano: borde de grano o cara descubierta.
    struct Sheet {
        size_t node;
        int mat;
        double size;  // cuánto del plano le toca a este nodo [cm]
        size_t traps;
    };
    struct State {
        WideVector u, v, w;
        double V;
    };

    static Device prepared(Device device, const Lateral& lateral);
    void check() const;
    void allocate();
    bool split_intervals();
    size_t node(int i, int j) const { return size_t(i) * ny_ + j; }

    template <int N, class Edge, class Across>
    void edges(Edge&& edge, Across&& across) const;
    template <class T>
    void sheet_rates(const Sheet& s, const T& u, const T& v, const T& w, T& rate, T& rho) const;
    void list_links();
    void assemble(bool reading = false);

    void update_share();
    double terminal_current() const;
    void set_contacts(double V);
    void apply_bias(double V);
    void connect(double V);
    WideVector voltage_column() const;
    double step_one(int variable);
    void gummel(int iterations);
    bool newton(int max_it, bool insist = true);
    bool attempt();
    std::vector<std::array<double, 2>> densities() const;
    void relax();
    bool jumped(const State& from) const;
    bool reach(double V);
    State state() const { return {u_, v_, w_, V_}; }
    void restore(const State& s);

    Lateral lat_;
    Solver line_;  // el dispositivo en 1D: de ahí salen la malla en x, los materiales y las fórmulas
    int nx_ = 0, ny_ = 0;
    std::vector<double> y_, width_;             // nodos laterales y ancho de sus cajas [cm]
    std::vector<int> layer_;                    // en qué capa está cada nodo de x. Dos sin salto entre ellas son la misma
    std::vector<std::vector<Piece>> pieces_;    // por nodo de x
    std::array<std::vector<int>, 2> metal_;     // por cara y columna: 0, contacto izquierdo; 1, derecho; -1, ninguno
    std::array<std::vector<double>, 2> covered_;  // por cara y columna: ancho de la caja bajo el metal [cm]
    std::vector<double> lit_;                   // ancho de cada caja que recibe luz [cm]
    std::vector<std::vector<Trap>> traps_;
    std::vector<Sheet> sheets_;

    WideVector u_, v_, w_;                      // como en 1D: potencial y cuasi-Fermi [kT]
    std::vector<double> G_;                     // por media caja de x [1/(cm^2 s)]
    double pace_ = 0.0;                         // 1/dt [1/s] mientras el dispositivo evoluciona; si no, cero
    std::vector<std::array<double, 2>> before_;  // densidades en el instante anterior, en el orden de densities()
    std::array<std::array<double, 2>, 2> phi_{};  // función de trabajo [kT] de cada contacto en cada cara
    std::array<double, 2> efm_{};               // niveles de Fermi de los metales [kT]
    bool forward_left_ = true;
    double V_ = 0.0, Rs_ = 0.0, Gsh_ = 0.0;
    struct Circuit { bool on; double alpha, beta, gamma; } circuit_{false, 1.0, 0.0, 0.0};
    std::vector<double> share_;                 // ver update_share()
    WideVector rest_;                           // el potencial en equilibrio, para no calcularlo dos veces
    bool guess_ = false;                        // u_ trae un punto de partida para el equilibrio
    bool settled_ = false;                      // el estado es solución con la luz y el circuito de ahora
    int iterations_ = 0;

    GridMatrix A_;                              // sistema de Newton: A d = -F
    WideVector F_;
    Balances balances_;                         // qué pasa entre las capas: ver list_links()
    std::vector<double> current_row_;           // derivadas de la corriente, si assemble() la leyó
    double current_now_ = 0.0;
    GridSolver linear_, one_;                   // para las tres ecuaciones, y para una sola
};

}  // namespace sim1d
