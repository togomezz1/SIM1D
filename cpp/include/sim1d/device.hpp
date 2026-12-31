// Descripción física del dispositivo, tal como la entrega el usuario.
// Unidades: cm, eV, cm^-3, cm^2/Vs, cm/s, s. Los parámetros se dan a 300 K.
#pragma once

#include <string>
#include <vector>

namespace sim1d {

struct Level {
    double Et = 0.0;
    double sigma_n = 1e-15;  // sección eficaz de captura de electrones [cm^2]
    double sigma_p = 1e-15;  // sección eficaz de captura de huecos [cm^2]
};

// Defecto. En una capa Nt va en cm^-3 y Et se mide desde Ev. En una interfaz Nt va en cm^-2 y Et
// se mide desde el Ev más alto de los dos lados.
struct Defect : Level {
    double Nt = 0.0;
    std::vector<Level> more;  // solo en una capa: los niveles que siguen, si puede capturar más de un electrón
    bool charged = false;     // si no, su carga no se tiene en cuenta
    int top_charge = 0;       // sin ningún electrón capturado: 1 en un donor, 0 en un aceptor
    double charge(size_t electrons) const { return charged ? top_charge - double(electrons) : 0.0; }
};

struct Layer {
    std::string name;
    double thickness = 1e-4;  // [cm]
    double Eg = 1.12;         // [eV]
    double chi = 4.05;        // afinidad electrónica [eV]
    double eps = 11.7;        // permitividad relativa
    double Nc = 2.8e19, Nv = 2.65e19;
    double vth_n = 1e7, vth_p = 1e7;
    double mu_n = 1000.0, mu_p = 400.0;
    double Nd = 0.0, Na = 0.0;
    double tau_n = 0.0, tau_p = 0.0;  // tiempos de vida SRH a mitad de gap; <= 0 los apaga
    double B_rad = 0.0;               // recombinación radiativa [cm^3/s]
    double Cn_auger = 0.0, Cp_auger = 0.0;  // Auger [cm^6/s]
    double ions = 0.0;                // iones móviles positivos, densidad media [cm^-3]
    double ion_diffusion = 0.0;       // [cm^2/s]
    std::vector<Defect> defects;
    bool trap_tunnel = false;           // el campo eléctrico aumenta la captura (hurkx.hpp)
    double mass_n = 1.0, mass_p = 1.0;  // masas efectivas de túnel, en masas del electrón

    // Composición gradual: la capa en varias posiciones, de 0 (izquierda) a 1 (derecha).
    // Entre ellas se interpola. Vacío: la capa es uniforme y vale lo de arriba.
    std::vector<double> at;
    std::vector<Layer> samples;
    std::vector<double> kinks;  // posiciones donde el perfil cambia de pendiente: ahí va un nodo
};

struct Interface {
    std::vector<Defect> defects;
    bool tunnel = false;                // túnel a través del pico de una banda
    bool band_to_band = false;          // túnel entre la banda de valencia de un lado y la de conducción del otro
    bool trap_tunnel = false;           // túnel entre las bandas y los defectos de la interfaz
    double mass_n = 1.0, mass_p = 1.0;  // masas efectivas de túnel, en masas del electrón
};

struct Contact {
    bool flat_band = true;       // true: la función de trabajo iguala la del semiconductor neutro
    double work_function = 0.0;  // [eV], solo si flat_band = false
    double Sn = 1e7, Sp = 1e7;   // velocidades de recombinación superficial [cm/s]
    bool tunnel = false;         // túnel entre el metal y las bandas
    double mass_n = 1.0, mass_p = 1.0;
};

// Valores elegidos comparando con mallas mucho más finas en 57 dispositivos aleatorios: el 95 %
// queda dentro de 0.07 mV en Voc, 0.007 mA/cm^2 en Jsc y 0.4 % en corriente oscura.
struct MeshOptions {
    double h_min = 1e-9;      // paso junto a cada borde de capa [cm]
    double growth = 1.15;     // razón entre pasos consecutivos
    double h_max = 1.0 / 40;  // paso mayor, como fracción del espesor de la capa
    double max_drop = 0.5;    // mayor cambio de potencial por intervalo en equilibrio [kT]
};

struct Device {
    double T = 300.0;
    bool fermi_dirac = false;           // false: estadística de Boltzmann
    std::vector<Layer> layers;          // de izquierda a derecha
    std::vector<Interface> interfaces;  // interfaces[k] está entre la capa k y la k+1
    Contact left, right;
    MeshOptions mesh;
};

}  // namespace sim1d
