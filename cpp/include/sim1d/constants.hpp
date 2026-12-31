// Constantes físicas (CODATA 2018). Todo el núcleo trabaja en cm, V, A, s, eV.
#pragma once

namespace sim1d {

constexpr double kQ = 1.602176634e-19;       // carga elemental [C]
constexpr double kBoltzmannEV = 8.617333262e-5;  // constante de Boltzmann [eV/K]
constexpr double kEps0 = 8.8541878128e-14;   // permitividad del vacío [F/cm]
constexpr double kTRef = 300.0;              // temperatura de referencia de los parámetros [K]

}  // namespace sim1d
