// Constantes físicas (CODATA 2018). Todo el núcleo trabaja en cm, V, A, s, eV.
#pragma once

namespace sim1d {

constexpr double kQ = 1.602176634e-19;       // carga elemental [C]
constexpr double kBoltzmannEV = 8.617333262e-5;  // constante de Boltzmann [eV/K]
constexpr double kEps0 = 8.8541878128e-14;   // permitividad del vacío [F/cm]
constexpr double kHbarEV = 6.582119569e-16;  // constante de Planck reducida [eV s]
constexpr double kWave = 5.123167e7;         // sqrt(2 m0 · 1 eV) / hbar [1/cm]
constexpr double kPi = 3.14159265358979323846;
constexpr double kTRef = 300.0;              // temperatura de referencia de los parámetros [K]

}  // namespace sim1d
