"""El túnel de SIM1D frente a COMSOL y a Ansys Lumerical: barreras, unión túnel y túnel hacia los defectos.

    python validation/commercial_tunnel.py [palabra]

Como en commercial.py, cada caso devuelve (referencia, valor de SIM1D). Cuando el otro programa usa una fórmula distinta,
se compara también esa fórmula evaluada con las bandas de SIM1D: así se separa el modelo del cálculo.
"""

from __future__ import annotations

import math

import numpy as np

from commercial import DATA, M0, PLANCK, Q, Case, case, core_device, currents, flat, profiled, report, solver, states, table
from sim1d import Defect, Device, Layer, _core
from sim1d.model import KB, Interface

CASES: list[Case] = []
HBAR = PLANCK / (2 * math.pi)

# ------------------------------------------------------------------ una barrera: GaAs / AlGaAs graduado / GaAs

WIDTHS, DOPING = (0.25, 0.078, 0.25), (1.5e17, 5e15, 8e17)  # um y cm-3
ALUMINIUM = {300.0: 0.30, 200.0: 0.27, 180.0: 0.28}  # el ejemplo cambia la composición de la barrera con la temperatura


def barrier_device(T: float, tunnel: bool, faster: float = 1.0) -> _core.Device:
    """`faster` multiplica la velocidad de emisión termoiónica."""
    top = ALUMINIUM[T]
    richardson = 4 * math.pi * Q * M0 * (KB * Q) ** 2 / PLANCK**3 * 1e-4 * 0.067  # con la menor de las masas [A/(K2 cm2)]

    def alloy(x: float, N: float) -> Layer:
        Eg = 1.519 + 1.247 * x - 5.405e-4 * T**2 / (T + 204)
        # Los donores están ionizados en parte: son defectos, con la degeneración del espín en la energía.
        donor = Defect("donor", N, Eg - (0.005 + 0.03 * x / top) - KB * T * math.log(2), 1e-12, 1e-40)
        speed = faster * richardson * T**2 / (Q * states(0.067 + 0.083 * x, T))
        return Layer("AlGaAs", 0.25, Eg=Eg, chi=4.07 - 0.6 * 1.247 * x, eps=13.1 - 3 * x, Nc=states(0.067 + 0.083 * x, 300),
                     Nv=states(0.48 + 0.31 * x, 300), mu_n=7200 / (1 + 5.51e-17 * N) ** 0.233 * (300 / T) ** 2.3 * (1 - 1.27 * x),
                     mu_p=380 / (1 + 3.17e-17 * N) ** 0.266 * (300 / T) ** 2.7 * (1 - 0.67 * x), vth_n=speed * math.sqrt(300 / T),
                     tau_n=1e-9, tau_p=1e-9, defects=[donor])

    graded = profiled("AlGaAs", WIDTHS[1], np.linspace(0, WIDTHS[1], 9), lambda z: alloy(top * (1 - z / WIDTHS[1]), DOPING[1]), T, False)
    sides = [alloy(0.0, N).to_core(T) for N in (DOPING[0], DOPING[2])]
    face = Interface([], tunnel, False, 0.067 + 0.083 * top * 0.98, 0.5)
    return core_device([sides[0], graded, sides[1]], T, faces=[face.to_core(1.4, T), Interface().to_core(1.4, T)], left=flat(1e9), right=flat(1e9))


def sweep(s: _core.Solver, V) -> np.ndarray:
    """Corriente con el voltaje aplicado en el contacto izquierdo, desde 0 V hacia cada lado."""
    sign, J = 1 if s.forward_on_left else -1, {}
    for part in (sorted(v for v in V if v < 0)[::-1], sorted(v for v in V if v >= 0)):
        s.solve(0.0)
        for v in part:
            s.solve(sign * float(v))
            J[v] = sign * s.current()
    return np.array([J[v] for v in V])


def barrier(T: float, column: str, low: float = -1.2, high: float = 0.25):
    d = table(DATA / "comsol_tunnelling.csv", T=T)
    d = d[(d["V"] >= low - 1e-9) & (d["V"] <= high + 1e-9)]
    return d[column], sweep(solver(barrier_device(T, column == "con"), T), d["V"].tolist())


def yang(p: dict, T: float) -> float:
    """Cuánto aumenta el túnel la corriente termoiónica, según la fórmula de Yang et al. (1993) que usa COMSOL:
    toda la corriente de túnel entra en la interfaz, y la masa cambia dentro de la barrera."""
    kT, x = KB * T, p["x"] * 1e4
    first, last = (np.flatnonzero(abs(x - edge) < 1e-9) for edge in (WIDTHS[0], WIDTHS[0] + WIDTHS[1]))
    inside = slice(first[-1], last[0] + 1)
    fine = np.unique(np.r_[x[inside], np.linspace(WIDTHS[0], WIDTHS[0] + 0.03, 3001)])
    edge = np.interp(fine, x[inside], p["Ec"][inside])
    mass = 0.067 + 0.083 * ALUMINIUM[T] * (1 - (fine - WIDTHS[0]) / WIDTHS[1])
    top = edge.max()
    E = np.linspace(max(p["Ec"][first[0]], p["Ec"][last[-1]]), top, 801)
    decay = 2 * np.sqrt(2 * mass * M0 * Q * np.clip(edge - E[:, None], 0, None)) / HBAR * 1e-6
    action = np.sum(0.5 * (decay[:, 1:] + decay[:, :-1]) * np.diff(fine), axis=1)
    y = np.exp((top - E) / kT - action)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(E)) / kT)


def barrier_with_their_formula(T: float, V=(-1.2, -0.8, -0.3)):
    d, ours = table(DATA / "comsol_tunnelling.csv", T=T), []
    for v in V:
        faster = 1.0
        for _ in range(40):  # el aumento cambia las bandas, y estas el aumento
            s = solver(barrier_device(T, False, faster), T)
            sign = 1 if s.forward_on_left else -1
            J = sign * currents(s, sign * v * np.array([0.25, 0.5, 0.75, 1.0]))[-1]
            before, faster = faster, 1 + yang(s.profile(), T)
            if abs(faster / before - 1) < 1e-4:
                break
        ours.append(J)
    return [d["con"][np.argmin(abs(d["V"] - v))] for v in V], ours


for _T, _tolerance in ((300.0, 4.0), (200.0, 1.0), (180.0, 1.0)):
    case("COMSOL", f"Barrera de AlGaAs a {_T:.0f} K, sin túnel", _tolerance, "%", _T, "sin", into=CASES)(barrier)
case("COMSOL", "Barrera de AlGaAs a 300 K, con túnel, de -0.6 a 0.15 V", 1.2, "%", 300.0, "con", -0.6, 0.15, into=CASES)(barrier)
for _T, _tolerance in ((300.0, 5.0), (200.0, 16.0), (180.0, 25.0)):
    case("COMSOL", f"Barrera de AlGaAs a {_T:.0f} K, con túnel, todos los voltajes", _tolerance, "%", _T, "con", into=CASES)(barrier)
for _T in (300.0, 200.0, 180.0):
    case("COMSOL", f"Barrera de AlGaAs a {_T:.0f} K, con la fórmula de COMSOL sobre las bandas de SIM1D", 2.5, "%", _T, into=CASES)(barrier_with_their_formula)


# ------------------------------------------------------------------ una unión túnel de germanio

GE = dict(Eg=0.66, chi=4.0, eps=16.0, Nc=1.04e19, Nv=6.0e18, mu_n=3900.0, mu_p=1900.0, tau_n=1e-5, tau_p=1e-5)
GE_MASS = 2 / (1 / 0.044 + 1 / 0.036)  # la del ejemplo; la reducida de las dos bandas es la mitad


def esaki(tunnel: bool) -> _core.Solver:
    layers = [Layer("p", 0.02, Na=2e19, **GE), Layer("n", 0.02, Nd=2e19, **GE)]
    return solver(Device("Ge", layers, [Interface([], False, tunnel, GE_MASS, GE_MASS)], flat(1e12), flat(1e12)), fermi_dirac=True)


def sze(p: dict) -> float:
    """Fórmula del ejemplo de COMSOL (Sze y Ng, ec. 8.2.1): una barrera triangular con la mitad del campo máximo.
    Las bandas se toman a 10 nm de la unión."""
    at = lambda key, nm: float(np.interp(nm * 1e-7, p["x"], p[key]))
    Ec, EFn, Ev, EFp = at("Ec", 30), at("EFn", 30), at("Ev", 10), at("EFp", 10)
    if Ev <= Ec:
        return 0.0
    field, mass, Eg, vt = 50 * abs(p["field"]).max(), GE_MASS * M0, GE["Eg"], KB * 300.0  # V/m, kg, eV
    spread = math.sqrt(2) * HBAR * field / (math.pi * math.sqrt(mass * Eg * Q))
    E = np.linspace(Ec, Ev, 2001)
    y = (1 / (1 + np.exp((E - EFn) / vt)) - 1 / (1 + np.exp((E - EFp) / vt))) * (1 - np.exp(-2 * np.minimum(E - Ec, Ev - E) / spread))
    overlap = float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(E)))
    decay = math.exp(-4 * math.sqrt(2 * mass * Eg * Q) * Eg / (3 * HBAR * field))
    return Q**3 * field / (36 * math.pi * HBAR**2) * math.sqrt(2 * mass / (Eg * Q)) * decay * overlap * 1e-4


@case("COMSOL", "Diodo túnel de germanio: cuánto entra el nivel de Fermi en cada banda", 0.15, "%", into=CASES)
def degeneracy():
    p = esaki(False).profile()
    return [0.060325, 0.034063], [p["Ev"][0] - p["EFp"][0], p["EFn"][-1] - p["Ec"][-1]]


@case("COMSOL", "Diodo túnel de germanio, forma de la curva J-V con la fórmula de COMSOL", 0.7, "puntos", True, into=CASES)
@case("COMSOL", "Diodo túnel de germanio, forma de la curva J-V con el modelo de SIM1D", 2.2, "puntos", False, into=CASES)
def esaki_shape(theirs: bool):
    """En porcentaje del máximo."""
    d, s, J = table(DATA / "comsol_tunnel_diode.csv"), esaki(not theirs), []
    for v in d["V"]:
        s.solve(float(v))
        J.append(s.current() + (sze(s.profile()) if theirs else 0.0))
    return 100 * d["J"] / d["J"].max(), 100 * np.array(J) / max(J)


# ------------------------------------------------------------------ túnel hacia los defectos de un diodo de silicio

def masetti(N: float, T: float) -> tuple[float, float]:
    """Movilidades del silicio según el dopaje, como en el ejemplo."""
    n = 68.5 + (1414 * (T / 300) ** -2.5 - 68.5) / (1 + (N / 9.2e16) ** 0.711) - 56.1 / (1 + (3.41e20 / N) ** 1.98)
    p = 44.9 * math.exp(-9.23e16 / N) + (470.5 * (T / 300) ** -2.2 - 44.9) / (1 + (N / 2.23e17) ** 0.719) - 29.0 / (1 + (6.1e20 / N) ** 2.0)
    return n, p


def silicon_diode(T: float, tunnel: bool) -> _core.Solver:
    """Diodo n+/p de 4 um. El dopaje se ajustó a las dos figuras del ejemplo que lo muestran, no a las corrientes. El
    ejemplo aplica el modelo de Hurkx solo a los electrones, y por eso la masa enorme de los huecos."""

    def silicon(z: float) -> Layer:
        Nd, Na = 1e20 * math.exp(-(max(z - 0.0921, 0.0) / 0.02405) ** 2), 1e18
        mu_n, mu_p = masetti(Nd + Na, T)
        tau = 1e-6 * (T / 300) ** -1.5 / (1 + (Nd + Na) / 7.1e15)
        return Layer("Si", Eg=1.16 - 4.73e-4 * 300**2 / 936, varshni_a=4.73e-4, varshni_b=636, bgn_energy=6.92e-3, bgn_density=1.3e17,
                     Nc=states(1.18, 300), Nv=states(0.81, 300), mu_n=mu_n, mu_p=mu_p, tau_n=tau, tau_p=tau, Nd=max(Nd, 1e-20), Na=Na,
                     trap_tunnel=tunnel, mass_n=0.25, mass_p=1e8)

    depths = np.unique(np.r_[np.linspace(0, 0.0921, 5), np.linspace(0.0921, 0.2124, 301), np.geomspace(0.2124, 4.0, 20)])
    return solver(core_device([profiled("Si", 4.0, depths, silicon, T, False)], T), T)


def hurkx_gain(T: float):
    """Cuántas veces aumenta la corriente por el túnel hacia los defectos."""
    d = table(DATA / "lumerical_diode.csv", T=T)
    without, with_ = (currents(silicon_diode(T, tunnel), d["V"]) for tunnel in (False, True))
    return d["con"] / d["sin"], with_ / without


for _T, _tolerance in ((300, 10.0), (330, 12.0), (360, 15.0)):
    case("Lumerical", f"Diodo de silicio a {_T} K, aumento de la corriente por túnel hacia los defectos", _tolerance, "%", _T, into=CASES)(hurkx_gain)


if __name__ == "__main__":
    report(CASES)
