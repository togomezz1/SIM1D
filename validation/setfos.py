"""SIM1D frente a Setfos 4.6 (Fluxim) en una celda de perovskita con iones móviles, trampas y transitorios.

    python validation/setfos.py [palabra]

La celda y las curvas son las de Neukom et al. (2019), en la versión con una sola especie de iones móviles; los puntos
leídos de la figura S2 están en data/neukom_2019/. El artículo no da dos cosas, y aquí se deducen de sus propias curvas:

- La resistencia en serie de los saltos de voltaje. La corriente inicial de Setfos dividida entre el salto da
  6.58 ohm cm2: los 25 ohm de la celda y unos 75 ohm más, que serían los del instrumento.
- El perfil de generación. Se usa luz uniforme en la perovskita con la corriente en corto de Setfos, 10.26 mA/cm2.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from commercial import Case, case, report, table
from sim1d import Contact, Defect, Device, Layer, _core
from sim1d.model import KB

DATA = Path(__file__).parent / "data" / "neukom_2019"
CASES: list[Case] = []
Q = 1.602176634e-19
T, AREA = 293.0, 0.065  # K y cm2
CELL_OHM, STEP_OHM = 25 * AREA, 6.58  # ohm cm2


def device() -> Device:
    kT, cold, free = KB * T, 300.0 / T, 1e9  # sin emisión termoiónica, que Setfos no incluye

    def layer(name, d, homo, lumo, N0, eps, **more):
        """Los estados del artículo son los de 293 K; SIM1D los pide a 300 K."""
        return Layer(name, d, Eg=homo - lumo, chi=lumo, eps=eps, Nc=N0 * cold**1.5, Nv=N0 * cold**1.5,
                     vth_n=free * cold**0.5, vth_p=free * cold**0.5, **more)

    trap = Defect("acceptor", 1.2e16, 1.62 - 0.5, 3e-10 / free, 3e-12 / free)
    layers = [layer("TaTm", 0.05, 5.38, 3.59, 1e21, 3.0, mu_n=1e-3, mu_p=1.5e-3, Na=7e18),
              layer("MAPI", 0.5, 5.44, 3.82, 6e19, 35.0, mu_n=0.2, mu_p=0.1, B_rad=1e-10, defects=[trap], ions=5e17, D_ion=5e-8 * kT),
              layer("C60", 0.05, 5.77, 3.85, 1e21, 3.9, mu_n=8.9e-4, mu_p=1e-3, Nd=1.5e18)]
    return Device("Setfos", layers, [], Contact(False, 5.38 - kT * np.log(1e21 / 6.8e18), free, free),
                  Contact(False, 3.85 + kT * np.log(1e21 / 6.5e17), free, free))


def solver(ohm: float) -> _core.Solver:
    s = _core.Solver(device().to_core(T))
    s.solve_equilibrium()
    s.set_ions_follow(True)
    s.set_external(ohm, 0.0)
    s.set_time_tolerance(0.05)
    return s


def shine(s: _core.Solver, fraction: float = 1.0) -> None:
    """Luz uniforme en la perovskita, como fracción de la mayor del artículo."""
    layer, x0, x1 = s.half_boxes()
    width = np.where(layer == 1, x1 - x0, 0.0)
    s.set_generation(fraction * 10.26e-3 / Q * width / width.sum())


def capacitance(s: _core.Solver, f) -> np.ndarray:
    return np.array([1e9 * s.admittance(2 * np.pi * x).imag / (2 * np.pi * x) for x in f])


@case("Setfos", "Capacitancia en la oscuridad, de 1 Hz a 3 MHz", 3.0, "%", False, 0.5, 3.2e6, into=CASES)
@case("Setfos", "Capacitancia con luz, de 1 kHz a 1 MHz", 8.0, "%", True, 800, 1.1e6, into=CASES)
def frequency(light, low, high):
    """Con luz, por debajo de 1 kHz la capacitancia depende de dónde se absorbe, que el artículo no dice."""
    d = table(DATA / ("capacitance_light.csv" if light else "capacitance_dark.csv"))
    d = d[(d["f"] > low) & (d["f"] < high)]
    s = solver(CELL_OHM)
    if light:
        shine(s)
    s.solve(0.0)
    return d["C"], capacitance(s, d["f"])


@case("Setfos", "Voltaje de circuito abierto con cuatro intensidades de luz", 17.0, "mV", into=CASES)
def open_circuit():
    d, s, Voc = table(DATA / "open_circuit.csv"), solver(CELL_OHM), []
    for fraction in d["luz"]:
        shine(s, fraction)
        low, high = 0.5, 1.4
        s.solve(low)
        while high - low > 1e-5:
            middle = 0.5 * (low + high)
            s.solve(middle)
            low, high = (low, middle) if s.current() > 0 else (middle, high)
        Voc.append(0.5 * (low + high))
    return 1e3 * d["Voc"], 1e3 * np.array(Voc)


def scan(rate: float):
    """Curva de ida y vuelta desde el estado estacionario en -0.9 V: voltajes y corrientes de cada sentido."""
    s, V = solver(CELL_OHM), np.r_[np.arange(-0.9, 0.65, 0.1), np.arange(0.7, 0.99, 0.04), np.arange(1.0, 1.301, 0.0075)]
    shine(s)
    s.solve(V[0])
    now, J = V[0], [s.current()]
    for v in [*V[1:], *V[-2::-1]]:
        s.evolve(abs(v - now) / rate, float(v))
        now = v
        J.append(s.current())
    J = 1e3 * np.array(J)
    return {"sube": (V, J[:len(V)]), "baja": (V, J[len(V) - 1:][::-1])}


@case("Setfos", "Curva J-V a 0.5 V/s, ida y vuelta: voltaje con cada corriente cerca del circuito abierto", 6.0, "mV", 0.5, into=CASES)
@case("Setfos", "Curva J-V a 16 V/s, ida y vuelta: voltaje con cada corriente cerca del circuito abierto", 10.0, "mV", 16.0, into=CASES)
def hysteresis(rate):
    ours, theirs = [], []
    curves = scan(rate)
    for way, (V, J) in curves.items():
        d = table(DATA / "scans.csv", rapidez=rate, sentido=way)
        d = d[(d["J"] > -7) & (d["J"] < 6)]
        theirs += (1e3 * d["V"]).tolist()
        ours += (1e3 * np.interp(d["J"], J, V)).tolist()
    return theirs, ours


@lru_cache
def step(V: float):
    """Corriente [mA/cm2] después de pasar de 0 V a V en la oscuridad: instantes [s], la de Setfos y la de SIM1D."""
    d, s, now, J = table(DATA / "steps.csv", V=V), solver(STEP_OHM), 0.0, []
    d = d[np.argsort(d["t"], kind="stable")]
    t = np.unique(np.r_[d["t"], np.geomspace(1e-5, 1e-3, 121)])
    s.solve(0.0)
    for x in t:
        s.evolve(x - now, V)
        now = x
        J.append(1e3 * s.current())
    return t, np.exp(np.interp(np.log(t), np.log(d["t"]), np.log(d["J"]))), np.array(J), np.isin(t, d["t"])


def opening(V: float, J: np.ndarray) -> float:
    """Los contactos se cargan en el primer microsegundo. Después casi no pasa corriente, hasta que los iones llegan a los
    bordes de la perovskita, dejan de tapar el campo de los contactos y la corriente sube de golpe. Este es el instante."""
    t = step(V)[0]
    level = {1.5: 9.0, 1.2: 1.8}[V]  # a mitad de camino, en escala logarítmica, entre la corriente de antes y la de después
    lowest = np.argmin(np.where(t < 1e-3, J, np.inf))
    k = lowest + np.flatnonzero(J[lowest:] > level)[0]
    return float(np.exp(np.interp(np.log(level), np.log(J[k - 1:k + 1]), np.log(t[k - 1:k + 1]))))


@case("Setfos", "Salto de 0 a 1.5 V: carga de los contactos, hasta 0.6 us", 2.5, "%", 1.5, 0.0, 6e-7, into=CASES)
@case("Setfos", "Salto de 0 a 1.2 V: carga de los contactos, hasta 0.6 us", 2.5, "%", 1.2, 0.0, 6e-7, into=CASES)
@case("Setfos", "Salto de 0 a 1.5 V: corriente pequeña de la espera, de 3 a 30 us", 19.0, "%", 1.5, 2e-6, 2.8e-5, into=CASES)
@case("Setfos", "Salto de 0 a 1.2 V: corriente pequeña de la espera, de 2 a 50 us", 19.0, "%", 1.2, 2e-6, 5e-5, into=CASES)
@case("Setfos", "Salto de 0 a 1.5 V: corriente después de moverse los iones, hasta 0.1 s", 4.0, "%", 1.5, 6.4e-5, 0.1, into=CASES)
@case("Setfos", "Salto de 0 a 1.2 V: corriente después de moverse los iones, hasta 0.1 s", 4.0, "%", 1.2, 2.3e-4, 0.1, into=CASES)
def voltage_step(V, start, end):
    t, theirs, ours, printed = step(V)
    use = printed & (t >= start) & (t <= end)
    return theirs[use], ours[use]


@case("Setfos", "Saltos a 1.5 y 1.2 V: instante en que los iones abren el paso a la corriente", 23.0, "%", into=CASES)
def opening_times():
    return [opening(V, step(V)[1]) for V in (1.5, 1.2)], [opening(V, step(V)[2]) for V in (1.5, 1.2)]


def two_pulses():
    """Corriente en corto [mA/cm2] mientras la luz se enciende y se apaga dos veces, y los instantes [us]."""
    s = solver(STEP_OHM)
    s.solve(0.0)
    now, t, J = -156.25, [-1000.0, -156.25], [1e3 * s.current()] * 2
    for until, light in ((-56.3, True), (0.0, False), (100.0, True), (112.7, False)):  # us
        shine(s) if light else s.set_dark()
        for end in now + np.geomspace(0.02, until - now, 60):
            s.evolve((end - now) * 1e-6, 0.0)
            now = end
            t.append(now)
            J.append(1e3 * s.current())
    return np.array(t), np.array(J)


@case("Setfos", "Dos pulsos de luz en corto: la trampa llena acelera el segundo", 0.9, "mA/cm²", into=CASES)
def pulses():
    d = table(DATA / "pulses.csv")
    at = np.array([-150, -140, -130, -120, -100, -80, -60, -50, -30, -10, 2, 5, 10, 20, 40, 80, 99.0])
    order = np.argsort(d["t"], kind="stable")
    return np.interp(at, d["t"][order], d["J"][order]), np.interp(at, *two_pulses())


if __name__ == "__main__":
    report(CASES)
