"""Resuelve en SIM1D una celda definida para SCAPS-1D y mide lo mismo que imprime SCAPS."""

from __future__ import annotations

import copy

import numpy as np

from scaps_files import KT300, read_spectrum
from sim1d import Device, _core, optics

KB = 8.617333262e-5  # [eV/K]


def with_scaps_kt(device: Device, T: float = 300.0) -> tuple[Device, float]:
    """SCAPS toma kT = 0.0259 eV a 300 K; el valor correcto es 0.025852 eV.

    Devuelve un dispositivo y una temperatura que reproducen ese kT sin cambiar nada más (las densidades de
    estados y la velocidad térmica dependen de T, y aquí se compensan). Sirve para separar esa diferencia de
    constantes de los errores numéricos.
    """
    d, T2 = copy.deepcopy(device), T * KT300 / (300.0 * KB)
    r = T / T2
    for L in d.layers:
        L.Nc *= r**1.5
        L.Nv *= r**1.5
        L.vth_n *= r**0.5
        L.vth_p *= r**0.5
    return d, T2


def conditions(device: Device, spectrum=None, T: float = 300.0):
    """(dispositivo, temperatura, longitudes de onda, flujo de fotones) para simular a 1 sol.

    Sin `spectrum` usa las constantes físicas y el espectro ASTM G173 de SIM1D. Con `spectrum`, un archivo .spe de
    SCAPS, usa ese espectro y el kT de SCAPS.
    """
    if spectrum is None:
        wl = np.arange(280.0, 2001.0, 2.0)
        return device, T, wl, optics.photon_flux(wl)
    return (*with_scaps_kt(device, T), *read_spectrum(spectrum))


def illumination(flux, alpha, transmission=1.0, light_side="left") -> _core.Illumination:
    g = _core.Illumination()
    g.flux, g.alpha = flux, alpha
    g.reflectance = np.full(len(flux), 1.0 - transmission)
    g.from_left = light_side == "left"
    return g


def solver(device: Device, T: float, light: _core.Illumination | None = None) -> _core.Solver:
    s = _core.Solver(device.to_core(T))
    s.solve_equilibrium()
    if light is not None:
        s.set_illumination(light)
    return s


def performance(s: _core.Solver, Rs: float = 0.0, Gsh: float = 0.0) -> tuple[float, float, float, float]:
    """Voc [V], Jsc [mA/cm^2], FF [%] y eficiencia [%] a 1 sol, con resistencias externas.

    Como en SCAPS, la conductancia paralela [S/cm^2] ve el voltaje interno y la resistencia serie [ohm cm^2]
    lleva toda la corriente: J = J_celda + Gsh V_int, V = V_int + Rs J.
    """
    seen: dict[float, float] = {}

    def J(v):
        v = float(v)
        if v not in seen:
            s.solve(v)
            seen[v] = s.current() + Gsh * v
        return seen[v]

    def root(f, a, b):  # secante protegida por bisección
        fa, fb = f(a), f(b)
        while b - a > 1e-7:
            m = min(max(a - fa * (b - a) / (fb - fa), a + 0.02 * (b - a)), b - 0.02 * (b - a))
            fm = f(m)
            a, fa, b, fb = (a, fa, m, fm) if fm > 0 else (m, fm, b, fb)
        return 0.5 * (a + b)

    v = 0.0
    while J(v) < 0:
        v += 0.05
    if v == 0.0:
        raise RuntimeError("la celda no entrega corriente")
    voc = root(J, v - 0.05, v)
    v0 = root(lambda x: x + Rs * J(x), 0.0, voc) if Rs else 0.0
    jsc = -J(v0)

    def power(x):
        return -(x + Rs * J(x)) * J(x)

    g, a, b = (5**0.5 - 1) / 2, v0, voc
    c, d = b - g * (b - a), a + g * (b - a)
    while b - a > 1e-5:  # sección áurea
        if power(c) > power(d):
            b, d = d, c
            c = b - g * (b - a)
        else:
            a, c = c, d
            d = a + g * (b - a)
    p = power(0.5 * (a + b))
    return voc, 1e3 * jsc, 100 * p / (jsc * voc), 1e3 * p
