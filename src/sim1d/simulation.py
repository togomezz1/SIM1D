"""Barridos sobre el núcleo en C++: curva J-V, perfiles internos y eficiencia cuántica."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from . import _core, optics
from .model import Conditions, Device

# Flujo solar de entrada en mW/cm^2 para 1 sol (AM1.5G).
P_SUN = 100.0


HINT = ("Suele pasar cuando una capa queda aislada por barreras de energía muy altas, de más de 1.5 eV: "
        "revise la afinidad electrónica y el gap de las capas vecinas.")


class Cancelled(Exception):
    """El usuario detuvo la simulación."""


@dataclass
class Metrics:
    Jsc: float  # [mA/cm^2], positiva
    Voc: float  # [V]
    FF: float   # [%]
    eta: float  # [%]
    Vmp: float
    Jmp: float


@dataclass
class Result:
    device: Device
    conditions: Conditions
    V: np.ndarray                      # [V]
    J_light: np.ndarray | None         # [mA/cm^2]; la fotocorriente es negativa
    J_dark: np.ndarray | None
    metrics: Metrics | None
    profiles: dict[float, dict]        # perfiles del último barrido (con luz, si la hay) por voltaje
    equilibrium: dict
    built_in: float
    wavelength: np.ndarray | None = None
    eqe: np.ndarray | None = None
    absorbed: np.ndarray | None = None  # fracción de fotones absorbida en el dispositivo
    J_generated: float = 0.0           # corriente equivalente a toda la luz absorbida [mA/cm^2]
    warnings: list[str] = field(default_factory=list)


def make_illumination(device: Device, cond: Conditions, wl: np.ndarray, flux: np.ndarray) -> _core.Illumination:
    light = _core.Illumination()
    light.flux = flux
    light.alpha = [optics.alpha_for(L.absorption, wl, L.Eg) for L in device.layers]
    light.reflectance = np.full(len(wl), cond.reflectance)
    light.from_left = cond.light_side == "left"
    return light


def solar_illumination(device: Device, cond: Conditions) -> _core.Illumination:
    wl = np.arange(280.0, 2001.0, 2.0)
    return make_illumination(device, cond, wl, optics.photon_flux(wl, cond.suns))


def measure(solver: _core.Solver, V: np.ndarray, J: np.ndarray, suns: float) -> Metrics | None:
    """Voc, Jsc, FF y eficiencia de la celda iluminada. None si el barrido no cruza Voc.

    El barrido solo sirve para acotar: Voc y el punto de máxima potencia se buscan
    resolviendo el dispositivo, así que no dependen del paso de voltaje elegido.
    """
    if len(J) < 2 or J[0] >= 0 or J[-1] <= 0:
        return None

    def current(v: float) -> float:
        solver.solve(float(v))
        return 1e3 * solver.current()

    k = int(np.argmax(J > 0))
    lo, hi, j_lo, j_hi = float(V[k - 1]), float(V[k]), float(J[k - 1]), float(J[k])
    while hi - lo > 1e-6:  # secante protegida por bisección
        v = float(np.clip(lo - j_lo * (hi - lo) / (j_hi - j_lo), lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo)))
        j = current(v)
        if j > 0:
            hi, j_hi = v, j
        else:
            lo, j_lo = v, j
    voc = 0.5 * (lo + hi)
    jsc = -current(0.0)
    if voc <= 0 or jsc <= 0:
        return None

    # Sección áurea sobre P(V) = -V J, que tiene un solo máximo entre 0 y Voc.
    g = (5**0.5 - 1) / 2
    a, b = 0.0, voc
    c, d = b - g * (b - a), a + g * (b - a)
    pc, pd = -c * current(c), -d * current(d)
    while b - a > 1e-4 * voc:
        if pc > pd:
            b, d, pd = d, c, pc
            c = b - g * (b - a)
            pc = -c * current(c)
        else:
            a, c, pc = c, d, pd
            d = a + g * (b - a)
            pd = -d * current(d)
    vmp, pmax = (c, pc) if pc > pd else (d, pd)
    return Metrics(jsc, voc, 100 * pmax / (jsc * voc), 100 * pmax / (P_SUN * suns), vmp, pmax / vmp)


def _sweep(solver: _core.Solver, V: np.ndarray, tick: Callable[[str], None], label: str,
           stop_after_voc: bool, profiles: dict | None) -> tuple[np.ndarray, str | None]:
    J = []
    for v in V:
        tick(f"{label}: V = {v:.3f} V")
        try:
            solver.solve(float(v))
        except RuntimeError as e:
            reach = f" La curva llega hasta {V[len(J) - 1]:.3f} V." if J else ""
            return np.array(J), f"{label}: {e}.{reach} {HINT}"
        J.append(1e3 * solver.current())
        if profiles is not None:
            profiles[round(float(v), 6)] = solver.profile()
        # Pasado Voc la corriente crece exponencialmente y ya no aporta información.
        if stop_after_voc and J[-1] > 2 * abs(J[0]) and len(J) > 2:
            break
    return np.array(J), None


def run(device: Device, cond: Conditions, progress: Callable[[float, str], bool] | None = None) -> Result:
    """Simula el dispositivo. `progress(fracción, mensaje)` devuelve False para cancelar."""
    problems = device.validate() + cond.validate()
    if problems:
        raise ValueError("\n".join(problems))

    V = cond.v_start + cond.v_step * np.arange(int(round((cond.v_stop - cond.v_start) / cond.v_step)) + 1)
    light_on = cond.illuminated and cond.suns > 0
    total = len(V) * ((1 if light_on else 0) + (1 if cond.compute_dark or not light_on else 0)) + 2
    done = 0

    def tick(msg: str) -> None:
        nonlocal done
        done += 1
        if progress is not None and progress(min(done / total, 1.0), msg) is False:
            raise Cancelled

    tick("Equilibrio")
    solver = _core.Solver(device.to_core(cond.T))
    solver.solve_equilibrium()
    res = Result(device, cond, V, None, None, None, {}, solver.profile(), solver.built_in_voltage)

    if cond.compute_dark or not light_on:
        res.J_dark, warn = _sweep(solver, V, tick, "Oscuridad", False, None if light_on else res.profiles)
        if warn:
            res.warnings.append(warn)

    if light_on or cond.compute_qe:
        solver.solve_equilibrium()
        if light_on:
            solver.set_illumination(solar_illumination(device, cond))
            res.J_generated = 1e3 * solver.photogenerated_current()
            try:
                solver.solve(0.0)
            except RuntimeError as e:
                res.warnings.append(f"Con luz: {e}. {HINT}")
                return res
        if cond.compute_qe:
            tick("Eficiencia cuántica")
            wl = np.arange(cond.wl_start, cond.wl_stop + 0.5 * cond.wl_step, cond.wl_step)
            probe = make_illumination(device, cond, wl, np.ones_like(wl))
            res.wavelength = wl
            res.eqe = 100 * solver.quantum_efficiency(probe)
            depth = sum(np.array(a) * L.thickness_um * 1e-4 for a, L in zip(probe.alpha, device.layers))
            res.absorbed = 100 * (1 - cond.reflectance) * -np.expm1(-depth)
    if light_on:
        res.J_light, warn = _sweep(solver, V, tick, "Con luz", True, res.profiles)
        if warn:
            res.warnings.append(warn)
        try:
            res.metrics = measure(solver, V, res.J_light, cond.suns)
        except RuntimeError as e:
            res.warnings.append(f"No se pudieron calcular los parámetros de la celda: {e}")
        if res.metrics is None and not res.warnings:
            res.warnings.append("La curva con luz no cruza corriente cero: amplíe el barrido de voltaje para obtener Voc, FF y eficiencia.")
    return res
