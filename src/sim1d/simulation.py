"""Barridos sobre el núcleo en C++: curva J-V, perfiles, eficiencia cuántica, capacitancia y tiempo."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from . import _core, optics
from .model import KB, Conditions, Device

# Flujo solar de entrada en mW/cm^2 para 1 sol (AM1.5G).
P_SUN = 100.0
EPS0 = 8.8541878128e-14  # [F/cm]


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
class Junction:
    """Recta ajustada a 1/C^2, y lo que dice de la unión."""

    slope: float      # [cm^4/(F^2 V)]
    intercept: float  # voltaje donde la recta se anula [V]
    doping: float     # [1/cm^3]
    built_in: float   # potencial interno [V]


@dataclass
class Capacitance:
    x: np.ndarray  # voltaje [V] o frecuencia [Hz]
    C: np.ndarray  # [nF/cm^2]
    G: np.ndarray  # conductancia [S/cm^2]

    def mott_schottky(self, eps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """1/C^2 [cm^4/F^2] y, para una unión en un material de permitividad `eps`, el ancho de la
        zona de carga [um] y el dopaje aparente [1/cm^3] en cada voltaje."""
        inverse = (1e-9 * self.C) ** -2.0
        with np.errstate(divide="ignore", invalid="ignore"):
            doping = -2.0 / (optics.Q * eps * EPS0 * np.gradient(inverse, self.x))
        return inverse, 1e4 * eps * EPS0 * np.sqrt(inverse), doping

    def junction(self, eps: float, T: float) -> Junction | None:
        """Dopaje y potencial interno por el método de Mott y Schottky, con los puntos de voltaje cero o
        negativo. None si ahí 1/C^2 no es una recta que baja: no hay una zona de carga que leer."""
        use = self.x <= 1e-9 if (self.x <= 1e-9).sum() >= 3 else np.ones(len(self.x), bool)
        if use.sum() < 3:
            return None
        x, y = self.x[use], (1e-9 * self.C[use]) ** -2.0
        slope, start = np.polyfit(x, y, 1)
        spread = np.sum((y - y.mean()) ** 2)
        if slope >= 0 or np.sum((y - slope * x - start) ** 2) > 2e-3 * spread:
            return None
        intercept = -start / slope
        return Junction(float(slope), float(intercept), float(-2.0 / (optics.Q * eps * EPS0 * slope)), float(intercept + KB * T))

    def step(self) -> np.ndarray:
        """-f dC/df [nF/cm^2]: tiene un máximo en la frecuencia a la que deja de responder cada defecto."""
        return -np.gradient(self.C, np.log(self.x))


@dataclass
class Scan:
    V: np.ndarray              # [V], de menor a mayor
    J_down: np.ndarray         # bajando desde el voltaje de espera [mA/cm^2]
    J_up: np.ndarray           # volviendo a subir
    down: Metrics | None
    up: Metrics | None


@dataclass
class Decay:
    t: np.ndarray              # tiempo desde que se apaga la luz [s]
    y: np.ndarray              # voltaje [V] o corriente [mA/cm^2]
    open: bool

    def lifetime(self, T: float) -> np.ndarray:
        """Tiempo de vida aparente [s] del decaimiento del voltaje: (kT/q) / |dV/dt|."""
        with np.errstate(divide="ignore"):
            return KB * T / np.abs(np.gradient(self.y, self.t))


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
    absorbed: np.ndarray | None = None  # fotones absorbidos en el dispositivo [%]
    reflected: np.ndarray | None = None  # [%]
    light_budget: dict[str, np.ndarray] | None = None  # [%] absorbido en cada capa, reflejado y transmitido
    cv: Capacitance | None = None
    cf: Capacitance | None = None
    scan: Scan | None = None
    decay: Decay | None = None
    J_generated: float = 0.0           # corriente equivalente a toda la luz absorbida [mA/cm^2]
    warnings: list[str] = field(default_factory=list)


def _peak(power: Callable[[float], float], v: np.ndarray, p: np.ndarray, tol: float) -> tuple[float, float] | None:
    """Máximo de `power`, por parábolas: cada una pasa por los tres puntos más altos y dice dónde probar el siguiente.
    `v` y `p` son tres puntos que lo encierran. None si por ahí la curva no tiene un solo máximo."""
    v, p = np.array(v), np.array(p)
    low, high = v[0], v[2]
    for _ in range(12):
        a, b, _ = np.polyfit(v - v[1], p, 2)
        x = float(v[1] - b / (2 * a)) if a < 0 else low
        if not low < x < high:
            return None
        if np.abs(v - x).min() < tol:
            return float(v[np.argmax(p)]), float(p.max())
        worst = np.argmin(p)
        v[worst], p[worst] = x, power(x)
    return None


def measure(solver: _core.Solver | _core.Solver2D, V: np.ndarray, J: np.ndarray, suns: float,
            tick: Callable[[], None] = lambda: None, few: bool = False) -> Metrics | None:
    """Voc, Jsc, FF y eficiencia de la celda iluminada. None si el barrido no cruza Voc.

    El barrido solo sirve para acotar: Voc y el punto de máxima potencia se buscan
    resolviendo el dispositivo, así que no dependen del paso de voltaje elegido.
    Antes de resolver cada voltaje llama a `tick`. Con `few` le bastan unos diez voltajes
    en lugar de treinta: en dos dimensiones cada uno tarda.
    """
    if len(J) < 2 or J[0] >= 0 or J[-1] <= 0:
        return None

    def current(v: float) -> float:
        tick()
        solver.solve(float(v))
        return 1e3 * solver.current()

    k = int(np.argmax(J > 0))
    top = 1.001 * np.abs(J[:k]).max()

    def height(j: float) -> float:
        return np.log1p(j / top) if few else j  # el logaritmo es casi una recta en el voltaje

    lo, hi, j_lo, j_hi = float(V[k - 1]), float(V[k]), height(float(J[k - 1])), height(float(J[k]))
    while hi - lo > 1e-6:  # secante protegida por bisección
        v = float(np.clip(lo - j_lo * (hi - lo) / (j_hi - j_lo), lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo)))
        j = height(current(v))
        if j > 0:
            hi, j_hi = v, j
        else:
            lo, j_lo = v, j
    voc = 0.5 * (lo + hi)
    zero = int(np.argmin(np.abs(V[: len(J)])))
    jsc = -float(J[zero]) if few and abs(V[zero]) < 1e-9 else -current(0.0)
    if voc <= 0 or jsc <= 0:
        return None

    def metrics(vmp: float, pmax: float) -> Metrics:
        return Metrics(jsc, voc, 100 * pmax / (jsc * voc), 100 * pmax / (P_SUN * suns), vmp, pmax / vmp)

    P = -V[: len(J)] * J
    m = int(np.argmax(P))
    if few and 0 < m < len(J) - 1:
        peak = _peak(lambda v: -v * current(v), V[m - 1 : m + 2], P[m - 1 : m + 2], 1e-5 * voc)
        if peak:
            return metrics(*peak)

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
    return metrics(c, pc) if pc > pd else metrics(d, pd)


def curve_metrics(V: np.ndarray, J: np.ndarray, suns: float) -> Metrics | None:
    """Los mismos parámetros, leídos de una curva ya medida (V creciente). None si no cruza Voc."""
    k = int(np.argmax(J > 0))
    if k == 0 or V[0] > 0:
        return None
    voc = V[k - 1] - J[k - 1] * (V[k] - V[k - 1]) / (J[k] - J[k - 1])
    jsc = -float(np.interp(0.0, V, J))
    P = -V * J
    m = int(np.clip(np.argmax(P[: k + 1]), 1, len(V) - 2))
    a, b, _ = np.polyfit(V[m - 1 : m + 2] - V[m], P[m - 1 : m + 2], 2)  # parábola por los tres puntos más altos
    vmp = V[m] - b / (2 * a) if a < 0 else V[m]
    pmax = P[m] - b * b / (4 * a) if a < 0 else P[m]
    if voc <= 0 or jsc <= 0 or pmax <= 0:
        return None
    return Metrics(*(float(x) for x in (jsc, voc, 100 * pmax / (jsc * voc), 100 * pmax / (P_SUN * suns), vmp, pmax / vmp)))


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


def _light_budget(device: Device, solver: _core.Solver, light: optics.Light, shade: float) -> dict[str, np.ndarray]:
    """Dónde queda la luz [%], en el orden en que están las capas; al final, lo transmitido, lo reflejado y lo que cae
    sobre el metal, que es una fracción `shade` del total."""
    layer = solver.half_boxes()[0]
    names = [o.name for o in device.left_optics] + [L.name for L in device.layers] + [o.name for o in device.right_optics]
    parts = list(light.parasitic.T[: len(device.left_optics)])
    parts += [light.absorbed[:, layer == k].sum(axis=1) for k in range(len(device.layers))]
    parts += list(light.parasitic.T[len(device.left_optics):])
    if not light.parasitic.shape[1]:  # sin interferencia, las capas ópticas no cuentan
        names = [L.name for L in device.layers]
    out: dict[str, np.ndarray] = {}
    for name, part in [*zip(names, parts), ("Transmitida", light.transmitted), ("Reflejada", light.reflected)]:
        while name in out:
            name += " "  # dos capas con el mismo nombre
        out[name] = 100 * (1 - shade) * part
    if shade > 0:
        out["Sombra del metal"] = np.full(len(light.reflected), 100 * shade)
    return out


def _admittance(solver: _core.Solver, frequency: float) -> tuple[float, float]:
    omega = 2 * np.pi * frequency
    y = solver.admittance(omega)
    return 1e9 * y.imag / omega, y.real


def _capacitance(solver: _core.Solver, x: np.ndarray, bias: Callable[[float], None], frequency: Callable[[float], float],
                 tick: Callable[[str], None], label: str) -> tuple[Capacitance, str | None]:
    out: list[tuple[float, float]] = []
    warn = None
    for value in x:
        tick(f"{label}: {value:.3g}")
        try:
            bias(float(value))
            out.append(_admittance(solver, frequency(float(value))))
        except RuntimeError as e:
            warn = f"{label}: {e}."
            break
    C, G = np.array(out).reshape(-1, 2).T
    return Capacitance(x[: len(out)], C, G), warn


def _scan(solver: _core.Solver, cond: Conditions, V: np.ndarray, tick: Callable[[str], None]) -> Scan:
    """Curva J-V con el voltaje cambiando a `scan_rate`: baja desde `scan_from` y vuelve a subir."""
    solver.set_ions_follow(True)
    solver.solve(float(V[-1]))  # la espera antes de medir
    J = [1e3 * solver.current()]
    path = np.concatenate([V[::-1][1:], V[1:]])
    before = V[-1]
    for v in path:
        tick(f"Barrido en el tiempo: V = {v:.3f} V")
        solver.evolve(abs(v - before) / cond.scan_rate, float(v))
        J.append(1e3 * solver.current())
        before = v
    down, up = np.array(J[: len(V)][::-1]), np.array(J[len(V) - 1 :])
    suns = cond.suns if cond.illuminated else 0.0
    return Scan(V, down, up, curve_metrics(V, down, suns) if suns else None, curve_metrics(V, up, suns) if suns else None)


def _decay(solver: _core.Solver, cond: Conditions, voc: float | None, t: np.ndarray, tick: Callable[[str], None]) -> Decay:
    """Voltaje a circuito abierto, o corriente en cortocircuito, después de apagar la luz."""
    solver.set_ions_follow(True)
    solver.solve(voc if cond.decay_open else 0.0)
    solver.set_dark()
    solver.set_ions_follow(False)
    y, before = [], 0.0
    for now in t:
        tick(f"Decaimiento: t = {now:.2e} s")
        if cond.decay_open:
            solver.evolve_open_circuit(now - before)
        else:
            solver.evolve(now - before, 0.0)
        y.append(solver.voltage() if cond.decay_open else 1e3 * solver.current())
        before = now
    return Decay(t, np.array(y), cond.decay_open)


def make_solver(device: Device, cond: Conditions) -> _core.Solver | _core.Solver2D:
    """El núcleo listo para el dispositivo: en una dimensión o, si describe la dirección lateral, en dos."""
    core = device.to_core(cond.T, cond.fermi_dirac)
    if device.lateral is None:
        return _core.Solver(core)
    return _core.Solver2D(core, device.lateral.to_core(device, cond.T, cond.light_side))


def problems(device: Device, cond: Conditions) -> list[str]:
    """Lo que impide simular, en lenguaje claro. Vacía si todo está bien."""
    out = device.validate() + cond.validate()
    if out or device.lateral is None:
        return out
    # Lo que en dos dimensiones todavía no se puede calcular, o no tiene sentido.
    names = {"compute_cv": "la curva C-V", "compute_cf": "la curva C-f", "compute_scan": "el barrido en el tiempo", "compute_decay": "el decaimiento"}
    out = [f"En dos dimensiones todavía no se calcula {name}: apáguelo en las condiciones." for key, name in names.items() if getattr(cond, key)]
    if cond.illuminated and cond.suns > 0 and device.lateral.shade(cond.light_side) > 1 - 1e-9:
        out.append("El metal tapa toda la cara iluminada: deje un tramo libre o márquelo como transparente.")
    return out


def _steps(start: float, stop: float, step: float) -> np.ndarray:
    return start + step * np.arange(int(round((stop - start) / step)) + 1)


def run(device: Device, cond: Conditions, progress: Callable[[float, str], bool] | None = None) -> Result:
    """Simula el dispositivo. `progress(fracción, mensaje)` devuelve False para cancelar."""
    wrong = problems(device, cond)
    if wrong:
        raise ValueError("\n".join(wrong))

    flat = device.lateral is None
    V = _steps(cond.v_start, cond.v_stop, cond.v_step)
    light_on = cond.illuminated and cond.suns > 0
    dark = cond.compute_dark or not light_on
    V_cv = _steps(cond.cv_start, cond.cv_stop, cond.cv_step) if cond.compute_cv else np.array([])
    f = np.geomspace(cond.cf_start, cond.cf_stop, 1 + int(round(10 * np.log10(cond.cf_stop / cond.cf_start)))) if cond.compute_cf else np.array([])
    V_scan = _steps(cond.v_start, cond.scan_from, cond.v_step) if cond.compute_scan else np.array([])
    t = cond.decay_time * np.geomspace(1e-6, 1.0, 61) if cond.compute_decay and light_on else np.array([])
    total = 2 + len(V) * (light_on + dark) + len(V_cv) + len(f) + 2 * len(V_scan) + len(t)
    done = 0

    def tell(msg: str) -> None:
        if progress is not None and progress(min(done / total, 1.0), msg) is False:
            raise Cancelled

    def tick(msg: str) -> None:
        nonlocal done
        done += 1
        tell(msg)

    tick("Equilibrio")
    external = cond.Rs, 1 / cond.Rsh if cond.Rsh > 0 else 0.0
    solver = make_solver(device, cond)
    solver.set_external(*external)
    if flat:
        solver.set_ions_follow(cond.ions_follow)
    solver.solve_equilibrium()
    res = Result(device, cond, V, None, None, None, {}, solver.profile(), solver.built_in_voltage)

    if dark:
        res.J_dark, warn = _sweep(solver, V, tick, "Oscuridad", False, None if light_on else res.profiles)
        if warn:
            res.warnings.append(warn)

    generation = None
    if light_on or cond.compute_qe:
        solver.solve_equilibrium()
        if light_on:
            generation = optics.solar_generation(device, cond, solver)
            solver.set_generation(generation)
            res.J_generated = 1e3 * solver.photogenerated_current()
        try:
            # Se mide con el dispositivo en cortocircuito, sin las resistencias externas.
            solver.set_external(0.0, 0.0)
            solver.solve(0.0)
        except RuntimeError as e:
            res.warnings.append(f"Con luz: {e}. {HINT}")
            return res
        if cond.compute_qe:
            tick("Eficiencia cuántica")
            wl = np.arange(cond.wl_start, cond.wl_stop + 0.5 * cond.wl_step, cond.wl_step)
            light = optics.spread_light(device, cond, solver, wl)
            shade = 0.0 if flat else device.lateral.shade(cond.light_side)
            res.wavelength = wl
            res.eqe = 100 * solver.quantum_efficiency(light.absorbed.ravel())
            res.absorbed = 100 * (1 - shade) * light.absorbed.sum(axis=1)
            res.reflected = 100 * (1 - shade) * light.reflected
            res.light_budget = _light_budget(device, solver, light, shade)
        solver.set_external(*external)
    if light_on:
        res.J_light, warn = _sweep(solver, V, tick, "Con luz", True, res.profiles)
        if warn:
            res.warnings.append(warn)
        try:
            res.metrics = measure(solver, V, res.J_light, cond.suns, lambda: tell("Voltaje de circuito abierto y máxima potencia"), few=not flat)
        except RuntimeError as e:
            res.warnings.append(f"No se pudieron calcular los parámetros de la celda: {e}")
        if res.metrics is None and not res.warnings:
            res.warnings.append("La curva con luz no cruza corriente cero: amplíe el barrido de voltaje para obtener Voc, FF y eficiencia.")

    def restart(light: bool) -> None:
        solver.set_ions_follow(cond.ions_follow)
        solver.solve_equilibrium()
        if light and generation is not None:
            solver.set_generation(generation)

    def biased(v: float) -> tuple[_core.Solver | None, str | None]:
        """Otro resolvedor, ya en el voltaje v. Su malla se afina medio voltio más en inversa: así el borde de la
        zona de carga, que decide la capacitancia, queda donde los pasos son finos."""
        s = _core.Solver(device.to_core(cond.T, cond.fermi_dirac))
        s.set_ions_follow(cond.ions_follow)
        try:
            s.refine(v - 0.5)
            s.set_external(*external)
            if cond.capacitance_light and light_on:
                s.set_generation(optics.solar_generation(device, cond, s))
            s.solve(v)
        except RuntimeError as e:
            return None, f"Capacitancia: {e}."
        return s, None

    if cond.compute_cv:
        s, warn = biased(cond.cv_start)
        if s is not None:
            res.cv, warn = _capacitance(s, V_cv, s.solve, lambda _: cond.cv_frequency, tick, "C-V, V")
        if warn:
            res.warnings.append(warn)
    if cond.compute_cf:
        s, warn = biased(cond.cf_voltage)
        if s is not None:
            res.cf, warn = _capacitance(s, f, lambda _: None, lambda x: x, tick, "C-f, f (Hz)")
        if warn:
            res.warnings.append(warn)
    try:
        if cond.compute_scan:
            restart(light_on)
            res.scan = _scan(solver, cond, V_scan, tick)
        if len(t):
            if cond.decay_open and res.metrics is None:
                res.warnings.append("El decaimiento del voltaje necesita una curva J-V que llegue hasta Voc.")
            else:
                restart(True)
                res.decay = _decay(solver, cond, res.metrics.Voc if res.metrics else None, t, tick)
    except RuntimeError as e:
        res.warnings.append(f"Cálculo en el tiempo: {e}.")
    return res
