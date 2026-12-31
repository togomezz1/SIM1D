"""Leyes exactas para las funciones avanzadas: gap, interferencia, capacitancia, transitorios e iones móviles.

    python validation/advanced_laws.py

Como en exact_laws.py, cada caso devuelve (valor teórico, valor de SIM1D) y la teoría se evalúa aquí con numpy.
tests/test_advanced.py exige que cada uno quede dentro de su tolerancia.
"""

from __future__ import annotations

import numpy as np

from exact_laws import EPS0, KB, NI2, Q, SI, VT, integral, solver
from light import Light
from sim1d import Conditions, Contact, Defect, Device, Layer, _core, optics
from sim1d.model import OpticalLayer

CASES = []  # (nombre, función, tolerancia relativa)


def case(name, tol, *args):
    def add(f):
        CASES.append((name, lambda: f(*args), tol))
        return f
    return add


def root(f, a, b, tol=1e-14):
    """Raíz de f entre a y b por bisección."""
    fa = f(a)
    for _ in range(200):
        c = 0.5 * (a + b)
        fc = f(c)
        if fc == 0 or b - a < tol * max(1.0, abs(c)):
            break
        a, b, fa = (c, b, fc) if fc * fa > 0 else (a, c, fa)
    return c


# ------------------------------------------------------------------ gap según la temperatura y el dopaje

SI_GAP = dict(varshni_a=4.73e-4, varshni_b=636.0)       # silicio: Eg(T) = 1.17 - 4.73e-4 T^2 / (T + 636)
SI_NARROWING = dict(bgn_energy=6.92e-3, bgn_density=1.3e17)


def intrinsic_growth():
    """Cuánto crece ni del silicio de 250 a 340 K, frente a la medida de Misiakos y Tsamakis (1993):
    ni = 5.29e19 (T/300)^2.54 exp(-6726/T)."""
    def ni(T):
        p = solver(Device("Si", [Layer("i", 10.0, **{**SI, "Eg": 1.1245}, **SI_GAP)]), T).profile()
        k = len(p["x"]) // 2
        return np.sqrt(p["n"][k] * p["p"][k])
    measured = lambda T: 5.29e19 * (T / 300) ** 2.54 * np.exp(-6726 / T)
    return measured(340) / measured(250), ni(340.0) / ni(250.0)


case("Crecimiento de ni del silicio de 250 a 340 K, según medidas", 0.05)(intrinsic_growth)


def narrowed_minority(T, N):
    """Minoritarios de un semiconductor dopado: n p = Nc Nv exp(-Eg/kT) con el gap ya corregido."""
    p = solver(Device("Si p", [Layer("p", 10.0, Na=N, **SI, **SI_GAP, **SI_NARROWING)]), T).profile()
    k, x = len(p["x"]) // 2, np.log(N / 1.3e17)
    Eg = SI["Eg"] + 4.73e-4 * (300**2 / 936 - T**2 / (T + 636)) - 6.92e-3 * (x + np.sqrt(x * x + 0.5))
    return SI["Nc"] * SI["Nv"] * (T / 300) ** 3 * np.exp(-Eg / (KB * T)) / N, p["n"][k]


for T, N in ((250.0, 1e16), (400.0, 1e19)):
    case(f"Minoritarios con el gap corregido, T = {T:g} K y Na = {N:.0e} cm-3", 1e-6, T, N)(narrowed_minority)


# ------------------------------------------------------------------ interferencia de la luz

def glass(n):
    """Reflectancia de una sola cara de vidrio, y de una placa gruesa con los rebotes entre sus dos caras."""
    face = ((n - 1) / (n + 1)) ** 2
    return face, 2 * face / (1 + face)


def optical(layers, wl, outside=(), side="left", **cond):
    """Reparto de la luz en un dispositivo de silicio transparente u opaco, sin resolver sus portadores."""
    d = Device("óptica", layers, left_optics=list(outside))
    s = _core.Solver(d.to_core(300.0))
    return optics.spread_light(d, Conditions(interference=True, light_side=side, **cond), s, np.asarray(wl, dtype=float))


CLEAR = dict(absorption={"model": "none"}, **SI)


def thick_plate():
    """Una placa gruesa y transparente refleja 2 r / (1 + r), con r la reflectancia de una cara."""
    return glass(1.5)[1], optical([Layer("placa", 500.0, refractive_index=1.5, **CLEAR)], [600.0]).reflected[0]


def thin_film(d_nm):
    """Lámina delgada en el aire (Airy): R = F sin^2(d) / (1 + F sin^2(d)), con F = 4 r / (1 - r)^2."""
    n, wl = 2.4, 600.0
    r = glass(n)[0]
    F, phase = 4 * r / (1 - r) ** 2, 2 * np.pi * n * d_nm / wl
    return F * np.sin(phase) ** 2 / (1 + F * np.sin(phase) ** 2), optical([Layer("lámina", 1e-3 * d_nm, refractive_index=n, **CLEAR)], [wl]).reflected[0]


def antireflection():
    """Un cuarto de onda sobre un material opaco: R = ((ns - n^2) / (ns + n^2))^2."""
    n, ns, wl = 2.0, 3.5, 700.0
    absorber = Layer("opaco", 300.0, refractive_index=ns, absorption={"model": "table", "wavelength_nm": [100, 5000], "alpha": [300, 300]}, **SI)
    coat = OpticalLayer("antirreflejo", 1e-3 * wl / (4 * n), "", n, 0.0)
    return ((ns - n * n) / (ns + n * n)) ** 2, optical([absorber], [wl], [coat]).reflected[0]


def no_contrast():
    """Con el mismo índice del aire no hay reflexiones, y queda la ley de Beer-Lambert."""
    a = {"model": "table", "wavelength_nm": [100, 5000], "alpha": [1e3, 1e3]}
    return 1 - np.exp(-0.9), optical([Layer("película", 9.0, refractive_index=1.0, absorption=a, **SI)], [550.0]).absorbed.sum()


case("Placa gruesa de vidrio: rebotes entre sus dos caras", 1e-12)(thick_plate)
for d in (60.0, 175.0):
    case(f"Interferencia en una lámina de {d:g} nm (Airy)", 1e-12, d)(thin_film)
case("Antirreflejo de un cuarto de onda", 2e-3)(antireflection)
case("Interferencia sin cambio de índice: Beer-Lambert", 1e-4)(no_contrast)


# ------------------------------------------------------------------ capacitancia

def schottky(Nd=1e16, defects=(), d=3.0, T=300.0, barrier=0.8):
    """Contacto rectificador sobre silicio tipo n: una zona de carga de un solo lado."""
    dev = Device("Schottky", [Layer("n", d, Nd=Nd, defects=list(defects), tau_n=0, tau_p=0, **SI)], [],
                 Contact(False, SI["chi"] + barrier, 1e7, 1e7), Contact())
    return solver(dev, T)


def capacitance(s, V, f):
    s.solve(V)
    return s.admittance(2 * np.pi * f).imag / (2 * np.pi * f)


def mott_schottky(what):
    """1/C^2 = 2 (Vbi - V - kT/q) / (q eps N): la pendiente da el dopaje y el corte, el potencial interno."""
    s = schottky()
    s.refine(-4.0)
    V = np.array([-4.0, -3.0, -2.0])
    y = np.array([capacitance(s, v, 1e5) ** -2 for v in V])
    slope, cut = np.polyfit(V, y, 1)
    if what == "dopaje":
        return 1e16, -2 / (Q * SI["eps"] * EPS0 * slope)
    return 0.8 - VT * np.log(SI["Nc"] / 1e16), -cut / slope + VT


case("Mott-Schottky: dopaje por la pendiente de 1/C^2", 2e-3, "dopaje")(mott_schottky)
case("Mott-Schottky: potencial interno por el corte con el eje", 5e-3, "corte")(mott_schottky)


TRAP = dict(type="acceptor", Nt=2e15, Et=1.12 - 0.35, sigma_n=1e-15, sigma_p=1e-19)


def trap_steps():
    """Donde el nivel de Fermi cruza el defecto, a una distancia fija L del borde de la zona de carga W."""
    N, Nt, eps = 1e16, TRAP["Nt"], SI["eps"] * EPS0
    # Lejos de la unión el defecto está lleno y resta dopaje; más allá del cruce está vacío.
    EF = VT * np.log(SI["Nc"] / (N - Nt))
    lam = np.sqrt(2 * eps * (0.35 - EF) / (Q * (N - Nt)))
    return N, Nt, eps, lam


def deep_level(what):
    """Un defecto profundo suma capacitancia a frecuencias bajas y a las altas deja de seguir la señal.

    Con W el ancho de la zona de carga y x = W - L el punto donde el nivel de Fermi cruza el defecto (vacío antes, lleno
    después), dQ = q (Nd - Nt + Nt) dW y dV = q/eps ((Nd - Nt) W + Nt x) dW. A frecuencias altas C = eps/W.
    """
    N, Nt, eps, lam = trap_steps()
    s = schottky(N, [Defect(**TRAP)])
    V = -4.0
    s.refine(V)
    high, low = capacitance(s, V, 1e9), capacitance(s, V, 1.0)
    if what == "baja frecuencia":
        W = eps / high
        return eps * N / ((N - Nt) * W + Nt * (W - lam)), low
    # -dC/d ln f tiene su máximo donde w = 2 e_n, la rapidez a la que responde un defecto lleno a medias.
    e_n = TRAP["sigma_n"] * 1e7 * SI["Nc"] * np.exp(-0.35 / VT)
    f = np.geomspace(0.05, 20, 61) * 2 * e_n / (2 * np.pi)
    C = np.array([s.admittance(2 * np.pi * x).imag / (2 * np.pi * x) for x in f])
    slope = -np.gradient(C, np.log(f))
    m = int(np.argmax(slope))
    a, b, _ = np.polyfit(np.log(f[m - 2 : m + 3] / f[m]), slope[m - 2 : m + 3], 2)
    return 2 * e_n / (2 * np.pi), f[m] * np.exp(-b / (2 * a))


case("Defecto profundo: capacitancia a baja frecuencia", 1e-2, "baja frecuencia")(deep_level)
case("Defecto profundo: frecuencia a la que deja de responder", 0.1, "frecuencia")(deep_level)


def step_response(f):
    """La respuesta a un escalón de voltaje da la admitancia a todas las frecuencias:

        Y(w) = [J(inf) + i w int (J(t) - J(inf)) e^(-i w t) dt] / dV

    Un cálculo avanza en el tiempo y el otro resuelve un sistema de números complejos: no comparten el método.
    """
    s, V, dV, ramp = schottky(1e16, [Defect(**TRAP)]), -1.0, 1e-3, 1e-15
    s.refine(V)
    s.solve(V)
    w = 2 * np.pi * f
    direct, J0 = s.admittance(w).imag / w, s.current()
    s.set_time_tolerance(0.03)
    s.evolve(ramp, V + dV)
    charge = (s.current() - J0) * ramp  # la que entra mientras sube el voltaje
    t, J = np.concatenate([[0.0], np.geomspace(1e-14, 0.1, 900)]), []
    for step in np.diff(t):
        s.evolve(step, V + dV)
        J.append(s.current() - J0)
    J = np.array([J[0]] + J)
    # Entre dos instantes J es casi recta: con ella la integral de J e^(-i w t) es exacta.
    z, h = 1j * w * np.diff(t), np.diff(t)
    z = np.where(abs(z) < 1e-2, 1, z)
    flat = np.where(z == 1, 1 - 0.5j * w * h - (w * h) ** 2 / 6, (1 - np.exp(-z)) / z)
    ramped = np.where(z == 1, 0.5 - 1j * w * h / 3 - (w * h) ** 2 / 8, (1 - (1 + z) * np.exp(-z)) / z**2)
    y = J - J[-1]
    charge = charge + np.sum(np.exp(-1j * w * t[:-1]) * h * (y[:-1] * flat + np.diff(y) * ramped))
    return direct, (J[-1] / dV + 1j * w * charge / dV).imag / w


for f in (1e3, 1e6, 1e10):
    case(f"Capacitancia a {f:.0e} Hz frente a la respuesta a un escalón", 1e-3, f)(step_response)


def _decay_mode(d, D, tau, S):
    beta = root(lambda b: b * np.tan(0.5 * b * d) - S / D, 1e-9 / d, (np.pi - 1e-9) / d)
    return 1 / (1 / tau + D * beta**2)


# ------------------------------------------------------------------ transitorios

def carrier_decay(S):
    """Una lámina iluminada que se apaga: el exceso de portadores decae con 1/tau_ef = 1/tau + D beta^2, donde beta es
    el primer modo de difusión, beta tan(beta d/2) = S/D."""
    d, tau, D = 20e-4, 1e-6, SI["mu_n"] * VT
    layer = Layer("p", 20.0, Na=1e16, tau_n=tau, tau_p=tau, **SI)
    s = solver(Device("lámina", [layer], [], Contact(True, 0, S, 1e7), Contact(True, 0, S, 1e7)))
    _, a, b = s.half_boxes()
    s.set_generation(1e18 * (b - a))
    s.solve(0.0)
    s.set_dark()
    s.set_time_tolerance(0.01)
    excess = []
    slowest = _decay_mode(d, D, tau, S)
    for wait in (3 * slowest, slowest):  # al principio decaen también los modos más rápidos
        s.evolve(wait, 0.0)
        p = s.profile()
        excess.append(integral(p["n"], p["x"]))
    n0 = integral(np.full(len(p["x"]), NI2 / 1e16), p["x"])
    return slowest, slowest / np.log((excess[0] - n0) / (excess[1] - n0))


for S in (1.0, 1e4):
    case(f"Decaimiento de portadores al apagar la luz, S = {S:g} cm/s", 1e-2, S)(carrier_decay)


def open_circuit_decay():
    """Al apagar la luz, el voltaje a circuito abierto baja en línea recta: dV/dt = -(kT/q)/tau."""
    tau = 1e-6
    base = Layer("p", 50.0, Na=1e17, tau_n=tau, tau_p=tau, **SI)
    s = solver(Device("OCVD", [Layer("n+", 0.2, Nd=1e18, tau_n=tau, tau_p=tau, **SI), base], [], Contact(True, 0, 1e7, 0.0), Contact(True, 0, 0.0, 1e7)))
    _, a, b = s.half_boxes()
    s.set_generation(5e21 * (b - a))
    s.solve(0.7)
    s.evolve_open_circuit(1.0)
    s.set_dark()
    s.set_time_tolerance(0.01)
    s.evolve_open_circuit(2 * tau)
    V1 = s.voltage()
    s.evolve_open_circuit(1e-6)
    return VT / tau, (V1 - s.voltage()) / 1e-6


case("Decaimiento del voltaje a circuito abierto", 2e-2)(open_circuit_decay)


# ------------------------------------------------------------------ iones móviles

IONIC = dict(Eg=3.0, chi=3.0, eps=25.0, Nc=1e18, Nv=1e18, mu_n=1e-3, mu_p=1e-3)


def ionic_film(N0, d_um, D_ion):
    """Aislante con iones positivos móviles entre dos metales iguales, casi sin electrones ni huecos."""
    dev = Device("iones", [Layer("aislante", d_um, ions=N0, D_ion=D_ion, **IONIC)], [], Contact(False, 4.5, 1e7, 1e7), Contact(False, 4.5, 1e7, 1e7))
    s = solver(dev)
    return s


def ionic_double_layer(V):
    """Iones móviles sobre un fondo fijo: se acumulan en un electrodo y dejan el otro. En cada lado
    eps E^2 / 2 = q N0 Vt (e^-psi + psi - 1), con el mismo campo en los dos y psi_1 + psi_2 = V."""
    N0, eps = 1e18, 25.0 * EPS0
    g = lambda psi: np.exp(-psi) + psi - 1
    drop = root(lambda x: g(-x) - g(V / VT - x), 0.0, V / VT)
    E = np.sqrt(2 * Q * N0 * VT * g(-drop) / eps)
    s = ionic_film(N0, 0.5, 1e-12)
    s.set_ions_follow(True)
    s.solve(V)
    p = s.profile()
    return E, abs(p["field"][0])


for V in (0.01, 0.2):
    case(f"Doble capa iónica en equilibrio, V = {V} V", 1e-2, V)(ionic_double_layer)


def ionic_relaxation():
    """Los iones cargan las dos capas de Debye a través de la resistencia del centro: tau = Ld d / (2 D)."""
    N0, d, D = 1e18, 1e-4, 1e-10
    Ld = np.sqrt(25.0 * EPS0 * VT / (Q * N0))
    s = ionic_film(N0, 1.0, D)
    tau = Ld * d / (2 * D) * (1 - 2 * Ld / d)
    V = 1e-3
    field = []
    s.evolve(1e-6 * tau, V)
    for _ in range(3):
        s.evolve(tau, V)
        p = s.profile()
        field.append(np.interp(0.5 * d, p["x"], p["field"]))
    return tau, -tau / np.log(abs((field[2] - field[1]) / (field[1] - field[0])))


case("Relajación de los iones hacia los electrodos", 3e-2)(ionic_relaxation)


def ion_conservation():
    """Un barrido de voltaje mueve los iones de lado a lado sin crear ni perder ninguno."""
    s = ionic_film(1e18, 0.5, 1e-10)
    def total():
        p = s.profile()
        return integral(p["ions"], p["x"])
    n0 = total()
    s.evolve(1.0, 0.8)
    s.evolve(5.0, -0.8)
    return n0, total()


case("Conservación del número de iones", 1e-10)(ion_conservation)


if __name__ == "__main__":
    print(f"{'caso':78s} {'teoría':>12s} {'SIM1D':>12s} {'diferencia':>11s}")
    for name, f, tol in CASES:
        t, v = f()
        print(f"{name:78s} {t:12.6g} {v:12.6g} {100 * (v / t - 1):+10.4f} %{'' if abs(v / t - 1) < tol else '   <-- fuera de tolerancia'}", flush=True)
