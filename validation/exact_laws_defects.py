"""Leyes exactas para los defectos con varias cargas y para el túnel hacia los defectos.

    python validation/exact_laws_defects.py

Como en exact_laws.py, cada caso devuelve (valor teórico, valor de SIM1D) y la teoría se evalúa aquí, con numpy y
con las rutinas de scipy para integrales y ecuaciones diferenciales. tests/test_exact_laws.py exige que cada uno
quede dentro de su tolerancia.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from scipy.integrate import quad, solve_ivp

from exact_laws import KB, Q, SI, VT, hetero, integral, reciprocity, report, solver
from exact_laws_dynamic import step_response
from sim1d import Contact, Defect, Device, Layer, Level, _core
from sim1d.model import Interface

CASES = []  # (nombre, función, tolerancia relativa)
WAVE = 5.123167e7  # sqrt(2 m0 q) / hbar [1/(cm sqrt(eV))]


def case(name, tol, *args):
    def add(f):
        CASES.append((name, lambda: f(*args), tol))
        return f
    return add


# ------------------------------------------------------------------ defectos con varias cargas

BASE = dict(Eg=1.5, chi=4.0, eps=10.0, Nc=2e18, Nv=1.8e19, mu_n=100.0, mu_p=100.0)
SECOND = Level(0.9, 1e-14, 1e-16)
FIVE = Defect("custom", 1e16, 0.26, 1e-15, 1e-13, more=[Level(0.49, 1e-14, 1e-16), Level(0.71, 1e-14, 1e-16), Level(0.93, 1e-14, 1e-16)], top_charge=2)
SEVERAL = {
    "anfótero": (Defect("amphoteric", 1e16, 0.5, 1e-15, 1e-13, more=[SECOND]), dict(Na=3e15)),
    "anfótero con los niveles invertidos": (Defect("amphoteric", 1e16, 0.9, 1e-15, 1e-13, more=[Level(0.5, 1e-14, 1e-16)]), dict(Na=3e15)),
    "doble aceptor": (Defect("double_acceptor", 1e16, 0.7, 1e-15, 1e-13, more=[Level(0.8, 1e-14, 1e-16)]), dict(Nd=1.3e16)),
    "doble donor": (Defect("double_donor", 1e16, 0.7, 1e-15, 1e-13, more=[Level(0.8, 1e-14, 1e-16)]), dict(Na=1.3e16)),
    "cinco cargas": (FIVE, dict(Na=3e15)),
}


def film(name, leaky=1e-3):
    """Lámina con el defecto, casi sin recombinación en los contactos: por dentro es uniforme."""
    d, doping = SEVERAL[name]
    return d, Contact(True, 0, leaky, leaky), Layer("a", 0.05, defects=[d], **doping, **BASE), doping.get("Nd", 0) - doping.get("Na", 0)


def states(d, EF, E_v=0.0):
    """Probabilidad de tener 0, 1, 2... electrones: la suma sobre estados del conjunto gran canónico."""
    E = [level.Et for level in d.all_levels()]
    w = np.array([math.comb(len(E), s) * np.exp((s * (EF - E_v) - sum(E[:s])) / VT) for s in range(len(E) + 1)])
    return w / w.sum()


def middle(s):
    p = s.profile()
    k = len(p["x"]) // 2
    return {key: p[key][k] for key in ("n", "p", "R_srh")}


def equilibrium_charge(name):
    """Carga media del defecto. La de SIM1D sale de que la lámina es neutra."""
    d, face, layer, doping = film(name)
    m = middle(solver(Device("lámina", [layer], [], face, face)))
    EF = BASE["Eg"] + VT * np.log(m["n"] / BASE["Nc"])
    return float(np.dot(states(d, EF), d.charges())), (m["n"] - m["p"] - doping) / d.Nt


def rates(d):
    """Coeficientes de captura, y densidades n1 y p1 de cada nivel, con la degeneración de cada carga."""
    H = len(d.more) + 1
    ways = [math.comb(H, s) for s in range(H + 1)]
    E = np.array([level.Et for level in d.all_levels()])
    cn, cp = (1e7 * np.array([getattr(level, key) for level in d.all_levels()]) for key in ("sigma_n", "sigma_p"))
    ratio = np.array([ways[s] / ways[s + 1] for s in range(H)])
    return cn, cp, BASE["Nc"] * np.exp((E - BASE["Eg"]) / VT) * ratio, BASE["Nv"] * np.exp(-E / VT) / ratio


def steady_rate(name):
    """Recombinación con luz constante: fórmula 9 de Decock, Khelifi y Burgelman (2011)."""
    d, face, layer, _ = film(name)
    s = solver(Device("lámina", [layer], [], face, face))
    _, a, b = s.half_boxes()
    s.set_generation(1e21 * (b - a))
    s.solve(0.0)
    m = middle(s)
    cn, cp, n1, p1 = rates(d)
    n, p = m["n"], m["p"]
    N = np.cumprod(np.r_[1.0, (cn * n + cp * p1) / (cp * p + cn * n1)])
    N *= d.Nt / N.sum()
    return float(np.sum((N[:-1] + N[1:]) * cn * cp * (n * p - n1 * p1) / (cn * (n + n1) + cp * (p + p1)))), m["R_srh"]


def evolution(name, t=1e-7):
    """Portadores al cabo de un tiempo de encender la luz, contra las ecuaciones de cada carga resueltas con scipy."""
    d, _, layer, doping = film(name)
    sealed = Contact(True, 0, 0, 0)
    s = solver(Device("lámina", [layer], [], sealed, sealed))
    m, G, (cn, cp, n1, p1) = middle(s), 1e23, rates(d)

    def change(_, y):
        n, p, P = y[0], y[1], y[2:]
        up, down = cn * (n * P[:-1] - n1 * P[1:]), cp * (p * P[1:] - p1 * P[:-1])
        flow = np.r_[0.0, up - down, 0.0]
        return np.r_[G - d.Nt * up.sum(), G - d.Nt * down.sum(), flow[:-1] - flow[1:]]

    start = np.r_[m["n"], m["p"], states(d, BASE["Eg"] + VT * np.log(m["n"] / BASE["Nc"]))]
    y = solve_ivp(change, (0, t), start, "Radau", rtol=1e-9, atol=np.r_[1.0, 1.0, np.full(len(start) - 2, 1e-14)]).y[:, -1]
    _, a, b = s.half_boxes()
    s.set_generation(G * (b - a))
    s.set_time_tolerance(0.003)
    s.evolve(t, 0.0)
    return y[0], middle(s)["n"]


for name in SEVERAL:
    case(f"Carga en equilibrio y suma sobre estados: {name}", 1e-7, name)(equilibrium_charge)
for name in ("anfótero", "doble aceptor", "cinco cargas"):
    case(f"Recombinación con varias cargas, Decock et al. (2011): {name}", 1e-7, name)(steady_rate)
for name in ("anfótero", "cinco cargas"):
    case(f"Encender la luz con varias cargas, y otro integrador: {name}", 1e-4, name)(evolution)

STEPS = Defect("double_acceptor", 2e15, SI["Eg"] - 0.42, 1e-15, 1e-19, more=[Level(SI["Eg"] - 0.33, 1e-16, 1e-19)])
for f in (1e3, 1e6):
    case(f"Capacitancia a {f:.0e} Hz frente a la respuesta a un escalón, doble aceptor", 1e-3, f, STEPS)(step_response)


# ------------------------------------------------------------------ túnel hacia los defectos

def enhancement(depth, field, mass, vt=VT):
    """Integral de Hurkx, con la energía en kT: exp(u - k u^(3/2)) entre 0 y `depth`."""
    k = 4 / 3 * WAVE * math.sqrt(mass) * vt**1.5 / field
    peak = (2 / (3 * k)) ** 2
    return quad(lambda u: math.exp(u - k * u**1.5), 0, depth, points=[peak] if peak < depth else None, limit=200, epsabs=0, epsrel=1e-10)[0]


MASS = 0.25
TRAP = Defect("neutral", 1e14, 0.45, 1e-15, 1e-16)


def reverse_pin(field, *middle_layers, faces=()):
    """Unión p-i-n en inversa: en la capa i el campo es casi uniforme."""
    layers = [Layer("p", 0.05, Na=1e19, **SI), *middle_layers, Layer("n", 0.05, Nd=1e19, **SI)]
    s = solver(Device("p-i-n", layers, list(faces)))
    width = 1e-4 * sum(L.thickness_um for L in middle_layers)
    s.solve(s.built_in_voltage - field * width)
    return s


def srh(n, p, cn, cp, Et, density):
    n1, p1 = SI["Nc"] * np.exp((Et - SI["Eg"]) / VT), SI["Nv"] * np.exp(-Et / VT)
    return density * cn * cp * (n * p - n1 * p1) / (cn * (n + n1) + cp * (p + p1))


def hurkx(field):
    """Generación en la mitad de la capa i, con la captura de cada banda aumentada por el campo de ese punto."""
    s = reverse_pin(field, Layer("i", 0.2, defects=[TRAP], trap_tunnel=True, mass_n=MASS, mass_p=1.4 * MASS, **SI))
    p = s.profile()
    k = int(np.argmin(abs(p["x"] - 0.15e-4)))
    n, h, F = p["n"][k], p["p"][k], abs(p["field"][k])
    # La captura cuenta desde la energía del defecto o desde el cuasi-Fermi, el que esté más cerca de la banda.
    deep = min((SI["Eg"] - TRAP.Et) / VT, np.log(SI["Nc"] / n)), min(TRAP.Et / VT, np.log(SI["Nv"] / h))
    cn = 1e7 * TRAP.sigma_n * (1 + enhancement(deep[0], F, MASS))
    cp = 1e7 * TRAP.sigma_p * (1 + enhancement(deep[1], F, 1.4 * MASS))
    return srh(n, h, cn, cp, TRAP.Et, TRAP.Nt), p["R_srh"][k]


def hurkx_interface(field):
    """Los mismos defectos concentrados en un plano. SIM1D suma los portadores de cada lado que llegan por túnel; en un
    campo uniforme el resultado tiene que ser el de Hurkx, más la captura directa de los dos lados del plano."""
    side = lambda: Layer("i", 0.1, **SI)
    face = Interface([Defect("neutral", 1e11, TRAP.Et, TRAP.sigma_n, TRAP.sigma_p)], mass_n=MASS, mass_p=1.4 * MASS, trap_tunnel=True)
    s = reverse_pin(field, side(), side(), faces=[Interface(), face, Interface()])
    p = s.profile()
    F = abs(np.interp(0.15e-4, p["x"], p["field"]))
    cn = 1e7 * TRAP.sigma_n * (2 + enhancement((SI["Eg"] - TRAP.Et) / VT, F, MASS))
    cp = 1e7 * TRAP.sigma_p * (2 + enhancement(TRAP.Et / VT, F, 1.4 * MASS))
    return Q * srh(0.0, 0.0, cn, cp, TRAP.Et, 1e11), s.current()


for F in (2e5, 8e5):
    case(f"Túnel hacia los defectos de una capa, Hurkx, {F:.0e} V/cm", 1e-6, F)(hurkx)
    case(f"Túnel hacia los defectos de una interfaz en un campo uniforme, {F:.0e} V/cm", 1e-4, F)(hurkx_interface)


def junction(tunnel, mass=0.1):
    """CdS / CIGS con defectos cargados en la interfaz."""
    common = dict(Nc=2.2e18, Nv=1.8e19, mu_n=100, mu_p=25)
    return Device("CdS/CIGS", [Layer("CdS", 0.05, Eg=2.4, chi=4.2, eps=10, Nd=2e17, **common),
                               Layer("CIGS", 1.0, Eg=1.15, chi=4.5, eps=13.6, Na=2e16, tau_n=1e-8, tau_p=1e-8, **common)],
                  [Interface([Defect("acceptor", 1e12, 0.6)], mass_n=mass, mass_p=1.5 * mass, trap_tunnel=tunnel)])


def tail(x, E, F, N, mass, level, vt, fermi):
    """Portadores que llegan por túnel al defecto desde un lado: (captura, emisión) de cada punto de salida, por unidad de
    coeficiente. `x` se aleja de la interfaz y `E` es el borde de la banda para ese portador."""
    def action(e):
        total = 0.0
        for h, b0, b1 in zip(np.diff(x), E[:-1] - e, E[1:] - e):
            if b0 <= 0:
                break
            total += h * 2 / 3 * ((b0**1.5 - b1**1.5) / (b0 - b1) if b1 > 0 and abs(b0 - b1) > 1e-9 else math.sqrt(b0) * 1.5 if b1 > 0 else b0**1.5 / (b0 - b1))
        return 2 * WAVE * math.sqrt(mass) * total

    out, lowest = [], E[0]
    for i in range(1, len(x)):
        if E[i] >= lowest:
            continue
        a, b, lowest = max(E[i], level), lowest, E[i]
        if b <= a:
            continue
        filled = lambda e: 1 / (fermi + math.exp((e - F[i]) / vt))
        n = N / vt * quad(lambda e: filled(e) * math.exp(-action(e)), a, b, epsabs=0, epsrel=1e-9)[0]
        out.append((n, n * math.exp((level - F[i]) / vt)))
        if action(a) > 40:
            break
    return out


def interface_recombination(T, fermi):
    """Recombinación en la interfaz a 0.6 V: la fórmula de Pauwels y Vanhoutte con cada lado y cada energía como una fuente
    más de portadores, y la que sale en SIM1D del balance de electrones entre los dos contactos."""
    dev = junction(True)
    s = _core.Solver(dev.to_core(T, fermi))
    s.solve_equilibrium()
    s.solve(0.6)
    p, vt, f, c = s.profile(), KB * T, (T / 300) ** 1.5, 1e-15 * 1e7 * math.sqrt(T / 300)
    x, face = p["x"], dev.interfaces[0]
    k = int(np.flatnonzero(np.diff(x) == 0)[0])
    level = max(p["Ev"][k], p["Ev"][k + 1]) + face.defects[0].Et
    fill = empty = 0.0
    electrons = []
    for band, sign, mass, N in (("n", 1, face.mass_n, "Nc"), ("p", -1, face.mass_p, "Nv")):
        for node, side, layer in ((k, slice(k, None, -1), dev.layers[0]), (k + 1, slice(k + 1, None), dev.layers[1])):
            E = sign * p["Ec" if band == "n" else "Ev"][side]
            F = sign * p["EFn" if band == "n" else "EFp"][side]
            here = p[band][node]
            for a, b in [(here, here * math.exp((sign * level - F[0]) / vt)), *tail(abs(x[side] - x[k]), E, F, f * getattr(layer, N), mass, sign * level, vt, fermi)]:
                fill, empty = fill + (a if band == "n" else b), empty + (b if band == "n" else a)
                if band == "n":
                    electrons.append((a, b))
    full = fill / (fill + empty)
    theory = face.defects[0].Nt * c * sum(a * (1 - full) - b * full for a, b in electrons)
    return theory, (p["Jn"][-1] - p["Jn"][0]) / Q - integral(p["R_srh"], x)


for T, fermi in ((300.0, False), (200.0, True)):
    case(f"Recombinación por túnel en una interfaz, {T:.0f} K, {'Fermi-Dirac' if fermi else 'Boltzmann'}", 1e-5, T, fermi)(interface_recombination)


def tunnelling_everywhere():
    """La heterounión de exact_laws.py con túnel hacia todos sus defectos."""
    d = hetero()
    d.layers = [replace(L, trap_tunnel=True, mass_n=0.1, mass_p=0.2) for L in d.layers]
    d.interfaces = [replace(f, trap_tunnel=True, mass_n=0.1, mass_p=0.2) for f in d.interfaces]
    return d


case("Reciprocidad de Donolato con túnel hacia todos los defectos", 1e-5, tunnelling_everywhere(), 1, 1e4)(reciprocity)


def slow_signal():
    """A frecuencia casi cero la conductancia es la pendiente de la curva J-V."""
    s, V, h, J = solver(junction(True)), 0.3, 1e-3, []
    for v in (V - 2 * h, V - h, V + h, V + 2 * h):
        s.solve(v)
        J.append(s.current())
    s.solve(V)
    return (J[0] - 8 * J[1] + 8 * J[2] - J[3]) / (12 * h), s.admittance(2 * np.pi * 1e-3).real


case("Conductancia a 1 mHz y pendiente de la curva J-V: túnel hacia una interfaz", 1e-5)(slow_signal)


if __name__ == "__main__":
    report(CASES)
