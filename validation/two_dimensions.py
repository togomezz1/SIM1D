"""Comprobaciones del cálculo en dos dimensiones.

    python validation/two_dimensions.py

1. Dispositivos uniformes a lo ancho: deben dar lo mismo que el núcleo en una dimensión.
2. Casos con solución exacta, que aquí se evalúa con numpy y scipy.
3. Un borde de grano calculado con COMSOL. Es la prueba TEST4 de Sesame, del NIST, que publica los valores:
   https://github.com/usnistgov/sesame, carpeta test_suite.
4. Cómo cambia el resultado al afinar la malla en cada dirección.

tests/test_two_dimensions.py exige que cada comparación quede dentro de su tolerancia.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ellipj, ellipk, ellipkm1

from exact_laws import Q, SI, VT, report
from sim1d import Conditions, Contact, Defect, Device, Layer, _core, load, load_example, optics
from sim1d.model import Grain, Lateral, Span, Surface

DATA = Path(__file__).resolve().parents[1] / "tests" / "data"
IDEAL = Contact(True, 0.0, 1e30, 1e30)  # contacto que no opone ninguna resistencia
CASES = []  # (nombre, función, tolerancia relativa)


def case(name, tol, *args):
    def add(f):
        CASES.append((name, lambda: f(*args), tol))
        return f
    return add


def solver_2d(device, T=300.0, fermi_dirac=False, light_side="left", finer=(1.0, 1.0), edge=(1e-8, 1e-7)):
    """El núcleo en 2D, en equilibrio. `finer` divide los pasos de la malla en la profundidad y a lo ancho; `edge` son los
    más pequeños [cm]."""
    lat = device.lateral.to_core(device, T, light_side)
    for name, k, h in (("depth", finer[0], edge[0]), ("across", finer[1], edge[1])):
        m = getattr(lat, name)
        m.h_min, m.growth, m.h_max, m.max_drop = h / k, 1 + (m.growth - 1) / k, m.h_max / k, m.max_drop / k
        setattr(lat, name, m)
    s = _core.Solver2D(device.to_core(T, fermi_dirac), lat)
    s.solve_equilibrium()
    return s


def uniform_light(s, G):
    """G pares por cm^3 y por segundo en todo el dispositivo."""
    _, x0, x1 = s.half_boxes()
    s.set_generation(G * (x1 - x0))


# ------------------------------------------------------------------ uniforme a lo ancho: igual que en 1D

UNIFORM = ["silicio_homounion", "perovskita_nip", "cds_cdte", "cigs_gradual", "union_pn_didactica", "diodo_schottky", "capas_15", "capas_30"]


def uniform_case(name):
    return load(DATA / f"{name}.json") if name.startswith("capas") else load_example(name)


def against_1d(device, cond, light, voltages=(0.001, 0.1, 0.3, 0.5, 0.6)):
    """En qué se apartan el 2D y el núcleo 1D, con la misma malla en la profundidad: la mayor diferencia relativa en la
    corriente y la mayor diferencia en la eficiencia cuántica. Con luz también hay resistencias en serie y en paralelo."""
    # Un borde sin defectos no hace nada, pero junta nodos a su alrededor: la malla a lo ancho queda desigual.
    lateral = Lateral(1.0, grains=[Grain(0.3, 0.0, sum(L.thickness_um for L in device.layers))])
    two = solver_2d(replace(device, lateral=lateral), cond.T, cond.fermi_dirac, finer=(1.0, 0.5), edge=(1e-8, 5e-6))
    core = device.to_core(cond.T, cond.fermi_dirac)
    core.mesh = _core.Lateral().depth
    one = _core.Solver(core)
    one.solve_equilibrium()
    for s in (one, two):
        if light:
            s.set_generation(optics.solar_generation(device, cond, s))
            s.set_external(2.0, 1e-4)
    wl = np.linspace(350.0, 950.0, 5)
    currents, efficiencies = [], []
    for V in ((0.0, *voltages) if light else voltages):
        one.solve(V)
        two.solve(V)
        currents.append(abs(two.current() / one.current() - 1))
        if V in (voltages[0], voltages[-1]):
            a, b = (np.array(s.quantum_efficiency(optics.spread_light(device, cond, s, wl).absorbed.ravel())) for s in (one, two))
            efficiencies.append(np.abs(a - b).max())
    return max(currents), max(efficiencies)


# ------------------------------------------------------------------ resistencia de una lámina con contactos parciales

def slab_resistance(W, t, a, b, sigma, same_face):
    """Lámina de W x t, con un contacto en [0, a] de una cara y otro en [W - b, W] de la misma cara o de la opuesta.
    Resistencia por unidad de largo [ohm cm].

    zeta = sn^2(z K / W) lleva el rectángulo al semiplano superior, con K(1 - m) / K(m) = t / W. Allí la resistencia
    entre dos segmentos del borde solo depende de la razón doble de sus extremos."""
    m1 = np.exp(brentq(lambda s: ellipk(np.exp(s)) / ellipkm1(np.exp(s)) - t / W, -600, -1e-12))
    m, K = 1 - m1, ellipkm1(m1)
    sn2 = lambda y: ellipj(y * K / W, m)[0] ** 2
    z1, z2 = 0.0, sn2(a)
    z3, z4 = (sn2(W - b), 1.0) if same_face else (1 / m, 1 / (m * sn2(W - b)))
    ratio = (z2 - z1) * (z4 - z3) / ((z3 - z1) * (z4 - z2))
    return ellipk(1 - ratio) / ellipk(ratio) / sigma


def slab(same_face, finer=1.0):
    W, t, a, b, N, mu, V = 4.0, 0.5, 1.0, 1.5, 1e17, 100.0, 1e-3
    lateral = Lateral(W, [Span(0.0, a)], [Span(W - b, W, "left" if same_face else "right")])
    d = Device("lámina", [Layer("n", t, Nd=N, **{**SI, "mu_n": mu})], [], IDEAL, IDEAL, lateral=lateral)
    s = solver_2d(d, finer=(finer, finer), edge=(5e-7, 1e-6))
    s.solve(V)
    return slab_resistance(W, t, a, b, Q * mu * N, same_face), V / (abs(s.current()) * W * 1e-4)


case("Lámina con contactos parciales en caras opuestas", 3e-3, False, 2.0)(slab)
case("Lámina con los dos contactos en la misma cara", 3e-3, True, 2.0)(slab)


# ------------------------------------------------------------------ difusión hacia un borde de grano y hacia una cara

P_TYPE = dict(Na=1e17, **{**SI, "mu_n": 200.0, "mu_p": 100.0})
BLOCKING = Contact(True, 0.0, 0.0, 1e7)  # deja pasar los huecos y no los electrones
SMALL = 1e10  # electrones de más [cm^-3]: muchos más que en equilibrio y muchos menos que los huecos


def collected(D, L, d, S):
    """Exceso en la superficie donde se recombina con velocidad S, relativo al que hay lejos. Generación uniforme en una
    zona de espesor d, difusión D, longitud de difusión L y simetría al otro lado."""
    diffusion = D / L * np.tanh(d / L)
    return diffusion / (diffusion + S)


def grain_recombination(speed):
    """Electrones que se difunden a lo ancho y se recombinan en un borde de grano. `speed` es sigma vth Nt [cm/s]."""
    tau, W = 1e-8, 4.0
    D = P_TYPE["mu_n"] * VT
    traps = [Defect("neutral", speed / 1e7 / 1e-15, 0.56, 1e-15, 1e-11)]  # captura tan bien los huecos que solo limitan los electrones
    d = Device("grano", [Layer("p", 1.0, tau_n=tau, tau_p=1e-13, **P_TYPE)], [], BLOCKING, BLOCKING,
               lateral=Lateral(W, grains=[Grain(W / 2, 0.0, 1.0, traps)]))
    s = solver_2d(d)
    before = s.profile()["n"]
    uniform_light(s, SMALL / tau)
    s.solve(0.0)
    p = s.profile()
    j = int(np.argmin(abs(p["y"] - W / 2 * 1e-4)))
    # A cada lado le toca la mitad de la recombinación del borde.
    return collected(D, np.sqrt(D * tau), W / 2 * 1e-4, speed / 2), (p["n"] - before)[len(p["x"]) // 2, j] / SMALL


def bare_surface(S):
    """Cara descubierta que recombina igual que el contacto de al lado: el problema queda en una dimensión."""
    tau, d = 1e-8, 2.0
    D = P_TYPE["mu_n"] * VT
    front = Contact(True, 0.0, S, 1e7)
    dev = Device("cara", [Layer("p", d, tau_n=tau, tau_p=1e-13, **P_TYPE)], [], front, BLOCKING,
                 lateral=Lateral(3.0, [Span(0.0, 0.5, transparent=True)], left_surface=Surface(S, 1e12)))
    s = solver_2d(dev)
    before = s.profile()["n"]
    uniform_light(s, SMALL / tau)
    s.solve(0.0)
    n = (s.profile()["n"] - before)[0]
    return collected(D, np.sqrt(D * tau), d * 1e-4, S), n[np.argmax(abs(n / n.mean() - 1))] / SMALL  # el nodo que más se aparta


for v in (1e3, 1e6):
    case(f"Recombinación en un borde de grano, {v:.0e} cm/s", 5e-3, v)(grain_recombination)
for v in (1e3, 1e5):
    case(f"Recombinación en una cara descubierta, {v:.0e} cm/s", 5e-3, v)(bare_surface)


# ------------------------------------------------------------------ carga de un borde de grano

def grain_charge(Nt, finer=2.0):
    """La carga de un borde de grano y lo que dobla las bandas cumplen la primera integral de Poisson-Boltzmann:
    (sigma / (2 eps))^2 = (2 q Vt / eps) [p0 (exp(-u) + u - 1) + n0 (exp(u) - u - 1)]."""
    Et = 0.7
    d = Device("grano", [Layer("p", 4.0, Na=1e16, **SI)], [], IDEAL, IDEAL,
               lateral=Lateral(4.0, grains=[Grain(2.0, 0.0, 4.0, [Defect("donor", Nt, Et)])]))
    p = solver_2d(d, finer=(1.0, finer)).profile()
    i, j = len(p["x"]) // 2, int(np.argmin(abs(p["y"] - 2e-4)))
    n, n0, p0 = p["n"][i, j], p["n"][i, 0], p["p"][i, 0]
    n1 = SI["Nc"] * np.exp((Et - SI["Eg"]) / VT)
    u = np.log(n / n0)
    density = p0 * (np.exp(-u) + u - 1) + n0 * (np.exp(u) - u - 1)
    return 2 * np.sqrt(2 * SI["eps"] * 8.8541878128e-14 * VT * density / Q), Nt * n1 / (n + n1)


for N in (1e11, 1e12):
    case(f"Carga y barrera de un borde de grano, Nt = {N:.0e} cm-2", 5e-3, N)(grain_charge)


# ------------------------------------------------------------------ reciprocidad

def finger_and_grain():
    base, cond = load_example("cds_cdte")
    depth = sum(L.thickness_um for L in base.layers)
    grain = Grain(3.0, 0.5, depth, [Defect("donor", 3e11, 0.8, 1e-14, 1e-14)])
    return replace(base, lateral=Lateral(5.0, [Span(0.0, 0.7)], left_surface=Surface(1e5, 1e5), grains=[grain])), cond


def reciprocity():
    """Con señales pequeñas, lo que se recoge de un par creado en un punto es lo que allí se separan los cuasi-Fermi por
    cada voltio que se aplica a oscuras (Donolato). Vale con cualquier geometría: aquí hay un dedo, un borde de grano
    cargado y una cara que recombina."""
    d, _ = finger_and_grain()
    s = solver_2d(d)
    V = 1e-7
    s.solve(V)
    p = s.profile()
    y = p["y"]
    width = np.diff(np.concatenate([[0.0], 0.5 * (y[1:] + y[:-1]), y[-1:]]))
    split = (p["EFn"] - p["EFp"]) @ width / width.sum() / V  # promedio a lo ancho en cada profundidad
    _, x0, x1 = s.half_boxes()
    # Dos medias cajas por intervalo, cada una en uno de sus nodos. Se ilumina el absorbedor.
    G = 1e10 * (x1 - x0) * (s.half_boxes()[0] == 1)
    lateral = d.lateral
    d.lateral = replace(lateral, left=[replace(lateral.left[0], transparent=True)])
    s = solver_2d(d)
    s.set_generation(G)
    s.solve(0.0)
    node = np.repeat(np.arange(len(p["x"]) - 1), 2) + np.tile([0, 1], len(p["x"]) - 1)
    return Q * float(np.sum(G * split[node])), abs(s.current())


case("Reciprocidad con dedo, borde de grano y cara descubierta", 1e-4)(reciprocity)


# ------------------------------------------------------------------ eficiencia cuántica

def small_light(wavelength=600.0, V=0.3):
    """Corriente que aparece al agregar de verdad un poco de luz a una celda que ya está al sol, contra la eficiencia
    cuántica, que sale de una sola cuenta lineal. El dispositivo es el de la prueba anterior."""
    d, cond = finger_and_grain()
    s = solver_2d(d)
    sun = optics.solar_generation(d, cond, s)
    extra = optics.spread_light(d, cond, s, np.array([wavelength])).absorbed.ravel()
    photons = 1e-4 * sun.sum() / extra.sum()
    J = []
    for sign in (-1, 1):
        s.set_generation(sun + sign * photons * extra)
        s.solve(V)
        J.append(s.current())
    s.set_generation(sun)
    s.solve(V)
    return (J[0] - J[1]) / (2 * photons * Q), s.quantum_efficiency(extra)[0]


case("Eficiencia cuántica contra agregar un poco de luz", 1e-8)(small_light)


# ------------------------------------------------------------------ borde de grano publicado

COMSOL_V = np.arange(9) * 0.1
COMSOL_J = -np.array([136.07, 135.73, 135.30, 134.73, 133.61, 129.76, 119.33, 83.149, -115.90])  # [A/m^2]


def published_grain(finer=1.0, voltages=COMSOL_V):
    """Unión n+/p de 3 x 3 um con un borde de grano cargado, con luz. Corriente [A/m^2] en cada voltaje."""
    material = dict(Eg=1.5, chi=4.1, eps=9.4, Nc=8e17, Nv=1.8e19, mu_n=320.0, mu_p=40.0, tau_n=1e-8, tau_p=1e-8)
    vth = 1e2 * np.sqrt(3 * 1.380649e-23 * 300 / 9.1093837e-31)  # la que usa Sesame [cm/s]
    traps = [Defect(kind, 1e14, 1.15, 1e-14 * vth / 1e7, 1e-14 * vth / 1e7) for kind in ("donor", "acceptor")]
    d = Device("borde de grano", [Layer("n", 0.1, Nd=1e17, **material), Layer("p", 2.9, Na=1e15, **material)], [], IDEAL, IDEAL,
               lateral=Lateral(3.0, grains=[Grain(1.5, 0.1, 2.9, traps)]))
    s = solver_2d(d, finer=(finer, finer))
    layer, x0, x1 = s.half_boxes()
    start = np.where(layer == 1, 1e-5, 0.0)
    s.set_generation(1e17 * (np.exp(-2.3e4 * (start + x0)) - np.exp(-2.3e4 * (start + x1))))
    J = []
    for V in voltages:
        s.solve(float(V))
        J.append(1e4 * s.current())
    return np.array(J), (s.depth_nodes, s.lateral_nodes)


# ------------------------------------------------------------------ malla

def finger_cell():
    """Media celda de silicio con un dedo metálico de 50 um (la mitad de uno de 100) cada 2 mm."""
    device, cond = load_example("silicio_homounion")
    return replace(device, lateral=Lateral(1000.0, [Span(0.0, 50.0)], left_surface=Surface(1e4, 1e4))), cond


def finger_currents(finer, voltages=(0.0, 0.55, 0.65)):
    device, cond = finger_cell()
    s = solver_2d(device, cond.T, cond.fermi_dirac, finer=finer)
    s.set_generation(optics.solar_generation(device, cond, s))
    J = []
    for V in voltages:
        s.solve(V)
        J.append(1e3 * s.current())
    return np.array(J), (s.depth_nodes, s.lateral_nodes)


def sunlight_collected():
    """Corriente de cortocircuito de la celda con dedos, contra la suma de su eficiencia cuántica sobre el espectro solar [mA/cm^2]."""
    device, cond = finger_cell()
    s = solver_2d(device, cond.T, cond.fermi_dirac)
    s.set_generation(optics.solar_generation(device, cond, s))
    s.solve(0.0)
    sun = optics.SOLAR_NM
    eqe = s.quantum_efficiency(optics.spread_light(device, cond, s, sun).absorbed.ravel())
    return -1e3 * s.current(), 1e3 * Q * float(optics.photon_flux(sun, cond.suns) @ eqe)


def emitter_drop():
    """Caída de voltaje a lo largo del emisor de la celda con dedos, promediada donde llega la luz, contra rho J L^2 / 3."""
    device, cond = finger_cell()
    s = solver_2d(device, cond.T, cond.fermi_dirac)
    s.set_generation(optics.solar_generation(device, cond, s))
    s.solve(0.0)
    p, emitter = s.profile(), device.layers[0]
    y = p["y"]
    width = np.diff(np.clip(np.concatenate([[0.0], 0.5 * (y[1:] + y[:-1]), y[-1:]]), 50e-4, None))
    i = int(np.argmin(abs(p["x"] - 0.5e-4 * emitter.thickness_um)))
    L = 950e-4
    sheet = 1 / (Q * emitter.mu_n * emitter.Nd * emitter.thickness_um * 1e-4)
    return sheet * abs(s.current()) * 1000 / 950 * L * L / 3, abs(p["EFn"][i] @ width / width.sum())


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:  # pocos procesos: cada uno ya usa varios hilos
        # Primero los que más tardan.
        grain = {k: pool.submit(published_grain, k) for k in (2.0, 1.0)}
        finger = {k: pool.submit(finger_currents, k) for k in ((2.0, 2.0), (1.0, 2.0), (2.0, 1.0), (1.0, 1.0))}
        flat = {name: [pool.submit(against_1d, *uniform_case(name), light) for light in (False, True)] for name in UNIFORM}
        slabs = {same: [pool.submit(slab, same, k) for k in (1.0, 2.0, 4.0)] for same in (False, True)}
        drop, collected_sun = pool.submit(emitter_drop), pool.submit(sunlight_collected)

        report(CASES)
        print("\nUniforme a lo ancho: mayor diferencia con el núcleo 1D, relativa en la corriente y absoluta en la eficiencia cuántica")
        for name, runs in flat.items():
            (dark, dark_eqe), (light, light_eqe) = (r.result() for r in runs)
            print(f"  {name:22s} a oscuras, desde 1 mV: {dark:.0e} y {dark_eqe:.0e}    con luz: {light:.0e} y {light_eqe:.0e}", flush=True)
        print("\nLas dos láminas al dividir todos los pasos por dos cada vez")
        for same, runs in slabs.items():
            print("  contactos en la misma cara: " if same else "  contactos en caras opuestas:",
                  ", ".join(f"{100 * (v / t - 1):+.3f} %" for t, v in (r.result() for r in runs)), flush=True)
        theory, ours = drop.result()
        print(f"\nCaída media en el emisor de una celda con dedos: {1e3 * ours:.2f} mV; rho J L^2 / 3 = {1e3 * theory:.2f} mV")
        jsc, total = collected_sun.result()
        print(f"Su corriente de cortocircuito: {jsc:.3f} mA/cm^2; su eficiencia cuántica sumada sobre el espectro solar: {total:.3f} mA/cm^2")
        print("\nCelda con dedos: J [mA/cm^2] a 0, 0.55 y 0.65 V al afinar la malla en cada dirección")
        for k in sorted(finger):
            J, nodes = finger[k].result()
            print(f"  {nodes[0]:4d} x {nodes[1]:3d}: " + "  ".join(f"{j:.5f}" for j in J), flush=True)
        print("\nBorde de grano de Sesame: diferencia con COMSOL [%] de 0 a 0.8 V")
        for k in sorted(grain):
            J, nodes = grain[k].result()
            print(f"  {nodes[0]:4d} x {nodes[1]:3d}: " + " ".join(f"{d:+.2f}" for d in 100 * (J / COMSOL_J - 1)), flush=True)
