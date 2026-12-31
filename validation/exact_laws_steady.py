"""Leyes exactas para las opciones físicas en estado estacionario: gap según la temperatura y el dopaje, estadística
de Fermi-Dirac, composición gradual, defectos repartidos en energía, resistencias externas, túnel e interferencia.

    python validation/exact_laws_steady.py

Como en exact_laws.py, cada caso devuelve (valor teórico, valor de SIM1D) y la teoría se evalúa aquí con numpy.
tests/test_exact_laws.py exige que cada uno quede dentro de su tolerancia.
"""

from __future__ import annotations

import numpy as np

from exact_laws import EPS0, KB, Q, SI, VT, integral, report, solver
from light import Light
from sim1d import Conditions, Contact, Defect, Device, Layer, _core, load_example, optics
from sim1d.model import Grading, Interface, OpticalLayer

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


def gauss(f, a, b, parts=100):
    """Integral de f entre a y b, con 16 puntos de Gauss en cada tramo."""
    z, w = np.polynomial.legendre.leggauss(16)
    h = (b - a) / parts
    return 0.5 * h * np.sum(w * f(a + h * (np.arange(parts)[:, None] + 0.5 * (z + 1))))


def fermi_dirac(dev, T=300.0):
    s = _core.Solver(dev.to_core(T, True))
    s.solve_equilibrium()
    return s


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


# La diferencia, de 7 %, viene de dejar fijas las masas efectivas: en el silicio crecen con la temperatura.
case("Crecimiento de ni del silicio de 250 a 340 K, según medidas", 0.08)(intrinsic_growth)


def narrowed_minority(T, N):
    """Minoritarios de un semiconductor dopado: n p = Nc Nv exp(-Eg/kT) con el gap ya corregido."""
    p = solver(Device("Si p", [Layer("p", 10.0, Na=N, **SI, **SI_GAP, **SI_NARROWING)]), T).profile()
    k, x = len(p["x"]) // 2, np.log(N / 1.3e17)
    Eg = SI["Eg"] + 4.73e-4 * (300**2 / 936 - T**2 / (T + 636)) - 6.92e-3 * (x + np.sqrt(x * x + 0.5))
    return SI["Nc"] * SI["Nv"] * (T / 300) ** 3 * np.exp(-Eg / (KB * T)) / N, p["n"][k]


for T, N in ((250.0, 1e16), (400.0, 1e19)):
    case(f"Minoritarios con el gap corregido, T = {T:g} K y Na = {N:.0e} cm-3", 1e-6, T, N)(narrowed_minority)


# ------------------------------------------------------------------ estadística de Fermi-Dirac

def fermi_half(eta):
    """Integral de Fermi de orden 1/2, (4/raíz(pi)) int x^2 / (1 + exp(x^2 - eta)) dx, por cuadratura de Gauss."""
    return 4 / np.sqrt(np.pi) * gauss(lambda x: x * x / (1 + np.exp(x * x - eta)), 0.0, np.sqrt(max(eta, 0.0) + 60.0))


def degenerate(N, what):
    """Barra neutra muy dopada: Nc F(eta) = N fija el nivel de Fermi, y con él los minoritarios."""
    eta = root(lambda e: fermi_half(e) / (N / SI["Nc"]) - 1, -30.0, 60.0)
    s = fermi_dirac(Device("barra", [Layer("n", 1.0, Nd=N, **SI)]))
    p = s.profile()
    k = len(p["x"]) // 2
    if what == "nivel de Fermi":
        return eta * VT, p["EFn"][k] - p["Ec"][k]
    return SI["Nv"] * np.exp(-SI["Eg"] / VT - eta), p["p"][k]


for N in (1e19, 1e21):
    case(f"Nivel de Fermi sobre la banda con Nd = {N:.0e} cm-3", 1e-8, N, "nivel de Fermi")(degenerate)
case("Minoritarios con Nd = 1e+20 cm-3 y Fermi-Dirac", 1e-8, 1e20, "minoritarios")(degenerate)


@case("Lo mismo con el gap estrechado: el producto np medido", 1e-8)
def apparent_narrowing():
    """El estrechamiento publicado es el que explica np con la estadística de Boltzmann. Con la de Fermi-Dirac,
    el programa debe corregirlo para llegar al mismo producto."""
    N = 1e20
    p = fermi_dirac(Device("barra", [Layer("n", 1.0, Nd=N, **SI, **SI_NARROWING)])).profile()
    k, x = len(p["x"]) // 2, np.log(N / 1.3e17)
    Eg = SI["Eg"] - 6.92e-3 * (x + np.sqrt(x * x + 0.5))
    return SI["Nc"] * SI["Nv"] * np.exp(-Eg / VT), p["n"][k] * p["p"][k]


def degenerate_bar():
    """La conductividad sigue siendo q mu N: la difusión de un gas degenerado cumple la relación de Einstein generalizada.
    Dos dopajes distintos en la barra crean un campo interno que la difusión debe compensar."""
    d, mu = 1e-4, SI["mu_n"]
    s = fermi_dirac(Device("barra", [Layer("n1", 1.0, Nd=1e21, **SI), Layer("n2", 1.0, Nd=2e20, **SI)], [], Contact(True, 0, 1e12, 1e7), Contact(True, 0, 1e12, 1e7)))
    s.solve(1e-3)
    return 1e-3 * Q * mu / (d / 1e21 + d / 2e20), abs(s.current())


case("Barra degenerada con dos dopajes: resistencia", 2e-3)(degenerate_bar)


# ------------------------------------------------------------------ composición gradual

def graded_collection(dEg, Nc_end):
    """Recolección en una capa p cuyo gap cambia en línea recta. La banda de valencia queda plana y la de conducción,
    inclinada: es un campo que solo sienten los electrones. La probabilidad de recolección en x = 0 cumple
    f'' - a f' - f/L^2 = 0, con a = Eg'/kT - (ln Nc)', f(0) = 1 y D f'(W) = -S f(W)."""
    W, tau, S, G, Nc = 1e-4, 1e-9, 1e4, 1e18, 1e18
    mat = {**SI, "mu_n": 10.0, "mu_p": 100.0, "Nc": Nc, "Nv": 1e19}
    D = mat["mu_n"] * VT
    a = (dEg / VT - np.log(Nc_end / Nc)) / W
    r = a / 2 + np.array([1, -1]) * np.sqrt(a * a / 4 + 1 / (D * tau))
    e = np.exp(r * W)
    c = np.linalg.solve([[1, 1], (D * r + S) * e], [1, 0])
    grading = Grading(end={"Eg": SI["Eg"] + dEg, "chi": SI["chi"] - dEg, "Nc": Nc_end})
    layer = Layer("p", 1.0, Na=1e17, tau_n=tau, tau_p=tau, grading=grading, **mat)
    s = solver(Device("gradual", [layer], [], Contact(True, 0, 1e12, 0.0), Contact(True, 0, S, 1e7)))
    _, x0, x1 = s.half_boxes()
    s.set_generation(G * (x1 - x0))
    s.solve(0.0)
    return Q * G * np.sum(c * (e - 1) / r), abs(s.current())


for dEg, Nc_end in ((0.2, 1e18), (-0.1, 1e18), (0.2, 1e19)):
    # Con una malla el doble de fina la diferencia baja cuatro veces.
    case(f"Recolección con el gap cambiando {dEg:+.1f} eV en 1 um y Nc, de 1e18 a {Nc_end:.0e}", 2e-3, dEg, Nc_end)(graded_collection)


# ------------------------------------------------------------------ defectos repartidos en energía

SHAPES = {"uniform": (np.ones_like, -0.5, 0.5), "gauss": (lambda z: np.exp(-z * z), -3.0, 3.0),
          "cb_tail": (np.exp, -7.0, 0.0), "vb_tail": (lambda z: np.exp(-z), 0.0, 7.0)}


def spread_defect(kind, shape, Et, width):
    """Recombinación por una distribución continua de niveles: la integral de Shockley-Read-Hall sobre la energía."""
    M = dict(Eg=1.5, chi=4.0, eps=10.0, Nc=2e18, Nv=1.8e19, mu_n=100.0, mu_p=100.0)
    d = Defect(kind, 1e16, Et, 3e-15, 1e-16, shape, width)
    surface = Contact(True, 0, 1e-3, 1e-3)
    s = solver(Device("bloque", [Layer("n", 0.05, Nd=2e16, defects=[d], **M)], [], surface, surface))
    _, a, b = s.half_boxes()
    s.set_generation(1e21 * (b - a))
    s.solve(0.0)
    p = s.profile()
    k = len(p["x"]) // 2
    n, h = p["n"][k], p["p"][k]
    f, low, high = SHAPES[shape]
    cn, cp = 3e-15 * 1e7, 1e-16 * 1e7
    def rate(z):
        E = Et + width * z
        n1, p1 = M["Nc"] * np.exp((E - M["Eg"]) / VT), M["Nv"] * np.exp(-E / VT)
        return f(z) * cn * cp * (n * h - M["Nc"] * M["Nv"] * np.exp(-M["Eg"] / VT)) / (cn * (n + n1) + cp * (h + p1))
    inside = gauss(rate, max(low, -Et / width), min(high, (M["Eg"] - Et) / width))
    return 1e16 / gauss(f, low, high) * inside, p["R_srh"][k]


for kind, shape, Et, width, name in (("acceptor", "gauss", 0.8, 0.1, "gaussiana"), ("neutral", "uniform", 0.75, 1.5, "niveles en todo el gap"),
                                     ("acceptor", "cb_tail", 1.5, 0.05, "cola bajo la banda de conducción"),
                                     ("donor", "vb_tail", 0.0, 0.03, "cola sobre la de valencia")):
    case(f"Defectos repartidos en energía: {name}", 2e-4, kind, shape, Et, width)(spread_defect)


# ------------------------------------------------------------------ resistencias externas

def external_circuit(Rs, Rsh):
    """Afuera se mide J = J_celda(Vi) + Vi/Rsh, a un voltaje V = Vi + J Rs."""
    d, c = load_example("perovskita_nip")
    def cell():
        s = solver(d)
        s.set_generation(optics.solar_generation(d, c, s))
        return s
    inside, whole, Vi = cell(), cell(), 0.95
    inside.solve(Vi)
    J = inside.current() + Vi / Rsh
    whole.set_external(Rs, 1 / Rsh)
    whole.solve(Vi + J * Rs)
    return J, whole.current()


case("Resistencias de 5 ohm cm2 en serie y 200 en paralelo", 1e-7, 5.0, 200.0)(external_circuit)


# ------------------------------------------------------------------ túnel

WAVE = 5.123167e7  # raíz(2 m0 1 eV) / hbar [1/cm]


def tsu_esaki(x, Ec, EF, metal, mass, prefactor, fermi, top):
    """Corriente de túnel entre un metal en x = 0 y la banda de conducción, energía por energía, en la aproximación WKB."""
    fine = np.linspace(x[0], x[-1], 20001)
    edge = np.interp(fine, x, Ec)
    E = np.linspace(Ec.min(), top, 1001)
    paid = np.empty_like(E)
    for i, e in enumerate(E):
        b = np.sqrt(np.clip(edge - e, 0, None))
        stop = np.argmax(edge <= e) if (edge <= e).any() else len(edge) - 1
        paid[i] = np.exp(-2 * WAVE * np.sqrt(mass) * np.sum(0.5 * (b[1 : stop + 1] + b[:stop])) * (fine[1] - fine[0]))
    inner = EF[[int(np.argmax(Ec <= e + 1e-12)) for e in E]]  # nivel de Fermi donde sale cada portador
    supply = (lambda mu: np.log1p(np.exp((mu - E) / VT))) if fermi else (lambda mu: np.exp((mu - E) / VT))
    return prefactor * integral(paid * (supply(inner) - supply(metal)), E) / VT


def schottky_tunnel(N, fermi, V):
    """Contacto rectificador sobre silicio muy dopado: la corriente que pasa por encima de la barrera y la que la cruza."""
    S, m = 2.7e6, 0.3
    dev = Device("contacto", [Layer("n", 0.4, Nd=N, **SI)], [], Contact(False, 4.75, S, S, True, m, m), Contact(True, 0, 1e7, 1e7))
    s = fermi_dirac(dev) if fermi else solver(dev)
    s.solve(V)
    p = s.profile()
    near = p["x"] < 0.35e-4
    metal = -V if s.forward_on_left else 0.0
    over = Q * S * p["n"][0] * -np.expm1((metal - p["EFn"][0]) / VT)
    return over + tsu_esaki(p["x"][near], p["Ec"][near], p["EFn"][near], metal, m, Q * S * SI["Nc"], fermi, p["Ec"][0]), s.current()


for N, fermi, V in ((1e19, False, 0.15), (1e20, True, 0.1)):
    case(f"Túnel en un contacto Schottky, Nd = {N:.0e} cm-3{' y Fermi-Dirac' if fermi else ''}", 2e-3, N, fermi, V)(schottky_tunnel)


def thin_barrier(d_nm, height, mass):
    """Dos capas iguales separadas por una barrera casi rectangular: pasan por ella el túnel y la emisión termoiónica."""
    n = dict(Nd=1e18, tau_n=0, tau_p=0, **SI)
    wall = Layer("barrera", 1e-3 * d_nm, **{**SI, "Eg": SI["Eg"] + 2 * height, "chi": SI["chi"] - height})
    face = lambda: Interface([], True, False, mass, mass)
    s = solver(Device("barrera", [Layer("n", 0.2, **n), wall, Layer("n", 0.2, **n)], [face(), face()]))
    s.solve(0.05)
    p = s.profile()
    x, Ec, EF = p["x"], p["Ec"], p["EFn"]
    left, right = np.flatnonzero(np.diff(x) == 0)
    side = min(Ec[left], Ec[right + 1]), max(Ec[left], Ec[right + 1])
    fine = np.linspace(x[left], x[right], 4001)
    edge = np.interp(fine, x[left + 1 : right + 1], Ec[left + 1 : right + 1])
    E = np.linspace(side[1], edge.max(), 2001)
    k = np.sqrt(np.clip(edge[None, :] - E[:, None], 0, None))
    through = np.exp(-2 * WAVE * np.sqrt(mass) * np.sum(0.5 * (k[:, 1:] + k[:, :-1]), axis=1) * (fine[1] - fine[0]))
    supply = np.exp((EF[left] - E) / VT) - np.exp((EF[right + 1] - E) / VT)
    # Por encima de la barrera cada interfaz frena como una emisión termoiónica.
    v = Q * 1e7 * SI["Nc"]
    over = v * np.exp((EF[left] - Ec[left + 1]) / VT) * -np.expm1((EF[left + 1] - EF[left]) / VT)
    return abs(v * integral(through * supply, E) / VT + over), abs(s.current())


case("Túnel a través de una barrera de 2 nm y 0.4 eV", 1e-2, 2.0, 0.4, 0.3)(thin_barrier)

KANE = dict(Eg=0.7, chi=4.0, eps=12.0, Nc=5e18, Nv=5e18, mu_n=1000.0, mu_p=1000.0, tau_n=1e-9, tau_p=1e-9)


def kane(Eg, m, d_nm):
    """Túnel de banda a banda en un campo uniforme (Kane, 1961): por cm3 y por segundo pasan
    q^2 F^2 m^(1/2) / (18 pi hbar^2 Eg^(1/2)) exp(-pi m^(1/2) Eg^(3/2) / (2 hbar q F)), con m la masa reducida."""
    hbar, m0, d, V = 1.054571817e-34, 9.1093837e-31, 1e-7 * d_nm, -2.0
    mat = dict(Eg=Eg, chi=4.0, eps=12.0, Nc=1e18, Nv=1e18, mu_n=1000.0, mu_p=1000.0)
    dev = Device("p-i", [Layer("p", 0.02, Na=1e21, **mat), Layer("i", 1e-3 * d_nm, **mat)], [Interface([], False, True, 2 * m, 2 * m)], Contact(), Contact(False, 4.1))
    s = fermi_dirac(dev)
    s.solve(V)
    p = s.profile()
    x = p["x"] - 0.02e-4
    F = np.abs(p["field"])[(x > 0.2 * d) & (x < 0.8 * d)].mean()
    E = np.linspace(p["Ec"][-1], p["Ev"].max(), 20001)
    fermi = lambda mu: 1 / (1 + np.exp(np.clip((E - mu) / VT, -600, 600)))
    window = integral(fermi(p["EFp"][0]) - fermi(p["EFn"][-1]), E)  # estados llenos de un lado y vacíos del otro
    f, e, mr = 100 * F, Eg * Q, m * m0
    G = 1e-6 * Q**2 * f**2 * np.sqrt(mr) / (18 * np.pi * hbar**2 * np.sqrt(e)) * np.exp(-np.pi * np.sqrt(mr) * e**1.5 / (2 * hbar * Q * f))
    return Q * G * window / F, -s.current()


for Eg, m, d in ((0.7, 0.02, 60.0), (1.12, 0.05, 40.0)):
    case(f"Túnel de banda a banda en un campo uniforme, Eg = {Eg:g} eV (Kane)", 2e-3, Eg, m, d)(kane)


def voltage_at(s, J):
    """Voltaje al que circula la corriente J, subiendo desde cortocircuito."""
    V0, V1 = 0.0, 0.0
    s.solve(0.0)
    J0 = J1 = s.current()
    while J1 < J:
        V0, J0, V1 = V1, J1, V1 + 0.04
        s.solve(V1)
        J1 = s.current()
    while V1 - V0 > 1e-7:
        V = float(np.clip(V0 + (J - J0) * (V1 - V0) / (J1 - J0), V0 + 0.05 * (V1 - V0), V1 - 0.05 * (V1 - V0)))
        s.solve(V)
        if s.current() < J:
            V0, J0 = V, s.current()
        else:
            V1, J1 = V, s.current()
    return 0.5 * (V0 + V1)


def tandem_layers():
    """Celda superior de 1.75 eV, unión túnel y celda inferior de 1.12 eV, con capas que bloquean minoritarios."""
    upper = dict(Eg=1.75, chi=4.0, eps=10.0, Nc=2e18, Nv=1e19, mu_n=500.0, mu_p=50.0, tau_n=1e-8, tau_p=1e-8)
    lower = dict(tau_n=1e-6, tau_p=1e-6, **SI)
    joint = {**lower, "tau_n": 1e-9, "tau_p": 1e-9}
    top = [Layer("p+", 0.05, Na=1e18, **upper), Layer("p", 0.6, Na=5e16, **upper), Layer("n", 0.1, Nd=5e17, **upper),
           Layer("bloqueo de huecos", 0.03, Nd=5e18, **{**upper, "Eg": 2.6})]
    middle = [Layer("n++", 0.02, Nd=1e20, **joint), Layer("p++", 0.02, Na=1e20, **joint)]
    bottom = [Layer("bloqueo de electrones", 0.03, Na=5e18, **{**lower, "Eg": 2.0, "chi": 3.17}),
              Layer("p", 3.0, Na=1e16, **lower), Layer("n+", 0.1, Nd=1e19, **lower)]
    return (top, [1e21, 2e21, 0, 0]), (middle, [0, 0]), (bottom, [0, 4e20, 0])


def lit(parts, tunnel=None):
    layers, G = sum((p[0] for p in parts), []), sum((p[1] for p in parts), [])
    faces = [Interface([], False, k == tunnel, 0.1, 0.1) for k in range(len(layers) - 1)]
    s = fermi_dirac(Device("tándem", layers, faces))
    layer, a, b = s.half_boxes()
    s.set_generation(np.where(layer >= 0, np.array(G)[layer], 0.0) * (b - a))
    return s


def tandem(J):
    """Dos celdas en serie: a la misma corriente, el voltaje del tándem es la suma de los de cada una."""
    top, middle, bottom = tandem_layers()
    return voltage_at(lit([top]), J) + voltage_at(lit([bottom]), J), voltage_at(lit([top, middle, bottom], 4), J)


case("Tándem con unión túnel a circuito abierto: suma de sus dos celdas", 1e-3, 0.0)(tandem)
case("Tándem con unión túnel a -15 mA/cm2: suma de sus dos celdas", 1e-3, -0.015)(tandem)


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


if __name__ == "__main__":
    report(CASES)
