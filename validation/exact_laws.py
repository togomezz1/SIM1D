"""Casos con solución exacta conocida: se compara lo que da SIM1D con la fórmula.

    python validation/exact_laws.py

Cada caso devuelve (valor teórico, valor de SIM1D). Las fórmulas se evalúan aquí con numpy, sin usar el
núcleo en C++. tests/test_exact_laws.py exige que cada uno quede dentro de su tolerancia.
"""

from __future__ import annotations

import numpy as np

from sim1d import Contact, Defect, Device, Layer, _core, optics

KB, Q, EPS0 = 8.617333262e-5, optics.Q, 8.8541878128e-14
VT = KB * 300.0
SI = dict(Eg=1.12, chi=4.05, eps=11.7, Nc=2.8e19, Nv=2.65e19, mu_n=1000.0, mu_p=400.0)
NI2 = SI["Nc"] * SI["Nv"] * np.exp(-SI["Eg"] / VT)

CASES = []  # (nombre, función, tolerancia relativa)


def case(name, tol, *args):
    def add(f):
        CASES.append((name, lambda: f(*args), tol))
        return f
    return add


def solver(dev, T=300.0, light=None):
    s = _core.Solver(dev.to_core(T))
    s.solve_equilibrium()
    if light is not None:
        s.set_illumination(light)
    return s


def integral(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def beam(dev, flux, alpha):
    """Luz monocromática desde la izquierda; `alpha` da la absorción de cada capa."""
    g = _core.Illumination()
    g.flux, g.alpha = [flux], [[a] for a in alpha]
    return g


# ------------------------------------------------------------------ transporte

def ohmic_bar(Nd):
    """Resistencia de una barra dopada más la de sus dos contactos, Vt / (q S N) cada uno."""
    d, S = 10e-4, 1e7
    s = solver(Device("barra", [Layer("n", 10.0, Nd=Nd, **SI)], [], Contact(True, 0.0, S, S), Contact(True, 0.0, S, S)))
    s.solve(1e-3)
    return 1e-3 / (d / (Q * 1000.0 * Nd) + 2 * VT / (Q * S * Nd)), abs(s.current())


for N in (1e15, 1e18):
    case(f"Barra óhmica, Nd = {N:.0e} cm-3", 1e-3, N)(ohmic_bar)


def space_charge_limited(ratio):
    """Corriente limitada por carga espacial, con difusión y contactos ideales.

    Con phi' = -2 Vt w'/w, las ecuaciones de un solo portador quedan w'' = -(k + c x) w, con c = J/(2 mu eps Vt^2)
    y w = 0 en los contactos. Entonces V = 2 Vt ln|w'(0)/w'(L)|. A voltaje bajo J = 4 pi^2 Vt mu eps V/L^3, y a
    voltaje alto tiende a Mott-Gurney, 9/8 mu eps V^2/L^3. `ratio` es c L^3.
    """
    L, mu, eps, n = 1e-4, 1e-3, 3.0 * EPS0, 8000
    x, h = np.linspace(0, 1, n + 1), 1 / n

    def shoot(k):  # Numerov, con w(0) = 0 y w'(0) = 1; devuelve w cerca de x = 1
        f = 1 + h * h * (k + ratio * x) / 12
        a, b = 0.0, h - (k * h**3) / 6 - ratio * h**4 / 12
        for i in range(1, n):
            a, b = b, ((12 - 10 * f[i]) * b - f[i - 1] * a) / f[i + 1]
            if b < 0:
                break  # ya hubo un cero antes de x = 1: k es demasiado grande
        return a, b

    lo, hi = -ratio, np.pi**2  # el primer cero de w cae en x = 1 para un solo k de este intervalo
    for _ in range(60):
        k = 0.5 * (lo + hi)
        lo, hi = (k, hi) if shoot(k)[1] > 0 else (lo, k)
    slope = shoot(lo)
    V = 2 * VT * abs(np.log(h / abs(slope[0] - slope[1])))
    J = ratio / L**3 * 2 * mu * eps * VT**2
    c = Contact(False, 3.0, 1e7, 1e7)
    s = solver(Device("aislante", [Layer("i", 1.0, Eg=2.5, chi=3.0, eps=3.0, Nc=1e21, Nv=1e21, mu_n=mu, mu_p=1e-12)], [], c, c))
    for v in np.linspace(0, V, 8)[1:]:
        s.solve(float(v))
    return J, abs(s.current())


for r in (1.0, 300.0, 1e4):
    case(f"Carga espacial (Mott-Gurney con difusión), J L3/(2 mu eps Vt2) = {r:g}", 1e-2, r)(space_charge_limited)


def schottky(V):
    """Diodo Schottky: emisión en el contacto en serie con la difusión en la barrera (Crowell y Sze)."""
    phi_b, N, S, mu, eps = 0.80, 1e16, 1e5, 1000.0, 11.7 * EPS0
    s = solver(Device("schottky", [Layer("n", 1.5, Nd=N, **SI)], [], Contact(False, SI["chi"] + phi_b, S, S), Contact(True, 0.0, 1e7, 1e7)))
    s.solve(V)
    drop = phi_b - VT * np.log(SI["Nc"] / N) - V
    W = np.sqrt(2 * eps * (drop - VT) / (Q * N))
    x = np.linspace(0, W, 20001)
    v_d = mu * VT / integral(np.exp(-(Q * N / eps) * (W * x - x * x / 2) / VT), x)
    return Q * S * SI["Nc"] * np.exp(-phi_b / VT) * np.expm1(V / VT) / (1 + S / v_d), s.current()


for V in (0.1, 0.3):
    case(f"Diodo Schottky a {V} V", 1e-2, V)(schottky)


# --------------------------------------------------------------- electrostática

def surface_field(bend):
    """Primera integral de Poisson-Boltzmann: campo en la superficie de un semiconductor en equilibrio."""
    N = 1e16
    phi = SI["chi"] + VT * np.log(SI["Nc"] / N) + bend
    s = solver(Device("superficie", [Layer("n", 3.0, Nd=N, **SI)], [], Contact(False, phi, 1e7, 1e7), Contact(True, 0.0, 1e7, 1e7)))
    y, p0 = -bend / VT, NI2 / N
    inside = N * (np.expm1(y) - y) + p0 * (np.expm1(-y) + y)
    return np.sqrt(2 * Q * VT * inside / (11.7 * EPS0)), abs(s.profile()["field"][0])


for b, what in ((-0.15, "acumulación"), (0.02, "casi plana"), (0.4, "vaciamiento"), (0.85, "inversión")):
    case(f"Poisson-Boltzmann, campo superficial en {what}", 5e-3, b)(surface_field)


# --------------------------------------------------------------- recombinación

def junction_srh(V):
    """Recombinación SRH en la zona de carga (Sah, Noyce y Shockley) más la difusión a los lados."""
    N, tau, eps = 1e17, 1e-10, 11.7 * EPS0
    s = solver(Device("pn", [Layer("p", 1.5, Na=N, tau_n=tau, tau_p=tau, **SI), Layer("n", 1.5, Nd=N, tau_n=tau, tau_p=tau, **SI)], [[]]))
    s.solve(V)
    vbi, ni = VT * np.log(N * N / NI2), np.sqrt(NI2)
    w = np.sqrt(eps * (vbi - V - 2 * VT) / (Q * N))  # mitad de la zona de carga
    x = np.linspace(-w, w, 200001)
    u = np.sign(x) * (Q * N / eps) * (w * abs(x) - x * x / 2) / VT
    m = np.exp(V / (2 * VT))
    scr = Q * integral(NI2 * np.expm1(V / VT) / (tau * (2 * ni * m * np.cosh(u) + 2 * ni)), x)
    neutral = Q * NI2 / N * np.expm1(V / VT) * sum(np.sqrt(mu * VT / tau) for mu in (1000.0, 400.0))
    return scr + neutral, s.current()


for V in (0.2, 0.4):
    case(f"Recombinación SRH en la unión a {V} V", 2.5e-2, V)(junction_srh)


def ideal_cell(Eg, B, d_um=1.0):
    """Celda sin más pérdidas que la recombinación radiativa: contactos perfectamente selectivos."""
    L = Layer("absorbedor", d_um, Eg=Eg, chi=4.0, eps=10.0, Nc=1e19, Nv=1e19, mu_n=1000.0, mu_p=1000.0, B_rad=B)
    return Device("ideal", [L], [], Contact(False, 4.0 + Eg - 0.1, 0.0, 1e7), Contact(False, 4.1, 1e7, 0.0))


def find_voc(s, guess):
    lo, hi = guess - 0.02, guess + 0.02
    s.solve(lo)
    j_lo = s.current()
    s.solve(hi)
    j_hi = s.current()
    if not j_lo < 0 < j_hi:
        raise RuntimeError("Voc quedó fuera del intervalo buscado")
    while hi - lo > 1e-8:
        v = min(max(lo - j_lo * (hi - lo) / (j_hi - j_lo), lo + 0.05 * (hi - lo)), hi - 0.05 * (hi - lo))
        s.solve(v)
        j = s.current()
        lo, j_lo, hi, j_hi = (lo, j_lo, v, j) if j > 0 else (v, j, hi, j_hi)
    return 0.5 * (lo + hi)


def radiative_voc(T, G):
    """En circuito abierto G = B (np - ni^2) en todo punto, así que Voc = Vt ln(1 + G / (B ni^2))."""
    Eg, B, d = 1.4, 1e-10, 1e-4
    vt, ni2 = KB * T, 1e38 * (T / 300) ** 3 * np.exp(-Eg / (KB * T))
    voc = vt * np.log1p(G / (B * ni2))
    dev = ideal_cell(Eg, B)
    return voc, find_voc(solver(dev, T, beam(dev, G * d / 1e-9, [1e-9 / d])), voc)


for T, G in ((250.0, 1e21), (300.0, 1e17), (300.0, 1e19), (300.0, 1e21), (350.0, 1e21), (400.0, 1e21)):
    case(f"Voc radiativo a {T:.0f} K con G = {G:.0e} cm-3 s-1", 1e-4, T, G)(radiative_voc)


def shockley_queisser(edge_nm, which):
    """Límite de Shockley y Queisser para un gap cuyo borde de absorción está en `edge_nm`."""
    Eg = optics.HC_EV_NM / edge_nm
    wl = np.arange(280.0, 2001.0, 2.0)
    flux = optics.photon_flux(wl)
    E = np.linspace(Eg, Eg + 2.5, 200001)
    h, c = 4.135667696e-15, 2.99792458e10  # eV s, cm/s
    j0 = Q * 2 * np.pi / (h**3 * c**2) * integral(E**2 / np.expm1(E / VT), E)
    fine = np.linspace(280.0, edge_nm, 200001)
    jsc = Q * optics.photon_flux(fine).sum()
    V = np.linspace(0, Eg, 400001)
    P = V * (jsc - j0 * np.expm1(V / VT))
    voc = VT * np.log1p(jsc / j0)
    theory = dict(Voc=voc, eta=1e3 * P.max(), FF=100 * P.max() / (jsc * voc))

    d = 1e-4
    dev = ideal_cell(Eg, j0 / (Q * d * 1e38 * np.exp(-Eg / VT)))
    g = _core.Illumination()
    g.flux, g.alpha = flux, [np.where(wl < edge_nm, 1e6, 0.0)]
    s = solver(dev, light=g)
    v = find_voc(s, voc)
    s.solve(0.0)
    j = -s.current()
    grid = V[np.argmax(P)] + np.linspace(-0.01, 0.01, 21)
    power = []
    for x in grid:
        s.solve(float(x))
        power.append(-x * s.current())
    a = np.polyfit(grid - grid[10], power, 2)
    p = a[2] - a[1] ** 2 / (4 * a[0])
    return theory[which], dict(Voc=v, eta=1e3 * p, FF=100 * p / (j * v))[which]


for nm in (1107.0, 925.0, 729.0):
    for w in ("Voc", "FF", "eta"):
        case(f"Límite de Shockley-Queisser, gap {optics.HC_EV_NM / nm:.2f} eV: {w}", 2e-3, nm, w)(shockley_queisser)


# ------------------------------------------------------------- colección de carga

def hovel_qe(alpha):
    """Eficiencia cuántica de una unión p-n con recombinación superficial (Hovel)."""
    Na, Nd, We, Wb, tn, tp, Sf, Sb, eps = 1e18, 1e16, 0.5e-4, 40e-4, 1e-8, 1e-7, 1e4, 1e4, 11.7 * EPS0
    dev = Device("celda", [Layer("p", 0.5, Na=Na, tau_n=tn, tau_p=tn, **SI), Layer("n", 40.0, Nd=Nd, tau_n=tp, tau_p=tp, **SI)], [[]],
                 Contact(True, 0.0, Sf, 1e7), Contact(True, 0.0, 1e7, Sb))
    s = solver(dev)
    sim = s.quantum_efficiency(beam(dev, 1.0, [alpha, alpha]))[0]
    vbi = VT * np.log(Na * Nd / NI2)
    W = np.sqrt(2 * eps / Q * (vbi - 2 * VT) * (1 / Na + 1 / Nd))
    xp, xn = W * Nd / (Na + Nd), W * Na / (Na + Nd)
    w, H = We - xp, Wb - xn
    Dn, Dp = 1000 * VT, 400 * VT
    Ln, Lp = np.sqrt(Dn * tn), np.sqrt(Dp * tp)
    a, k, z = alpha * Ln, Sf * Ln / Dn, w / Ln
    e = np.exp(-alpha * w)
    front = a / (a * a - 1) * ((k + a - e * (k * np.cosh(z) + np.sinh(z))) / (k * np.sinh(z) + np.cosh(z)) - a * e)
    a, k, z = alpha * Lp, Sb * Lp / Dp, H / Lp
    e2 = np.exp(-alpha * H)
    back = a / (a * a - 1) * np.exp(-alpha * (w + W)) * (
        a - (k * (np.cosh(z) - e2) + np.sinh(z) + a * e2) / (k * np.sinh(z) + np.cosh(z)))
    return front + e * (1 - np.exp(-alpha * W)) + back, sim


for A in (1e2, 1e3, 1e4, 1e5):
    case(f"Eficiencia cuántica de una unión p-n, alpha = {A:.0e} cm-1", 5e-3, A)(hovel_qe)


def reciprocity(dev, layer, alpha):
    """Teorema de Donolato: la probabilidad de colectar un par creado en x es (EFn - EFp)(x) / qV a oscuras y V -> 0.

    Vale para cualquier dispositivo cerca del equilibrio, con interfaces y defectos incluidos.
    """
    s = solver(dev)
    a = [alpha if k == layer else 0.0 for k in range(len(dev.layers))]
    sim = s.quantum_efficiency(beam(dev, 1.0, a))[0]
    V = 1e-6
    s.solve(V)
    p = s.profile()
    x0 = sum(L.thickness_um for L in dev.layers[:layer]) * 1e-4
    x1 = x0 + dev.layers[layer].thickness_um * 1e-4
    inside = np.flatnonzero((p["x"] >= x0 * (1 - 1e-12)) & (p["x"] <= x1 * (1 + 1e-12)))
    if layer and p["x"][inside[1]] == p["x"][inside[0]]:
        inside = inside[1:]  # la primera copia del nodo de interfaz es de la capa anterior
    if layer + 1 < len(dev.layers) and p["x"][inside[-1]] == p["x"][inside[-2]]:
        inside = inside[:-1]
    x, f = p["x"][inside] - x0, (p["EFn"] - p["EFp"])[inside] / V
    edges = np.concatenate([[x[0]], 0.5 * (x[1:] + x[:-1]), [x[-1]]])
    return -np.sum(f * np.diff(np.exp(-alpha * edges))), sim


def hetero():
    """Heterounión con defectos cargados en volumen y en las dos interfaces."""
    return Device("hetero", [
        Layer("ETL", 0.05, Eg=3.2, chi=4.1, eps=9, Nc=2e18, Nv=1.8e19, mu_n=20, mu_p=10, Nd=1e18, defects=[Defect("neutral", 1e16, 0.6, 1e-15, 1e-15)]),
        Layer("absorbedor", 0.6, Eg=1.55, chi=3.9, eps=6.5, Nc=2.2e18, Nv=1.8e19, mu_n=2, mu_p=2, Na=1e15,
              defects=[Defect("donor", 5e15, 0.6, 2e-15, 1e-15), Defect("acceptor", 3e15, 0.9, 1e-15, 3e-15)]),
        Layer("HTL", 0.1, Eg=3.0, chi=2.2, eps=3, Nc=2.2e18, Nv=1.8e19, mu_n=2e-3, mu_p=2e-3, Na=1e18, defects=[Defect("neutral", 1e15, 1.5, 1e-15, 1e-15)])],
        [[Defect("donor", 1e11, 0.6, 1e-16, 1e-16)], [Defect("acceptor", 1e11, 0.6, 1e-16, 1e-16)]])


for A in (1e3, 1e5):
    case(f"Reciprocidad de Donolato en una heterounión con defectos, alpha = {A:.0e} cm-1", 1e-5, hetero(), 1, A)(reciprocity)


if __name__ == "__main__":
    print(f"{'caso':78s} {'teoría':>12s} {'SIM1D':>12s} {'diferencia':>11s}")
    for name, f, tol in CASES:
        t, v = f()
        print(f"{name:78s} {t:12.6g} {v:12.6g} {100 * (v / t - 1):+10.4f} %{'' if abs(v / t - 1) < tol else '   <-- fuera de tolerancia'}", flush=True)
