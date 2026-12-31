"""Segunda solución, independiente, de las ecuaciones que resuelve SIM1D. Requiere scipy.

    python validation/independent_solver.py [semilla] [cantidad]     dispositivos aleatorios
    python validation/independent_solver.py articulos                las 65 celdas de articles.py

Escribe las mismas ecuaciones con otro código y las resuelve con scipy.integrate.solve_bvp: colocación de
cuarto orden en una malla adaptativa, en vez de volúmenes finitos con Scharfetter-Gummel. SIM1D solo aporta
el punto de partida de las iteraciones. Si los dos coinciden, ni la discretización ni la programación de
SIM1D están cambiando el resultado.

Todas las capas se resuelven a la vez sobre x/d entre 0 y 1; los contactos y las interfaces son condiciones
de contorno. Incógnitas por capa: potencial u [kT/q], su pendiente, y el cuasi-Fermi [kT] y la corriente [J0]
de electrones y de huecos.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.integrate import solve_bvp
from scipy.interpolate import CubicSpline

from sim1d import Contact, Defect, Device, Layer, _core

KB, Q, EPS0 = 8.617333262e-5, 1.602176634e-19, 8.8541878128e-14
J0 = 1e-2  # unidad de corriente [A/cm^2]
U, SLOPE, FN, JN, FP, JP = range(6)
CHARGE = {"neutral": (0, 0), "donor": (1, 0), "acceptor": (0, -1)}  # vacío, ocupado


def exp(x):
    return np.exp(np.clip(x, -700.0, 700.0))


class Problem:
    def __init__(self, dev: Device, T: float, light: _core.Illumination | None = None):
        self.dev, self.Vt, t = dev, KB * T, T / 300.0
        self.m = [dict(d=L.thickness_um * 1e-4, chi=L.chi, Eg=L.Eg, eps=L.eps * EPS0, Nc=L.Nc * t**1.5, Nv=L.Nv * t**1.5,
                       Dn=L.mu_n * self.Vt, Dp=L.mu_p * self.Vt, vn=L.vth_n * t**0.5, vp=L.vth_p * t**0.5, dop=L.Nd - L.Na,
                       B=L.B_rad, Cn=L.Cn_auger, Cp=L.Cp_auger, tau=(L.tau_n, L.tau_p), defects=L.defects) for L in dev.layers]
        self.G = self.generation(light)
        self.phi = [c.work_function if not c.flat_band else self.flat_band(k)
                    for c, k in ((dev.left, 0), (dev.right, len(self.m) - 1))]

    def generation(self, g):
        """Beer-Lambert. Devuelve una función G(x) por capa, en 1/(cm^3 s)."""
        zero = [lambda x: 0.0 * x for _ in self.m]
        if g is None:
            return zero
        flux = np.array(g.flux) * (1 - (np.array(g.reflectance) if len(g.reflectance) else 0.0))
        out, order = zero, range(len(self.m))
        for k in order if g.from_left else reversed(order):
            a, d = np.array(g.alpha[k]), self.m[k]["d"]
            use = flux * a > 0
            if use.any():
                depth = np.linspace(0, d, 4001)
                rate = np.log(np.exp(-np.outer(depth, a[use])) @ (flux * a)[use])
                fit = CubicSpline(depth, rate)
                out[k] = (lambda x, fit=fit: np.exp(fit(x))) if g.from_left else (lambda x, fit=fit, d=d: np.exp(fit(d - x)))
            flux = flux * np.exp(-a * d)
        return out

    # ---- física de una capa

    def densities(self, m, u, fn, fp):
        return m["Nc"] * exp(fn + u + m["chi"] / self.Vt), m["Nv"] * exp(-u - (m["chi"] + m["Eg"]) / self.Vt - fp)

    def charge_and_loss(self, m, n, p):
        """Densidad de carga (en q) y recombinación neta."""
        Vt = self.Vt
        ni2 = m["Nc"] * m["Nv"] * np.exp(-m["Eg"] / Vt)
        excess = n * p - ni2
        rho, R = p - n + m["dop"], (m["B"] + m["Cn"] * n + m["Cp"] * p) * excess
        for D in m["defects"]:
            cn, cp = D.sigma_n * m["vn"], D.sigma_p * m["vp"]
            p1, n1 = m["Nv"] * np.exp(-D.Et / Vt), m["Nc"] * np.exp((D.Et - m["Eg"]) / Vt)
            den = cn * (n + n1) + cp * (p + p1)
            f = (cn * n + cp * p1) / den
            empty, full = CHARGE[D.type]
            R = R + D.Nt * cn * cp * excess / den
            rho = rho + D.Nt * (empty * (1 - f) + full * f)
        if m["tau"][0] > 0 and m["tau"][1] > 0:
            ni = np.sqrt(ni2)
            R = R + excess / (m["tau"][1] * (n + ni) + m["tau"][0] * (p + ni))
        return rho, R

    def flat_band(self, k):
        """Función de trabajo que deja plana la banda de la capa k: la que anula su carga."""
        m, lo, hi = self.m[k], self.m[k]["chi"] - 0.5, self.m[k]["chi"] + self.m[k]["Eg"] + 0.5
        for _ in range(200):
            phi = 0.5 * (lo + hi)
            n, p = self.densities(m, -phi / self.Vt, 0.0, 0.0)
            lo, hi = (lo, phi) if self.charge_and_loss(m, n, p)[0] > 0 else (phi, hi)
        return 0.5 * (lo + hi)

    # ---- ecuaciones diferenciales y condiciones de contorno

    def rhs(self, xi, Y):
        F = np.empty_like(Y)
        for k, m in enumerate(self.m):
            y, f, d = Y[6 * k:6 * k + 6], F[6 * k:6 * k + 6], m["d"]
            n, p = self.densities(m, y[U], y[FN], y[FP])
            rho, R = self.charge_and_loss(m, n, p)
            net = Q * d / J0 * (R - self.G[k](xi * d))
            f[U], f[SLOPE] = y[SLOPE], -Q * rho * d * d / (m["eps"] * self.Vt)
            f[FN], f[JN] = J0 * d * y[JN] / (Q * m["Dn"] * n), net
            f[FP], f[JP] = J0 * d * y[JP] / (Q * m["Dp"] * p), -net
        return F

    def bc(self, A, B):
        r, last = [], len(self.m) - 1
        for k, y, c, phi, efm, out in ((0, A, self.dev.left, self.phi[0], self.ef[0], -1), (last, B, self.dev.right, self.phi[1], self.ef[1], 1)):
            m, y = self.m[k], y[6 * k:6 * k + 6]
            n, p = self.densities(m, y[U], y[FN], y[FP])
            u0 = -(efm + phi) / self.Vt
            n0, p0 = self.densities(m, u0, efm / self.Vt, efm / self.Vt)
            r += [y[U] - u0,
                  (J0 * y[JN] + out * Q * c.Sn * (n - n0)) / (J0 + Q * c.Sn * n0),
                  (J0 * y[JP] - out * Q * c.Sp * (p - p0)) / (J0 + Q * c.Sp * p0)]
        for k in range(last):
            r += self.interface(k, B[6 * k:6 * k + 6], A[6 * k + 6:6 * k + 12])
        return np.array(r)

    def joined(self, k):
        """Homounión sin defectos: las dos capas se tocan sin emisión termoiónica."""
        a, b = self.m[k], self.m[k + 1]
        return abs(a["chi"] - b["chi"]) < 1e-9 and abs(a["Eg"] - b["Eg"]) < 1e-9 and not self.dev.interfaces[k]

    def interface(self, k, l, r):
        a, b, Vt = self.m[k], self.m[k + 1], self.Vt
        ka, kb = a["eps"] / a["d"], b["eps"] / b["d"]
        jump = (ka * l[SLOPE] - kb * r[SLOPE]) * Vt  # salto de eps E = carga de la interfaz
        if self.joined(k):
            return [l[U] - r[U], jump / (Vt * max(ka, kb)), l[FN] - r[FN], l[JN] - r[JN], l[FP] - r[FP], l[JP] - r[JP]]
        nl, pl = self.densities(a, l[U], l[FN], l[FP])
        nr, pr = self.densities(b, r[U], r[FN], r[FP])
        vn, vp = min(a["vn"], b["vn"]), min(a["vp"], b["vp"])
        eva, evb = -a["chi"] - a["Eg"], -b["chi"] - b["Eg"]
        capture = dict(nl=0.0, nr=0.0, pl=0.0, pr=0.0)
        sheet = 0.0
        for D in self.dev.interfaces[k]:  # Pauwels y Vanhoutte: un defecto, cuatro intercambios
            cn, cp, E = D.sigma_n * vn, D.sigma_p * vp, max(eva, evb) + D.Et
            n1l, n1r = a["Nc"] * np.exp((E + a["chi"]) / Vt), b["Nc"] * np.exp((E + b["chi"]) / Vt)
            p1l, p1r = a["Nv"] * np.exp((eva - E) / Vt), b["Nv"] * np.exp((evb - E) / Vt)
            f = (cn * (nl + nr) + cp * (p1l + p1r)) / (cn * (nl + nr + n1l + n1r) + cp * (pl + pr + p1l + p1r))
            capture["nl"] += D.Nt * cn * ((1 - f) * nl - f * n1l)
            capture["nr"] += D.Nt * cn * ((1 - f) * nr - f * n1r)
            capture["pl"] += D.Nt * cp * (f * pl - (1 - f) * p1l)
            capture["pr"] += D.Nt * cp * (f * pr - (1 - f) * p1r)
            empty, full = CHARGE[D.type]
            sheet += D.Nt * (empty * (1 - f) + full * f)
        # Emisión termoiónica sobre la banda más alta, con la vth de la capa más lenta.
        ul, ur = -l[U] - a["chi"] / Vt, -r[U] - b["chi"] / Vt
        top, bottom = max(ul, ur), min(ul - a["Eg"] / Vt, ur - b["Eg"] / Vt)
        An, Ap = min(a["vn"] * a["Nc"], b["vn"] * b["Nc"]), min(a["vp"] * a["Nv"], b["vp"] * b["Nv"])
        el, er = An * exp(l[FN] - top), An * exp(r[FN] - top)
        hl, hr = Ap * exp(bottom - l[FP]), Ap * exp(bottom - r[FP])
        se, sh = J0 + Q * max(el, er), J0 + Q * max(hl, hr)
        return [l[U] - r[U], (jump - Q * sheet) / (Vt * max(ka, kb)),
                (J0 * l[JN] + Q * (el - er + capture["nl"])) / se, (J0 * r[JN] + Q * (el - er - capture["nr"])) / se,
                (J0 * l[JP] - Q * (hl - hr + capture["pl"])) / sh, (J0 * r[JP] - Q * (hl - hr - capture["pr"])) / sh]

    # ---- punto de partida y solución

    def start(self, prof):
        """Perfiles de SIM1D pasados a estas incógnitas, en una malla común."""
        x, right, i0, parts = prof["x"], 0.0, 0, []
        for k, m in enumerate(self.m):
            right += m["d"]
            i1 = len(x) - 1 if k == len(self.m) - 1 else int(np.argmin(abs(x - right)))
            s = slice(i0, i1 + 1)
            parts.append((s, (x[s] - x[i0]) / (x[i1] - x[i0])))
            i0 = i1 if k < len(self.m) - 1 and self.joined(k) else i1 + 1
        xi = np.unique(np.concatenate([g for _, g in parts]))
        xi = xi[np.append(True, np.diff(xi) > 1e-8)]  # dos nodos casi iguales arruinan el cálculo por redondeo
        xi[-1] = 1.0
        Y = np.zeros((6 * len(self.m), len(xi)))
        for k, (m, (s, g)) in enumerate(zip(self.m, parts)):
            u = -(prof["Ec"][s] + m["chi"]) / self.Vt
            for i, y in ((U, u), (SLOPE, np.gradient(u, g)), (FN, prof["EFn"][s] / self.Vt), (JN, prof["Jn"][s] / J0),
                         (FP, prof["EFp"][s] / self.Vt), (JP, prof["Jp"][s] / J0)):
                Y[6 * k + i] = np.interp(xi, g, y)
        return xi, Y

    def solve(self, V, prof, tol=1e-5, max_nodes=8000):
        """Corriente [A/cm^2] a un voltaje V, o None si solve_bvp no converge."""
        forward_left = self.phi[0] >= self.phi[1]
        self.ef = (-V, 0.0) if forward_left else (0.0, -V)
        xi, Y = self.start(prof)
        with np.errstate(all="ignore"):
            for t in (max(tol, 1e-4), tol):
                r = solve_bvp(self.rhs, self.bc, xi, Y, tol=t, max_nodes=max_nodes)
                if r.status:
                    return None
                xi, Y = r.x, r.y
        J = J0 * (Y[-6 + JN, -1] + Y[-6 + JP, -1])
        return J if forward_left else -J


def compare(dev, T, V, light=None, tol=1e-5):
    """(corriente de SIM1D, corriente independiente) en A/cm^2."""
    s = _core.Solver(dev.to_core(T))
    s.solve_equilibrium()
    if light is not None:
        s.set_illumination(light)
    s.solve(float(V))
    return s.current(), Problem(dev, T, light).solve(float(V), s.profile(), tol)


def random_device(rng):
    """Celda n-i-p o p-i-n verosímil de 2 a 5 capas, con todos los mecanismos que modela SIM1D."""
    def log(a, b):
        return 10 ** rng.uniform(np.log10(a), np.log10(b))

    def defects(lo, hi, Eg):
        return [Defect(str(rng.choice(list(CHARGE))), log(lo, hi), rng.uniform(0.3, Eg - 0.3), log(1e-17, 1e-14), log(1e-17, 1e-14))
                for _ in range(rng.integers(0, 3))]

    Eg, chi = rng.uniform(1.0, 1.8), rng.uniform(3.7, 4.3)
    layers = []
    for k in range(rng.integers(2, 6)):
        side = rng.choice(["n", "p"]) if k else "abs"
        gap = Eg if side == "abs" else Eg + rng.uniform(0.0, 1.2)
        x = chi + (0.0 if side == "abs" else rng.uniform(-0.15, 0.25) if side == "n" else Eg - gap + rng.uniform(-0.2, 0.2))
        dop = log(1e13, 1e16) if side == "abs" else log(1e16, 3e18)
        layers.append((side, Layer(
            f"{side}{k}", log(0.3, 1.5) if side == "abs" else log(0.03, 0.3), Eg=gap, chi=x, eps=rng.uniform(3, 15), Nc=log(1e18, 2e19), Nv=log(1e18, 2e19),
            mu_n=log(0.5, 200), mu_p=log(0.5, 200), Nd=dop if side == "n" else 0.0, Na=dop if side != "n" else 0.0, B_rad=log(1e-12, 1e-9),
            Cn_auger=log(1e-31, 1e-28), Cp_auger=log(1e-31, 1e-28), defects=defects(1e13, 1e16, gap))))
    order = [L for s, L in layers if s == "n"] + [L for s, L in layers if s == "abs"] + [L for s, L in layers if s == "p"]
    if rng.random() < 0.5:
        order.reverse()
    dev = Device("azar", order, [defects(1e8, 1e11, 1.0) for _ in order[1:]])
    light = _core.Illumination()
    light.flux, light.from_left = [1e17, 1e17], bool(rng.random() < 0.5)
    light.alpha = [[log(1e3, 1e5) if L.Eg == Eg else 0.0, log(1e2, 1e5)] for L in order]
    return dev, rng.uniform(250, 400), light


def report(name, dev, T, voltages, light, tol=1e-5):
    for V in voltages:
        a, b = compare(dev, T, V, light, tol)
        text = "sin convergencia en solve_bvp" if b is None else f"independiente {1e3 * b:+11.6f}  diferencia {1e3 * (a - b):+.6f} mA/cm2"
        print(f"{name}  V = {V:.2f}  SIM1D {1e3 * a:+11.6f}  {text}", flush=True)


def _article(index):
    from articles import cells
    from scaps_run import conditions, illumination
    from sim1d import optics

    c = cells()[index]
    dev, T, wl, flux = conditions(c.device)
    Voc = c.published[0] if c.published[0] == c.published[0] else 0.6
    light = illumination(flux, [optics.alpha_for(L.absorption, wl, L.Eg) for L in dev.layers])
    report(f"{index:2d} {c.article:14s} {c.name:26s}", dev, T, (0.0, 0.8 * Voc), light, 1e-4)


if __name__ == "__main__":
    if sys.argv[1:] == ["articulos"]:
        with ProcessPoolExecutor() as pool:
            list(pool.map(_article, range(65)))
    else:
        seed, count = (int(a) for a in (sys.argv[1:] + ["0", "10"][len(sys.argv) - 1:]))
        for i in range(count):
            dev, T, light = random_device(np.random.default_rng([seed, i]))
            report(f"{seed}-{i:02d}  {len(dev.layers)} capas  {T:.0f} K", dev, T, (0.0, 0.5), light)
