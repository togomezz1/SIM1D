"""Gráficas de las opciones físicas y numéricas: gap, estadística, composición gradual, túnel, interferencia,
circuito externo, capacitancia, tiempo e iones. Se hacen con graficas.py."""

from __future__ import annotations

import copy
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from estilo import (AMBAR, FONDO, GRIS, HERE, KB, MORADO, NARANJA, RAMPA, TINTA, TURQUESA, bands, expand, figure, fine_mesh,
                    layer_axis, metrics, panel, save, solver)
from sim1d import Contact, Defect, Device, Layer, Level, _core, load_example, optics, run
from sim1d.model import Interface, OpticalLayer

DASH, DOTS = (0, (4, 2)), (0, (2, 2))


# ------------------------------------------------------------------------ física

SILICON = dict(varshni_a=4.73e-4, varshni_b=636.0, bgn_energy=6.92e-3)


def fermi_half(eta):
    x = np.linspace(0.0, 12.0, 4001)
    y = x * x / (1 + np.exp(x * x - np.asarray(eta)[..., None]))
    return 4 / np.sqrt(np.pi) * np.sum(0.5 * (y[..., 1:] + y[..., :-1]), axis=-1) * (x[1] - x[0])


def correcciones():
    """Gap del silicio según la temperatura y el dopaje, y estadística de Fermi-Dirac."""
    fig, (a, b, c) = figure(1, 3, height=5.6)
    T = np.linspace(0, 500, 201)
    a.plot(T, [1.12 + Layer(**SILICON).gap_change(t)[0] for t in T], color=MORADO)
    a.axhline(1.12, color=GRIS, lw=1.0, ls=DASH)
    a.plot(300, 1.12, "o", color=MORADO, ms=5.5, mec="white", mew=1.2)
    a.text(12, 1.113, "sin la opción", fontsize=8, color=GRIS, va="top")
    a.set(xlabel="Temperatura (K)", ylabel="$E_g$ del silicio (eV)", xlim=(0, 500), ylim=(1.05, 1.18))
    panel(a, "a", "Gap y temperatura")
    N = np.logspace(15, 21, 121)
    b.semilogx(N, [1e3 * Layer(Nd=n, **SILICON).gap_change(300)[1] for n in N], color=MORADO)
    b.set(xlabel="Dopaje (cm$^{-3}$)", ylabel="Estrechamiento del gap (meV)", xlim=(1e15, 1e21), ylim=(0, 140), xticks=[1e15, 1e17, 1e19, 1e21])
    panel(b, "b", "Gap y dopaje")
    eta = np.linspace(-6, 12, 181)
    c.semilogy(eta, np.exp(eta), color=NARANJA, ls=DASH, lw=1.2, label="Boltzmann")
    c.semilogy(eta, fermi_half(eta), color=MORADO, label="Fermi–Dirac")
    c.axvline(0, color=GRIS, lw=0.7, ls=DOTS)
    c.text(-0.4, 25, "borde de\nla banda", fontsize=7.5, color=GRIS, ha="right", linespacing=1.2)
    c.legend(loc="lower right", handlelength=1.4)
    c.set(xlabel=r"$(E_{Fn}-E_C)/k_BT$", ylabel="$n/N_C$", xlim=(-6, 12), ylim=(2e-3, 200), xticks=[-6, 0, 6, 12])
    panel(c, "c", "Estadística")
    save(fig, "correcciones")
    x = np.array([-3.0, -2.0, 0.0, 5.0])
    shift = [Layer(Nd=n, **SILICON).gap_change(300)[1] * 1e3 for n in (1e17, 1e18, 1e19, 1e20, 1e21)]
    return (f"correcciones: Eg(250)={1.12 + Layer(**SILICON).gap_change(250)[0]:.4f}, Eg(350)={1.12 + Layer(**SILICON).gap_change(350)[0]:.4f}; "
            f"estrechamiento 1e17..1e21 (meV) {np.round(shift, 1)}; F(eta)/exp(eta) en {x}: {np.round(fermi_half(x) / np.exp(x), 4)}")


def distribuciones():
    """Las cuatro distribuciones de defectos y los niveles con que las representa el cálculo."""
    Eg, fig_ax = 1.5, figure(height=5.2, width=15.0)
    fig, ax = fig_ax
    shapes = {"uniform": (np.ones_like, -0.5, 0.5, 1.0), "gauss": (lambda z: np.exp(-z * z), -3, 3, np.sqrt(np.pi)),
              "cb_tail": (np.exp, -7, 0, 1.0), "vb_tail": (lambda z: np.exp(-z), 0, 7, 1.0)}
    cases = (("vb_tail", 0.0, 0.04, 1e15, "cola hacia $E_V$", 0.155, 1.6), ("gauss", 0.55, 0.06, 1e15, "gaussiana", 0.55, 1.12),
             ("uniform", 0.95, 0.24, 1e15, "niveles repartidos", 0.95, 0.60), ("cb_tail", Eg, 0.04, 1e15, "cola hacia $E_C$", 1.345, 1.6))
    count = []
    for shape, Et, w, Nt, name, x, y in cases:
        f, lo, hi, total = shapes[shape]
        z = np.linspace(lo, hi, 400)
        E, g = Et + w * z, Nt / (total * w) * f(z) / 1e16
        ax.fill_between(E, g, color=FONDO, lw=0, zorder=1)
        ax.plot(E, g, color=MORADO, lw=1.3)
        if shape in ("uniform", "cb_tail", "vb_tail"):
            for k in {"uniform": (0, -1), "cb_tail": (-1,), "vb_tail": (0,)}[shape]:
                ax.plot([E[k]] * 2, [0, g[k]], color=MORADO, lw=1.3)
        levels = Defect("neutral", Nt, Et, distribution=shape, width=w).levels(Eg)
        at = np.array([e for e, _ in levels])
        ax.plot(at, Nt / (total * w) * f((at - Et) / w) / 1e16, "o", ms=3.6, mfc="white", mec=NARANJA, mew=1.1, zorder=4)
        ax.text(x, y, name, ha="center", fontsize=8.5)
        count.append(f"{shape}: {len(levels)} niveles, suma {sum(n for _, n in levels) / Nt:.6f}")
    ax.set(xlabel="Energía sobre la banda de valencia (eV)", ylabel="Defectos ($10^{16}$ cm$^{-3}$ eV$^{-1}$)", xlim=(0, Eg), ylim=(0, 2.7))
    ax.grid(axis="x", visible=False)
    save(fig, "distribuciones")
    return "distribuciones: " + "; ".join(count)


def _collection(device, cond):
    """Probabilidad de que se recoja un par creado a cada profundidad de la última capa: la eficiencia cuántica de un punto."""
    s = solver(device, cond)
    s.solve(0.0)
    layer, x0, _ = s.half_boxes()
    first = np.flatnonzero(layer == len(device.layers) - 1)[::2]  # la primera mitad de cada intervalo: un valor por nodo
    probe = np.zeros((len(first), len(layer)))
    probe[np.arange(len(first)), first] = 1.0
    return x0[first], np.array(s.quantum_efficiency(probe.ravel()))


def gradual():
    """Una capa CIGS cuyo gap crece hacia atrás: el campo que solo sienten los electrones y lo que se gana con él."""
    device, cond = load_example("cigs_gradual")
    k = len(device.layers) - 1
    back = copy.deepcopy(device)
    flat = copy.deepcopy(device)
    flat.layers[k].grading = None
    back.layers[k].grading.profile = [[0.0, 0.0], [0.2, 0.0], [1.0, 0.94]]
    front = sum(L.thickness_um for L in device.layers[:k])
    fig, (a, b) = figure(1, 2, height=6.2)
    s = solver(back, cond, light=False, mesh=fine_mesh())
    p = s.profile()
    x = p["x"] * 1e4 - front
    a.plot(x, p["Ec"], color=MORADO)
    a.plot(x, p["Ev"], color=NARANJA)
    a.axhline(0, color=GRIS, lw=1.0, ls=DASH)
    a.text(2.93, 0.05, "$E_F$", fontsize=8.5, color=GRIS, ha="right")
    a.text(0.45, 0.95, "$E_C$", fontsize=8.5)
    a.text(0.45, -0.42, "$E_V$", fontsize=8.5)
    a.annotate("", (1.15, 1.2), (2.35, 1.62), arrowprops={"arrowstyle": "-|>", "color": TINTA, "lw": 1.0})
    a.plot(2.42, 1.645, "o", color=MORADO, ms=5)
    a.text(1.78, 1.5, "campo que solo\nsienten los electrones", fontsize=8, ha="right", linespacing=1.2)
    a.set(xlabel="Profundidad en el CIGS (µm)", ylabel="Energía (eV)", xlim=(-0.25, 3.0), ylim=(-1.6, 2.0))
    panel(a, "a", "Bandas en equilibrio")
    out = []
    for d, color, name, style in ((back, MORADO, "gap creciente hacia atrás", "-"), (flat, NARANJA, "gap uniforme", DASH)):
        x, prob = _collection(d, cond)
        b.plot(x * 1e4, 100 * prob, color=color, ls=style, label=name)
        out.append(f"{name}: a 1 y 2 um {np.interp([1e-4, 2e-4], x, 100 * prob).round(1)}, {run(d, cond).metrics}")
    b.set(xlabel="Profundidad en el CIGS (µm)", ylabel="Portadores recogidos (%)", xlim=(0, 3), ylim=(0, 103))
    b.legend(loc="upper right")
    panel(b, "b", "Recolección según la profundidad")
    save(fig, "gradual")
    return "gradual: " + "; ".join(out)


def interferencia():
    """A dónde va la luz en la perovskita de ejemplo, y dónde crea los portadores."""
    device, cond = load_example("perovskita_iones")
    s = _core.Solver(device.to_core(cond.T))
    s.solve_equilibrium()
    wl = np.arange(300.0, 851.0, 2.0)
    light = optics.spread_light(device, cond, s, wl)
    layer, x0, x1 = s.half_boxes()
    part = lambda k: 100 * light.absorbed[:, layer == k].sum(axis=1)
    names = [L.name for L in device.layers]
    stack = [("perovskita", part(1), MORADO), (names[0], part(0), RAMPA[0]), ("ITO", 100 * light.parasitic[:, 1], AMBAR),
             ("vidrio", 100 * light.parasitic[:, 0], TURQUESA), ("oro", 100 * light.parasitic[:, 2], NARANJA), ("reflejada", 100 * light.reflected, "#d9d6e2")]
    fig, (a, b) = figure(1, 2, height=6.4)
    a.stackplot(wl, [y for _, y, _ in stack], colors=[c for *_, c in stack], lw=0.6, edgecolor="white")
    a.text(520, 40, "perovskita", color="white", ha="center", fontsize=9)
    a.text(826, 55, "reflejada", ha="center", va="center", rotation=90, fontsize=8.5)
    handles = [a.fill_between([0, 0], 0, 0, color=c) for *_, c in stack[1:5]]
    fig.legend(handles, ["TiO$_2$" if n.startswith("TiO") else n for n, *_ in stack[1:5]], loc="outside lower left", ncol=4, handlelength=1.0, columnspacing=1.2)
    a.set(xlabel="Longitud de onda (nm)", ylabel="Fotones incidentes (%)", xlim=(300, 850), ylim=(0, 100))
    a.grid(False)
    panel(a, "a", "A dónde va cada fotón")
    plain = copy.deepcopy(cond)
    plain.interference, plain.reflectance = False, 0.0
    mine = layer == 1
    x = 0.5 * (x0 + x1)[mine] * 1e4
    out = []
    for c, color, style, name in ((cond, MORADO, "-", "con interferencia"), (plain, NARANJA, DASH, "Beer–Lambert")):
        g = optics.solar_generation(device, c, s)
        b.plot(x, g[mine] / (x1 - x0)[mine] / 1e21, color=color, ls=style, label=name)
        out.append(f"{name}: {1e3 * optics.Q * g.sum():.2f} mA/cm2")
    b.set(xlabel="Profundidad en la perovskita (µm)", ylabel="Generación ($10^{21}$ cm$^{-3}$ s$^{-1}$)", xlim=(0, 0.4), ylim=(0, None))
    b.legend(loc="upper right")
    panel(b, "b", "Dónde se crean los portadores")
    save(fig, "interferencia")
    flux = optics.photon_flux(wl)
    return "interferencia: " + "; ".join(out) + "; mA/cm2 de 300 a 850 nm: " + ", ".join(f"{n} {10 * optics.Q * (flux @ y):.2f}" for n, y, _ in stack)


# ---------------------------------------------------------------------- ejemplos

def _curve(job):
    device, cond, V = job
    s = solver(device, cond)
    s.set_external(cond.Rs, 1 / cond.Rsh if cond.Rsh else 0.0)
    J = []
    for v in V:
        s.solve(float(v))
        J.append(1e3 * s.current())
    return np.array(J)


def resistencias():
    device, cond = load_example("perovskita_nip")
    V = np.arange(0.0, 1.161, 0.02)
    series, shunt = [(0, 0), (2, 0), (5, 0), (10, 0)], [(0, 0), (0, 2000), (0, 500), (0, 200)]
    jobs = []
    for Rs, Rsh in series + shunt:
        c = copy.deepcopy(cond)
        c.Rs, c.Rsh = Rs, Rsh
        jobs.append((device, c))
    with ProcessPoolExecutor() as pool:
        curves = list(pool.map(_curve, [(*j, V) for j in jobs]))
        M = list(pool.map(metrics, jobs))
    fig, axes = figure(1, 2, height=6.2, sharey=True)
    colors = (RAMPA[4], RAMPA[3], RAMPA[1], NARANJA)
    for ax, letter, title, k, unit in ((axes[0], "a", "Resistencia en serie", 0, "$R_s$"), (axes[1], "b", "Resistencia en paralelo", 4, "$R_{sh}$")):
        ax.axhline(0, color=GRIS, lw=0.8)
        for i in range(4):
            R = (series + shunt)[k + i][0 if k == 0 else 1]
            ax.plot(V, curves[k + i], color=colors[i], label=("0" if k == 0 else "sin fugas") if i == 0 else f"{R}")
        ax.set(xlabel="Voltaje (V)", xlim=(0, 1.16), ylim=(-26, 14))
        ax.legend(title=unit + r" ($\Omega\,$cm$^2$)", title_fontsize=8, loc="upper left")
        panel(ax, letter, title)
    axes[0].set_ylabel("Densidad de corriente (mA/cm²)")
    save(fig, "resistencias")
    return "resistencias: " + "; ".join(f"Rs {a} Rsh {b}: Voc {m[0]:.4f} Jsc {m[1]:.2f} FF {m[2]:.1f} eta {m[3]:.2f}" for (a, b), m in zip(series + shunt, M))


def _emitter(job):
    N, full = job
    device, cond = load_example("silicio_homounion")
    device.layers[0].Nd = N
    if full:
        for L in device.layers:
            for key, value in SILICON.items():
                setattr(L, key, value)
        cond.fermi_dirac = True
    return metrics((device, cond))


def emisor():
    """Un emisor de silicio cada vez más dopado, con y sin el estrechamiento del gap y la estadística de Fermi-Dirac."""
    N = np.logspace(18, 20.5, 11)
    with ProcessPoolExecutor() as pool:
        M = np.array(list(pool.map(_emitter, [(n, full) for full in (False, True) for n in N]))).reshape(2, len(N), 4)
    fig, axes = figure(1, 3, height=5.6)
    for ax, k, letter, title, label in zip(axes, (0, 1, 3), "abc", ("Voltaje", "Corriente", "Eficiencia"), ("$V_{oc}$ (V)", "$J_{sc}$ (mA/cm²)", "$\\eta$ (%)")):
        ax.semilogx(N, M[0, :, k], "s--", ms=3.4, lw=1.1, color=NARANJA, mfc="white", mew=1.1, label="sin las opciones")
        ax.semilogx(N, M[1, :, k], "o-", ms=3.4, lw=1.3, color=MORADO, label="con las opciones")
        ax.set(xlabel="Dopaje del emisor (cm$^{-3}$)", ylabel=label, xticks=[1e18, 1e19, 1e20])
        ax.minorticks_off()
        panel(ax, letter, title)
    axes[1].legend(loc="lower left")
    save(fig, "emisor")
    return "emisor: " + "; ".join(f"{n:.1e}: " + " | ".join(f"{M[i, j, 0]:.4f} {M[i, j, 1]:.2f} {M[i, j, 3]:.2f}" for i in (0, 1)) for j, n in enumerate(N))


def _coated(d_nm):
    device, cond = load_example("silicio_homounion")
    cond.interference = True
    device.left_optics = [OpticalLayer("Si3N4", d_nm * 1e-3, "Si3N4")] if d_nm else []
    device.right_optics = [OpticalLayer("Al", 1.0, "Al")]
    s = _core.Solver(device.to_core(cond.T))
    s.solve_equilibrium()
    wl = np.arange(300.0, 1201.0, 5.0)
    return (*metrics((device, cond)), wl, 100 * optics.spread_light(device, cond, s, wl).reflected)


def antirreflejo():
    d = np.array([0, 20, 35, 50, 60, 70, 75, 80, 90, 100, 115, 130, 150], dtype=float)
    with ProcessPoolExecutor() as pool:
        R = list(pool.map(_coated, d))
    fig, (a, b) = figure(1, 2, height=6.0)
    for x, color, style, name in ((0.0, NARANJA, DASH, "silicio desnudo"), (75.0, MORADO, "-", "con 75 nm de Si$_3$N$_4$")):
        r = R[list(d).index(x)]
        a.plot(r[4], r[5], color=color, ls=style, label=name)
    a.set(xlabel="Longitud de onda (nm)", ylabel="Luz reflejada (%)", xlim=(300, 1200), ylim=(0, 100))
    a.legend(loc="upper center")
    panel(a, "a", "Reflectancia")
    J = np.array([r[1] for r in R])
    b.plot(d, J, "o-", color=MORADO, ms=4, lw=1.3)
    b.set(xlabel="Espesor del Si$_3$N$_4$ (nm)", ylabel="$J_{sc}$ (mA/cm²)", xlim=(-4, 154))
    panel(b, "b", "Corriente de la celda")
    save(fig, "antirreflejo")
    return "antirreflejo: " + "; ".join(f"{x:.0f} nm: Jsc {r[1]:.2f}, eta {r[3]:.2f}" for x, r in zip(d, R)) + f"; mínimo de R con 75 nm {R[6][5].min():.2f} % a {R[6][4][R[6][5].argmin()]:.0f} nm"


def _cigs(front, back, notch, Eg=1.04):
    """El CIGS del ejemplo con otro perfil: cuánto sube el gap [eV] hacia cada lado de un mínimo a `notch` micras del CdS."""
    device, cond = load_example("cigs_gradual")
    L = device.layers[-1]
    L.Eg, L.chi = Eg, 4.61 - (Eg - 1.04)
    top = max(front, back)
    if top:
        L.grading.profile = [[0.0, front / top], [notch / L.thickness_um, 0.0], [1.0, back / top]]
        L.grading.end.update(Eg=Eg + top, chi=L.chi - top)
    else:
        L.grading = None
    return device, cond


def cigs():
    cases = (("uniforme, 1.04 eV", _cigs(0, 0, 0), RAMPA[0], DASH), ("uniforme, 1.30 eV", _cigs(0, 0, 0, 1.30), GRIS, DASH),
             ("creciente hacia atrás", _cigs(0, 0.6, 0.18), RAMPA[1], "-"), ("doble gradiente", _cigs(0.3, 0.6, 0.18), RAMPA[4], "-"))
    notch = np.array([0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0])
    V = np.arange(0.0, 0.8001, 0.01)
    with ProcessPoolExecutor() as pool:
        curves = list(pool.map(_curve, [(*job, V) for _, job, *_ in cases]))
        M = list(pool.map(metrics, [job for _, job, *_ in cases]))
        N = np.array(list(pool.map(metrics, [_cigs(0.3, 0.6, x) for x in notch])))
    fig, (a, b, c) = figure(1, 3, height=6.4)
    for (name, (device, _), color, style), J in zip(cases, curves):
        L = device.layers[-1]
        at = L.positions() if L.grading else np.array([0.0, 1.0])
        a.plot(3 * at, [L.at(x).Eg for x in at], color=color, ls=style, lw=3.6 if color == RAMPA[1] else 1.6, label=name)
        b.plot(V, J, color=color, ls=style)
    a.set(xlabel="Profundidad en el CIGS (µm)", ylabel="Gap (eV)", xlim=(0, 3), ylim=(1.0, 1.7))
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncol=4, columnspacing=1.4)
    panel(a, "a", "Cuatro perfiles")
    b.axhline(0, color=GRIS, lw=0.8)
    b.set(xlabel="Voltaje (V)", ylabel="Corriente (mA/cm²)", xlim=(0, 0.8), ylim=(-42, 10))
    panel(b, "b", "Curva J-V")
    c.plot(notch, N[:, 3], "o-", color=RAMPA[4], ms=3.6, lw=1.3)
    c.set(xlabel="Profundidad del mínimo (µm)", ylabel="Eficiencia (%)", xlim=(0, 1.03), ylim=(10, 18))
    panel(c, "c", "Lugar del mínimo")
    save(fig, "cigs")
    return "cigs: " + "; ".join(f"{name}: {m[0]:.4f} V {m[1]:.2f} {m[2]:.2f} {m[3]:.2f}" for (name, *_), m in zip(cases, M)) + \
        " || mínimo: " + "; ".join(f"{x:g}: {m[0]:.3f} {m[1]:.1f} {m[2]:.1f} {m[3]:.2f}" for x, m in zip(notch, N))


def _tandem(N):
    device, cond = load_example("tandem_perovskita_silicio")
    device.layers[3].Na = device.layers[4].Nd = N
    return device, cond


def _tandem_curve(job):
    N, V = job
    s = _tandem_solver(*_tandem(N))
    J = []
    for v in V:
        s.solve(float(v))
        J.append(1e3 * s.current())
    return np.array(J)


def _tandem_solver(device, cond):
    s = _core.Solver(device.to_core(cond.T, cond.fermi_dirac))
    s.solve_equilibrium()
    s.set_generation(optics.solar_generation(device, cond, s))
    return s


def _cell_alone(job):
    """Una de las celdas del tándem por separado, con la luz que le llega cuando está adentro."""
    first, last, V = job
    device, cond = load_example("tandem_perovskita_silicio")
    wl = optics.SOLAR_NM
    above = sum(optics.layer_alpha(L, wl, np.array([0.5]), cond.T)[:, 0] * L.thickness_um * 1e-4 for L in device.layers[:first]) if first else 0.0
    part = Device("parte", device.layers[first:last], device.interfaces[first:last - 1], device.left if not first else Contact(), device.right if last == len(device.layers) else Contact())
    s = _core.Solver(part.to_core(cond.T, cond.fermi_dirac))
    s.solve_equilibrium()
    layer, x0, x1 = s.half_boxes()
    alpha = np.zeros((len(wl), len(layer)))
    for k, L in enumerate(part.layers):
        mine = layer == k
        alpha[:, mine] = optics.layer_alpha(L, wl, np.full(mine.sum(), 0.5), cond.T)
    flux = optics.photon_flux(wl) * (1 - cond.reflectance) * np.exp(-above)
    s.set_generation(flux @ optics.beer_lambert(alpha * (x1 - x0)))
    J = []
    for v in V:
        s.solve(float(v))
        J.append(1e3 * s.current())
    return np.array(J)


def tandem_bandas():
    device, cond = load_example("tandem_perovskita_silicio")
    m = run(device, _quick(cond)).metrics
    s = _tandem_solver(device, cond)
    for v in np.arange(0.1, m.Vmp, 0.1):
        s.solve(float(v))
    s.solve(m.Vmp)
    p = s.profile()
    X, _, edges = expand(p["x"] * 1e4, device.layers)
    fig, ax = figure(height=7.0)
    bands(ax, X, p)
    layer_axis(ax, device.layers, edges, names=False)
    short = ("SnO$_2$", "perovskita", "capa de\nhuecos", "Si p++", "Si n++", "emisor\nn+", "base p", "BSF\np+")
    for k, name in enumerate(short):
        ax.text(k + 0.5, 1.02, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color=GRIS, linespacing=1.1)
    ax.set_xlabel("Posición (µm); cada capa con el mismo ancho")
    ax.legend(ncol=4, loc="lower left", columnspacing=1.0, handlelength=1.5)
    ax.set_ylim(-5.2, 2.6)
    save(fig, "tandem_bandas")
    i = np.flatnonzero(np.isclose(p["x"], sum(L.thickness_um for L in device.layers[:4]) * 1e-4))
    F = np.abs(p["field"]).max()
    return f"tandem_bandas: {m}; campo en la unión túnel {np.abs(p['field'][i]).max():.3g} V/cm, máximo {F:.3g}"


def _quick(cond):
    c = copy.deepcopy(cond)
    c.compute_dark = c.compute_qe = c.compute_scan = c.compute_decay = c.compute_cv = c.compute_cf = False
    return c


def tandem():
    V = np.arange(0.0, 2.061, 0.02)
    N = np.array([1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 7, 10, 14, 20]) * 1e19
    with ProcessPoolExecutor() as pool:
        whole = pool.submit(_tandem_curve, (1e20, V))
        top, bottom = pool.map(_cell_alone, [(0, 4, V[V < 1.5]), (4, 8, V[V < 0.85])])
        M = np.array(list(pool.map(metrics, [_tandem(n) for n in N])))
        whole = whole.result()
    J = np.linspace(-18.5, 10, 40)
    total = np.interp(J, top, V[V < 1.5]) + np.interp(J, bottom, V[V < 0.85])
    fig, (a, b) = figure(1, 2, height=6.4)
    a.axhline(0, color=GRIS, lw=0.8)
    a.plot(V[V < 0.85], bottom, color=NARANJA)
    a.plot(V[V < 1.5], top, color=RAMPA[1])
    a.plot(V, whole, color=RAMPA[4])
    a.plot(total[::3], J[::3], "o", ms=4, mfc="white", mec=RAMPA[4], mew=1.1)
    for x, name in ((0.61, "silicio"), (1.31, "perovskita"), (1.86, "tándem")):
        a.text(x, 4, name, fontsize=8, ha="right")
    a.set(xlabel="Voltaje (V)", ylabel="Densidad de corriente (mA/cm²)", xlim=(0, 2.06), ylim=(-23, 14))
    panel(a, "a", "El tándem y sus dos celdas")
    b.semilogx(N, M[:, 3], "o-", color=RAMPA[4], ms=4, lw=1.3)
    b.set(xlabel="Dopaje de la unión túnel (cm$^{-3}$)", ylabel="Eficiencia (%)", ylim=(20, 34))
    b.text(1.7e19, 22.4, "bloquea", fontsize=8, ha="center")
    b.text(8.5e19, 31.0, "conduce", fontsize=8, ha="center")
    panel(b, "b", "¿Cuánto dopar la unión túnel?")
    save(fig, "tandem")
    return "tandem: " + "; ".join(f"{n:.1e}: {m[0]:.4f} V {m[1]:.2f} {m[2]:.2f} {m[3]:.2f}" for n, m in zip(N, M)) + \
        f"; sola arriba Jsc {-top[0]:.2f}, Voc {np.interp(0, top, V[V < 1.5]):.4f}; abajo Jsc {-bottom[0]:.2f}, Voc {np.interp(0, bottom, V[V < 0.85]):.4f}; suma {np.interp(0, J, total):.4f} V"


def _schottky(job):
    """Capacitancia del diodo del ejemplo a la temperatura T; la sección de captura baja en un factor `less`."""
    T, less, f = job
    device, cond = load_example("diodo_schottky")
    for d in device.layers[0].defects:
        d.sigma_n, d.sigma_p = d.sigma_n * less, d.sigma_p * less
    cond.T = T
    s = _core.Solver(device.to_core(T))
    s.refine(-0.5)
    s.solve(0.0)
    return np.array([s.admittance(2 * np.pi * x).imag / (2 * np.pi * x) for x in f]) * 1e9


def schottky():
    device, cond = load_example("diodo_schottky")
    cond.compute_dark = cond.compute_qe = False
    r = run(device, cond)
    L = device.layers[0]
    V, y = r.cv.x, r.cv.mott_schottky(L.eps)[0]
    line = r.cv.junction(L.eps, cond.T)
    T = np.arange(260.0, 341.0, 20.0)
    f = np.geomspace(1e0, 1e8, 81)
    with ProcessPoolExecutor() as pool:
        C = list(pool.map(_schottky, [(t, 1.0, f) for t in T]))
    top = []
    for c in C:  # la frecuencia del escalón: el máximo de -dC/d(ln f), afinado con una parábola
        step = -np.gradient(c, np.log(f))
        k = step.argmax()
        p = np.polyfit(np.log(f[k - 2 : k + 3]), step[k - 2 : k + 3], 2)
        top.append(np.exp(-p[1] / (2 * p[0])))
    top = np.array(top)
    kT = KB * T
    slope, _ = np.polyfit(1 / kT, np.log(top / T**2), 1)
    fig, (a, b, c) = figure(1, 3, height=5.8)
    x = np.array([V.min(), line.intercept])
    a.plot(x, 1e-15 * line.slope * (x - line.intercept), color=NARANJA, lw=1.2, ls=DASH)
    a.plot(V, 1e-15 * y, "o", color=MORADO, ms=3)
    a.set(xlabel="Voltaje (V)", ylabel="$1/C^2$ (10$^{15}$ cm$^4$/F$^2$)", xlim=(-4.1, 0.9), ylim=(0, 6.4))
    panel(a, "a", "Recta de Mott–Schottky")
    for t, curve, color in zip(T, C, RAMPA):
        b.semilogx(f, curve, color=color, label=f"{t:.0f} K")
    b.set(xlabel="Frecuencia (Hz)", ylabel="Capacitancia (nF/cm²)", xlim=(1, 1e8), xticks=[1e0, 1e2, 1e4, 1e6, 1e8])
    b.minorticks_off()
    b.legend(loc="lower left", handlelength=1.3)
    panel(b, "b", "Capacitancia y frecuencia")
    c.semilogy(1e3 / T, top / T**2, "o", color=MORADO, ms=4)
    c.semilogy(1e3 / T, np.exp(np.polyval(np.polyfit(1e3 / T, np.log(top / T**2), 1), 1e3 / T)), color=NARANJA, lw=1.2, ls=DASH)
    c.set(xlabel="$1000/T$ (K$^{-1}$)", ylabel="$f/T^2$ (Hz/K$^2$)")
    c.set_yticks([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"])
    c.minorticks_off()
    panel(c, "c", "Gráfica de Arrhenius")
    save(fig, "schottky")
    return f"schottky: dopaje {line.doping:.4g}, potencial {line.built_in:.4f} V; escalones {top.round(1)}; energía {-slope:.4f} eV; " \
           f"C-f del ejemplo {r.cf.C[0]:.2f} a {r.cf.C[-1]:.2f}; C(-4) {r.cv.C[0]:.2f}, C(0) {np.interp(0, V, r.cv.C):.2f}"


def _scan_metrics(rate):
    device, cond = load_example("perovskita_iones")
    cond.compute_dark = cond.compute_qe = False
    cond.scan_rate = rate
    r = run(device, cond)
    return rate, r.scan.down.eta, r.scan.up.eta, r.metrics.eta


def histeresis():
    device, cond = load_example("perovskita_iones")
    cond.compute_dark = cond.compute_qe = False
    r = run(device, cond)
    rates = np.concatenate([np.geomspace(1e-4, 1e-2, 5), np.geomspace(1e-2, 3, 16)[1:], [10, 30, 100, 300, 1000]])
    # El campo a media perovskita en cada voltaje: en equilibrio, bajando y subiendo.
    s = solver(device, cond)
    s.set_ions_follow(True)
    middle = (device.layers[0].thickness_um + 0.5 * device.layers[1].thickness_um) * 1e-4
    V = np.arange(0.0, 1.2001, 0.02)

    def field():
        p = s.profile()
        return 1e-3 * np.interp(middle, p["x"], p["field"])

    F = [[], [], []]
    for v in V:
        s.solve(float(v))
        F[0].append(field())
    path = [(1, v) for v in V[::-1][1:]] + [(2, v) for v in V[1:]]
    F[1].append(F[0][-1])
    for k, v in path:
        if k == 2 and not F[2]:
            F[2].append(F[1][-1])
        s.evolve(0.02 / cond.scan_rate, float(v))
        F[k].append(field())
    with ProcessPoolExecutor() as pool:
        R = np.array(list(pool.map(_scan_metrics, rates)))
    fig, (a, b, c) = figure(1, 3, height=6.4)
    for ax in (a, b):
        ax.axhline(0, color=GRIS, lw=0.8)
    a.plot(r.V[: len(r.J_light)], r.J_light, color=GRIS, lw=1.2, ls=DASH, label="con los iones ya acomodados")
    a.plot(r.scan.V, r.scan.J_down, color=MORADO, label="bajando el voltaje")
    a.plot(r.scan.V, r.scan.J_up, color=NARANJA, label="subiéndolo")
    a.set(xlabel="Voltaje (V)", ylabel="Corriente (mA/cm²)", xlim=(0, 1.2), ylim=(-26, 8))
    panel(a, "a", "Barrido a 0.1 V/s")
    b.plot(V, F[0], color=GRIS, lw=1.2, ls=DASH)
    b.plot(V, F[1][::-1], color=MORADO)
    b.plot(V, F[2], color=NARANJA)
    b.set(xlabel="Voltaje (V)", ylabel="Campo (kV/cm)", xlim=(0, 1.2))
    panel(b, "b", "Campo en la perovskita")
    c.semilogx(R[:, 0], R[:, 1], "o-", ms=3, lw=1.3, color=MORADO)
    c.semilogx(R[:, 0], R[:, 2], "s-", ms=3, lw=1.3, color=NARANJA, mfc="white", mew=1.1)
    c.axhline(r.metrics.eta, color=GRIS, lw=1.2, ls=DASH)
    c.set(xlabel="Velocidad (V/s)", ylabel="Eficiencia (%)", xticks=[1e-4, 1e-2, 1, 1e2])
    c.minorticks_off()
    panel(c, "c", "Velocidad del barrido")
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncol=3, columnspacing=1.6)
    save(fig, "histeresis")
    return f"histeresis: estable {r.metrics}, bajando {r.scan.down}, subiendo {r.scan.up}; " + "; ".join(f"{x[0]:.1e}: {x[1]:.2f}/{x[2]:.2f}" for x in R) + \
        f"; campo a 0.8 V: {[round(float(np.interp(0.8, V, y)), 2) for y in (F[0], F[1][::-1], F[2])]}, a 0 V {[round(float(y[0]), 2) for y in (F[0], F[1][::-1], F[2])]}"


def _voltage_decay(tau):
    device, cond = load_example("silicio_homounion")
    device.layers[1].tau_n = device.layers[1].tau_p = tau
    cond.compute_dark = cond.compute_qe = False
    cond.compute_decay, cond.decay_time = True, 12 * tau
    r = run(device, cond)
    return r.decay.t, r.decay.y, r.decay.lifetime(cond.T), r.metrics.Voc


def decaimiento():
    """El voltaje de la celda de silicio al apagar la luz, y el tiempo de vida que se lee de él."""
    taus = (2e-5, 1e-4, 5e-4)
    with ProcessPoolExecutor() as pool:
        R = list(pool.map(_voltage_decay, taus))
    fig, (a, b) = figure(1, 2, height=6.0)
    out = []
    for tau, (t, V, life, Voc), color in zip(taus, R, (NARANJA, RAMPA[1], RAMPA[4])):
        name = f"{1e6 * tau:.0f} µs"
        a.semilogx(t, V, color=color, label=name)
        b.semilogy(V[2:-2], 1e6 * life[2:-2], color=color, label=name)
        b.axhline(1e6 * tau, color=color, lw=1.0, ls=DOTS)
        out.append(f"{name}: Voc {Voc:.4f}; vida aparente a 0.60, 0.55, 0.45 y 0.35 V: {[round(1e6 * float(np.interp(-v, -V, life)), 1) for v in (0.60, 0.55, 0.45, 0.35)]}")
    a.set(xlabel="Tiempo desde que se apaga la luz (s)", ylabel="Voltaje a circuito abierto (V)", xlim=(1e-8, 1e-2), ylim=(0.2, 0.7))
    a.legend(title="Tiempo de vida en la base", title_fontsize=8, loc="lower left")
    panel(a, "a", "Decaimiento del voltaje")
    b.set(xlabel="Voltaje (V)", ylabel="Tiempo de vida aparente (µs)", xlim=(0.7, 0.38), ylim=(5, 3000))
    panel(b, "b", "Lo que se lee de él")
    save(fig, "decaimiento")
    return "decaimiento: " + "; ".join(out)


# ---------------------------------------------------------------------- método numérico

def _shut(job):
    """Pasos y voltaje final de un decaimiento de 0.1 ms con una tolerancia dada."""
    tol, times = job
    device, cond = load_example("silicio_homounion")
    s = solver(device, cond)
    s.solve(0.65)
    s.evolve_open_circuit(1.0)
    s.set_dark()
    s.set_time_tolerance(tol)
    steps, before, start = [], 0.0, s.time_steps
    for t in times:
        s.evolve_open_circuit(t - before)
        steps.append(s.time_steps - start)
        before = t
    return np.array(steps), s.voltage()


def tiempo():
    times = np.geomspace(1e-13, 1e-2, 56)
    tol = np.array([0.4, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005])
    with ProcessPoolExecutor() as pool:
        long = pool.submit(_shut, (0.05, times))
        ends = list(pool.map(_shut, [(x, [1e-4]) for x in (0.0004, *tol)]))
        steps, _ = long.result()
    n = np.array([e[0][-1] for e in ends[1:]])
    error = np.abs(np.array([e[1] for e in ends[1:]]) - ends[0][1])
    fig, (a, b) = figure(1, 2, height=5.8)
    size = np.diff(times) / np.diff(steps)
    a.loglog(np.sqrt(times[1:] * times[:-1]), size, "o-", color=MORADO, ms=3, lw=1.2)
    a.loglog(times, 0.1 * times, color=GRIS, lw=1.0, ls=DOTS)
    a.text(3e-6, 2e-5, "un décimo del tiempo", fontsize=8, ha="right", color=GRIS)
    a.set(xlabel="Tiempo desde que se apaga la luz (s)", ylabel="Paso de tiempo (s)", xlim=(1e-13, 1e-2))
    panel(a, "a", "El paso crece con el tiempo")
    b.loglog(tol, error[4] * (tol / tol[4]) ** 2, color=NARANJA, lw=1.2, ls=DASH)
    b.loglog(tol, error, "o", color=MORADO, ms=4)
    for x, e, k in list(zip(tol, error, n))[::3]:
        b.annotate(f"{k} pasos", (x, e), xytext=(6, -9), textcoords="offset points", fontsize=8)
    b.set(xlabel="Tolerancia del paso", ylabel="Error del voltaje (V)", xlim=(3.5e-3, 1.5), ylim=(4e-8, 2e-3))
    panel(b, "b", "Error según la tolerancia")
    save(fig, "tiempo")
    return f"tiempo: {steps[-1]} pasos hasta {times[-1]:g} s; paso {size.min():.1e} a {size.max():.1e} s; " + "; ".join(f"tol {x:g}: {k} pasos, error {e:.1e}" for x, k, e in zip(tol, n, error)) + \
        f"; exponente con la tolerancia {np.polyfit(np.log(tol[2:]), np.log(error[2:]), 1)[0]:.2f}"


# ------------------------------------------------- defectos con varias cargas y túnel hacia ellos

def cargas():
    """Probabilidad de cada carga de un defecto anfótero según el nivel de Fermi."""
    import exact_laws_defects as laws
    d = Defect("amphoteric", 1e15, 0.45, more=[Level(0.65)])
    EF = np.linspace(0.2, 0.9, 281)
    P = np.array([laws.states(d, e) for e in EF])
    fig, ax = figure(height=5.0, width=6.9)
    for k, (name, color) in enumerate((("$D^+$", MORADO), ("$D^0$", GRIS), ("$D^-$", NARANJA))):
        ax.plot(EF, P[:, k], color=color)
        ax.text((0.27, 0.55, 0.83)[k], 1.06, name, color=color, ha="center", va="center", fontsize=9)
    for e in (0.45, 0.65):
        ax.axvline(e, color=GRIS, lw=0.7, ls=DOTS)
    ax.set(xlabel=r"Nivel de Fermi sobre $E_V$ (eV)", ylabel="Probabilidad", xlim=(0.2, 0.9), ylim=(0, 1.13), yticks=[0, 0.5, 1])
    ax.set_xticks([0.2, 0.45, 0.65, 0.9], ["0.2", "$E_1$ = 0.45", "$E_2$ = 0.65", "0.9"])
    save(fig, "cargas")
    return f"cargas: D0 llega a {P[:, 1].max():.3f}; donde D+ y D0 se igualan, E_F = {np.interp(0, P[:, 1] - P[:, 0], EF):.3f} eV"


SLOW, FAST = 1e-17, 1e-13


def _amphoteric(kind):
    device, cond = load_example("cigs_gradual")
    layer = device.layers[-1]
    layer.grading, layer.tau_n, layer.tau_p = None, 0.0, 0.0
    layer.defects = {"sin": [], "anfótero": [Defect("amphoteric", 1e15, 0.45, SLOW, FAST, more=[Level(0.65, FAST, SLOW)])],
                     "pareja": [Defect("donor", 1e15, 0.45, SLOW, FAST), Defect("acceptor", 1e15, 0.65, FAST, SLOW)]}[kind]
    cond.compute_dark, cond.v_step = False, 0.01
    r = run(device, cond)
    return r.V[:len(r.J_light)], r.J_light, r.wavelength, r.eqe, r.metrics


def anfotero():
    """Un defecto anfótero no equivale a un donor y un aceptor: CIGS uniforme de 1.04 eV."""
    with ProcessPoolExecutor() as pool:
        out = dict(zip(("sin", "anfótero", "pareja"), pool.map(_amphoteric, ("sin", "anfótero", "pareja"))))
    fig, (a, b) = figure(1, 2, height=5.8)
    for kind, color, ls, name in (("anfótero", MORADO, "-", "un defecto anfótero"), ("pareja", NARANJA, "-", "un donor y un aceptor"), ("sin", GRIS, DASH, "sin defectos")):
        V, J, wl, qe, m = out[kind]
        a.plot(V, J, color=color, ls=ls, lw=1.2 if kind == "sin" else 1.6, label=name)
        b.plot(wl, qe, color=color, ls=ls, lw=1.2 if kind == "sin" else 1.6)
    a.axhline(0, color=GRIS, lw=0.8)
    a.set(xlabel="Voltaje (V)", ylabel="Densidad de corriente (mA/cm²)", xlim=(0, 0.65), ylim=(-43, 10))
    a.legend(loc="upper left", bbox_to_anchor=(0.02, 0.86))
    panel(a, "a", "Curva J-V")
    b.set(xlabel="Longitud de onda (nm)", ylabel="EQE (%)", xlim=(300, 1200), ylim=(0, 100))
    panel(b, "b", "Eficiencia cuántica")
    save(fig, "anfotero")
    return "anfotero: " + "; ".join(f"{k}: Voc {o[4].Voc:.3f}, Jsc {o[4].Jsc:.2f}, FF {o[4].FF:.1f}, eta {o[4].eta:.2f}" for k, o in out.items())


def _reverse(job):
    """Corriente en inversa de la unión p-n, con 1e18 dopantes de cada lado."""
    T, tunnel, V = job
    device, _ = load_example("union_pn_didactica")
    device.layers[0].Na = device.layers[1].Nd = 1e18
    for layer in device.layers:
        layer.trap_tunnel, layer.mass_n, layer.mass_p = tunnel, 0.25, 0.25
    s = _core.Solver(device.to_core(T))
    s.solve_equilibrium()
    J = []
    for v in V:
        s.solve(-float(v))
        J.append(-s.current())
    p = s.profile()
    return np.array(J), abs(p["field"]).max()


def _doped_cdte(job):
    N, tunnel = job
    device, cond = load_example("cds_cdte")
    device.layers[2].Na = N
    device.interfaces[1] = Interface([Defect("neutral", 1e12, 0.75)], mass_n=0.2, mass_p=0.2, trap_tunnel=tunnel)
    return metrics((device, cond))


def fugas():
    """Túnel hacia los defectos: cuánto aumenta la captura, corriente en inversa de un diodo y voltaje de una celda."""
    import exact_laws_defects as laws
    V, temperatures = np.r_[0.02, 0.05, np.arange(0.1, 3.01, 0.1)], (250.0, 300.0, 350.0)
    doping = np.geomspace(1e14, 1e17, 13)
    with ProcessPoolExecutor() as pool:
        J = list(pool.map(_reverse, [(T, on, V) for T in temperatures for on in (False, True)]))
        cell = np.array(list(pool.map(_doped_cdte, [(N, on) for on in (False, True) for N in doping]))).reshape(2, -1, 4)
    fig, (a, b, c) = figure(1, 3, height=6.0)
    F, colors = np.geomspace(1e4, 2e6, 81), (RAMPA[0], RAMPA[2], RAMPA[4])
    gain = {T: np.array([1 + laws.enhancement(0.56 / (KB * T), f, 0.25, KB * T) for f in F]) for T in temperatures}
    for T, color in zip(temperatures, colors):
        a.loglog(F, gain[T], color=color, label=f"{T:.0f} K")
    a.set(xlabel="Campo eléctrico (V/cm)", ylabel="Captura con túnel / sin túnel", xlim=(1e4, 2e6), ylim=(1, 1e6))
    a.legend(loc="upper left")
    panel(a, "a", "Aumento de la captura")
    for k, color in enumerate(colors):
        b.semilogy(-V, J[2 * k][0], color=color, ls=DASH, lw=1.2)
        b.semilogy(-V, J[2 * k + 1][0], color=color)
    for ls, name in (("-", "con túnel"), (DASH, "sin túnel")):
        b.plot([], [], color=GRIS, ls=ls, lw=1.2, label=name)
    b.legend(loc="upper right")
    b.set(xlabel="Voltaje (V)", ylabel="Corriente en inversa (A/cm²)", xlim=(-3, 0), ylim=(1e-11, 1e-1))
    panel(b, "b", "Diodo de silicio")
    c.semilogx(doping, cell[0, :, 0], color=GRIS, ls=DASH, lw=1.2, label="sin túnel")
    c.semilogx(doping, cell[1, :, 0], color=MORADO, label="con túnel")
    c.set(xlabel="Dopaje del CdTe (cm$^{-3}$)", ylabel="$V_{oc}$ (V)", xlim=(1e14, 1e17), ylim=(0.7, 0.9))
    c.legend(loc="lower left")
    panel(c, "c", "Celda de CdS/CdTe")
    save(fig, "fugas")
    k = np.argmin(abs(V - 1.0))
    return (f"fugas: a -1 V, sin y con túnel: {[f'{J[2 * i][0][k]:.2e} {J[2 * i + 1][0][k]:.2e}' for i in range(3)]}; campo {J[3][1]:.2e} V/cm a -3 V; "
            f"ganancia a 300 K con 1e5, 5e5 y 1e6 V/cm: {np.interp(np.log([1e5, 5e5, 1e6]), np.log(F), gain[300.0])}; "
            f"Voc {[(f'{n:.1e}', round(float(x), 4), round(float(y), 4)) for n, x, y in zip(doping, cell[0, :, 0], cell[1, :, 0])]}")


# ---------------------------------------------------------------------- validación

def _contact(job):
    N, V = job
    import exact_laws_steady as laws
    return laws.schottky_tunnel(N, True, V)


def val_opciones():
    import exact_laws_dynamic as moving
    import exact_laws_steady as laws

    cases = [(N, V) for N in (1e18, 1e19, 1e20) for V in (0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3)]
    with ProcessPoolExecutor() as pool:
        J = np.array(list(pool.map(_contact, cases))).reshape(3, -1, 2)
    fig, (a, b, c) = figure(1, 3, height=6.0)
    V = [v for _, v in cases[:7]]
    for k, (name, color) in enumerate(((r"$10^{18}$", RAMPA[0]), (r"$10^{19}$", RAMPA[2]), (r"$10^{20}$", RAMPA[4]))):
        a.semilogy(V, J[k, :, 0], color=color)
        a.text(0.06, 5 * J[k, 1, 0], name + (" cm$^{-3}$" if k == 2 else ""), fontsize=8, ha="center")
        a.semilogy(V, J[k, :, 1], "o", ms=3.6, mfc="white", mec=color, mew=1.1)
    a.set(xlabel="Voltaje (V)", ylabel="Corriente (A/cm²)", xlim=(0, 0.31), ylim=(1e-4, 1e7))
    panel(a, "a", "Túnel en un contacto")

    # Capacitancia por respuesta a la frecuencia y a partir del escalón de voltaje.
    f = np.geomspace(1e2, 1e10, 9)
    with ProcessPoolExecutor() as pool:
        C = np.array(list(pool.map(moving.step_response, f)))
    fine = np.geomspace(1e2, 1e10, 81)
    s = moving.schottky(1e16, [moving.Defect(**moving.TRAP)])
    s.refine(-1.0)
    s.solve(-1.0)
    b.semilogx(fine, [1e9 * s.admittance(2 * np.pi * x).imag / (2 * np.pi * x) for x in fine], color=MORADO)
    b.semilogx(f, 1e9 * C[:, 1], "o", ms=3.8, mfc="white", mec=NARANJA, mew=1.2)
    b.set(xlabel="Frecuencia (Hz)", ylabel="Capacitancia (nF/cm²)", xticks=[1e2, 1e4, 1e6, 1e8, 1e10])
    b.minorticks_off()
    panel(b, "b", "Frecuencia y tiempo")

    # Una lámina de índice 2.4 en el aire, entre 400 y 1000 nm.
    wl = np.linspace(400, 1000, 301)
    r = laws.glass(2.4)[0]
    F = 4 * r / (1 - r) ** 2
    worst = 0.0
    for d, color in ((200.0, RAMPA[1]), (600.0, RAMPA[4])):
        airy = F * np.sin(2 * np.pi * 2.4 * d / wl) ** 2 / (1 + F * np.sin(2 * np.pi * 2.4 * d / wl) ** 2)
        ours = laws.optical([laws.Layer("lámina", 1e-3 * d, refractive_index=2.4, **laws.CLEAR)], wl).reflected
        worst = max(worst, np.abs(ours - airy).max())
        c.plot(wl, 100 * airy, color=color, label=f"{d:.0f} nm")
        c.plot(wl[::15], 100 * ours[::15], "o", ms=3.6, mfc="white", mec=color, mew=1.1)
    c.set(xlabel="Longitud de onda (nm)", ylabel="Reflectancia (%)", xlim=(400, 1000), ylim=(0, 68))
    c.legend(loc="upper center", ncol=2)
    panel(c, "c", "Lámina delgada")
    save(fig, "val_opciones")
    return f"val_opciones: contacto, mayor diferencia {100 * np.abs(J[:, :, 1] / J[:, :, 0] - 1).max():.3f} %, de {J[0, 0, 0]:.2e} a {J.max():.2e} A/cm2; " \
           f"capacitancia, mayor diferencia {100 * np.abs(C[:, 1] / C[:, 0] - 1).max():.3f} %; lámina {worst:.1e}"


def _published(job):
    """Curvas de SIM1D para comparar con las publicadas."""
    kind, *a = job
    import commercial
    import commercial_tunnel as tunnel
    import setfos
    if kind == "silicio":
        return commercial.silicon_cell(*a)
    if kind == "cdte":
        return commercial.cdte(*a)
    if kind == "schottky":
        return commercial.schottky(*a)
    if kind == "barrera":
        T, on, V = a
        return tunnel.sweep(tunnel.solver(tunnel.barrier_device(T, on), T), V)
    if kind == "esaki":
        theirs, V = a
        s, J = tunnel.esaki(not theirs), []
        for v in V:
            s.solve(float(v))
            J.append(s.current() + (tunnel.sze(s.profile()) if theirs else 0.0))
        return np.array(J)
    if kind == "hurkx":
        T, V = a
        return tunnel.currents(tunnel.silicon_diode(T, True), V) / tunnel.currents(tunnel.silicon_diode(T, False), V)
    if kind == "pulsos":
        return setfos.two_pulses()
    if kind == "salto":
        return setfos.step(*a)
    s = setfos.solver(setfos.CELL_OHM)  # capacitancia, con luz o sin ella
    if a[0]:
        setfos.shine(s)
    s.solve(0.0)
    return setfos.capacitance(s, a[1])


OPEN = dict(ls="", mfc="white", mew=1.1)


def val_comerciales():
    """SIM1D frente a COMSOL, Sentaurus, SCAPS y Lumerical, con los resultados que ellos publican."""
    from commercial import DATA, table
    V, x, U = np.r_[0, np.linspace(0.3, 0.62, 65)], np.linspace(0.004, 0.26, 65), np.linspace(-1.2, -0.05, 24).round(4).tolist()
    W, D, temperatures = np.linspace(0, 0.0944, 60), np.linspace(0.1, 0.36, 14), (180.0, 200.0, 300.0)
    jobs = [("silicio", V, True), ("silicio", V, False), ("schottky", x), ("esaki", False, W), ("esaki", True, W),
            *[("cdte", p) for p in ("Sentaurus", "Sesame", "COMSOL", "SCAPS")],
            *[("barrera", T, on, U) for T in temperatures for on in (False, True)], *[("hurkx", T, D) for T in (300, 330, 360)]]
    with ProcessPoolExecutor() as pool:
        out = list(pool.map(_published, jobs))
    fig, ((a, b, c), (d, e, f)) = figure(2, 3, height=11.8)

    t = table(DATA / "comsol_silicon_iv.csv")
    a.plot(V, out[1], color=NARANJA, ls=DASH, lw=1.2, label="Boltzmann")
    a.plot(V, out[0], color=MORADO, label="Fermi–Dirac")
    a.plot(t["V"], t["J"], "o", ms=3.8, mec=TINTA, label="COMSOL", **OPEN)
    a.set(xlabel="Voltaje (V)", ylabel="Corriente (mA/cm²)", xlim=(0.35, 0.63), ylim=(-5, 38))
    a.legend(loc="lower left")
    panel(a, "a", "Celda de silicio")

    worst = {}
    for k, (name, color) in enumerate((("Sentaurus", MORADO), ("Sesame", TURQUESA), ("COMSOL", NARANJA), ("SCAPS", AMBAR))):
        v, theirs, ours = out[5 + k]
        b.plot(v, 1e3 * (ours - theirs), color=color, marker="o", ms=2.4, lw=1.3, label="SCAPS-1D" if name == "SCAPS" else name)
        worst[name] = np.abs(ours - theirs)[v <= 0.801].max()
    b.axhline(0, color=GRIS, lw=0.8)
    b.set(xlabel="Voltaje (V)", ylabel="SIM1D − programa (µA/cm²)", xlim=(0, 0.8), ylim=(-50, 25))
    b.legend(loc="lower left")
    panel(b, "b", "Celda de CdS/CdTe")

    t, m = table(DATA / "comsol_schottky.csv"), table(DATA / "crowell_1965.csv")
    c.semilogy(x, out[2], color=MORADO, label="SIM1D")
    c.semilogy(t["V"][::2], t["J"][::2], "o", ms=3.8, mec=TINTA, label="COMSOL", **OPEN)
    c.semilogy(m["V"], m["J"], "x", ms=4, color=NARANJA, mew=1.1, label="medido")
    c.set(xlabel="Voltaje (V)", ylabel="Corriente (A/cm²)", xlim=(0, 0.26), ylim=(1e-5, 2))
    c.legend(loc="upper left")
    panel(c, "c", "Tungsteno sobre silicio")

    for k, (T, color) in enumerate(zip(temperatures, (RAMPA[0], RAMPA[2], RAMPA[4]))):
        t = table(DATA / "comsol_tunnelling.csv", T=T)
        t = t[t["V"] < 0]
        for on, ls, mark in ((0, DASH, "s"), (1, "-", "o")):
            d.semilogy(U, -out[9 + 2 * k + on], color=color, ls=ls, lw=1.6 if on else 1.2, label=f"{T:.0f} K" if on else None)
            d.semilogy(t["V"][::2], -t["con" if on else "sin"][::2], mark, ms=3.4, mec=color, **OPEN)
    d.set(xlabel="Voltaje (V)", ylabel="Corriente en inversa (A/cm²)", xlim=(-1.25, 0), ylim=(0.1, 3e5))
    d.legend(loc="upper right", handlelength=1.2, borderaxespad=0.1)
    panel(d, "d", "Barrera de AlGaAs")

    t = table(DATA / "comsol_tunnel_diode.csv")
    e.plot(1e3 * W, out[4] / out[4].max(), color=NARANJA, ls=DASH, lw=1.2, label="su fórmula")
    e.plot(1e3 * W, out[3] / out[3].max(), color=MORADO, label="SIM1D")
    e.plot(1e3 * t["V"], t["J"] / t["J"].max(), "o", ms=3.8, mec=TINTA, label="COMSOL", **OPEN)
    e.set(xlabel="Voltaje (mV)", ylabel="Corriente / máximo", xlim=(0, 95), ylim=(0, 1.08))
    e.legend(loc="upper right", bbox_to_anchor=(1.04, 1.04), handlelength=1.4)
    panel(e, "e", "Diodo túnel de germanio")

    for k, (T, color) in enumerate(zip((300, 330, 360), (RAMPA[0], RAMPA[2], RAMPA[4]))):
        t = table(DATA / "lumerical_diode.csv", T=T)
        f.plot(D, out[15 + k], color=color, label=f"{T} K")
        f.plot(t["V"], t["con"] / t["sin"], "o", ms=3.8, mec=color, **OPEN)
    f.set(xlabel="Voltaje (V)", ylabel="Corriente con túnel / sin túnel", xlim=(0.1, 0.36), ylim=(1, 3.6))
    f.legend(loc="lower left", handlelength=1.2)
    panel(f, "f", "Diodo de silicio")
    save(fig, "val_comerciales")
    return f"val_comerciales: mayor diferencia en el CdTe hasta 0.8 V [mA/cm2] {({k: round(float(v), 4) for k, v in worst.items()})}; " \
           f"máximo del diodo túnel, SIM1D {out[3].max():.0f} y su fórmula {out[4].max():.3f} A/cm2"


def val_setfos():
    """SIM1D frente a Setfos en una perovskita con iones: capacitancia, saltos de voltaje y pulsos de luz."""
    from commercial import table
    from setfos import DATA
    freq = np.geomspace(1, 3e6, 60)
    with ProcessPoolExecutor() as pool:
        out = list(pool.map(_published, [("C", False, freq), ("C", True, freq), ("salto", 1.5), ("salto", 1.2), ("pulsos",)]))
    fig, (a, b, c) = figure(1, 3, height=6.2)
    for C, name, color, label in ((out[1], "capacitance_light.csv", NARANJA, "con luz"), (out[0], "capacitance_dark.csv", MORADO, "a oscuras")):
        t = table(DATA / name)
        t = t[t["f"] < 3.2e6]
        a.loglog(freq, C, color=color, label=label)
        a.loglog(t["f"], t["C"], "o", ms=3.4, mec=color, **OPEN)
    a.set(xlabel="Frecuencia (Hz)", ylabel="Capacitancia (nF/cm²)", xlim=(1, 4e6), ylim=(10, 1e4), xticks=[1, 1e2, 1e4, 1e6])
    a.legend(loc="upper right")
    a.minorticks_off()
    panel(a, "a", "Capacitancia")
    for (t, theirs, ours, printed), color, name in ((out[2], MORADO, "1.5 V"), (out[3], NARANJA, "1.2 V")):
        b.loglog(1e6 * t, ours, color=color, label=name)
        b.loglog(1e6 * t[printed][::2], theirs[printed][::2], "o", ms=3.0, mec=color, **OPEN)
    b.set(xlabel="Tiempo (µs)", ylabel="Corriente (mA/cm²)", xlim=(8e-3, 2e5), ylim=(0.3, 400), xticks=[1e-2, 1, 1e2, 1e4])
    b.legend(loc="lower left")
    b.minorticks_off()
    panel(b, "b", "Salto de voltaje")
    p = table(DATA / "pulses.csv")
    c.axvspan(-156.25, -56.3, color=FONDO, lw=0, zorder=0)
    c.axvspan(0, 100, color=FONDO, lw=0, zorder=0)
    c.plot(*out[4], color=MORADO)
    c.plot(p["t"], p["J"], "o", ms=3.0, mec=MORADO, **OPEN)
    c.set(xlabel="Tiempo (µs)", ylabel="Corriente (mA/cm²)", xlim=(-170, 112), ylim=(-10.5, 1))
    panel(c, "c", "Dos pulsos de luz")
    save(fig, "val_setfos")
    return "val_setfos"


def val_ionmonger():
    """Solo las corrientes de SIM1D y su diferencia con IonMonger: el archivo de referencia no se distribuye."""
    data = np.genfromtxt(HERE / "datos" / "ionmonger.csv", delimiter=",", names=True)
    fig, (a, b) = figure(1, 2, height=5.8)
    for way, color, name in (("bajando", MORADO, "bajando el voltaje"), ("subiendo", NARANJA, "subiéndolo")):
        a.plot(data["V"], data[f"J_{way}"], color=color, label=name)
        b.plot(data["V"], 1e3 * data[f"diferencia_{way}"], color=color)
    a.set(xlabel="Voltaje (V)", ylabel="Densidad de corriente (mA/cm²)", xlim=(0, 1.2), ylim=(-5, 24))
    a.legend(loc="lower left")
    panel(a, "a", "Curvas de SIM1D")
    ok = data["J_bajando"] > -5
    top = max(np.abs(1e3 * data[f"diferencia_{w}"][data[f"J_{w}"] > -5]).max() for w in ("bajando", "subiendo"))
    b.axhline(0, color=GRIS, lw=0.8)
    b.set(xlabel="Voltaje (V)", ylabel="SIM1D − IonMonger (µA/cm²)", xlim=(0, data["V"][ok].max()), ylim=(-1.2 * top, 1.2 * top))
    panel(b, "b", "Diferencia de corriente")
    save(fig, "val_ionmonger")
    return f"val_ionmonger: mayor diferencia con J > -5 mA/cm2: {top:.2f} uA/cm2"


FIGURES = [correcciones, distribuciones, gradual, interferencia, resistencias, emisor, antirreflejo, cigs, tandem_bandas, tandem, schottky,
           histeresis, decaimiento, tiempo, cargas, anfotero, fugas, val_opciones, val_comerciales, val_setfos,
           val_ionmonger]
