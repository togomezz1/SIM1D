"""Genera las gráficas de la documentación en docs/latex/figuras/.

    python docs/graficas.py               todas
    python docs/graficas.py optica sq     solo las que se nombren

Todas salen de correr SIM1D, salvo las diferencias de la validación, que se leen de docs/datos/ (ver validacion_datos.py).
"""

from __future__ import annotations

import copy
import csv
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "validation"))

from sim1d import Defect, _core, load_example, optics, run  # noqa: E402
from sim1d.simulation import make_illumination, solar_illumination  # noqa: E402

OUT = HERE / "latex" / "figuras"
Q, KB, EPS0 = optics.Q, 8.617333262e-5, 8.8541878128e-14
VT = KB * 300.0
CM = 1 / 2.54

# Paleta verificada para daltonismo. Morado es siempre SIM1D o electrones; naranja, huecos o el segundo caso.
MORADO, NARANJA, TURQUESA, AMBAR, ROSA = "#6b43a1", "#f47230", "#00b894", "#f2a600", "#ee7fac"
RAMPA = ["#b59bdc", "#9676c8", "#7a52b3", "#5c3492", "#3b1f62"]
TINTA, GRIS, REJILLA, FONDO = "#232323", "#5f6368", "#ebe9f0", "#f6f4fa"


def style():
    family = "DejaVu Serif"
    if shutil.which("kpsewhich"):  # la misma letra del documento, si hay LaTeX instalado
        names = ["lmroman10-regular.otf", "lmroman10-italic.otf", "lmroman10-bold.otf"]
        for path in subprocess.run(["kpsewhich", *names], capture_output=True, text=True).stdout.split("\n"):
            if path:
                font_manager.fontManager.addfont(path)
                family = "Latin Modern Roman"
    plt.rcParams.update({
        "font.family": family, "mathtext.fontset": "cm", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "text.color": TINTA, "axes.labelcolor": TINTA, "xtick.color": GRIS, "ytick.color": GRIS,
        "axes.edgecolor": "#cfcbd8", "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": REJILLA, "grid.linewidth": 0.7, "axes.axisbelow": True, "lines.linewidth": 1.6, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.handlelength": 1.8, "axes.titlelocation": "left", "axes.titlepad": 8,
        "figure.constrained_layout.use": True, "axes.formatter.useoffset": False})


def figure(rows=1, cols=1, height=5.6, width=16.2, **kw):
    return plt.subplots(rows, cols, figsize=(width * CM, height * CM), **kw)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def panel(ax, letter, title):
    ax.set_title(f"({letter})  {title}")


def solver(device, conditions, light=True, mesh=None):
    core = device.to_core(conditions.T)
    if mesh:
        core.mesh = mesh
    s = _core.Solver(core)
    s.solve_equilibrium()
    if light:
        s.set_illumination(solar_illumination(device, conditions))
    return s


def fine_mesh():
    """Malla más densa que la normal, para que los perfiles se dibujen sin quiebres."""
    m = _core.MeshOptions()
    m.h_max, m.max_drop = 1 / 200, 0.1
    return m


def metrics(job):
    """Voc, Jsc, FF y eficiencia de un dispositivo; todo NaN si la celda no entrega potencia."""
    device, conditions = job
    c = copy.deepcopy(conditions)
    c.compute_dark = c.compute_qe = False
    c.v_step = 0.1
    c.v_stop = max(c.v_stop, max(L.Eg for L in device.layers))
    m = run(device, c).metrics
    return (m.Voc, m.Jsc, m.FF, m.eta) if m else (np.nan,) * 4


def expand(x_um, layers):
    """Eje donde cada capa ocupa el mismo ancho, como en la aplicación. Devuelve las posiciones y los índices de cada capa."""
    edges = np.concatenate([[0.0], np.cumsum([L.thickness_um for L in layers])])
    X, groups = np.empty_like(x_um), []
    for k in range(len(layers)):
        idx = np.flatnonzero((x_um >= edges[k] - 1e-9) & (x_um <= edges[k + 1] + 1e-9))
        if k and x_um[idx[0]] == x_um[idx[1]]:
            idx = idx[1:]
        if k < len(layers) - 1 and x_um[idx[-1]] == x_um[idx[-2]]:
            idx = idx[:-1]
        X[idx] = k + np.linspace(0, 1, len(idx))
        groups.append(idx)
    return X, groups, edges


def layer_axis(ax, layers, edges, names=True):
    for k, L in enumerate(layers):
        if k % 2:
            ax.axvspan(k, k + 1, color=FONDO, lw=0, zorder=0)
        if names:
            ax.text(k + 0.5, 1.015, L.name, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color=GRIS)
    ax.set_xticks(range(len(edges)), [f"{e:.4g}" for e in edges])
    ax.set_xlim(0, len(layers))
    ax.grid(axis="x", visible=False)


def bands(ax, x, p, vertical_label=True):
    dash = (0, (4, 2))
    ax.plot(x, p["Ec"], color=MORADO, label="$E_C$")
    ax.plot(x, p["EFn"], color=MORADO, ls=dash, lw=1.2, label="$E_{Fn}$")
    ax.plot(x, p["EFp"], color=NARANJA, ls=dash, lw=1.2, label="$E_{Fp}$")
    ax.plot(x, p["Ev"], color=NARANJA, label="$E_V$")
    if vertical_label:
        ax.set_ylabel("Energía (eV)")


# ------------------------------------------------------------------ fundamentos

def optica():
    fig, (a, b, c) = figure(1, 3, height=5.4)
    wl = np.arange(300.0, 1301.0, 1.0)
    flux = optics.photon_flux(wl)
    a.plot(wl, flux / 1e14, color=GRIS, lw=0.8)
    for Eg, color in ((1.12, RAMPA[0]), (1.55, RAMPA[2])):
        use = wl <= optics.HC_EV_NM / Eg
        a.fill_between(wl[use], flux[use] / 1e14, color=color, lw=0)
    a.set(xlabel="Longitud de onda (nm)", ylabel=r"Fotones ($10^{14}$ cm$^{-2}$ s$^{-1}$ nm$^{-1}$)", xlim=(300, 1300), ylim=(0, 6.4))
    for Eg, x, y in ((1.55, 312, 5.75), (1.12, 815, 5.75)):
        fine = np.linspace(280, optics.HC_EV_NM / Eg, 4001)
        a.text(x, y, f"$E_g$ = {Eg} eV\n{1e3 * Q * optics.photon_flux(fine).sum():.1f} mA/cm²", fontsize=7.5, va="center", linespacing=1.25)
    panel(a, "a", "Espectro AM1.5G")
    b.semilogy(wl, np.where(wl <= 1290, optics.alpha_silicon(wl), np.nan), color=NARANJA)
    direct = optics.alpha_sqrt(wl, 1.55, 1e5)
    b.semilogy(wl, np.where(direct > 0, direct, np.nan), color=MORADO)
    b.set(xlabel="Longitud de onda (nm)", ylabel=r"Absorción $\alpha$ (cm$^{-1}$)", xlim=(300, 1300), ylim=(1e-1, 4e6))
    b.text(640, 1.2e5, "borde directo,\n$E_g$ = 1.55 eV", fontsize=7.5, linespacing=1.2)
    b.text(700, 60, "silicio", fontsize=7.5)
    panel(b, "b", "Coeficiente de absorción")
    depth = np.logspace(-2, 3, 200)
    for alpha, edge, color, text, xy in ((optics.alpha_silicon(wl), 1107, NARANJA, "silicio", (30, 62)), (direct, 800, MORADO, "borde directo", (0.45, 84))):
        use = wl <= edge
        absorbed = [(flux[use] * -np.expm1(-alpha[use] * d * 1e-4)).sum() / flux[use].sum() for d in depth]
        c.semilogx(depth, 100 * np.array(absorbed), color=color)
        c.text(*xy, text, fontsize=7.5)
    c.set(xlabel="Profundidad (µm)", ylabel="Fotones absorbidos (%)", xlim=(1e-2, 1e3), ylim=(0, 102), xticks=[1e-2, 1e-1, 1, 10, 100, 1000])
    panel(c, "c", "Luz absorbida")
    save(fig, "optica")


def bandas_perovskita():
    device, cond = load_example("perovskita_nip")
    m = run(device, cond).metrics
    s = solver(device, cond, light=False, mesh=fine_mesh())
    fig, axes = figure(1, 2, height=6.6, sharey=True)
    for ax, letter, title, V in ((axes[0], "a", "Equilibrio: 0 V, a oscuras", None), (axes[1], "b", f"Máxima potencia: {m.Vmp:.2f} V, con luz", m.Vmp)):
        if V is not None:
            s.set_illumination(solar_illumination(device, cond))
            s.solve(V)
        p = s.profile()
        X, _, edges = expand(p["x"] * 1e4, device.layers)
        bands(ax, X, p, ax is axes[0])
        layer_axis(ax, device.layers, edges)
        ax.set_xlabel("Posición (µm); cada capa con el mismo ancho")
        ax.set_title(f"({letter})  {title}", pad=18)
    axes[0].legend(ncol=4, loc="lower left", bbox_to_anchor=(0.0, 0.0), columnspacing=1.0, handlelength=1.5)
    axes[0].set_ylim(-4.4, 3.4)
    save(fig, "bandas_perovskita")


# ---------------------------------------------------------------- método numérico

def B(x):
    x = np.asarray(x, dtype=float)
    return np.where(np.abs(x) < 1e-6, 1 - x / 2, x / np.expm1(np.where(x == 0, 1.0, x)))


def bernoulli():
    """Deriva y difusión en campo uniforme: n'' = a n', con n(0) = 1 y n(1) = 0."""
    fig, (a, b) = figure(1, 2, height=5.8)
    x = np.linspace(-6, 6, 400)
    a.axhline(0, color=GRIS, lw=0.8)
    a.plot(x, B(x), color=MORADO)
    a.plot(x, 1 - x / 2, color=NARANJA, ls=(0, (4, 2)))
    a.axvspan(2, 6, color=FONDO, lw=0, zorder=0)
    a.text(-2.6, 4.3, "Scharfetter–Gummel:\n" + r"$B(\Delta u)=\Delta u/(e^{\Delta u}-1)$", fontsize=8, linespacing=1.4)
    a.text(-5.8, 0.85, r"centradas: $1-\Delta u/2$", fontsize=8)
    a.text(4.0, 1.2, "coeficiente\nnegativo", fontsize=8, ha="center", color=GRIS)
    a.set(xlabel=r"Cambio de potencial del intervalo, $\Delta u$ ($kT/q$)", ylabel="Peso del nodo vecino", xlim=(-6, 6), ylim=(-2.2, 6.2))
    panel(a, "a", "Peso de cada nodo en la corriente")
    field, N = 40.0, 10
    X, h = np.linspace(0, 1, N + 1), 1 / N
    fine = np.linspace(0, 1, 800)
    b.plot(fine, -np.expm1(field * (fine - 1)) / -np.expm1(-field), color=GRIS, lw=1.0, label="solución exacta")
    du = field * h
    for right, left, color, marker, name in ((1 - du / 2, 1 + du / 2, NARANJA, "s", "diferencias centradas"), (B(du), B(-du), MORADO, "o", "Scharfetter–Gummel")):
        A, f = np.eye(N + 1), np.zeros(N + 1)
        f[0] = 1.0
        for i in range(1, N):
            A[i, i - 1:i + 2] = left, -(right + left), right
        b.plot(X, np.linalg.solve(A, f), marker, ms=5, mfc="white", mec=color, mew=1.4, color=color, ls=(0, (1, 2)), lw=0.8, label=name)
    b.set(xlabel="Posición (fracción del espesor)", ylabel="Densidad relativa", xlim=(-0.02, 1.02), ylim=(-0.35, 2.15))
    b.legend(loc="upper left")
    panel(b, "b", r"Campo uniforme, malla gruesa ($\Delta u=4$)")
    save(fig, "bernoulli")


def malla():
    device, cond = load_example("perovskita_nip")
    s = solver(device, cond, light=False)
    p = s.profile()
    x = p["x"] * 1e4
    X, groups, edges = expand(x, device.layers)
    fig, ax = figure(height=5.2)
    for idx in groups:
        h = np.diff(x[idx]) * 1e3
        ax.semilogy(0.5 * (X[idx][1:] + X[idx][:-1]), h, "o-", color=MORADO, ms=2.6, lw=0.8)
    layer_axis(ax, device.layers, edges)
    ax.set(xlabel="Posición (µm); cada capa con el mismo ancho, avanzando por nodo", ylabel="Paso de la malla (nm)", ylim=(3e-3, 40))
    save(fig, "malla")
    return f"malla: {len(x)} nodos, por capa {[len(i) for i in groups]}, paso de {np.diff(x)[np.diff(x) > 0].min() * 1e3:.3g} a {np.diff(x).max() * 1e3:.3g} nm"


CASES = {"silicio_homounion": ("silicio", MORADO, "o"), "cds_cdte": ("CdS/CdTe", NARANJA, "s"), "perovskita_nip": ("perovskita", TURQUESA, "^")}


def _mesh_job(job):
    name, r, V = job
    device, cond = load_example(name)
    mesh = _core.MeshOptions()
    mesh.h_min, mesh.growth, mesh.h_max, mesh.max_drop = 1e-9 * r, 1 + 0.15 * r, r / 40, 0.5 * r
    s = solver(device, cond, mesh=mesh)
    s.solve(V)
    return s.num_nodes, s.current()


def convergencia():
    fig, (a, b) = figure(1, 2, height=6.0)
    scales = [4, 2.8, 2, 1.4, 1, 0.7, 0.5, 0.35, 0.25]
    with ProcessPoolExecutor() as pool:
        for name, (label, color, marker) in CASES.items():
            m = run(*load_example(name)).metrics
            res = list(pool.map(_mesh_job, [(name, r, m.Vmp) for r in (*scales, 0.05)]))
            ref = res[-1][1]
            nodes, error = zip(*[(n, 100 * abs(j / ref - 1)) for n, j in res[:-1]])
            a.loglog(nodes, error, marker + "-", color=color, ms=4.5, mfc="white", mew=1.3, lw=1.0, label=label)
            k = scales.index(1)
            a.loglog(nodes[k], error[k], marker, color=color, ms=6)
        n = np.array([130, 1100])
        a.loglog(n, 0.13 * (n / 130.0) ** -2.0, color=GRIS, lw=0.9, ls=(0, (4, 2)))
        a.text(410, 0.0175, "pendiente $-2$", fontsize=8, color=GRIS)
        a.set(xlabel="Nodos de la malla", ylabel="Error de la corriente en $V_{mp}$ (%)", xticks=[125, 250, 500, 1000, 2000],
              xticklabels=["125", "250", "500", "1000", "2000"])
        a.xaxis.minorticks_off()
        a.legend(loc="lower left")
        panel(a, "a", "Error de malla (relleno: malla por defecto)")
    for name, (label, color, marker) in CASES.items():
        device, cond = load_example(name)
        s = solver(device, cond)
        V, its = np.arange(0.0, 1.21, 0.02), []
        voc = run(device, cond).metrics.Voc
        V = V[V < voc + 0.05]
        for v in V:
            s.solve(float(v))
            its.append(s.newton_iterations)
        b.plot(V, its, marker, color=color, ms=4, mfc="white", mew=1.1, label=label)
    b.set(xlabel="Voltaje (V)", ylabel="Iteraciones de Newton", ylim=(0, 10))
    panel(b, "b", "Barrido con luz, pasos de 20 mV")
    save(fig, "convergencia")


# --------------------------------------------------------------------- ejemplos

def pn():
    device, cond = load_example("union_pn_didactica")
    return device, cond, solver(device, cond, light=False, mesh=fine_mesh())


def pn_bandas():
    device, _, s = pn()
    fig, axes = figure(1, 3, height=6.2, sharey=True)
    for ax, letter, V, title in zip(axes, "abc", (-0.5, 0.0, 0.5), ("Inversa, $-0.5$ V", "Equilibrio, 0 V", "Directa, 0.5 V")):
        s.solve(V)
        p = s.profile()
        bands(ax, p["x"] * 1e4, p, ax is axes[0])
        ax.axvline(2.0, color=GRIS, lw=0.7, ls=(0, (2, 2)))
        ax.set(xlabel="Posición (µm)", xlim=(1.2, 2.9))
        panel(ax, letter, title)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    save(fig, "pn_bandas")


def depletion(device, V=0.0):
    """Aproximación de agotamiento con la corrección 2kT/q: anchos de cada lado [cm] y campo máximo [V/cm]."""
    p, n = device.layers
    eps, ni2 = p.eps * EPS0, p.Nc * p.Nv * np.exp(-p.Eg / VT)
    vbi = VT * np.log(p.Na * n.Nd / ni2)
    W = np.sqrt(2 * eps / Q * (vbi - V - 2 * VT) * (1 / p.Na + 1 / n.Nd))
    xp = W * n.Nd / (p.Na + n.Nd)
    return xp, W - xp, Q * p.Na * xp / eps, ni2, vbi


def pn_agotamiento():
    device, _, s = pn()
    s.solve(0.0)
    p, (xp, xn, peak, _, _) = s.profile(), depletion(device)
    x, Na, Nd = p["x"] * 1e4, device.layers[0].Na, device.layers[1].Nd
    fig, (a, b) = figure(1, 2, height=5.4)
    a.axhline(0, color=GRIS, lw=0.8)
    a.plot(x, p["rho"] / 1e16, color=MORADO, label="SIM1D")
    e = np.array([1.4, 2 - xp * 1e4, 2 - xp * 1e4, 2, 2, 2 + xn * 1e4, 2 + xn * 1e4, 2.9])
    a.plot(e, np.array([0, 0, -Na, -Na, Nd, Nd, 0, 0]) / 1e16, color=NARANJA, lw=1.1, ls=(0, (4, 2)), label="agotamiento")
    a.set(xlabel="Posición (µm)", ylabel=r"Carga $\rho/q$ ($10^{16}$ cm$^{-3}$)", xlim=(1.7, 2.6))
    a.legend(loc="lower right")
    panel(a, "a", "Densidad de carga")
    b.plot(x, -p["field"] / 1e3, color=MORADO)
    b.plot([1.4, 2 - xp * 1e4, 2, 2 + xn * 1e4, 2.9], np.array([0, 0, peak, 0, 0]) / 1e3 * -np.sign(p["field"][np.abs(p["field"]).argmax()]), color=NARANJA, lw=1.1, ls=(0, (4, 2)))
    b.set(xlabel="Posición (µm)", ylabel="Campo, $-\\mathcal{E}$ (kV/cm)", xlim=(1.7, 2.6))
    panel(b, "b", "Campo eléctrico")
    save(fig, "pn_agotamiento")
    return f"pn_agotamiento: campo máximo {np.abs(p['field']).max():.4g} V/cm, aproximación {peak:.4g}; Vbi {s.built_in_voltage:.4f} V; xn {xn * 1e4:.3f} um, xp {xp * 1e4:.4f} um"


def pn_corriente():
    device, _, s = pn()
    V = np.arange(0.04, 0.8001, 0.01)
    J = []
    for v in V:
        s.solve(float(v))
        J.append(s.current())
    J = np.array(J)
    p, n = device.layers
    xp, xn, _, ni2, _ = depletion(device)
    j0 = 0.0  # difusión hacia contactos ideales, con recombinación en las zonas neutras
    for mu, tau, N, w in ((p.mu_n, p.tau_n, p.Na, p.thickness_um * 1e-4 - xp), (n.mu_p, n.tau_p, n.Nd, n.thickness_um * 1e-4 - xn)):
        D = mu * VT
        L = np.sqrt(D * tau)
        j0 += Q * D * ni2 / (N * L) / np.tanh(w / L)
    fig, (a, b) = figure(1, 2, height=6.0)
    a.semilogy(V, 1e3 * J, color=MORADO, label="SIM1D")
    a.semilogy(V, 1e3 * j0 * np.expm1(V / VT), color=NARANJA, lw=1.1, ls=(0, (4, 2)), label="solo difusión (Shockley)")
    a.set(xlabel="Voltaje (V)", ylabel="Corriente (mA/cm²)", ylim=(1e-7, 1e5), xlim=(0, 0.8))
    a.legend(loc="upper left")
    panel(a, "a", "Curva a oscuras")
    ideality = np.diff(V) / (VT * np.diff(np.log(J)))
    mid = 0.5 * (V[1:] + V[:-1])
    use = mid > 0.12
    b.plot(mid[use], ideality[use], color=MORADO)
    for y, text in ((1, "1: difusión"), (2, "2: recombinación en la unión")):
        b.axhline(y, color=GRIS, lw=0.8, ls=(0, (2, 2)))
        b.text(0.14, y + 0.04, text, fontsize=8, color=GRIS)
    b.set(xlabel="Voltaje (V)", ylabel="Factor de idealidad local", ylim=(0.8, 2.4), xlim=(0.1, 0.8))
    panel(b, "b", "Pendiente de la curva")
    save(fig, "pn_corriente")
    at = {v: float(np.interp(v, mid, ideality)) for v in (0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)}
    return f"pn_corriente: J0 difusión {j0:.3e} A/cm2; idealidad {', '.join(f'{v}: {i:.2f}' for v, i in at.items())}"


def silicio():
    device, cond = load_example("silicio_homounion")
    r = run(device, cond)
    m = r.metrics
    fig, (a, b) = figure(1, 2, height=6.0)
    a.axhline(0, color=GRIS, lw=0.8)
    a.fill_between([0, m.Vmp], [0, 0], [-m.Jmp] * 2, color=FONDO, lw=0)
    V = r.V[:len(r.J_light)]
    a.plot(V, r.J_light, color=MORADO, label="con luz")
    a.plot(r.V, r.J_dark, color=GRIS, ls=(0, (4, 2)), lw=1.2, label="a oscuras")
    for x, y in ((0, -m.Jsc), (m.Voc, 0), (m.Vmp, -m.Jmp)):
        a.plot(x, y, "o", ms=5.5, color=MORADO, mec="white", mew=1.2, clip_on=False, zorder=5)
    a.text(0.02, -m.Jsc + 1.6, f"$J_{{sc}}$ = {m.Jsc:.2f} mA/cm²", fontsize=8)
    a.text(m.Voc + 0.015, -3.2, f"$V_{{oc}}$ = {m.Voc:.3f} V", fontsize=8)
    a.text(m.Vmp / 2, -m.Jmp / 2, f"potencia máxima\n{m.eta:.2f} mW/cm²", fontsize=8, ha="center", va="center", linespacing=1.3)
    a.set(xlabel="Voltaje (V)", ylabel="Densidad de corriente (mA/cm²)", xlim=(0, 0.86), ylim=(-41, 21))
    a.legend(loc="upper left")
    panel(a, "a", "Curva J-V")
    b.fill_between(r.wavelength, r.eqe, r.absorbed, color=FONDO, lw=0)
    b.plot(r.wavelength, r.absorbed, color=GRIS, ls=(0, (4, 2)), lw=1.2, label="luz absorbida")
    b.plot(r.wavelength, r.eqe, color=MORADO, label="EQE")
    b.set(xlabel="Longitud de onda (nm)", ylabel="Porcentaje de los fotones", xlim=(300, 1200), ylim=(0, 100))
    b.legend(loc="lower center")
    panel(b, "b", "Eficiencia cuántica externa")
    save(fig, "silicio")
    return f"silicio: {m}"


def silicio_espesor():
    device, cond = load_example("silicio_homounion")
    d = np.array([5, 10, 20, 35, 50, 75, 100, 150, 200, 300, 400, 500.0])
    taus = (1e-5, 1e-4, 1e-3)
    jobs = []
    for tau in taus:
        for t in d:
            c = copy.deepcopy(device)
            c.layers[1].thickness_um, c.layers[1].tau_n, c.layers[1].tau_p = float(t), tau, tau
            jobs.append((c, cond))
    with ProcessPoolExecutor() as pool:
        M = np.array(list(pool.map(metrics, jobs))).reshape(len(taus), len(d), 4)
    fig, axes = figure(1, 3, height=5.4)
    text = ("10 µs", "100 µs", "1 ms")
    for ax, k, letter, title, label in zip(axes, (1, 0, 3), "abc", ("Corriente", "Voltaje", "Eficiencia"), ("$J_{sc}$ (mA/cm²)", "$V_{oc}$ (V)", "$\\eta$ (%)")):
        for i, color in enumerate((RAMPA[0], RAMPA[2], RAMPA[4])):
            ax.semilogx(d, M[i, :, k], "o-", ms=3, lw=1.3, color=color, label=text[i])
        ax.set(xlabel="Espesor de la base (µm)", ylabel=label, xticks=[5, 10, 50, 100, 500], xticklabels=["5", "10", "50", "100", "500"])
        ax.minorticks_off()
        panel(ax, letter, title)
    axes[0].legend(title="Tiempo de vida", title_fontsize=8, loc="lower right")
    save(fig, "silicio_espesor")
    return "silicio_espesor: óptimo " + ", ".join(f"{t}: {d[M[i, :, 3].argmax()]:.0f} um, {M[i, :, 3].max():.2f} %" for i, t in enumerate(text)) + \
        "; Voc a 5 y 500 um " + ", ".join(f"{M[i, 0, 0]:.3f}/{M[i, -1, 0]:.3f}" for i in range(3))


def _jv(job):
    device, cond, V = job
    s = solver(device, cond)
    J = []
    for v in V:
        s.solve(float(v))
        J.append(1e3 * s.current())
    return J


def cdte_contacto():
    device, cond = load_example("cds_cdte")
    phis, V = (4.7, 4.9, 5.1, 5.3), np.arange(0.0, 1.301, 0.02)
    devices = []
    for phi in phis:
        c = copy.deepcopy(device)
        c.right.work_function = phi
        devices.append(c)
    with ProcessPoolExecutor() as pool:
        curves = list(pool.map(_jv, [(c, cond, V) for c in devices]))
        M = list(pool.map(metrics, [(c, cond) for c in devices]))
    fig, (a, b) = figure(1, 2, height=6.4)
    a.axhline(0, color=GRIS, lw=0.8)
    for phi, J, color in zip(phis, curves, (RAMPA[0], RAMPA[1], RAMPA[3], RAMPA[4])):
        a.plot(V, J, color=color, label=f"{phi} eV")
    a.set(xlabel="Voltaje (V)", ylabel="Densidad de corriente (mA/cm²)", xlim=(0, 1.3), ylim=(-27, 30))
    a.legend(title=r"Función de trabajo $\Phi$", title_fontsize=8, loc="upper left")
    panel(a, "a", "Curva J-V con luz")
    for phi, c, color in zip((4.7, 5.3), (devices[0], devices[-1]), (RAMPA[0], RAMPA[4])):
        s = solver(c, cond, light=False, mesh=fine_mesh())
        p = s.profile()
        x = p["x"] * 1e4
        use = x > 0.53
        b.plot(x[use], p["Ev"][use], color=color)
        b.plot(x[use], p["Ec"][use], color=color)
        b.text(4.66, p["Ev"][-1] + (0.02 if phi < 5 else -0.02), f"{phi} eV", fontsize=8, va="center")
    b.axhline(0, color=GRIS, lw=0.9, ls=(0, (4, 2)))
    b.text(0.62, 0.05, "$E_F$", fontsize=8, color=GRIS)
    b.text(1.5, 0.92, "$E_C$", fontsize=8)
    b.text(1.5, -1.12, "$E_V$", fontsize=8)
    b.set(xlabel="Posición (µm)", ylabel="Energía (eV)", xlim=(0.5, 5.3), ylim=(-1.5, 1.6))
    panel(b, "b", "Bandas del CdTe en equilibrio")
    save(fig, "cdte_contacto")
    return "cdte_contacto: " + "; ".join(f"{phi}: Voc {m[0]:.3f} Jsc {m[1]:.2f} FF {m[2]:.1f} eta {m[3]:.2f}" for phi, m in zip(phis, M))


def perovskita_mapa():
    device, cond = load_example("perovskita_nip")
    d, Nt = np.linspace(0.1, 1.2, 12), np.logspace(12, 17, 16)
    jobs = []
    for n in Nt:
        for t in d:
            c = copy.deepcopy(device)
            c.layers[1].thickness_um, c.layers[1].defects[0].Nt = float(t), float(n)
            jobs.append((c, cond))
    with ProcessPoolExecutor() as pool:
        eta = np.array(list(pool.map(metrics, jobs, chunksize=4)))[:, 3].reshape(len(Nt), len(d))
    fig, ax = figure(height=6.8, width=11.5)
    cmap = LinearSegmentedColormap.from_list("morados", ["#fbfafd", *RAMPA])
    levels = np.arange(0, 28, 2)
    filled = ax.contourf(d, Nt, eta, levels=levels, cmap=cmap)
    lines = ax.contour(d, Nt, eta, levels=levels, colors="white", linewidths=0.6)
    column = eta[:, 8]  # las etiquetas van en fila, a 0.9 um
    shown = [v for v in levels[1:] if column.min() < v < column.max()]
    places = [(d[8], 10 ** np.interp(-v, -column, np.log10(Nt))) for v in shown]
    ax.clabel(lines, levels=shown, fmt="%d", fontsize=7.5, inline_spacing=3, manual=places, colors=[TINTA if v < 12 else "white" for v in shown])
    base = device.layers[1]
    ax.plot(base.thickness_um, base.defects[0].Nt, "o", color=NARANJA, mec="white", mew=1.2, ms=7)
    ax.annotate("ejemplo incluido", (base.thickness_um, base.defects[0].Nt), xytext=(8, -3), textcoords="offset points", fontsize=8, color="white")
    ax.set(yscale="log", xlabel="Espesor de la perovskita (µm)", ylabel="Densidad de defectos $N_t$ (cm$^{-3}$)")
    ax.grid(False)
    fig.colorbar(filled, ax=ax, label="Eficiencia (%)", ticks=levels[::2])
    save(fig, "perovskita_mapa")
    i, j = np.unravel_index(np.nanargmax(eta), eta.shape)
    best = [f"{n:.0e}: {d[row.argmax()]:.1f} um, {row.max():.1f} %" for n, row in zip(Nt[::3], eta[::3])]
    return f"perovskita_mapa: máximo {eta[i, j]:.2f} % en {d[j]:.2f} um y {Nt[i]:.0e}; mínimo {np.nanmin(eta):.2f}; mejor espesor por Nt {best}"


def perovskita_alineacion():
    device, cond = load_example("perovskita_nip")
    offset = np.round(np.arange(-0.6, 0.601, 0.05), 3)  # Ec(TiO2) - Ec(perovskita)
    dens = (1e9, 1e11, 1e13)
    jobs = []
    for N in dens:
        for x in offset:
            c = copy.deepcopy(device)
            c.layers[0].chi = c.layers[1].chi - float(x)
            c.interfaces[0] = [Defect("neutral", N, 0.6, 1e-15, 1e-15)]
            jobs.append((c, cond))
    with ProcessPoolExecutor() as pool:
        M = np.array(list(pool.map(metrics, jobs, chunksize=2))).reshape(len(dens), len(offset), 4)
    fig, axes = figure(1, 3, height=5.6)
    for ax, k, letter, title, label in zip(axes, (0, 2, 3), "abc", ("Voltaje", "Factor de forma", "Eficiencia"), ("$V_{oc}$ (V)", "FF (%)", "$\\eta$ (%)")):
        for i, color in enumerate((RAMPA[0], RAMPA[2], RAMPA[4])):
            ax.plot(offset, M[i, :, k], "o-", ms=2.6, lw=1.3, color=color, label=f"$10^{{{int(np.log10(dens[i]))}}}$ cm$^{{-2}}$")
        ax.axvline(0, color=GRIS, lw=0.7, ls=(0, (2, 2)))
        ax.set(xlabel=r"$\Delta E_C$ (eV)", ylabel=label, xticks=[-0.6, -0.3, 0, 0.3, 0.6])
        panel(ax, letter, title)
    axes[0].legend(title="Defectos de interfaz", title_fontsize=8, loc="lower right")
    save(fig, "perovskita_alineacion")
    pick = [int(np.argmin(abs(offset - v))) for v in (-0.6, -0.3, 0, 0.2, 0.3, 0.4, 0.5, 0.6)]
    return "perovskita_alineacion: " + "; ".join(f"{N:.0e}: " + ", ".join(f"{offset[j]:+.1f}: {M[i, j, 0]:.3f}/{M[i, j, 2]:.1f}/{M[i, j, 3]:.1f}" for j in pick) for i, N in enumerate(dens))


def temperatura():
    T = np.arange(220.0, 401.0, 15.0)
    fig, (a, b) = figure(1, 2, height=6.0)
    out = []
    with ProcessPoolExecutor() as pool:
        for name, (label, color, marker) in CASES.items():
            device, cond = load_example(name)
            jobs = []
            for t in T:
                c = copy.deepcopy(cond)
                c.T = float(t)
                jobs.append((device, c))
            M = np.array(list(pool.map(metrics, jobs)))
            room = np.abs(T - 300) <= 46
            slope, at0 = np.polyfit(T[room], M[room, 0], 1)
            a.plot(T, M[:, 0], marker, color=color, ms=4, mfc="white", mew=1.2)
            a.plot([0, 400], [at0, at0 + 400 * slope], color=color, lw=1.0, ls=(0, (4, 2)))
            eta300 = np.interp(300, T, M[:, 3])
            b.plot(T, 100 * M[:, 3] / eta300, marker + "-", color=color, ms=4, mfc="white", mew=1.2, lw=1.0, label=label)
            loss = np.polyfit(T[room], 100 * M[room, 3] / eta300, 1)[0]
            out.append(f"{label}: dVoc/dT {1e3 * slope:.2f} mV/K, Voc(0 K) {at0:.3f} V, eta {loss:+.2f} %/K")
            a.text(8, 0.80 - 0.105 * len(out), f"{label}: {at0:.2f} V", fontsize=8)
    a.text(8, 0.80, "Extrapolado a 0 K:", fontsize=8, color=GRIS)
    a.set(xlabel="Temperatura (K)", ylabel="$V_{oc}$ (V)", xlim=(0, 410), ylim=(0.35, 1.75))
    panel(a, "a", "Voltaje, extrapolado a 0 K")
    b.axhline(100, color=GRIS, lw=0.7, ls=(0, (2, 2)))
    b.set(xlabel="Temperatura (K)", ylabel="Eficiencia respecto a 300 K (%)")
    b.legend(loc="lower left")
    panel(b, "b", "Eficiencia")
    save(fig, "temperatura")
    return "temperatura: " + "; ".join(out)


# ------------------------------------------------------------------- validación

def sq():
    from exact_laws import shockley_queisser
    wl = np.linspace(280.0, 2480.0, 1200)
    h, c = 4.135667696e-15, 2.99792458e10
    Eg = np.linspace(0.6, 2.4, 181)
    eta = []
    for g in Eg:
        E = np.linspace(g, g + 2.5, 4001)
        y = E**2 / np.expm1(E / VT)
        j0 = Q * 2 * np.pi / (h**3 * c**2) * np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(E))
        jsc = Q * optics.photon_flux(np.linspace(280.0, optics.HC_EV_NM / g, 4001)).sum()
        V = np.linspace(0, g, 4001)
        eta.append(1e3 * (V * (jsc - j0 * np.expm1(V / VT))).max())
    fig, ax = figure(height=6.4, width=11.5)
    ax.plot(Eg, eta, color=GRIS, lw=1.2, label="límite de Shockley–Queisser")
    edges = [1771, 1457, 1239, 1107, 1001, 925, 827, 729, 651, 577]
    points = [(optics.HC_EV_NM / nm, *shockley_queisser(float(nm), "eta")) for nm in edges]
    ax.plot([p[0] for p in points], [p[2] for p in points], "o", ms=5.5, mfc="white", mec=MORADO, mew=1.5, label="SIM1D, celda ideal")
    for name, (label, _, _) in CASES.items():
        device, cond = load_example(name)
        m = run(device, cond).metrics
        absorber = max(device.layers, key=lambda L: L.thickness_um)
        ax.plot(absorber.Eg, m.eta, "s", color=NARANJA, ms=5.5, mec="white", mew=1, label="ejemplos incluidos" if name.startswith("sil") else None)
        ax.annotate(label, (absorber.Eg, m.eta), xytext=(7, -3), textcoords="offset points", fontsize=8)
    ax.set(xlabel="Gap del absorbedor (eV)", ylabel="Eficiencia (%)", xlim=(0.6, 2.4), ylim=(0, 37))
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.02))
    save(fig, "sq")
    return f"sq: máximo teórico {max(eta):.2f} % en {Eg[int(np.argmax(eta))]:.2f} eV; mayor diferencia relativa {max(abs(p[2] / p[1] - 1) for p in points):.1e}"


def _sclc(ratio):
    from exact_laws import space_charge_limited
    return space_charge_limited(ratio)


def val_exactas():
    import exact_laws as ex
    fig, (a, b, c) = figure(1, 3, height=5.6)
    ratios = np.logspace(0, 5, 11)
    with ProcessPoolExecutor() as pool:
        J, sim = np.array(list(pool.map(_sclc, ratios))).T
    L, mu, eps = 1e-4, 1e-3, 3 * EPS0
    # El voltaje de cada punto sale de la misma solución exacta: J fija el voltaje.
    V = np.array([_sclc_voltage(r) for r in ratios])
    a.loglog(V, 1e3 * J, color=GRIS, lw=1.2, label="solución exacta")
    v = np.array([1.0, 40.0])
    a.loglog(v, 1e3 * 9 / 8 * mu * eps * v**2 / L**3, color=NARANJA, lw=1.0, ls=(0, (4, 2)), label="Mott–Gurney")
    a.loglog(V, 1e3 * sim, "o", ms=4.5, mfc="white", mec=MORADO, mew=1.4, label="SIM1D")
    a.set(xlabel="Voltaje (V)", ylabel="Corriente (mA/cm²)", ylim=(1e-4, 1e6), yticks=[1e-3, 1e-1, 1e1, 1e3, 1e5])
    a.minorticks_off()
    a.legend(loc="upper left")
    panel(a, "a", "Carga espacial")
    alpha = np.logspace(1.5, 5.5, 60)
    b.semilogx(alpha, [100 * ex.hovel_qe(x)[0] for x in alpha], color=GRIS, lw=1.2)
    few = np.logspace(1.5, 5.5, 14)
    b.semilogx(few, [100 * ex.hovel_qe(x)[1] for x in few], "o", ms=4.5, mfc="white", mec=MORADO, mew=1.4)
    b.set(xlabel=r"Absorción $\alpha$ (cm$^{-1}$)", ylabel="Eficiencia cuántica (%)", ylim=(0, 100))
    panel(b, "b", "Unión p-n de silicio")
    for G, color in ((1e21, RAMPA[4]), (1e17, RAMPA[1])):
        T = np.linspace(230, 420, 40)
        ni2 = 1e38 * (T / 300) ** 3 * np.exp(-1.4 / (KB * T))
        c.plot(T, KB * T * np.log1p(G / (1e-10 * ni2)), color=GRIS, lw=1.2)
        few = np.arange(240.0, 421.0, 30.0)
        c.plot(few, [ex.radiative_voc(t, G)[1] for t in few], "o", ms=4.5, mfc="white", mec=color, mew=1.4)
        c.text(296 if G > 1e20 else 232, 1.09 if G > 1e20 else 0.56, f"$G=10^{{{int(np.log10(G))}}}$ cm$^{{-3}}$ s$^{{-1}}$", fontsize=8)
    c.set(xlabel="Temperatura (K)", ylabel="$V_{oc}$ (V)", ylim=(0.5, 1.3))
    panel(c, "c", "Límite radiativo")
    save(fig, "val_exactas")
    return f"val_exactas: carga espacial, mayor diferencia {100 * np.abs(sim / J - 1).max():.2f} %, voltajes de {V[0]:.3f} a {V[-1]:.1f} V"


def _sclc_voltage(ratio, n=8000):
    """Voltaje de la solución exacta de carga espacial (ver exact_laws.space_charge_limited)."""
    x, h = np.linspace(0, 1, n + 1), 1 / n

    def shoot(k):
        f = 1 + h * h * (k + ratio * x) / 12
        a, b = 0.0, h - (k * h**3) / 6 - ratio * h**4 / 12
        for i in range(1, n):
            a, b = b, ((12 - 10 * f[i]) * b - f[i - 1] * a) / f[i + 1]
            if b < 0:
                break
        return a, b

    lo, hi = -ratio, np.pi**2
    for _ in range(60):
        k = 0.5 * (lo + hi)
        lo, hi = (k, hi) if shoot(k)[1] > 0 else (lo, k)
    s = shoot(lo)
    return 2 * VT * abs(np.log(h / abs(s[0] - s[1])))


def val_scaps_curvas():
    import scaps_files as sf
    from scaps_hamrouni import DATA, RS, RSH, load as load_cell, prepare
    from scaps_run import illumination
    colors = {"S0": MORADO, "S1": NARANJA, "S2": TURQUESA, "S3": AMBAR}
    window = {"S0": "ZrO$_2$ puro", "S1": "ZrO$_2$ con F", "S2": "ZrO$_2$ con Ti", "S3": "ZrO$_2$ con F y Ti"}
    fig, (a, b) = figure(1, 2, height=7.0)
    for code, color in colors.items():
        cell = load_cell(code)
        s = prepare(cell)
        V, J = np.genfromtxt(DATA / "baseline" / f"{code}_jv.csv", delimiter=",", skip_header=1, encoding="utf-8-sig").T
        ours = []
        for v in np.linspace(0.0, 1.16, 117):
            s.solve(float(v))
            j = s.current() + v / RSH
            ours.append((v + RS * j, -1e3 * j))
        ours = np.array(ours)
        a.plot(*ours[ours[:, 1] > -6].T, color=color, label=window[code])
        a.plot(V[::4], J[::4], "o", ms=4.2, mfc="white", mec=color, mew=1.2)
        wl, eqe = np.genfromtxt(DATA / "baseline" / f"{code}_eqe.csv", delimiter=",", skip_header=1, encoding="utf-8-sig").T
        fine = np.arange(300.0, 851.0, 2.0)
        s.solve(0.0)
        alpha = [sf.alpha_from_file(DATA / "absorption" / f, fine) for f in cell.absorption_files]
        b.plot(fine, 100 * np.array(s.quantum_efficiency(illumination(np.ones(len(fine)), alpha, cell.transmission, cell.light_side))), color=color)
        b.plot(wl, eqe, "o", ms=4.2, mfc="white", mec=color, mew=1.2)
    a.plot([], [], "o", ms=4.2, mfc="white", mec=GRIS, mew=1.2, label="puntos: SCAPS-1D")
    a.plot([], [], color=GRIS, label="líneas: SIM1D")
    a.set(xlabel="Voltaje (V)", ylabel="Densidad de corriente (mA/cm²)", xlim=(0, 1.2), ylim=(0, 21), yticks=range(0, 21, 5))
    a.legend(loc="lower left")
    panel(a, "a", "Curva J-V")
    b.set(xlabel="Longitud de onda (nm)", ylabel="Eficiencia cuántica externa (%)", xlim=(290, 850), ylim=(0, 100))
    panel(b, "b", "Eficiencia cuántica")
    save(fig, "val_scaps_curvas")


def rows(name):
    with open(HERE / "datos" / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def val_scaps_dif():
    data = rows("scaps.csv")
    fig, axes = figure(1, 3, height=5.6, sharey=True)
    marks = (("Hamrouni et al.", "Hamrouni et al. (188)", MORADO, "o", 2.4), ("Grupo de Le Corre", "Grupo de Le Corre (37)", NARANJA, "s", 2.6), ("Patel", "Patel (1)", TURQUESA, "D", 4.5))
    rng = np.random.default_rng(0)
    for ax, key, letter, title, unit in zip(axes, ("dVoc_mV", "dJsc_pct", "dFF_puntos"), "abc", ("Voltaje", "Corriente", "Factor de forma"),
                                            (r"Diferencia de $V_{oc}$ (mV)", r"Diferencia de $J_{sc}$ (%)", "Diferencia de FF (puntos)")):
        ax.axvline(0, color=GRIS, lw=0.8)
        for y0, mode in ((1, "instalado"), (0, "constantes de SCAPS")):
            for k, (who, label, color, marker, size) in enumerate(marks):
                v = np.array([float(r[key]) for r in data if r["conjunto"] == who and r["modo"] == mode])
                y = y0 + 0.24 - 0.24 * k + (rng.uniform(-0.075, 0.075, len(v)) if len(v) > 1 else 0)
                ax.plot(v, y, marker, ms=size, mfc=color, mec="white", mew=0.25, alpha=0.85, label=label if y0 else None)
        ax.set(xlabel=unit, yticks=[1, 0], yticklabels=["tal como\nse instala", "con las\nconstantes\nde SCAPS"], ylim=(-0.5, 1.5))
        ax.grid(axis="y", visible=False)
        panel(ax, letter, title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, markerscale=1.8, handletextpad=0.3)
    save(fig, "val_scaps_dif")


NICE = {"InPbI3": "InPbI$_3$", "CsSnI3/rGO": "CsSnI$_3$", "MASnI3": "MASnI$_3$", "CsCdI3": "CsCdI$_3$", "FAPbI3/C60": "FAPbI$_3$",
        "CdTe / FeSi2": "CdTe y FeSi$_2$", "3D/2D MAPbI3": "MAPbI$_3$ 3D/2D", "C2N": "C$_2$N", "Sb2Se3": "Sb$_2$Se$_3$", "Cs2AgBiBr6": "Cs$_2$AgBiBr$_6$"}


def val_articulos():
    data = rows("articulos.csv")
    names = list(NICE)
    fig, ax = figure(height=7.6, width=13.0)
    ax.axvspan(-4, 4, color=FONDO, lw=0, zorder=0)
    ax.axvline(0, color=GRIS, lw=0.8)
    rng = np.random.default_rng(1)
    for i, name in enumerate(names):
        e = np.array([float(r["error_eta_pct"]) for r in data if r["articulo"] == name])
        y = np.full(len(e), float(-i)) + (rng.uniform(-0.2, 0.2, len(e)) if len(e) > 8 else 0)
        inside = e <= 65
        ax.plot(e[inside], y[inside], "o", ms=4.6, mfc=MORADO, mec="white", mew=0.5, alpha=0.9, clip_on=False)
        for v in e[~inside]:
            ax.annotate(f"{v:+.0f} %", (65, -i), xytext=(-30, 0), textcoords="offset points", ha="right", va="center", fontsize=8,
                        arrowprops={"arrowstyle": "-|>", "color": MORADO, "lw": 1.2})
    count = {n: sum(r["articulo"] == n for r in data) for n in names}
    ax.set_yticks([-i for i in range(len(names))], [f"{NICE[n]}  ({count[n]})" for n in names])
    ax.set(xlabel="Error en la eficiencia (%)", xlim=(-32, 65), ylim=(-len(names) + 0.4, 1.15), xticks=range(-30, 61, 10))
    ax.text(4.6, 0.55, "±4 %", fontsize=8, color=GRIS)
    ax.grid(axis="y", visible=False)
    save(fig, "val_articulos")


FIGURES = [optica, bandas_perovskita, bernoulli, malla, convergencia, pn_bandas, pn_agotamiento, pn_corriente, silicio, silicio_espesor, cdte_contacto,
           perovskita_mapa, perovskita_alineacion, temperatura, sq, val_exactas, val_scaps_curvas, val_scaps_dif, val_articulos]

if __name__ == "__main__":
    style()
    OUT.mkdir(parents=True, exist_ok=True)
    wanted = sys.argv[1:]
    unknown = set(wanted) - {f.__name__ for f in FIGURES}
    if unknown:
        sys.exit(f"no existe: {', '.join(sorted(unknown))}. Hay: {', '.join(f.__name__ for f in FIGURES)}")
    for f in FIGURES:
        if not wanted or f.__name__ in wanted:
            print(f() or f.__name__, flush=True)
