"""Lo que comparten las gráficas de la documentación: letra, colores, ejes y cómo se arma cada cálculo."""

from __future__ import annotations

import copy
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "validation"))

from sim1d import _core, optics, run  # noqa: E402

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
        s.set_generation(optics.solar_generation(device, conditions, s))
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
