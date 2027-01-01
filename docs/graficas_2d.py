"""Gráficas del cálculo en dos dimensiones: dedos metálicos, bordes de grano y su validación. Se hacen con graficas.py."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

import two_dimensions as checks
from estilo import GRIS, MORADO, NARANJA, RAMPA, TINTA, Q, bands, figure, panel, save
from sim1d import Defect, load_example, optics, run
from sim1d.simulation import make_solver

DASH = (0, (4, 2))
PROCESSES = 3  # cada uno ya usa varios hilos


def _numbers(device, cond):
    cond.compute_dark = cond.compute_qe = False
    m = run(device, cond).metrics
    return m.Voc, m.Jsc, m.FF, m.eta


def _fingers(job):
    """La celda de silicio con dedos en dos dimensiones y como se haría en una: con la sombra dentro de la reflectancia y el
    emisor en la resistencia en serie."""
    width, Nd = job
    device, cond = load_example("silicio_dedos")
    emitter, metal = device.layers[0], device.lateral.left[0].to_um
    emitter.Nd, device.lateral.width_um = Nd, width
    two = _numbers(device, cond)
    sheet = 1 / (Q * emitter.mu_n * emitter.Nd * emitter.thickness_um * 1e-4)
    device.lateral = None
    cond.reflectance = 1 - (1 - cond.reflectance) * (1 - metal / width)
    cond.Rs = sheet * (width - metal) * width * 1e-8 / 3
    return two, _numbers(device, cond), sheet


def dos_dedos():
    """Cuánto separar los dedos metálicos de una celda de silicio, con dos emisores."""
    widths = np.array([300.0, 500.0, 700.0, 1000.0, 1250.0, 1500.0, 2000.0])
    doping = (1e19, 3e19)
    with ProcessPoolExecutor(PROCESSES) as pool:
        runs = list(pool.map(_fingers, [(w, N) for N in doping for w in widths]))
    M = np.array([[r[0], r[1]] for r in runs]).reshape(2, len(widths), 2, 4)
    sheet = [runs[k * len(widths)][2] for k in range(2)]
    fig, axes = figure(1, 3, height=5.8)
    x = 2e-3 * widths  # de un dedo al siguiente [mm]
    for ax, k, letter, title, label in zip(axes, (1, 2, 3), "abc", ("Corriente", "Factor de forma", "Eficiencia"), ("$J_{sc}$ (mA/cm²)", "FF (%)", "$\\eta$ (%)")):
        for i, color in enumerate((MORADO, NARANJA)):
            ax.plot(x, M[i, :, 1, k], ls=DASH, lw=1.1, color=color)
            ax.plot(x, M[i, :, 0, k], "o-", ms=3.6, lw=1.4, color=color, label=f"{sheet[i]:.0f} Ω por cuadro")
        ax.set(xlabel="Distancia entre dedos (mm)", ylabel=label, xlim=(0.4, 4.2), xticks=range(1, 5))
        panel(ax, letter, title)
    axes[0].legend(loc="lower right", title="Emisor", title_fontsize=8, alignment="left")
    axes[1].plot([], [], "o-", ms=3.6, lw=1.4, color=GRIS, label="en 2D")
    axes[1].plot([], [], ls=DASH, lw=1.1, color=GRIS, label="en 1D, con $R_s$")
    axes[1].legend(handles=axes[1].lines[-2:], loc="lower left")
    save(fig, "dos_dedos")
    rows = [f"  {sheet[i]:.1f} ohm, {x[j]:.1f} mm: 2D " + " ".join(f"{v:.4f}" for v in M[i, j, 0]) + " | 1D " + " ".join(f"{v:.4f}" for v in M[i, j, 1])
            for i in range(2) for j in range(len(widths))]
    return "\n".join(["dos_dedos: Voc Jsc FF eta", *rows])


def _grains(job):
    """La celda de CdTe con un borde de grano cada `size` micras, y con los mismos defectos repartidos en toda la capa."""
    size, Nt, kind = job
    device, cond = load_example("cdte_borde_de_grano")
    absorber, grain = device.layers[2], device.lateral.grains[0]
    grain.at_um = device.lateral.width_um = size / 2
    grain.defects = [Defect(kind, Nt, 0.8, 1e-14, 1e-14)] if Nt else []
    two = _numbers(device, cond)
    device.lateral = None
    if Nt:
        absorber.defects = [*absorber.defects, Defect(kind, Nt / (size * 1e-4), 0.8, 1e-14, 1e-14)]
    return two, _numbers(device, cond)


def dos_grano():
    """Lo que cuesta un borde de grano según la distancia entre ellos y la carga de sus defectos."""
    sizes, densities, kinds = (1.0, 2.0, 4.0, 8.0), (1e10, 1e11, 1e12), ("neutral", "donor")
    jobs = [(s, N, kind) for kind in kinds for N in densities for s in sizes]
    with ProcessPoolExecutor(PROCESSES) as pool:
        runs = list(pool.map(_grains, [*jobs, (4.0, 0.0, "neutral")]))
    clean, M = runs.pop()[0], np.array(runs).reshape(2, len(densities), len(sizes), 2, 4)

    device, cond = load_example("cdte_borde_de_grano")
    s = make_solver(device, cond)
    s.solve_equilibrium()
    s.set_generation(optics.solar_generation(device, cond, s))
    s.solve(0.6)
    p = s.profile()
    i = int(np.argmin(abs(p["x"] - 2.5e-4)))
    fig, axes = figure(1, 3, height=6.2)
    a, *rest = axes
    bands(a, p["y"] * 1e4, {k: p[k][i] for k in ("Ec", "Ev", "EFn", "EFp")})
    a.axvline(1.5, color=GRIS, lw=0.8, ls=(0, (1, 2)), zorder=0)
    a.set(xlabel="Posición a lo ancho (µm)", xlim=(0, 3), ylim=(-1.3, 1.25), xticks=range(4))
    a.legend(ncol=2, loc="upper center", columnspacing=1.0, handlelength=1.6)
    panel(a, "a", "Bandas a lo ancho")
    for ax, kind, letter, title in zip(rest, range(2), "bc", ("Defectos neutros", "Defectos donores")):
        ax.axhline(clean[3], color=GRIS, lw=0.8)
        for k, color in enumerate((RAMPA[0], RAMPA[2], RAMPA[4])):
            ax.semilogx(sizes, M[kind, k, :, 1, 3], ls=DASH, lw=1.1, color=color)
            ax.semilogx(sizes, M[kind, k, :, 0, 3], "o-", ms=3.6, lw=1.4, color=color, label=f"$10^{{{10 + k}}}$ cm$^{{-2}}$")
        ax.minorticks_off()
        ax.set(xlabel="Distancia entre bordes (µm)", ylabel="$\\eta$ (%)", xlim=(0.9, 9), ylim=(0, 15.4), xticks=sizes, xticklabels=["1", "2", "4", "8"])
        panel(ax, letter, title)
    rest[0].text(1.0, clean[3] + 0.5, "sin bordes de grano", fontsize=7.5, color=TINTA)
    rest[0].legend(loc="lower left")
    rest[1].plot([], [], "o-", ms=3.6, lw=1.4, color=GRIS, label="en 2D")
    rest[1].plot([], [], ls=DASH, lw=1.1, color=GRIS, label="en 1D")
    rest[1].legend(handles=rest[1].lines[-2:], loc="lower right", bbox_to_anchor=(1.0, 0.13))
    save(fig, "dos_grano")
    j = int(np.argmin(abs(p["y"] - 1.5e-4)))
    rows = [f"  {kind:8s} {N:.0e} cm-2 cada {size:g} um: 2D " + " ".join(f"{v:.4f}" for v in M[a, b, c, 0]) + " | 1D " + " ".join(f"{v:.4f}" for v in M[a, b, c, 1])
            for a, kind in enumerate(kinds) for b, N in enumerate(densities) for c, size in enumerate(sizes)]
    return "\n".join([f"dos_grano: las bandas bajan {1e3 * (p['Ec'][i, 0] - p['Ec'][i, j]):.0f} meV en el borde, a {1e4 * p['x'][i]:.2f} um; sin bordes {clean}", *rows])


def _error(job):
    """Diferencia con la solución exacta [%] al dividir todos los pasos de la malla por `k`."""
    name, k = job
    exact, got = checks.slab(False, k) if name == "slab" else checks.grain_charge(1e11, k)
    return 100 * abs(got / exact - 1)


def val_dos_dimensiones():
    V, finer = np.linspace(0.0, 0.8, 33), (1.0, 2.0, 4.0)
    with ProcessPoolExecutor(PROCESSES) as pool:
        curve, at_points = pool.submit(checks.published_grain, 1.0, V), pool.submit(checks.published_grain)
        error = np.array(list(pool.map(_error, [(name, k) for name in ("slab", "charge") for k in finer]))).reshape(2, -1)
        J, points = curve.result()[0], at_points.result()[0]
    fig, (a, b) = figure(1, 2, height=6.0)
    a.plot(V, -0.1 * J, color=MORADO, label="SIM1D")
    a.plot(checks.COMSOL_V, -0.1 * checks.COMSOL_J, "o", ms=4.6, mfc="white", mec=NARANJA, mew=1.3, label="COMSOL")
    a.axhline(0, color=GRIS, lw=0.8)
    a.set(xlabel="Voltaje (V)", ylabel="Corriente que entrega (mA/cm²)", xlim=(0, 0.82))
    a.legend(loc="lower left")
    panel(a, "a", "Unión con un borde de grano")
    for row, color, name in zip(error, (MORADO, NARANJA), ("resistencia de una lámina", "carga de un borde de grano")):
        b.loglog(1 / np.array(finer), row, "o-", ms=4, lw=1.4, color=color, label=name)
    b.set(xlabel="Pasos, respecto a la malla inicial", ylabel="Error (%)", xticks=[0.25, 0.5, 1], xticklabels=["1/4", "1/2", "1"],
          yticks=[0.1, 0.2, 0.5, 1.0], yticklabels=["0.1", "0.2", "0.5", "1"], ylim=(0.06, 2.4))
    b.minorticks_off()
    b.legend(loc="upper left")
    panel(b, "b", "Error al afinar la malla")
    save(fig, "val_dos_dimensiones")
    return ("val_dos_dimensiones: diferencia con COMSOL [%] " + " ".join(f"{d:+.2f}" for d in 100 * (points / checks.COMSOL_J - 1))
            + "; lámina y carga [%] " + " | ".join(" ".join(f"{e:.3f}" for e in row) for row in error))


FIGURES = [dos_dedos, dos_grano, val_dos_dimensiones]
