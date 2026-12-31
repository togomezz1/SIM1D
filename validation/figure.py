"""Dibuja scaps_vs_sim1d.png: curvas J-V y EQE de SCAPS-1D (puntos) y de SIM1D (líneas) en las celdas base de Hamrouni et al.

    python validation/figure.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import scaps_files as sf
from scaps_hamrouni import DATA, RS, RSH, load, prepare
from scaps_run import illumination

COLORS = {"S0": "#257de0", "S1": "#f47230", "S2": "#00b894", "S3": "#f2a600"}
WINDOW = {"S0": "ZrO2 puro", "S1": "ZrO2 con F", "S2": "ZrO2 con Ti", "S3": "ZrO2 con F y Ti"}
INK, MUTED, GRID = "#191919", "#5f6368", "#ebecef"

if __name__ == "__main__":
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.edgecolor": "#dcdfe4", "axes.spines.top": False, "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for code, color in COLORS.items():
        cell = load(code)
        s = prepare(cell)
        V, J = np.genfromtxt(DATA / "baseline" / f"{code}_jv.csv", delimiter=",", skip_header=1, encoding="utf-8-sig").T
        ours = []
        for v in np.linspace(0.0, 1.16, 117):  # voltaje interno
            s.solve(float(v))
            j = s.current() + v / RSH
            ours.append((v + RS * j, -1e3 * j))
        ours = np.array(ours)
        left.plot(*ours[ours[:, 1] > -6].T, color=color, lw=2, label=WINDOW[code])
        left.plot(V[::4], J[::4], "o", ms=5.5, mfc="white", mec=color, mew=1.4)
        wl, eqe = np.genfromtxt(DATA / "baseline" / f"{code}_eqe.csv", delimiter=",", skip_header=1, encoding="utf-8-sig").T
        fine = np.arange(300.0, 851.0, 2.0)
        s.solve(0.0)
        alpha = [sf.alpha_from_file(DATA / "absorption" / f, fine) for f in cell.absorption_files]
        q = 100 * np.array(s.quantum_efficiency(illumination(np.ones(len(fine)), alpha, cell.transmission, cell.light_side)))
        right.plot(fine, q, color=color, lw=2)
        right.plot(wl, eqe, "o", ms=5.5, mfc="white", mec=color, mew=1.4)
    left.plot([], [], "o", ms=5.5, mfc="white", mec=MUTED, mew=1.4, label="puntos: SCAPS-1D")
    left.plot([], [], color=MUTED, lw=2, label="líneas: SIM1D")
    left.set(xlabel="Voltaje (V)", ylabel="Densidad de corriente (mA/cm²)", xlim=(0, 1.2), ylim=(0, 21), yticks=range(0, 21, 5))
    right.set(xlabel="Longitud de onda (nm)", ylabel="Eficiencia cuántica externa (%)", xlim=(290, 850), ylim=(0, 100))
    for ax in (left, right):
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    left.legend(frameon=False, loc="lower left", fontsize=9)
    fig.savefig(Path(__file__).parent / "scaps_vs_sim1d.png", dpi=160)
