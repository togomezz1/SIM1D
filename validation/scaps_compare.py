"""Compara SIM1D con una simulación de SCAPS-1D, a partir de los archivos que guarda SCAPS.

    python validation/scaps_compare.py CELDA.def RESULTADO.iv [ESPECTRO.spe] [CARPETA_ABS]

CELDA es la definición (.def o .scaps) y RESULTADO la curva J-V calculada con ella. Si se da el espectro de SCAPS
("AM1_5G 1 sun.spe") también se usa su kT, y lo que queda es la diferencia numérica. CARPETA_ABS es donde están los
archivos .abs, si la celda los usa. Si la definición tiene algo que SIM1D no modela, lo dice y no compara.

Voc: SCAPS lo interpola entre los puntos de su barrido. Con pasos de 20 mV ese valor puede estar corrido 0.4 mV
aunque las curvas sean iguales; por eso también se comparan las corrientes punto por punto.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

import scaps_files as sf
from light import Light
from scaps_run import conditions, performance, solver
from sim1d import optics


def compare(definition, result, spectrum=None, absorption="."):
    """(resumen de SCAPS, resumen de SIM1D, mayor diferencia de corriente [mA/cm2] entre 0 y Voc)."""
    case, curve = sf.read_definition(definition), sf.read_iv(result)[0]
    m = re.search(r"Temperature\s+([\d.]+)\s+K", Path(result).read_text(encoding="latin-1"))
    device, T, wl, flux = conditions(case.device, spectrum, float(m[1]) if m else 300.0)
    alpha = [optics.alpha_for(L.absorption, wl, L.Eg) if f is None else sf.alpha_from_file(Path(absorption) / f, wl)
             for L, f in zip(device.layers, case.absorption_files)]
    s = solver(device, T, Light(flux, alpha, case.transmission, case.light_side == "left"))
    ours = performance(s, case.Rs, case.Gsh)
    ref = tuple(curve.summary[k] for k in ("Voc", "Jsc", "FF", "eta"))
    worst = float("nan")
    if not case.Rs:
        use = (curve.V >= 0) & (curve.V <= ref[0])
        worst = 0.0
        for V, J in zip(curve.V[use], curve.J[use]):
            s.solve(float(V))
            worst = max(worst, abs(1e3 * (s.current() + case.Gsh * V) - J))
    return ref, ours, worst


if __name__ == "__main__":
    if not 3 <= len(sys.argv) <= 5:
        sys.exit(__doc__)
    ref, ours, worst = compare(*sys.argv[1:])
    print(f"{'':10s} {'Voc [V]':>10s} {'Jsc [mA/cm2]':>13s} {'FF [%]':>9s} {'efic. [%]':>10s}")
    for name, v in (("SCAPS", ref), ("SIM1D", ours)):
        print(f"{name:10s} {v[0]:10.6f} {v[1]:13.5f} {v[2]:9.4f} {v[3]:10.4f}")
    print(f"diferencia: Voc {1e3 * (ours[0] - ref[0]):+.3f} mV, Jsc {100 * (ours[1] / ref[1] - 1):+.3f} %, FF {ours[2] - ref[2]:+.3f} puntos")
    if np.isfinite(worst):
        print(f"mayor diferencia de corriente entre 0 y Voc: {worst:.4f} mA/cm2")
