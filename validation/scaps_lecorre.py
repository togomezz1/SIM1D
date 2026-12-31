"""Compara SIM1D con 37 celdas de SCAPS-1D 3.3.07 publicadas por el grupo de V. M. Le Corre.

    git clone https://github.com/VMLC-PV/PVLC
    python validation/scaps_lecorre.py PVLC

Son las que ese grupo usa para verificar su propio simulador, SIMsalabim: celdas n-i-p con distintas capas de
transporte, con defectos en volumen, con defectos en las interfaces, y de una sola capa con contactos metálicos.
El repositorio no declara licencia, así que sus archivos no se incluyen aquí.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

import scaps_files as sf
from scaps_run import performance, solver, with_scaps_kt
from sim1d import Contact, Device, Layer, _core
from sim1d.optics import Q

FAMILIES = {"Capas de transporte": ("Pin-nip Configuration", "TLtest{}.iv"), "Defectos en volumen": ("Traps Configuration", "traptest{}.iv"),
            "Defectos de interfaz": ("Interface Traps Configuration", "iftest{}.iv"), "Una capa, contactos metálicos": ("MIM Configuration", "test{}.iv")}
# Celdas de una capa, descritas en la presentación del repositorio: espesor [um], Eg, mu_n, mu_p, B, y las dos
# funciones de trabajo, en el orden de los archivos (izquierda, derecha).
SINGLE = {"ref": (0.3, 1.6, 1, 1, 1e-12, 5.2, 3.6), "1": (0.3, 1.6, 1, 1, 1e-11, 5.2, 3.6), "2": (0.3, 1.6, 1e-3, 1e-3, 1e-12, 5.2, 3.6),
          "3": (0.3, 1.6, 1, 1e-3, 1e-12, 3.6, 5.2), "4": (0.1, 1.6, 1, 1, 1e-12, 5.2, 3.6), "5": (0.3, 1.6, 1, 1, 1e-12, 5.0, 3.8),
          "6": (0.3, 1.2, 1, 1, 1e-12, 4.8, 3.6)}


def single_layer(d, Eg, mu_n, mu_p, B, left, right):
    L = Layer("AL", d, Eg=Eg, chi=3.6, eps=24.1, Nc=5e18, Nv=5e18, mu_n=mu_n, mu_p=mu_p, B_rad=B)
    return Device("una capa", [L], [], Contact(False, left), Contact(False, right))


def uniform(device, photons):
    """Generación uniforme en la capa activa: absorción tan débil que no decae con la profundidad."""
    k = [L.name for L in device.layers].index("AL")
    g = _core.Illumination()
    g.flux = [photons / 1e-9]
    g.alpha = [[1e-9 / (L.thickness_um * 1e-4) if i == k else 0.0] for i, L in enumerate(device.layers)]
    return g


def cells(root):
    for family, (folder, name) in FAMILIES.items():
        here = Path(root) / "codes" / "Test simulation" / folder
        for n in ["ref", *map(str, range(1, 12))]:
            iv = next(iter(sorted(here.glob("*" + name.format(n)))), None)
            if iv is None or (family.startswith("Una") and n not in SINGLE):
                continue
            device = single_layer(*SINGLE[n]) if family.startswith("Una") else sf.read_definition(here / f"SCAPS settings {n}.scaps").device
            yield family, n, device, iv


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = {}
    for family, n, device, iv in cells(sys.argv[1]):
        curve = sf.read_iv(iv)[0]
        ref, text = curve.summary, iv.read_text(encoding="latin-1")
        declared = float(re.search(r"Total generation, photons/cm2/s\s+([\d.eE+]+)", text)[1])
        integrated = curve.columns["j_total_gen(mA/cm2)"][0] * 1e-3 / Q  # la que SCAPS obtuvo en su malla
        row = []
        for dev, T, photons in ((device, 300.0, declared), (*with_scaps_kt(device), integrated)):
            m = performance(solver(dev, T, uniform(dev, photons)))
            row.append((1e3 * (m[0] - ref["Voc"]), 100 * (m[1] / ref["Jsc"] - 1), m[2] - ref["FF"]))
        out.setdefault(family, []).append(row)
    print(f"{'mayor diferencia':42s} {'constantes de SIM1D':>32s}   {'constantes de SCAPS':>32s}")
    print(f"{'':42s} " + "   ".join([f"{'Voc [mV]':>10s} {'Jsc [%]':>10s} {'FF [pt]':>10s}"] * 2))
    for family, rows in [*out.items(), ("Todas", sum(out.values(), []))]:
        e = np.abs(rows).max(0)
        print(f"{family + f' ({len(rows)})':42s} " + "   ".join(" ".join(f"{x:10.3f}" for x in level) for level in e))
