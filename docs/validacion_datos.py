"""Vuelve a correr la validación contra SCAPS-1D y guarda las diferencias en docs/datos/, de donde salen las gráficas.

    python docs/validacion_datos.py [--espectro "AM1_5G 1 sun.spe"] [--pvlc PVLC] [--patel perovskite-agents] [--ionmonger simulation_2.0.mat]

Sin opciones usa solo lo que viene en este repositorio (Hamrouni et al. y los artículos). Las opciones agregan el espectro que
trae SCAPS, los dos conjuntos que hay que descargar de su sitio, porque no declaran licencia, y la simulación de referencia
de IonMonger, que tiene otra (AGPL-3.0). De esta última solo se guardan las corrientes de SIM1D y las diferencias.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "validation"))

import articles  # noqa: E402
import scaps_compare  # noqa: E402
import scaps_files as sf  # noqa: E402
import scaps_hamrouni as ham  # noqa: E402
import scaps_lecorre as lec  # noqa: E402
from scaps_run import performance, solver, with_scaps_kt  # noqa: E402
from sim1d.optics import Q  # noqa: E402

INSTALLED, SCAPS = "instalado", "constantes de SCAPS"


def hamrouni(job):
    group, i, spectrum = job
    name, cell, Rs, Rsh, ref = list(ham.cells(group))[i]
    d = ham.compare(cell, Rs, Rsh, ref, spectrum)
    return ["Hamrouni et al.", f"{ham.GROUPS[group]}: {name}", SCAPS if spectrum else INSTALLED, *d[:3]]


def lecorre(root):
    for family, n, device, iv in lec.cells(root):
        curve = sf.read_iv(iv)[0]
        ref, text = curve.summary, iv.read_text(encoding="latin-1")
        declared = float(re.search(r"Total generation, photons/cm2/s\s+([\d.eE+]+)", text)[1])
        integrated = curve.columns["j_total_gen(mA/cm2)"][0] * 1e-3 / Q
        for mode, dev, T, photons in ((INSTALLED, device, 300.0, declared), (SCAPS, *with_scaps_kt(device), integrated)):
            m = performance(solver(dev, T, lec.uniform(dev, photons)))
            yield ["Grupo de Le Corre", f"{family}: {n}", mode, 1e3 * (m[0] - ref["Voc"]), 100 * (m[1] / ref["Jsc"] - 1), m[2] - ref["FF"]]


def patel(root, spectrum):
    base = next(Path(root).rglob("*02_graded_pin_exptail.def"))
    for s in (None, spectrum):
        ref, ours, _ = scaps_compare.compare(base, base.with_suffix(".iv"), s)
        yield ["Patel", base.stem, SCAPS if s else INSTALLED, 1e3 * (ours[0] - ref[0]), 100 * (ours[1] / ref[1] - 1), ours[2] - ref[2]]


def ionmonger(path):
    """El barrido de vuelta y el de ida, ordenados por voltaje."""
    import numpy as np
    from scipy.io import loadmat

    import ionmonger as im

    sol = loadmat(path, squeeze_me=True, struct_as_record=False)["sol"]
    J, _ = im.scan(sol)
    theirs = sol.J.astype(float)
    down, up = slice(200, 99, -1), slice(200, 301)
    return np.column_stack([sol.V[up], J[down], J[up], (J - theirs)[down], (J - theirs)[up]]).tolist()


def write(name, header, rows):
    with open(HERE / "datos" / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows([[f"{x:.5g}" if isinstance(x, float) else x for x in r] for r in rows])
    print(f"{name}: {len(rows)} filas")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("--espectro", "--pvlc", "--patel", "--ionmonger"):
        p.add_argument(option)
    a = p.parse_args()
    (HERE / "datos").mkdir(exist_ok=True)
    if a.ionmonger:
        write("ionmonger.csv", ["V", "J_bajando", "J_subiendo", "diferencia_bajando", "diferencia_subiendo"], ionmonger(a.ionmonger))
    with ProcessPoolExecutor() as pool:
        jobs = [(g, i, s) for s in filter(lambda s: s is None or s, dict.fromkeys((None, a.espectro)))
                for g in ham.GROUPS for i in range(len(list(ham.cells(g))))]
        rows = list(pool.map(hamrouni, jobs, chunksize=4))
        if a.pvlc:
            rows += lecorre(a.pvlc)
        if a.patel and a.espectro:
            rows += patel(a.patel, a.espectro)
        write("scaps.csv", ["conjunto", "celda", "modo", "dVoc_mV", "dJsc_pct", "dFF_puntos"], rows)
        cells = articles.cells()
        out = [[c.article, c.name, *c.published, *m, 100 * (m[3] / c.published[3] - 1)]
               for c, m in zip(cells, pool.map(articles._job, [(c, None) for c in cells]))]
    write("articulos.csv", ["articulo", "celda", *(f"{k}_{who}" for who in ("publicado", "sim1d") for k in ("Voc_V", "Jsc_mAcm2", "FF_pct", "eta_pct")),
                            "error_eta_pct"], out)
