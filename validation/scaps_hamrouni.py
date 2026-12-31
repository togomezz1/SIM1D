"""Compara SIM1D con 188 resultados de SCAPS-1D 3.3.12, de 176 celdas de perovskita distintas.

    python validation/scaps_hamrouni.py                 constantes físicas y espectro ASTM G173 de SIM1D
    python validation/scaps_hamrouni.py ESPECTRO.spe    kT y espectro de SCAPS

El segundo modo usa el archivo "AM1_5G 1 sun.spe" que trae SCAPS (aquí no se incluye) y separa los errores
numéricos de las diferencias de constantes. Los datos son de Hamrouni et al. (2026), CC BY 4.0: ver
data/hamrouni_2026/ATTRIBUTION.md.

Las interfaces de estas celdas tienen activado el túnel dentro de cada banda. Solo se nota en la celda con PEDOT:PSS,
donde una barrera de pocos nanómetros frena a los huecos: con las constantes de SCAPS su Voc difiere 0.1 mV, y sin túnel, 1.5 mV.
"""

from __future__ import annotations

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import scaps_files as sf
from light import Light
from scaps_run import conditions, performance, solver

DATA = Path(__file__).parent / "data" / "hamrouni_2026"
RS, RSH = 3.5, 1150.0  # las fijan los autores en todos los barridos, salvo en 6A
GROUPS = {"base": "Celdas base, y una con interfaz defectuosa", "1A": "Dopaje y alineación de bandas", "3A": "Capa de transporte de huecos",
          "4A": "Espesores", "5A": "Defectos del absorbedor", "6A": "Resistencias externas", "7B": "Espesor del absorbedor"}


def table(name):
    with open(DATA / name, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load(code):
    return sf.read_definition(DATA / "def" / f"GoldMaster_{code}.def")


def window_alpha(Eg, urbach):
    """Absorción del ZrO2 dopado con la fórmula de los autores (scripts/phaseB_export.py): nm, 1/cm."""
    wl = np.arange(300.0, 1000.01, 5.0)
    x = 1240.0 / wl - Eg
    a = 7.4e4 * np.sqrt(urbach * np.log1p(np.exp(np.clip(x / urbach, -40, 40)))) + 140 * np.exp(np.clip(x / (2.2 * urbach), -25, 0))
    return wl, np.maximum(np.where(x < -0.15, a * np.exp((x + 0.15) / 0.02), a), 0.01)


def cells(group):
    """(nombre, celda, Rs, Rsh, (Voc, Jsc, FF, eta) según SCAPS) de un grupo."""
    if group == "base":
        for r in table("baseline/summary.csv"):
            yield r["Sample"], load(r["Sample"]), RS, RSH, tuple(float(r[f"SCAPS1D_{k}"]) for k in ("Voc_V", "Jsc_mA_cm2", "FF_Percent", "PCE_Percent"))
        k, s = load("S3"), sf.read_iv(DATA / "baseline" / "prod_S3_Nit2e12.iv")[0].summary
        k.device.interfaces[1].defects[0].Nt = 2e12
        yield "S3, Nit = 2e12 cm-2", k, RS, RSH, (s["Voc"], s["Jsc"], s["FF"], s["eta"])
        return
    for r in table(f"sweeps/{group}.csv"):
        k, Rs, Rsh = load("S3"), RS, RSH
        htl, absorber, etl = k.device.layers
        if group == "1A":
            name, x = r["Label"], float(r["CoDoping_Total_Percent"])
            etl.Eg, etl.chi = float(r["Eg_eV"]), float(r["Chi_eV"])
            if name[0] == "S":
                k = load(name[:2])  # es una de las celdas base
            elif x < 5:
                t = x / 5
                etl.Nd = 10 ** (np.log10(4.5e15) + (np.log10(1.9e19) - np.log10(4.5e15)) * t**0.75)
                etl.mu_n = round(6.4 + 12.1 * t, 2)
                k.absorption_files[2] = f"ZrO2_sw{x:.0f}.abs"
            else:
                etl.Nd, etl.mu_n = {6: (1.4e19, 15.0), 7: (8.5e18, 12.2), 8: (4.0e18, 9.8)}[round(x)]
                k.absorption_files[2] = (etl.Eg, 0.048 + 0.006 * (x - 5))
        elif group == "3A":
            name, htl.Na = r["HTL"], float(r["NA_cm3"])
            htl.thickness_um = float(r["Thickness_nm"]) / 1e3
            htl.Eg, htl.chi, htl.eps = float(r["Eg_eV"]), float(r["Chi_eV"]), float(r["Eps_r"])
            htl.mu_n = htl.mu_p = float(r["Hole_Mobility_cm2_Vs"])
        elif group in ("4A", "7B"):
            absorber.thickness_um = float(r["Absorber_Thickness_nm"]) / 1e3
            etl.thickness_um = float(r.get("ETL_Thickness_nm", 90)) / 1e3
            name = f"ventana {1e3 * etl.thickness_um:.0f} nm, absorbedor {1e3 * absorber.thickness_um:.0f} nm"
        elif group == "5A":
            D = absorber.defects[0]
            D.Nt, D.Et = float(r["Nt_cm3"]), float(r["Et_eV"])
            D.sigma_n = D.sigma_p = float(r["Sigma_cm2"])
            name = f"Nt = {D.Nt:.0e}, Et = {D.Et:.1f}, sigma = {D.sigma_n:.0e}"
        else:
            Rs, Rsh = float(r["Rs_Ohm_cm2"]), float(r["Rsh_Ohm_cm2"])
            name = f"Rs = {Rs:g}, Rsh = {Rsh:g}"
        yield name, k, Rs, Rsh, tuple(float(r[c]) for c in ("Voc_V", "Jsc_mA_cm2", "FF_Percent", "PCE_Percent"))


def prepare(cell, spectrum=None):
    """Resolvedor iluminado. Con `spectrum`, un archivo de SCAPS, usa también su kT."""
    device, T, wl, flux = conditions(cell.device, spectrum)
    alpha = []
    for f in cell.absorption_files:
        if isinstance(f, tuple):
            x, a = window_alpha(*f)
            alpha.append(np.exp(np.interp(wl, x, np.log(a))))
        else:
            alpha.append(sf.alpha_from_file(DATA / "absorption" / f, wl))
    return solver(device, T, Light(flux, alpha, cell.transmission, cell.light_side == "left"))


def full_curves(code, spectrum=None):
    """De una celda base: mayor diferencia de la curva J-V [mA/cm2], y mayor y media cuadrática de la EQE [puntos]."""
    cell = load(code)
    s = prepare(cell, spectrum)
    jv = np.genfromtxt(DATA / "baseline" / f"{code}_jv.csv", delimiter=",", skip_header=1, encoding="utf-8-sig")
    dJ = []
    for V, J in jv:
        v = V + RS * J * 1e-3  # voltaje interno de ese punto en SCAPS
        s.solve(v)
        dJ.append(1e3 * (s.current() + v / RSH) + J)
    wl, eqe = np.genfromtxt(DATA / "baseline" / f"{code}_eqe.csv", delimiter=",", skip_header=1, encoding="utf-8-sig").T
    alpha = [sf.alpha_from_file(DATA / "absorption" / f, wl) for f in cell.absorption_files]
    s.solve(0.0)
    dQ = 100 * Light(None, alpha, cell.transmission, cell.light_side == "left").quantum_efficiency(s) - eqe
    return np.abs(dJ).max(), np.abs(dQ).max(), np.sqrt(np.mean(dQ**2))


def compare(cell, Rs, Rsh, ref, spectrum=None):
    """Diferencias SIM1D - SCAPS: Voc [mV], Jsc [%], FF [puntos], eficiencia [puntos]."""
    m = performance(prepare(cell, spectrum), Rs, 1 / Rsh if Rsh else 0.0)
    return 1e3 * (m[0] - ref[0]), 100 * (m[1] / ref[1] - 1), m[2] - ref[2], m[3] - ref[3]


def _job(args):
    group, i, spectrum = args
    name, cell, Rs, Rsh, ref = list(cells(group))[i]
    return group, name, ref, compare(cell, Rs, Rsh, ref, spectrum)


if __name__ == "__main__":
    spectrum = sys.argv[1] if len(sys.argv) > 1 else None
    jobs = [(g, i, spectrum) for g in GROUPS for i in range(len(list(cells(g))))]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(_job, jobs, chunksize=4))
    everything = np.abs([r[3] for r in results])
    print(f"{len(results)} resultados, " + ("kT y espectro de SCAPS" if spectrum else "constantes y espectro de SIM1D"))
    print(f"{'mayor diferencia':52s} {'Voc [mV]':>9s} {'Jsc [%]':>9s} {'FF [pt]':>9s} {'efic. [pt]':>10s}")
    for g, title in GROUPS.items():
        rows = [r for r in results if r[0] == g]
        e = np.abs([r[3] for r in rows])
        print(f"{title + f' ({len(rows)})':52s} " + " ".join(f"{x:9.3f}" for x in e.max(0)) + f"   peor Voc: {rows[e[:, 0].argmax()][1]}")
    print(f"{'Mediana de todas':52s} " + " ".join(f"{x:9.3f}" for x in np.median(everything, 0)))
    print("\nCurvas completas de las celdas base")
    for code in ("S0", "S1", "S2", "S3"):
        print("  {}: J-V, mayor diferencia {:.4f} mA/cm2; EQE, mayor diferencia {:.2f} puntos, rms {:.2f}".format(code, *full_curves(code, spectrum)))
