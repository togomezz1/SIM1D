"""Óptica: espectro solar y coeficientes de absorción.

Longitudes de onda en nm, energías en eV, absorción en 1/cm.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources

import numpy as np

HC_EV_NM = 1239.841984  # h*c [eV nm]
Q = 1.602176634e-19     # carga elemental [C]


@lru_cache(maxsize=1)
def am15g() -> tuple[np.ndarray, np.ndarray]:
    """Espectro AM1.5G: longitud de onda [nm] e irradiancia [W m^-2 nm^-1]."""
    with resources.files("sim1d").joinpath("data/am15g.csv").open(encoding="utf-8") as f:
        data = np.loadtxt(f, delimiter=",")
    return data[:, 0], data[:, 1]


def photon_flux(wavelength_nm: np.ndarray, suns: float = 1.0) -> np.ndarray:
    """Flujo de fotones AM1.5G en el intervalo de cada longitud de onda [cm^-2 s^-1]."""
    wl, irradiance = am15g()
    # Integral acumulada exacta del flujo espectral, repartida entre los puntos pedidos.
    per_nm = irradiance * 1e-4 * wl / (HC_EV_NM * Q)
    cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (per_nm[1:] + per_nm[:-1]) * np.diff(wl))])
    mid = 0.5 * (wavelength_nm[1:] + wavelength_nm[:-1])
    edges = np.concatenate([[wavelength_nm[0]], mid, [wavelength_nm[-1]]])
    return suns * np.diff(np.interp(edges, wl, cumulative))


@lru_cache(maxsize=1)
def _silicon_table() -> np.ndarray:
    with resources.files("sim1d").joinpath("data/si_alpha.csv").open(encoding="utf-8") as f:
        return np.loadtxt(f, delimiter=",")


def alpha_silicon(wavelength_nm: np.ndarray) -> np.ndarray:
    """Absorción medida del silicio cristalino a 300 K (Green y Keevers, 1995).

    Se interpola el logaritmo, porque alpha cae varias décadas cerca del gap.
    """
    wl, alpha = _silicon_table().T
    return np.exp(np.interp(wavelength_nm, wl, np.log(alpha), right=-np.inf))


def alpha_sqrt(wavelength_nm: np.ndarray, Eg: float, A: float, B: float = 0.0) -> np.ndarray:
    """Borde de absorción directo: (A + B/hv) * sqrt(hv - Eg)."""
    E = HC_EV_NM / np.asarray(wavelength_nm, dtype=float)
    return (A + B / E) * np.sqrt(np.clip(E - Eg, 0, None))


def alpha_for(absorption: dict, wavelength_nm: np.ndarray, Eg: float) -> np.ndarray:
    """Evalúa el modelo de absorción de una capa descrito como diccionario."""
    model = absorption.get("model", "none")
    if model == "none":
        return np.zeros_like(wavelength_nm)
    if model == "sqrt":
        return alpha_sqrt(wavelength_nm, Eg, absorption.get("A", 1e5), absorption.get("B", 0.0))
    if model == "silicon":
        return alpha_silicon(wavelength_nm)
    if model == "table":
        wl = np.asarray(absorption["wavelength_nm"], dtype=float)
        a = np.asarray(absorption["alpha"], dtype=float)
        order = np.argsort(wl)
        return np.interp(wavelength_nm, wl[order], a[order], left=a[order][0], right=0.0)
    raise ValueError(f"modelo de absorción desconocido: {model!r}")
