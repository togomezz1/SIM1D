"""Óptica: espectro solar, absorción de los materiales y reparto de la luz en el dispositivo.

Longitudes de onda en nm, energías en eV, absorción en 1/cm.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources

import numpy as np

from . import _core
from .model import Conditions, Device, Layer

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


# ---------------------------------------------------------------- materiales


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


# ---------------------------------------------------------------- reparto de la luz


def layer_alpha(layer: Layer, wl: np.ndarray, position: np.ndarray, T: float = 300.0) -> np.ndarray:
    """Absorción de una capa [1/cm]: una fila por longitud de onda y una columna por posición (0 a 1)."""
    if layer.grading is None:
        Eg = layer.Eg + layer.gap_change(T)[0]
        return np.repeat(_shifted(layer.absorption, wl, layer.Eg, np.array([Eg])), len(position), axis=1)
    y = layer.grading.composition(position)
    ends = [layer.at(x) for x in position]
    Eg = np.array([m.Eg + m.gap_change(T)[0] for m in ends])
    first = _shifted(layer.absorption, wl, layer.Eg, Eg)
    if layer.grading.absorption is None:
        return first
    second = _shifted(layer.grading.absorption, wl, layer.grading.end.get("Eg", layer.Eg), Eg)
    # Promedio logarítmico de los dos materiales puros, como en SCAPS-1D.
    with np.errstate(divide="ignore"):
        return np.exp((1 - y) * np.log(first) + y * np.log(second), where=(first > 0) & (second > 0),
                      out=np.zeros_like(first))


def _shifted(absorption: dict, wl: np.ndarray, Eg: float, target: np.ndarray) -> np.ndarray:
    """Absorción de un material de gap Eg llevada a otros gaps, una columna por cada uno.

    El espectro se estira para que su borde quede en el gap nuevo, dejando quieto el ultravioleta.
    """
    if absorption.get("model") == "sqrt":  # el modelo ya depende del gap
        return np.stack([alpha_for(absorption, wl, g) for g in target], axis=1)
    fixed, edge = 300.0, HC_EV_NM / Eg
    new_edge = HC_EV_NM / target
    source = np.where(wl[:, None] > fixed, fixed + (wl[:, None] - fixed) * (edge - fixed) / (new_edge - fixed),
                      wl[:, None])
    return alpha_for(absorption, source.ravel(), Eg).reshape(source.shape)


def beer_lambert(depth: np.ndarray, from_left: bool = True) -> np.ndarray:
    """Fracción de la luz que queda en cada tramo, dada la profundidad óptica de cada uno."""
    if not from_left:
        return beer_lambert(depth[:, ::-1])[:, ::-1]
    before = np.cumsum(depth, axis=1) - depth
    return np.exp(-before) * -np.expm1(-depth)


def absorbed_fraction(device: Device, cond: Conditions, solver: _core.Solver, wl: np.ndarray) -> np.ndarray:
    """Fracción de los fotones incidentes que absorbe cada media caja de la malla.

    Una fila por longitud de onda. Es exacta dentro de cada media caja: la cantidad de fotones
    absorbidos no depende de la malla.
    """
    layer, x0, x1 = solver.half_boxes()
    depth = np.zeros((len(wl), len(layer)))
    for k, L in enumerate(device.layers):
        mine = layer == k
        middle = 0.5 * (x0[mine] + x1[mine]) / (L.thickness_um * 1e-4)
        depth[:, mine] = layer_alpha(L, wl, middle, cond.T) * (x1 - x0)[mine]
    return (1 - cond.reflectance) * beer_lambert(depth, cond.light_side == "left")


SOLAR_NM = np.arange(280.0, 2001.0, 2.0)


def solar_generation(device: Device, cond: Conditions, solver: _core.Solver) -> np.ndarray:
    """Pares electrón-hueco que crea el Sol en cada media caja [1/(cm^2 s)]."""
    return photon_flux(SOLAR_NM, cond.suns) @ absorbed_fraction(device, cond, solver, SOLAR_NM)
