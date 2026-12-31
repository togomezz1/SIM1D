"""Óptica: espectro solar, absorción de los materiales y reparto de la luz en el dispositivo.

Longitudes de onda en nm, energías en eV, absorción en 1/cm.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

import numpy as np

from . import _core
from .model import Conditions, Device, Layer, OpticalLayer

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
def materials() -> dict[str, str]:
    """Biblioteca de índices de refracción: nombre de cada material y de dónde salen sus datos."""
    out = {}
    for f in sorted(resources.files("sim1d").joinpath("data/nk").iterdir(), key=lambda f: f.name.lower()):
        if f.name.endswith(".csv"):
            with f.open(encoding="utf-8") as text:
                out[f.name[:-4]] = text.readline().lstrip("# ").strip()
    return out


@lru_cache(maxsize=None)
def material_table(name: str) -> np.ndarray:
    """Longitud de onda [nm], índice de refracción n y coeficiente de extinción k de un material de la biblioteca."""
    if name not in materials():
        raise ValueError(f"no hay un material óptico llamado {name!r}")
    with resources.files("sim1d").joinpath(f"data/nk/{name}.csv").open(encoding="utf-8") as f:
        return np.loadtxt(f, delimiter=",")


def _log_interp(x: np.ndarray, xp: np.ndarray, fp: np.ndarray, right: float | None = None) -> np.ndarray:
    """Interpola el logaritmo, porque la absorción cae varias décadas cerca del gap."""
    with np.errstate(divide="ignore"):
        return np.exp(np.interp(x, xp, np.log(np.maximum(fp, 1e-30)), right=right)) * (np.interp(x, xp, fp) > 0)


@lru_cache(maxsize=1)
def _silicon_table() -> np.ndarray:
    with resources.files("sim1d").joinpath("data/si_alpha.csv").open(encoding="utf-8") as f:
        return np.loadtxt(f, delimiter=",")


def alpha_silicon(wavelength_nm: np.ndarray) -> np.ndarray:
    """Absorción medida del silicio cristalino a 300 K (Green y Keevers, 1995)."""
    wl, alpha = _silicon_table().T
    return _log_interp(wavelength_nm, wl, alpha, right=-np.inf)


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
    if model == "material":
        wl, _, k = material_table(absorption["name"]).T
        return 4e7 * np.pi * _log_interp(wavelength_nm, wl, k) / wavelength_nm
    if model == "table":
        wl, a = _columns(absorption, "alpha")
        return np.interp(wavelength_nm, wl, a, left=a[0], right=0.0)
    raise ValueError(f"modelo de absorción desconocido: {model!r}")


def index_for(absorption: dict, wavelength_nm: np.ndarray, default: float) -> np.ndarray:
    """Índice de refracción que acompaña a una absorción; `default` si el modelo no trae uno."""
    model = absorption.get("model", "none")
    if model in ("material", "silicon"):
        wl, n, _ = material_table(absorption["name"] if model == "material" else "Si").T
    elif model == "table" and "n" in absorption:
        wl, n = _columns(absorption, "n")
    else:
        return np.full(np.shape(wavelength_nm), float(default))
    return np.interp(wavelength_nm, wl, n)


def _columns(absorption: dict, key: str) -> tuple[np.ndarray, np.ndarray]:
    wl = np.asarray(absorption["wavelength_nm"], dtype=float)
    order = np.argsort(wl)
    return wl[order], np.asarray(absorption[key], dtype=float)[order]


# ---------------------------------------------------------------- absorción dentro de una capa


def layer_alpha(layer: Layer, wl: np.ndarray, position: np.ndarray, T: float = 300.0) -> np.ndarray:
    """Absorción de una capa [1/cm]: una fila por longitud de onda y una columna por posición (0 a 1)."""
    if layer.grading is None:
        Eg = layer.Eg + layer.gap_change(T)[0]
        return np.repeat(_shifted(alpha_for, layer.absorption, wl, layer.Eg, np.array([Eg])), len(position), axis=1)
    y, Eg = _composition(layer, position, T)
    first = _shifted(alpha_for, layer.absorption, wl, layer.Eg, Eg)
    if layer.grading.absorption is None:
        return first
    second = _shifted(alpha_for, layer.grading.absorption, wl, layer.grading.end.get("Eg", layer.Eg), Eg)
    # Promedio logarítmico de los dos materiales puros, como en SCAPS-1D.
    with np.errstate(divide="ignore"):
        return np.exp((1 - y) * np.log(first) + y * np.log(second), where=(first > 0) & (second > 0),
                      out=np.zeros_like(first))


def layer_index(layer: Layer, wl: np.ndarray, position: np.ndarray, T: float = 300.0) -> np.ndarray:
    """Índice de refracción de una capa, con la misma forma que `layer_alpha`."""
    evaluate = lambda n: lambda absorption, w, _: index_for(absorption, w, n)
    n0 = layer.refractive_index
    if layer.grading is None:
        Eg = layer.Eg + layer.gap_change(T)[0]
        return np.repeat(_shifted(evaluate(n0), layer.absorption, wl, layer.Eg, np.array([Eg])), len(position), axis=1)
    y, Eg = _composition(layer, position, T)
    end = layer.grading.end
    other = layer.grading.absorption or layer.absorption
    return ((1 - y) * _shifted(evaluate(n0), layer.absorption, wl, layer.Eg, Eg)
            + y * _shifted(evaluate(end.get("refractive_index", n0)), other, wl, end.get("Eg", layer.Eg), Eg))


def _composition(layer: Layer, position: np.ndarray, T: float) -> tuple[np.ndarray, np.ndarray]:
    """Composición y gap de una capa graduada en cada posición."""
    here = [layer.at(x) for x in position]
    return layer.grading.composition(position), np.array([m.Eg + m.gap_change(T)[0] for m in here])


def _shifted(evaluate, absorption: dict, wl: np.ndarray, Eg: float, target: np.ndarray) -> np.ndarray:
    """Una propiedad óptica de un material de gap Eg llevada a otros gaps, una columna por cada uno.

    El espectro se estira para que su borde quede en el gap nuevo, dejando quieto el ultravioleta.
    """
    if absorption.get("model") == "sqrt":  # el modelo ya depende del gap
        return np.stack([evaluate(absorption, wl, g) for g in target], axis=1)
    fixed, edge = 300.0, HC_EV_NM / Eg
    new_edge = HC_EV_NM / target
    source = np.where(wl[:, None] > fixed, fixed + (wl[:, None] - fixed) * (edge - fixed) / (new_edge - fixed),
                      wl[:, None])
    return evaluate(absorption, source.ravel(), Eg).reshape(source.shape)


# ---------------------------------------------------------------- reparto de la luz


@dataclass
class Light:
    """A dónde van los fotones que llegan, en fracciones: una fila por longitud de onda."""

    absorbed: np.ndarray     # en cada media caja de la malla: crean pares electrón-hueco
    parasitic: np.ndarray    # en cada capa óptica, de izquierda a derecha: se pierden
    reflected: np.ndarray
    transmitted: np.ndarray


def beer_lambert(depth: np.ndarray, from_left: bool = True) -> np.ndarray:
    """Fracción de la luz que queda en cada tramo, dada la profundidad óptica de cada uno."""
    if not from_left:
        return beer_lambert(depth[:, ::-1])[:, ::-1]
    before = np.cumsum(depth, axis=1) - depth
    return np.exp(-before) * -np.expm1(-depth)


def spread_light(device: Device, cond: Conditions, solver: _core.Solver, wl: np.ndarray) -> Light:
    """Reparte la luz en el dispositivo.

    Lo que absorbe cada media caja es exacto: la cantidad de fotones absorbidos no depende de la malla.
    """
    layer, x0, x1 = solver.half_boxes()
    alpha, index = np.zeros((len(wl), len(layer))), np.ones((len(wl), len(layer)))
    for k, L in enumerate(device.layers):
        mine = layer == k
        middle = 0.5 * (x0[mine] + x1[mine]) / (L.thickness_um * 1e-4)
        alpha[:, mine] = layer_alpha(L, wl, middle, cond.T)
        if cond.interference:
            index[:, mine] = layer_index(L, wl, middle, cond.T)
    if not cond.interference:
        depth = alpha * (x1 - x0)
        enter = 1 - cond.reflectance
        absorbed = enter * beer_lambert(depth, cond.light_side == "left")
        return Light(absorbed, np.zeros((len(wl), 0)), np.full(len(wl), float(cond.reflectance)),
                     enter * np.exp(-depth.sum(axis=1)))

    extinction = 1e-7 * wl / (4 * np.pi)  # de alpha [1/cm] a k
    slabs = []
    outside = [*device.left_optics, *device.right_optics]
    for i, o in enumerate(outside):
        if i == len(device.left_optics):
            slabs += _device_slabs(device, layer, x0, x1, index + 1j * extinction[:, None] * alpha)
        slabs.append(_optical_slab(o, wl, len(layer) + i))
    if not device.right_optics:
        slabs += _device_slabs(device, layer, x0, x1, index + 1j * extinction[:, None] * alpha)
    if cond.light_side == "right":
        slabs = [s.mirrored() for s in reversed(slabs)]
    absorbed, R, T = interference(slabs, wl, len(layer) + len(outside))
    return Light(absorbed[:, : len(layer)], absorbed[:, len(layer):], R, T)


def absorbed_fraction(device: Device, cond: Conditions, solver: _core.Solver, wl: np.ndarray) -> np.ndarray:
    """Fracción de los fotones incidentes que absorbe cada media caja de la malla."""
    return spread_light(device, cond, solver, wl).absorbed


SOLAR_NM = np.arange(280.0, 2001.0, 2.0)


def solar_generation(device: Device, cond: Conditions, solver: _core.Solver) -> np.ndarray:
    """Pares electrón-hueco que crea el Sol en cada media caja [1/(cm^2 s)]."""
    return photon_flux(SOLAR_NM, cond.suns) @ absorbed_fraction(device, cond, solver, SOLAR_NM)


# ---------------------------------------------------------------- interferencia

COHERENT_CM = 10e-4  # en una capa más gruesa las franjas se borran: ahí se suman intensidades y no campos


@dataclass
class Slab:
    """Capa que atraviesa la luz, dividida en tramos. Sus distancias se miden desde el lado por donde entra."""

    index: np.ndarray  # índice complejo n + ik: una fila por longitud de onda y una columna por tramo, o una sola
    edges: np.ndarray  # bordes de los tramos [cm], de 0 al espesor
    where: np.ndarray  # columna del resultado donde va lo que absorbe cada tramo

    @property
    def thickness(self) -> float:
        return float(self.edges[-1])

    def mirrored(self) -> "Slab":
        return Slab(self.index[:, ::-1], self.thickness - self.edges[::-1], self.where[::-1])

    def pieces(self) -> list["Slab"]:
        """Capas de índice uniforme en que se divide."""
        if self.index.shape[1] == 1:
            return [self]
        return [Slab(self.index[:, i : i + 1], np.array([0.0, d]), self.where[i : i + 1])
                for i, d in enumerate(np.diff(self.edges))]


def _device_slabs(device: Device, layer: np.ndarray, x0: np.ndarray, x1: np.ndarray, index: np.ndarray) -> list[Slab]:
    out = []
    for k, L in enumerate(device.layers):
        where = np.flatnonzero(layer == k)
        columns = where if L.grading is not None else where[:1]
        out.append(Slab(index[:, columns], np.append(x0[where], x1[where[-1]]), where))
    return out


def _optical_slab(o: OpticalLayer, wl: np.ndarray, column: int) -> Slab:
    if o.material:
        table, n, k = material_table(o.material).T
        index = np.interp(wl, table, n) + 1j * _log_interp(wl, table, k)
    else:
        index = np.full(len(wl), o.n + 1j * o.k)
    return Slab(index[:, None], np.array([0.0, o.thickness_um * 1e-4]), np.array([column]))


def interference(slabs: list[Slab], wl: np.ndarray, columns: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Luz que llega desde el aire, de frente, a una pila de capas con aire también detrás.

    Devuelve lo que absorbe cada tramo, lo que se refleja y lo que sale por detrás. Las capas delgadas se
    resuelven con el campo eléctrico, que interfiere consigo mismo; las gruesas separan la pila en grupos
    y entre ellas solo se intercambian intensidades (Byrnes, arXiv:1603.02720).
    """
    k0 = 2e7 * np.pi / wl  # [1/cm]
    out = np.zeros((len(wl), columns))
    air = np.ones((len(wl), 1), dtype=complex)
    thick: list[Slab | None] = [None]  # las gruesas, con el aire en cada extremo
    groups: list[list[Slab]] = [[]]    # las delgadas que hay entre cada dos de ellas
    for s in slabs:
        if s.thickness > COHERENT_CM:
            thick.append(s)
            groups.append([])
        else:
            groups[-1] += s.pieces()
    thick.append(None)

    depth = [None if s is None else 2 * k0[:, None] * s.index.imag * np.diff(s.edges) for s in thick]
    passes = [np.zeros(len(wl)) if d is None else np.exp(-d.sum(axis=1)) for d in depth]
    enter = [air if s is None else s.index[:, :1] for s in thick]
    leave = [air if s is None else s.index[:, -1:] for s in thick]

    # Cada grupo, visto desde los dos lados.
    ahead = [_coherent(leave[j], g, enter[j + 1], k0, columns) for j, g in enumerate(groups)]
    back = [None if thick[j + 1] is None else
            _coherent(enter[j + 1], [s.mirrored() for s in reversed(g)], leave[j], k0, columns) for j, g in enumerate(groups)]

    # Reflectancia total que se ve al final de cada capa gruesa, contando los rebotes.
    total = [np.zeros(len(wl)) for _ in thick]
    for j in reversed(range(len(groups))):
        R, T, _ = ahead[j]
        total[j] = R
        if back[j] is not None:
            again = passes[j + 1] ** 2 * total[j + 1]
            total[j] = R + T * again * back[j][1] / (1 - again * back[j][0])

    arrives = np.ones(len(wl))  # intensidad que llega al grupo j
    for j in range(len(groups)):
        R, T, absorbed = ahead[j]
        out += arrives[:, None] * absorbed
        if back[j] is None:
            return out, total[0], arrives * T
        s, d = thick[j + 1], depth[j + 1]
        launched = arrives * T / (1 - passes[j + 1] ** 2 * total[j + 1] * back[j][0])
        arrives = launched * passes[j + 1]
        returned = arrives * total[j + 1]
        out[:, s.where] += launched[:, None] * beer_lambert(d) + returned[:, None] * beer_lambert(d, False)
        out += (returned * passes[j + 1])[:, None] * back[j][2]


def _coherent(first: np.ndarray, slabs: list[Slab], last: np.ndarray, k0: np.ndarray,
              columns: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Capas delgadas entre dos medios: reflectancia, transmitancia y lo que absorbe cada tramo.

    En cada capa el campo es A [exp(ikx) + rho exp(ik(2d - x))]: lo que avanza y lo que vuelve del final, con
    rho la reflexión de todo lo que hay detrás. Así ninguna exponencial crece, por gruesa que sea la capa.
    """
    first = first[:, 0].real  # el medio de donde viene la luz se toma transparente
    N = [first.astype(complex), *(s.index[:, 0] for s in slabs), last[:, 0]]
    phase = [None, *(1j * k0 * s.index[:, 0] * s.thickness for s in slabs)]
    rho, t = [None] * len(N), [None] * len(N)
    seen = np.zeros(len(k0), dtype=complex)  # reflexión vista desde el inicio de la capa siguiente
    for j in range(len(slabs), -1, -1):
        r = (N[j] - N[j + 1]) / (N[j] + N[j + 1])
        rho[j] = (r + seen) / (1 + r * seen)
        t[j] = 2 * N[j] / (N[j] + N[j + 1]) / (1 + r * seen)
        if j:
            seen = rho[j] * np.exp(2 * phase[j])

    out = np.zeros((len(k0), columns))
    A = t[0]
    for j, s in enumerate(slabs, 1):
        ik = 1j * k0[:, None] * s.index
        forward, backward = np.exp(ik * s.edges), rho[j][:, None] * np.exp(ik * (2 * s.thickness - s.edges))
        flux = (s.index * (forward - backward) * np.conj(forward + backward)).real  # vector de Poynting
        out[:, s.where] = (np.abs(A) ** 2 / first)[:, None] * np.maximum(-np.diff(flux, axis=1), 0.0)
        A = A * np.exp(phase[j]) * t[j]
    return np.abs(rho[0]) ** 2, last[:, 0].real * np.abs(A) ** 2 / first, out
