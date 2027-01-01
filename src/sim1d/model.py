"""Descripción del dispositivo y de las condiciones de simulación.

Es la única fuente de verdad: la interfaz gráfica edita estos objetos y los
archivos .json son su copia literal. Las unidades son las usuales en
semiconductores (cm, eV, cm^-3, cm^2/Vs), salvo el espesor, que va en micras.

Todo lo opcional (composición gradual, iones, túnel...) está apagado por defecto.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np

from . import _core

FORMAT_VERSION = 2  # la 1, de SIM1D 0.1, también se lee
LATERAL_VERSION = 3  # con dirección lateral. Los demás archivos siguen en la 2, y SIM1D 0.2.0 los abre
EXAMPLES = Path(__file__).resolve().parent / "examples"
KB = 8.617333262e-5  # constante de Boltzmann [eV/K]


@dataclass
class Level:
    """Nivel de un defecto: la energía con que cambia de una carga a la siguiente."""

    Et: float = 0.6        # sobre la banda de valencia [eV]
    sigma_n: float = 1e-15
    sigma_p: float = 1e-15


# Defectos con dos niveles, y la carga que tienen sin haber capturado ningún electrón.
MULTIVALENT = {"double_donor": 2, "amphoteric": 1, "double_acceptor": 0}
MAX_LEVELS = 6
# Cuántos niveles puede tener cada tipo de defecto.
LEVELS = {"donor": (1, 1), "acceptor": (1, 1), "neutral": (1, MAX_LEVELS), "custom": (1, MAX_LEVELS), **dict.fromkeys(MULTIVALENT, (2, 2))}


@dataclass
class Defect:
    """Defecto. Nt en cm^-3 dentro de una capa, en cm^-2 en una interfaz.

    Con `distribution` distinta de "single" sus niveles se reparten en energía, con las
    definiciones de SCAPS-1D: `width` es la energía característica y Nt, la densidad total.

    Dentro de una capa puede capturar más de un electrón. `Et`, `sigma_n` y `sigma_p` son entonces los del
    primero y `more` trae los de cada uno de los que siguen. Con el tipo "custom", sus cargas empiezan en
    `top_charge` y bajan de a una; con "neutral" ninguna cuenta.
    """

    type: str = "neutral"  # "donor", "neutral", "acceptor", uno de MULTIVALENT o "custom"
    Nt: float = 1e14
    Et: float = 0.6        # sobre la banda de valencia [eV]
    sigma_n: float = 1e-15
    sigma_p: float = 1e-15
    distribution: str = "single"  # "single", "uniform", "gauss", "cb_tail" o "vb_tail"
    width: float = 0.1            # energía característica [eV]
    Nt_end: float | None = None   # densidad en y = 1, en una capa de composición gradual
    more: list[Level] = field(default_factory=list)
    top_charge: int = 0
    degeneracy: bool = True  # con H niveles, hay H!/(s!(H - s)!) maneras de tener s electrones; si no, una sola

    def all_levels(self) -> list[Level]:
        return [Level(self.Et, self.sigma_n, self.sigma_p), *self.more]

    def charges(self) -> list[int]:
        """Carga con 0, 1, 2... electrones capturados."""
        top = {"donor": 1, "neutral": 0, "acceptor": 0, "custom": self.top_charge, **MULTIVALENT}
        return [0 if self.type == "neutral" else top[self.type] - s for s in range(len(self.more) + 2)]

    def levels(self, Eg: float, T: float = 300.0) -> list[tuple[float, float]]:
        """Niveles con que se representa el defecto: [(energía, densidad), ...]. Si tiene varias cargas,
        los demás se corren lo mismo que el primero."""
        if self.distribution == "single" or not self.width > 0:
            return [(self.Et, self.Nt)]
        low, high, density, total = DISTRIBUTIONS[self.distribution]
        # Cuadratura de Gauss-Legendre sobre la parte que cae dentro del gap. La ocupación cambia en
        # unos pocos kT: con un nivel por kT el error de la suma es de una parte en diez mil.
        n = max(10, math.ceil((high - low) * self.width / (KB * T)))
        z, weight = np.polynomial.legendre.leggauss(n)
        energies = [level.Et for level in self.all_levels()]
        low, high = max(low, -min(energies) / self.width), min(high, (Eg - max(energies)) / self.width)
        half = 0.5 * max(high - low, 0.0)
        z = 0.5 * (low + high) + half * z
        return [(float(self.Et + self.width * a), float(self.Nt * b))
                for a, b in zip(z, half * weight * density(z) / total)]

    def to_core(self, Eg: float, T: float) -> list[_core.Defect]:
        # Con g maneras de tener cada carga, un nivel se comporta como uno sin degeneración corrido kT ln(g/g').
        H = len(self.more) + 1
        ways = [math.comb(H, s) if self.degeneracy else 1 for s in range(H + 1)]
        shift = [KB * T * math.log(a / b) for a, b in zip(ways, ways[1:])]
        out = []
        for Et, Nt in self.levels(Eg, T):
            d = _core.Defect()
            d.Nt, d.charged, d.top_charge = Nt, self.type != "neutral", self.charges()[0]
            parts = [d] + [_core.Level() for _ in self.more]
            for part, level, change in zip(parts, self.all_levels(), shift):
                part.Et, part.sigma_n, part.sigma_p = level.Et + (Et - self.Et) + change, level.sigma_n, level.sigma_p
            d.more = parts[1:]
            out.append(d)
        return out


# Distribuciones de SCAPS-1D, en z = (E - Et) / width: límites, forma e integral entre ellos.
DISTRIBUTIONS = {
    "uniform": (-0.5, 0.5, np.ones_like, 1.0),
    "gauss": (-3.0, 3.0, lambda z: np.exp(-z * z), math.sqrt(math.pi) * math.erf(3.0)),
    "cb_tail": (-7.0, 0.0, np.exp, 1.0 - math.exp(-7.0)),
    "vb_tail": (0.0, 7.0, lambda z: np.exp(-z), 1.0 - math.exp(-7.0)),
}

# Propiedades que pueden cambiar con la composición. Las segundas se interpolan en escala
# logarítmica, como hace SCAPS-1D, porque suelen variar en órdenes de magnitud.
LINEAR = ("Eg", "chi", "eps", "mu_n", "mu_p", "refractive_index")
LOGARITHMIC = ("Nc", "Nv", "vth_n", "vth_p", "Nd", "Na", "tau_n", "tau_p", "B_rad", "Cn_auger", "Cp_auger")


@dataclass
class Grading:
    """Composición y que cambia dentro de una capa, entre dos materiales.

    Los parámetros de la capa son los del material puro y = 0; `end` da los que son distintos en
    y = 1. Con curvatura b, una propiedad vale P0 (1 - y) + P1 y - b y (1 - y).
    """

    profile: list = field(default_factory=lambda: [[0.0, 0.0], [1.0, 1.0]])  # [posición de 0 a 1, y], ...
    end: dict = field(default_factory=dict)
    bowing: dict = field(default_factory=dict)
    absorption: dict | None = None  # en y = 1; None: la misma de la capa, corrida con el gap

    def composition(self, position):
        """Composición y en una posición relativa: 0 es el borde izquierdo y 1 el derecho."""
        x, y = np.array(self.profile, dtype=float).T
        return np.interp(position, x, y)


@dataclass
class Layer:
    name: str = "Capa"
    thickness_um: float = 1.0
    Eg: float = 1.12
    chi: float = 4.05
    eps: float = 11.7
    Nc: float = 2.8e19
    Nv: float = 2.65e19
    mu_n: float = 1000.0
    mu_p: float = 400.0
    vth_n: float = 1e7
    vth_p: float = 1e7
    Nd: float = 0.0
    Na: float = 0.0
    tau_n: float = 0.0  # 0 apaga la recombinación SRH por tiempo de vida
    tau_p: float = 0.0
    B_rad: float = 0.0
    Cn_auger: float = 0.0
    Cp_auger: float = 0.0
    absorption: dict = field(default_factory=lambda: {"model": "sqrt", "A": 1e5, "B": 0.0})
    refractive_index: float = 3.0  # para la interferencia, si el modelo de absorción no trae uno
    defects: list[Defect] = field(default_factory=list)
    grading: Grading | None = None
    # Gap según la temperatura (Varshni): Eg(T) = Eg(300) + a [300^2/(300 + b) - T^2/(T + b)]
    varshni_a: float = 0.0  # [eV/K]
    varshni_b: float = 0.0  # [K]
    # Gap según el dopaje N: Eg - E [ln(N/N0) + sqrt(ln(N/N0)^2 + 1/2)]
    bgn_energy: float = 0.0  # [eV]
    bgn_density: float = 1.3e17  # [cm^-3]
    # Iones positivos móviles, sobre un fondo negativo fijo que los compensa
    ions: float = 0.0   # densidad media [cm^-3]
    D_ion: float = 1e-12  # [cm^2/s]
    # Túnel desde las bandas hacia los defectos, que crece con el campo eléctrico (modelo de Hurkx)
    trap_tunnel: bool = False
    mass_n: float = 1.0  # masas efectivas de túnel, en masas del electrón
    mass_p: float = 1.0

    def at(self, position: float) -> "Layer":
        """La capa en una posición relativa de 0 a 1, ya con su composición: un material uniforme."""
        g = self.grading
        if g is None:
            return self
        y = float(g.composition(position))
        changes = {}
        for key in LINEAR + LOGARITHMIC:
            a = getattr(self, key)
            b = g.end.get(key, a)
            if key in LOGARITHMIC and a > 0 and b > 0:
                changes[key] = a * (b / a) ** y
            else:
                changes[key] = a + (b - a) * y - g.bowing.get(key, 0.0) * y * (1 - y)
        changes["defects"] = [replace(d, Nt=_mix(d.Nt, d.Nt_end, y)) for d in self.defects]
        return replace(self, grading=None, **changes)

    def gap_change(self, T: float, fermi_dirac: bool = False) -> tuple[float, float]:
        """Cuánto cambia el gap [eV] respecto a 300 K, y cuánto lo estrecha el dopaje.

        El estrechamiento que se publica es el aparente: el que explica la densidad de minoritarios medida con la
        estadística de Boltzmann. La de Fermi-Dirac ya la reduce, y para llegar a la misma densidad el gap tiene que
        estrecharse más, en lo que el nivel de Fermi sube respecto al de Boltzmann.
        """
        a, b = self.varshni_a, self.varshni_b
        thermal = a * (300.0**2 / (300.0 + b) - T**2 / (T + b)) if a else 0.0
        doping = abs(self.Nd) + abs(self.Na)
        if not self.bgn_energy or not doping:
            return thermal, 0.0
        x = math.log(doping / self.bgn_density)
        narrowing = self.bgn_energy * (x + math.sqrt(x * x + 0.5))
        ratio = max((self.Nd - self.Na) / self.Nc, (self.Na - self.Nd) / self.Nv)
        if fermi_dirac and ratio > 0:
            narrowing += KB * 300.0 * (_core.fermi_level(ratio) - math.log(ratio))
        return thermal, narrowing

    def positions(self) -> np.ndarray:
        """Posiciones donde se evalúa una capa graduada: los quiebres del perfil y puntos entre ellos."""
        kinks = np.clip([p[0] for p in self.grading.profile], 0.0, 1.0)
        return np.unique(np.concatenate([[0.0, 1.0], kinks, np.linspace(0.0, 1.0, 101)]))

    def to_core(self, T: float, fermi_dirac: bool = False) -> _core.Layer:
        c = _core.Layer()
        c.name = self.name
        c.thickness = self.thickness_um * 1e-4
        for key in ("eps", "Nc", "Nv", "mu_n", "mu_p", "vth_n", "vth_p", "Nd", "Na",
                    "tau_n", "tau_p", "B_rad", "Cn_auger", "Cp_auger", "ions", "trap_tunnel", "mass_n", "mass_p"):
            setattr(c, key, getattr(self, key))
        c.ion_diffusion = self.D_ion
        thermal, narrowing = self.gap_change(T, fermi_dirac)
        change = thermal - narrowing
        c.Eg, c.chi = self.Eg + change, self.chi - 0.5 * change  # repartido por igual entre las dos bandas
        c.defects = [level for d in self.defects for level in d.to_core(self.Eg, T)]
        if self.grading is not None:
            c.at = self.positions()
            c.samples = [self.at(x).to_core(T, fermi_dirac) for x in c.at]
            c.kinks = sorted(p[0] for p in self.grading.profile[1:-1])
        return c


def _mix(a: float, b: float | None, y: float) -> float:
    if b is None:
        return a
    return a * (b / a) ** y if a > 0 and b > 0 else a + (b - a) * y


@dataclass
class Interface:
    """Unión entre dos capas vecinas."""

    defects: list[Defect] = field(default_factory=list)
    tunnel: bool = False        # túnel a través del pico de una banda o de una capa muy delgada
    band_to_band: bool = False  # túnel de banda a banda: unión túnel de una celda tándem
    mass_n: float = 1.0         # masas efectivas de túnel, en masas del electrón
    mass_p: float = 1.0
    trap_tunnel: bool = False   # túnel desde las bandas de las dos capas hacia los defectos de la interfaz

    def to_core(self, Eg: float, T: float) -> _core.Interface:
        c = _core.Interface()
        c.defects = [level for d in self.defects for level in d.to_core(Eg, T)]
        for key in ("tunnel", "band_to_band", "trap_tunnel", "mass_n", "mass_p"):
            setattr(c, key, getattr(self, key))
        return c


@dataclass
class Contact:
    flat_band: bool = True       # el metal no dobla las bandas (contacto óhmico ideal)
    work_function: float = 4.5   # [eV], solo se usa si flat_band es False
    Sn: float = 1e7
    Sp: float = 1e7
    tunnel: bool = False         # túnel entre el metal y el semiconductor
    mass_n: float = 1.0
    mass_p: float = 1.0

    def to_core(self) -> _core.Contact:
        c = _core.Contact()
        for f in fields(self):
            setattr(c, f.name, getattr(self, f.name))
        return c


@dataclass
class OpticalLayer:
    """Capa que solo actúa sobre la luz: vidrio, antirreflejo, electrodo transparente o metal."""

    name: str = "Vidrio"
    thickness_um: float = 1000.0
    material: str = ""   # nombre en la biblioteca óptica; vacío usa n y k
    n: float = 1.5
    k: float = 0.0


@dataclass
class Span:
    """Tramo de una cara cubierto por un contacto."""

    from_um: float = 0.0
    to_um: float = 1.0
    face: str | None = None    # "left" o "right"; None es la cara del mismo nombre que el contacto
    transparent: bool = False  # deja pasar la luz; si no, debajo hay sombra


@dataclass
class Surface:
    """Recombinación de una cara donde no hay contacto: velocidades de un nivel neutro a mitad de gap [cm/s]."""

    Sn: float = 0.0  # si alguna de las dos es cero, no hay
    Sp: float = 0.0


@dataclass
class Grain:
    """Borde de grano: un plano perpendicular a las capas. Sus defectos son como los de una interfaz, con Nt en cm^-2, y
    sus energías se miden desde la banda de valencia de cada capa que cruza."""

    at_um: float = 0.5    # posición lateral
    from_um: float = 0.0  # profundidades entre las que va, desde la cara izquierda
    to_um: float = 1.0
    defects: list[Defect] = field(default_factory=list)


@dataclass
class Lateral:
    """Lo que un dispositivo tiene a lo ancho, para simularlo en dos dimensiones.

    Las capas son iguales en todo el ancho. Los dos lados son planos de simetría: basta describir medio periodo, por
    ejemplo desde el centro de un dedo metálico hasta la mitad de la distancia al siguiente. Un contacto sin tramos
    cubre toda su cara y deja pasar la luz, como en 1D.
    """

    width_um: float = 1.0
    left: list[Span] = field(default_factory=list)   # tramos de cada contacto
    right: list[Span] = field(default_factory=list)
    left_surface: Surface = field(default_factory=Surface)
    right_surface: Surface = field(default_factory=Surface)
    grains: list[Grain] = field(default_factory=list)

    def spans(self) -> list[tuple[str, Span, str]]:
        """Todos los tramos: contacto, tramo y cara en que está."""
        return [(side, s, s.face or side) for side in ("left", "right") for s in getattr(self, side)]

    def contacts(self) -> list[tuple[str, Span, str]]:
        """Como `spans`, pero el contacto que no tiene tramos sale con el que cubre toda su cara."""
        whole = Span(0.0, self.width_um, transparent=True)
        return self.spans() + [(side, whole, side) for side in ("left", "right") if not getattr(self, side)]

    def shade(self, light_side: str) -> float:
        """Fracción de la cara iluminada que tapa el metal."""
        return sum(s.to_um - s.from_um for _, s, face in self.spans() if face == light_side and not s.transparent) / self.width_um

    def to_core(self, device: "Device", T: float, light_side: str = "left") -> _core.Lateral:
        c = _core.Lateral()
        c.width, c.light_from_left = self.width_um * 1e-4, light_side == "left"
        for side in ("left", "right"):
            spans = []
            for _, s, face in (x for x in self.spans() if x[0] == side):
                span = _core.Span()
                span.start, span.end, span.left_face, span.transparent = s.from_um * 1e-4, s.to_um * 1e-4, face == "left", s.transparent
                spans.append(span)
            setattr(c, side, spans)
            surface = _core.Surface()
            surface.Sn, surface.Sp = getattr(self, f"{side}_surface").Sn, getattr(self, f"{side}_surface").Sp
            setattr(c, f"{side}_surface", surface)
        grains = []
        for g in self.grains:  # uno por capa: las energías dependen de su gap
            for L, x0, start, end in device.crossed(g):
                grain = _core.Grain()
                grain.at, grain.start, grain.end = g.at_um * 1e-4, (x0 + start) * 1e-4, (x0 + end) * 1e-4
                grain.defects = [level for d in g.defects for level in d.to_core(_smallest_gap(L, start, end), T)]
                grains.append(grain)
        c.grains = grains
        return c


def _smallest_gap(L: Layer, start_um: float, end_um: float) -> float:
    if L.grading is None:
        return L.Eg
    x = L.positions()
    inside = x[(x >= start_um / L.thickness_um) & (x <= end_um / L.thickness_um)]
    return min(L.at(p).Eg for p in (start_um / L.thickness_um, *inside, end_um / L.thickness_um))


@dataclass
class Device:
    """Capas de izquierda a derecha; interfaces[k] está entre la capa k y la k+1.

    `left_optics` y `right_optics` son las capas ópticas que hay por fuera de cada contacto,
    también de izquierda a derecha. Solo cuentan cuando se calcula la interferencia de la luz.

    Con `lateral` el dispositivo se simula en dos dimensiones.
    """

    name: str = "Dispositivo sin título"
    layers: list[Layer] = field(default_factory=lambda: [Layer()])
    interfaces: list[Interface] = field(default_factory=list)  # al crearlo vale dar solo listas de defectos
    left: Contact = field(default_factory=Contact)
    right: Contact = field(default_factory=Contact)
    left_optics: list[OpticalLayer] = field(default_factory=list)
    right_optics: list[OpticalLayer] = field(default_factory=list)
    lateral: Lateral | None = None

    def __post_init__(self) -> None:
        self.interfaces = [i if isinstance(i, Interface) else Interface(list(i)) for i in self.interfaces]

    def normalized_interfaces(self) -> list[Interface]:
        """Lista de interfaces con exactamente un elemento por par de capas vecinas."""
        n = max(len(self.layers) - 1, 0)
        return (self.interfaces + [Interface() for _ in range(n)])[:n]

    def validate(self) -> list[str]:
        """Problemas que impiden simular, en lenguaje claro. Vacía si todo está bien."""
        out = []
        if not self.layers:
            return ["El dispositivo no tiene capas."]
        for i, L in enumerate(self.layers, 1):
            who = f"Capa {i} ({L.name})"
            if L.grading is None:
                out += _check_layer(who, L)
                continue
            x = [p[0] for p in L.grading.profile]
            if len(x) < 2 or x != sorted(x) or not all(0 <= p[0] <= 1 and 0 <= p[1] <= 1 for p in L.grading.profile):
                out.append(f"{who}: el perfil de composición necesita dos puntos o más, en orden, con valores de 0 a 1.")
                continue
            if not L.thickness_um > 0:
                out.append(f"{who}: el espesor debe ser mayor que cero.")
                continue
            for x in L.positions():
                y = L.grading.composition(x)
                problems = _check_layer(f"{who}, donde y = {y:.2g}", L.at(x))
                if problems:
                    out += problems
                    break
        for k, f in enumerate(self.normalized_interfaces(), 1):
            if (f.tunnel or f.band_to_band or f.trap_tunnel) and not (f.mass_n > 0 and f.mass_p > 0):
                out.append(f"Interfaz {k}: las masas de túnel deben ser mayores que cero.")
            for d in f.defects:
                if d.more or d.type in MULTIVALENT or d.type == "custom":
                    out.append(f"Interfaz {k}: los defectos con varias cargas solo pueden ir dentro de una capa.")
                else:
                    out += _check_type(f"Interfaz {k}", d)
        for side, c in (("izquierdo", self.left), ("derecho", self.right)):
            if c.tunnel and not (c.mass_n > 0 and c.mass_p > 0):
                out.append(f"Contacto {side}: las masas de túnel deben ser mayores que cero.")
        return out + (_check_lateral(self, self.lateral) if self.lateral is not None and not out else [])

    def crossed(self, grain: Grain) -> list[tuple[Layer, float, float, float]]:
        """Las capas que cruza un borde de grano: (capa, dónde empieza la capa, desde dónde y hasta dónde) [um]. Las dos
        últimas se cuentan desde el comienzo de la capa."""
        out, x0 = [], 0.0
        for L in self.layers:
            start, end = max(grain.from_um - x0, 0.0), min(grain.to_um - x0, L.thickness_um)
            if end - start > 1e-9 * L.thickness_um:
                out.append((L, x0, start, end))
            x0 += L.thickness_um
        return out

    def to_core(self, T: float, fermi_dirac: bool = False) -> _core.Device:
        c = _core.Device()
        c.T, c.fermi_dirac = T, fermi_dirac
        c.layers = [L.to_core(T, fermi_dirac) for L in self.layers]
        c.interfaces = [f.to_core(min(a.at(1.0).Eg, b.at(0.0).Eg), T)
                        for f, a, b in zip(self.normalized_interfaces(), self.layers, self.layers[1:])]
        c.left, c.right = self.left.to_core(), self.right.to_core()
        return c


def _check_type(who: str, d: Defect) -> list[str]:
    if d.type not in LEVELS:
        return [f"{who}: no existe el tipo de defecto '{d.type}'."]
    low, high = LEVELS[d.type]
    n = len(d.more) + 1
    return [] if low <= n <= high else [f"{who}: un defecto de tipo '{d.type}' no puede tener {n} nivel{'es' if n > 1 else ''}."]


def _check_layer(who: str, L: Layer) -> list[str]:
    out = []
    for key, label in (("thickness_um", "el espesor"), ("Eg", "el gap"), ("eps", "la permitividad"),
                       ("Nc", "Nc"), ("Nv", "Nv"), ("mu_n", "la movilidad de electrones"),
                       ("mu_p", "la movilidad de huecos"), ("vth_n", "la velocidad térmica de electrones"),
                       ("vth_p", "la velocidad térmica de huecos")):
        if not getattr(L, key) > 0:
            out.append(f"{who}: {label} debe ser mayor que cero.")
    for key in ("Nd", "Na", "tau_n", "tau_p", "B_rad", "Cn_auger", "Cp_auger", "varshni_a", "varshni_b",
                "bgn_energy", "ions", "D_ion"):
        if getattr(L, key) < 0:
            out.append(f"{who}: {key} no puede ser negativo.")
    if (L.tau_n > 0) != (L.tau_p > 0):
        out.append(f"{who}: indique los dos tiempos de vida, o deje ambos en cero.")
    for d in L.defects:
        for level in d.all_levels():
            if not 0 <= level.Et <= L.Eg:
                out.append(f"{who}: hay un defecto con energía {level.Et:g} eV, fuera del gap (0 a {L.Eg:g} eV).")
        out += _check_type(who, d)
    if L.trap_tunnel and not (L.mass_n > 0 and L.mass_p > 0):
        out.append(f"{who}: las masas de túnel deben ser mayores que cero.")
    return out


def _check_lateral(device: Device, lat: Lateral) -> list[str]:
    W, depth, names = lat.width_um, sum(L.thickness_um for L in device.layers), {"left": "izquierdo", "right": "derecho"}
    if not W > 0:
        return ["Dirección lateral: el ancho debe ser mayor que cero."]
    out, same = [], 1e-9 * W
    for side, s, face in lat.spans():
        if face not in names:
            out.append(f"Contacto {names[side]}: la cara de un tramo debe ser 'left' o 'right'.")
        if not -same <= s.from_um < s.to_um <= W + same:
            out.append(f"Contacto {names[side]}: el tramo de {s.from_um:g} a {s.to_um:g} um no cabe en el ancho (0 a {W:g} um).")
    spans = lat.spans() + [(side, Span(0.0, W), side) for side in names if not getattr(lat, side)]
    for k, (a, s, face) in enumerate(spans):
        for b, t, other in spans[k + 1:]:
            if face == other and s.from_um < t.to_um + (same if a != b else -same) and t.from_um < s.to_um + (same if a != b else -same):
                out.append("Los dos contactos se tocan en la misma cara." if a != b else f"Contacto {names[a]}: dos de sus tramos se montan.")
    for side in names:
        s = getattr(lat, f"{side}_surface")
        if s.Sn < 0 or s.Sp < 0:
            out.append("Las velocidades de recombinación de una cara no pueden ser negativas.")
    for k, g in enumerate(lat.grains, 1):
        who = f"Borde de grano {k}"
        if not 0 <= g.at_um <= W:
            out.append(f"{who}: su posición no cabe en el ancho (0 a {W:g} um).")
        if not 0 <= g.from_um < g.to_um <= depth * (1 + 1e-9):
            out.append(f"{who}: debe ir de una profundidad a otra mayor, entre 0 y {depth:g} um.")
            continue
        for d in g.defects:
            if d.more or d.type in MULTIVALENT or d.type == "custom":
                out.append(f"{who}: los defectos con varias cargas solo pueden ir dentro de una capa.")
                continue
            out += _check_type(who, d)
            for L, _, start, end in device.crossed(g):
                if not 0 <= d.Et <= (gap := _smallest_gap(L, start, end)):
                    out.append(f"{who}: hay un defecto con energía {d.Et:g} eV, fuera del gap de la capa {L.name} (0 a {gap:g} eV).")
    # Lo que en dos dimensiones todavía no se puede calcular.
    tunnel = device.left.tunnel or device.right.tunnel or any(L.trap_tunnel for L in device.layers)
    if tunnel or any(f.tunnel or f.band_to_band or f.trap_tunnel for f in device.normalized_interfaces()):
        out.append("En dos dimensiones todavía no hay túnel: apáguelo en las capas, las interfaces y los contactos.")
    if any(L.ions > 0 for L in device.layers):
        out.append("En dos dimensiones todavía no hay iones móviles.")
    return out


@dataclass
class Conditions:
    """Condiciones de trabajo y barridos."""

    T: float = 300.0
    illuminated: bool = True
    suns: float = 1.0
    light_side: str = "left"   # "left" o "right"
    reflectance: float = 0.0   # fracción reflejada en la cara iluminada
    v_start: float = 0.0
    v_stop: float = 0.8
    v_step: float = 0.02
    compute_dark: bool = True
    compute_qe: bool = True
    wl_start: float = 300.0
    wl_stop: float = 1200.0
    wl_step: float = 10.0
    # Modelos físicos
    fermi_dirac: bool = False    # estadística de Fermi-Dirac; si no, la de Boltzmann
    interference: bool = False   # reflexión e interferencia; si no, absorción de Beer-Lambert
    # Circuito externo. Los voltajes son los de los terminales
    Rs: float = 0.0              # resistencia en serie [ohm cm^2]
    Rsh: float = 0.0             # resistencia en paralelo [ohm cm^2]; 0: no hay
    # Capacitancia
    capacitance_light: bool = False  # con la luz de la curva J-V; si no, en la oscuridad
    compute_cv: bool = False
    cv_start: float = -1.0
    cv_stop: float = 0.4
    cv_step: float = 0.05
    cv_frequency: float = 1e6    # [Hz]
    compute_cf: bool = False
    cf_voltage: float = 0.0
    cf_start: float = 1e2        # [Hz]
    cf_stop: float = 1e7
    # Iones móviles: en las curvas estacionarias se acomodan a cada voltaje; si no, se quedan
    # donde estaban en equilibrio
    ions_follow: bool = True
    # Curva J-V medida en el tiempo, de ida y de vuelta (histéresis)
    compute_scan: bool = False
    scan_rate: float = 0.1       # [V/s]
    scan_from: float = 1.2       # voltaje donde se espera antes de empezar, y de donde se baja
    # Respuesta al apagar la luz
    compute_decay: bool = False
    decay_open: bool = True      # a circuito abierto se sigue el voltaje; si no, la corriente en cortocircuito
    decay_time: float = 1e-3     # [s]

    def validate(self) -> list[str]:
        out = []
        if not self.T > 0:
            out.append("La temperatura debe ser mayor que cero.")
        if not self.v_step > 0 or self.v_stop <= self.v_start:
            out.append("El barrido de voltaje necesita un paso positivo y un final mayor que el inicio.")
        if not self.wl_step > 0 or self.wl_stop <= self.wl_start:
            out.append("El barrido de longitud de onda necesita un paso positivo y un final mayor que el inicio.")
        if not 0 <= self.reflectance < 1:
            out.append("La reflectancia debe estar entre 0 y 1.")
        if self.suns < 0:
            out.append("La concentración de luz no puede ser negativa.")
        if self.Rs < 0 or self.Rsh < 0:
            out.append("Las resistencias no pueden ser negativas.")
        if self.compute_cv and (not self.cv_step > 0 or self.cv_stop <= self.cv_start or not self.cv_frequency > 0):
            out.append("La curva C-V necesita un paso y una frecuencia positivos, y un final mayor que el inicio.")
        if self.compute_cf and not 0 < self.cf_start < self.cf_stop:
            out.append("La curva C-f necesita frecuencias positivas, con la final mayor que la inicial.")
        if self.compute_scan and (not self.scan_rate > 0 or self.scan_from <= self.v_start):
            out.append("El barrido en el tiempo necesita una rapidez positiva y salir de un voltaje mayor que el inicio.")
        if self.compute_decay and not self.decay_time > 0:
            out.append("El tiempo para seguir el decaimiento debe ser positivo.")
        return out


def _build(cls, data: dict):
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"campos desconocidos en {cls.__name__}: {', '.join(sorted(unknown))}")
    return cls(**data)


def _defects(items) -> list[Defect]:
    return [_build(Defect, {**d, "more": [_build(Level, x) for x in d.get("more", [])]}) for d in items]


def _layer(data: dict) -> Layer:
    grading = data.get("grading")
    return _build(Layer, {**data, "defects": _defects(data.get("defects", [])),
                          "grading": None if grading is None else _build(Grading, grading)})


def _interface(data) -> Interface:
    if isinstance(data, list):  # versión 1: solo la lista de defectos
        return Interface(_defects(data))
    return _build(Interface, {**data, "defects": _defects(data.get("defects", []))})


def _lateral(data: dict) -> Lateral:
    d = dict(data)
    for side in ("left", "right"):
        d[side] = [_build(Span, s) for s in d.get(side, [])]
        d[f"{side}_surface"] = _build(Surface, d.get(f"{side}_surface", {}))
    d["grains"] = [_build(Grain, {**g, "defects": _defects(g.get("defects", []))}) for g in d.get("grains", [])]
    return _build(Lateral, d)


def to_dict(device: Device, conditions: Conditions) -> dict:
    d = asdict(device)
    d["interfaces"] = [asdict(i) for i in device.normalized_interfaces()]
    if device.lateral is None:
        del d["lateral"]
    return {"sim1d": FORMAT_VERSION if device.lateral is None else LATERAL_VERSION, "device": d, "conditions": asdict(conditions)}


def from_dict(data: dict) -> tuple[Device, Conditions]:
    if data.get("sim1d") not in (1, FORMAT_VERSION, LATERAL_VERSION):
        raise ValueError("el archivo no es un dispositivo de SIM1D o es de una versión no compatible")
    d = dict(data["device"])
    d["layers"] = [_layer(L) for L in d.get("layers", [])]
    d["interfaces"] = [_interface(i) for i in d.get("interfaces", [])]
    for side in ("left", "right"):
        d[side] = _build(Contact, d.get(side, {}))
        d[f"{side}_optics"] = [_build(OpticalLayer, o) for o in d.get(f"{side}_optics", [])]
    if d.get("lateral") is not None:
        d["lateral"] = _lateral(d["lateral"])
    return _build(Device, d), _build(Conditions, data.get("conditions", {}))


def save(path: str | Path, device: Device, conditions: Conditions) -> None:
    Path(path).write_text(json.dumps(to_dict(device, conditions), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load(path: str | Path) -> tuple[Device, Conditions]:
    return from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def load_example(name: str) -> tuple[Device, Conditions]:
    """Uno de los dispositivos incluidos, por el nombre de su archivo en la carpeta `examples`.

    silicio_homounion, cds_cdte, perovskita_nip, cigs_gradual, perovskita_iones, tandem_perovskita_silicio,
    union_pn_didactica o diodo_schottky. En dos dimensiones, silicio_dedos o cdte_borde_de_grano.
    """
    return load(EXAMPLES / f"{name}.json")
