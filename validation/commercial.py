"""SIM1D frente a programas comerciales y a los modelos de SCAPS-1D que no están en los archivos de celdas.

    python validation/commercial.py            todas las comparaciones
    python validation/commercial.py COMSOL     solo las que tengan esa palabra

Los resultados de los otros programas son los que publican sus fabricantes o artículos; están en data/commercial/, con
su fuente. Cada caso devuelve (referencia, valor de SIM1D) y tests/test_commercial.py exige que la mayor diferencia
quede dentro de su tolerancia. Las de túnel están en commercial_tunnel.py y las de Setfos, en setfos.py.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from sim1d import Conditions, Contact, Defect, Device, Layer, Level, _core, run
from sim1d.model import KB
from sim1d.optics import Slab, _coherent

DATA = Path(__file__).parent / "data" / "commercial"
Q, EPS0, PLANCK, M0 = 1.602176634e-19, 8.8541878128e-14, 6.62607015e-34, 9.1093837015e-31


@dataclass
class Case:
    program: str
    name: str
    run: Callable
    tolerance: float
    unit: str  # "%": diferencia relativa; si no, la diferencia absoluta en esa unidad

    def worst(self) -> tuple[float, int]:
        """La mayor diferencia y cuántos puntos se compararon."""
        reference, ours = (np.atleast_1d(np.asarray(x, dtype=float)) for x in self.run())
        difference = 100 * (ours / reference - 1) if self.unit == "%" else ours - reference
        return float(difference[np.argmax(np.abs(difference))]), len(ours)


CASES: list[Case] = []


def case(program: str, name: str, tolerance: float, unit: str = "%", *args, into: list[Case] = CASES):
    def add(f):
        into.append(Case(program, name, lambda: f(*args), tolerance, unit))
        return f
    return add


def report(cases: list[Case]) -> None:
    words = [w.lower() for w in sys.argv[1:]]
    print(f"{'programa':10s} {'caso':88s} {'puntos':>6s} {'mayor diferencia':>18s}")
    for c in cases:
        if all(w in f"{c.program} {c.name}".lower() for w in words):
            worst, n = c.worst()
            print(f"{c.program:10s} {c.name:88s} {n:6d} {worst:+12.3g} {c.unit}{'' if abs(worst) <= c.tolerance else '   <-- fuera de tolerancia'}", flush=True)


def table(path: Path, **where) -> np.ndarray:
    """Columnas de un archivo de datos, solo con los renglones que cumplen `where`."""
    a = np.genfromtxt(path, delimiter=",", names=True, skip_header=sum(line.startswith("#") for line in path.open(encoding="utf-8")),
                      dtype=None, encoding="utf-8", comments=None)
    for key, value in where.items():
        a = a[a[key] == value]
    return a


def solver(device, T: float = 300.0, fermi_dirac: bool = False, fine: float = 1.0) -> _core.Solver:
    """`device` puede ser del modelo o del núcleo. `fine` divide el tamaño de la malla."""
    core = device.to_core(T, fermi_dirac) if isinstance(device, Device) else device
    core.mesh.h_max, core.mesh.max_drop = core.mesh.h_max / fine, core.mesh.max_drop / fine
    s = _core.Solver(core)
    s.solve_equilibrium()
    return s


def currents(s: _core.Solver, V) -> np.ndarray:
    """Corriente en A/cm2, positiva en directa."""
    J = []
    for v in V:
        s.solve(float(v))
        J.append(s.current())
    return np.array(J)


def uniform_light(s: _core.Solver, G: float) -> None:
    _, x0, x1 = s.half_boxes()
    s.set_generation(G * (x1 - x0))


def flat(S: float) -> Contact:
    return Contact(True, 0.0, S, S)


# Con esta velocidad térmica la emisión termoiónica no limita, y la interfaz queda como en los programas sin ella.
FREE = dict(vth_n=1e11, vth_p=1e11)

# ------------------------------------------------------------------ uniones con luz

_HETERO = dict(eps=10, Nc=8e17, Nv=1.8e19, mu_n=320, mu_p=40, tau_n=1e-8, tau_p=1e-8, **FREE)
_HOMO = dict(Eg=1.5, chi=4.05, Nc=2.2e18, Nv=2.2e18, mu_n=100, mu_p=40, **FREE)
SESAME_CELLS = {
    "heterounion": [Layer("n", 0.5, Eg=2.4, chi=4.15, Nd=1e17, **_HETERO), Layer("p", 2.5, Eg=1.5, chi=4.05, Na=1e15, **_HETERO)],
    "homounion": [Layer("n", 2.0, eps=1000, Nd=1e15, **_HOMO), Layer("p", 2.0, eps=10000, Na=1e15, **_HOMO)],
}


@case("COMSOL", "Heterounión con luz uniforme, curva J-V (pruebas de Sesame)", 0.02, "%", "heterounion")
@case("COMSOL", "Homounión sin recombinación, curva J-V (pruebas de Sesame)", 0.02, "%", "homounion")
def sesame_cell(name):
    d = table(DATA / "comsol_sesame.csv", celda=name)
    s = solver(Device(name, SESAME_CELLS[name], [], flat(1e40), flat(1e40)))
    uniform_light(s, 1e18)
    return d["J"], -1e3 * currents(s, d["V"])


def cdte(program: str, last: float = 0.9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Celda de CdS/CdTe. El artículo da la generación con dos cifras, 3.3e20: aquí se ajusta a la corriente en corto."""
    d = table(DATA / "cdte_programs.csv")
    d = d[d["V"] <= last + 1e-6]
    common = dict(Nv=1.8e19, **FREE)
    layers = [Layer("CdS", 0.025, Eg=2.4, chi=4.0, eps=10, Nc=2.2e18, mu_n=100, mu_p=25, Nd=1e17, tau_n=1e-8, tau_p=1e-13, **common),
              Layer("CdTe", 4.0, Eg=1.5, chi=3.9, eps=9.4, Nc=8e17, mu_n=320, mu_p=40, Na=1e15, tau_n=5e-9, tau_p=5e-9, **common)]
    s = solver(Device("CdTe", layers, [], flat(1e7), flat(1e7)))
    G = 3.3e20
    for _ in range(3):
        uniform_light(s, G)
        s.solve(0.0)
        G *= d[program][0] / (1e3 * s.current())
    uniform_light(s, G)
    return d["V"], d[program], 1e3 * currents(s, d["V"])


for _program, _tolerance in (("Sentaurus", 0.003), ("COMSOL", 0.02), ("SCAPS", 0.06)):
    case(_program, "Celda de CdS/CdTe, curva J-V hasta 0.8 V", _tolerance, "mA/cm²", _program, 0.8)(lambda p, v: cdte(p, v)[1:])


# ------------------------------------------------------------------ silicio

def profiled(name: str, thickness_um: float, depths_um, sample: Callable[[float], Layer], T: float, fermi_dirac: bool) -> _core.Layer:
    """Capa cuyas propiedades cambian con la profundidad: `sample(z)` es el material uniforme que tiene en z."""
    layer = sample(0.0).to_core(T, fermi_dirac)
    layer.name, layer.thickness = name, thickness_um * 1e-4
    layer.at = [float(z / thickness_um) for z in depths_um]
    layer.samples = [sample(float(z)).to_core(T, fermi_dirac) for z in depths_um]
    return layer


def core_device(layers, T: float, fermi_dirac: bool = False, faces=(), left: Contact | None = None, right: Contact | None = None) -> _core.Device:
    d = _core.Device()
    d.T, d.fermi_dirac, d.layers, d.interfaces = T, fermi_dirac, list(layers), list(faces)
    d.left, d.right = (left or flat(1e12)).to_core(), (right or flat(1e12)).to_core()
    return d


def silicon_cell(V, fermi_dirac: bool = True) -> np.ndarray:
    """Celda de silicio de 150 um a 293.15 K con un emisor gaussiano de 1e19 cm-3: corriente [mA/cm2]."""
    light = table(DATA / "comsol_silicon_generation.csv")
    length = 0.25 / math.sqrt(math.log(1e3))  # la concentración baja a la de la base a 0.25 um
    depths = np.unique(np.r_[np.linspace(0, 0.6, 241), np.geomspace(0.6, 150.0, 60)])
    layer = profiled("Si", 150.0, depths, lambda z: Layer("Si", Nc=2.8e19, Nv=1.04e19, mu_n=1450, mu_p=500, tau_n=1e-5, tau_p=1e-5,
                                                          Nd=1e16, Na=1e19 * math.exp(-(z / length) ** 2)), 293.15, fermi_dirac)
    s = solver(core_device([layer], 293.15, fermi_dirac))
    z = np.unique(np.r_[0, np.geomspace(1e-4, 150, 4000)])
    G = np.exp(np.interp(z, light["z"], np.log(light["G"])))
    total = np.r_[0, np.cumsum(0.5 * (G[1:] + G[:-1]) * np.diff(z) * 1e-4)]
    _, x0, x1 = s.half_boxes()
    s.set_generation(np.interp(x1 * 1e4, z, total) - np.interp(x0 * 1e4, z, total))
    return -1e3 * currents(s, V)


@case("COMSOL", "Celda de silicio con Fermi-Dirac, curva J-V", 0.08, "mA/cm²")
def silicon_comparison():
    d = table(DATA / "comsol_silicon_iv.csv")
    return d["J"], silicon_cell(d["V"])


def schottky(V, T=298.0):
    Nc, Nv = (N * (T / 300) ** 1.5 for N in (2.8e19, 1.04e19))
    # Velocidades de emisión con las constantes de Richardson del ejemplo, 110 y 90 A/(K2 cm2).
    metal = Contact(False, 4.72, 110 * T**2 / (Q * Nc), 90 * T**2 / (Q * Nv))
    layer = Layer("Si", 254.0, Nc=2.8e19, Nv=1.04e19, mu_n=1450, mu_p=500, Nd=1e16, tau_n=1e-5, tau_p=1e-5)
    return currents(solver(Device("W/Si", [layer], [], metal, Contact(True, 0.0, 1e9, 1e9)), T), V)


@case("COMSOL", "Contacto de tungsteno sobre silicio, curva J-V", 0.1)
def tungsten():
    d = table(DATA / "comsol_schottky.csv")
    return d["J"], schottky(d["V"])


@case("Medidas", "El mismo contacto, medido por Crowell, Sarace y Sze (1965): voltaje con cada corriente", 11.0, "mV")
def tungsten_measured():
    d, V = table(DATA / "crowell_1965.csv"), np.linspace(0.002, 0.26, 87)
    return 1e3 * d["V"], 1e3 * np.interp(np.log(d["J"]), np.log(schottky(V)), V)


# ------------------------------------------------------------------ Fermi-Dirac en una superficie

def states(mass: float, T: float) -> float:
    """Densidad efectiva de estados de una banda parabólica [cm-3]."""
    return 2 * (2 * math.pi * mass * M0 * KB * Q * T / PLANCK**2) ** 1.5 * 1e-6


def gaas_surface(fermi_dirac: bool = True, fine: float = 4.0) -> dict[str, float]:
    layer = Layer("GaAs", 0.2, Eg=1.424, chi=4.07, eps=12.93, Nc=states(0.067, 300), Nv=7e18, mu_n=8000, mu_p=400, Nd=1e18)
    s = solver(Device("n-GaAs", [layer], [], Contact(False, 4.07 + 0.53), Contact()), fermi_dirac=fermi_dirac, fine=fine)
    p = s.profile()
    rho = p["rho"]
    charge = float(np.sum(0.5 * (rho[1:] + rho[:-1]) * np.diff(p["x"])))  # C/cm2 o por carga elemental
    charge = abs(charge) / (Q if abs(charge) < 1 else 1.0)
    return {"Ec - EF (eV)": p["Ec"][-1] - p["EFn"][-1], "carga (cm-2)": charge, "campo (V/cm)": Q * charge / (12.93 * EPS0)}


NEXTNANO = {"Ec - EF (eV)": -0.04184, "carga (cm-2)": 2.7675e12, "campo (V/cm)": 387.3e3}
case("nextnano³", "Barrera de 0.53 eV sobre GaAs con 1e18 cm-3: nivel de Fermi, carga y campo", 0.2, "%")(
    lambda: (list(NEXTNANO.values()), list(gaas_surface().values())))


# ------------------------------------------------------------------ óptica

def coating(films, wl):
    """Reflectancia en % de un vidrio de índice 1.5 con capas de (índice, espesor en nm)."""
    index = lambda n: np.full((len(wl), 1), n + 0j)
    slabs = [Slab(index(n), np.array([0.0, d * 1e-7]), np.array([0])) for n, d in films]
    return 100 * _coherent(index(1.0), slabs, index(1.5), 2e7 * np.pi / wl, 1)[0]


@case("COMSOL", "Vidrio con dos capas antirreflejo, reflectancia de 400 a 800 nm", 0.002, "puntos", 2, (1.38, 1.63), (4, 4))
@case("COMSOL", "Vidrio con tres capas antirreflejo, reflectancia de 400 a 800 nm", 0.002, "puntos", 3, (1.38, 2.2, 1.63), (4, 2, 4))
def antireflective(films, n, fraction):
    d = table(DATA / "comsol_coating.csv", capas=films)
    return d["R"], coating([(a, 550.0 / a / b) for a, b in zip(n, fraction)], d["wl"].astype(float))


# ------------------------------------------------------------------ defectos con varias cargas

def cigs(kind: str, A: float = 1e5) -> Device:
    """Celda de CIGS de Decock et al.: un defecto anfótero, o el donor y el aceptor que equivaldrían a él. `A` es la
    absorción del CIGS, A (hv - Eg)^(1/2)."""
    shift, common = KB * 300.0 * math.log(2), dict(Nc=2.2e18, Nv=1.8e19, mu_n=100, mu_p=25)
    low, high = (1e-17, 1e-13), (1e-13, 1e-17)  # secciones de captura de cada nivel: electrones y huecos
    pair = lambda N: [Defect("donor", N, 0.45 - shift, *low), Defect("acceptor", N, 0.65 + shift, *high)]
    defects = {"anfotero": [Defect("amphoteric", 1e15, 0.45, *low, more=[Level(0.65, *high)])], "pareja": pair(1e15), "pareja_1e13": pair(1e13)}
    return Device("CIGS", [Layer("ZnO", 0.05, Eg=3.3, chi=4.45, eps=9, Nd=1e18, **common),
                           Layer("CdS", 0.05, Eg=2.4, chi=4.2, eps=10, Nd=1.1e18, defects=[Defect("acceptor", 1e18, 1.2, 1e-17, 1e-12, "gauss", 0.1)], **common),
                           Layer("CIGS", 3.0, Eg=1.1, chi=4.5, eps=13.6, Na=2e16, defects=defects[kind], absorption={"model": "sqrt", "A": A, "B": 0.0}, **common)])


def capacitance(s: _core.Solver, f) -> np.ndarray:
    return np.array([1e9 * s.admittance(2 * np.pi * x).imag / (2 * np.pi * x) for x in f])


@case("SCAPS", "Celda de CIGS con un defecto anfótero, C-f a 0 y 0.25 V", 0.6, "%", "anfotero")
@case("SCAPS", "La misma con un donor y un aceptor, C-f a 0 y 0.25 V", 0.6, "%", "pareja")
@case("SCAPS", "La misma con cien veces menos defectos, C-f a 0 y 0.25 V", 0.6, "%", "pareja_1e13")
def amphoteric(kind):
    s, ours, theirs = solver(cigs(kind)), [], []
    for V in (0.0, 0.25):
        d = table(DATA / "scaps_amphoteric.csv", V=V)
        s.solve(V)
        ours += capacitance(s, d["f"]).tolist()
        theirs += d[kind].tolist()
    return theirs, ours


@case("SCAPS", "La misma: eficiencia que cuesta el donor y el aceptor en lugar del anfótero", 0.2, "puntos")
def amphoteric_loss(A=5.34e4, reflectance=0.131):
    """El artículo no da la absorción ni la reflectancia: son las que reproducen sus dos corrientes en corto, 34.6 y
    31.0 mA/cm2."""
    light = Conditions(v_stop=0.8, compute_dark=False, compute_qe=False, reflectance=reflectance)
    eta = [run(cigs(kind, A), light).metrics.eta for kind in ("anfotero", "pareja")]
    return 3.7, eta[0] - eta[1]


if __name__ == "__main__":
    report(CASES)
