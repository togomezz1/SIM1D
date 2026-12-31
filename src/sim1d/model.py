"""Descripción del dispositivo y de las condiciones de simulación.

Es la única fuente de verdad: la interfaz gráfica edita estos objetos y los
archivos .json son su copia literal. Las unidades son las usuales en
semiconductores (cm, eV, cm^-3, cm^2/Vs), salvo el espesor, que va en micras.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from . import _core

FORMAT_VERSION = 1
EXAMPLES = Path(__file__).resolve().parent / "examples"


@dataclass
class Defect:
    """Defecto de un nivel. Nt en cm^-3 dentro de una capa, en cm^-2 en una interfaz."""

    type: str = "neutral"  # "donor", "neutral" o "acceptor"
    Nt: float = 1e14
    Et: float = 0.6        # sobre la banda de valencia [eV]
    sigma_n: float = 1e-15
    sigma_p: float = 1e-15

    def to_core(self) -> _core.Defect:
        d = _core.Defect()
        d.type = getattr(_core.Charge, self.type)
        d.Nt, d.Et, d.sigma_n, d.sigma_p = self.Nt, self.Et, self.sigma_n, self.sigma_p
        return d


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
    defects: list[Defect] = field(default_factory=list)

    def to_core(self) -> _core.Layer:
        c = _core.Layer()
        c.name = self.name
        c.thickness = self.thickness_um * 1e-4
        for key in ("Eg", "chi", "eps", "Nc", "Nv", "mu_n", "mu_p", "vth_n", "vth_p", "Nd", "Na",
                    "tau_n", "tau_p", "B_rad", "Cn_auger", "Cp_auger"):
            setattr(c, key, getattr(self, key))
        c.defects = [d.to_core() for d in self.defects]
        return c


@dataclass
class Contact:
    flat_band: bool = True       # el metal no dobla las bandas (contacto óhmico ideal)
    work_function: float = 4.5   # [eV], solo se usa si flat_band es False
    Sn: float = 1e7
    Sp: float = 1e7

    def to_core(self) -> _core.Contact:
        c = _core.Contact()
        c.flat_band, c.work_function, c.Sn, c.Sp = self.flat_band, self.work_function, self.Sn, self.Sp
        return c


@dataclass
class Device:
    """Capas de izquierda a derecha; interfaces[k] está entre la capa k y la k+1."""

    name: str = "Dispositivo sin título"
    layers: list[Layer] = field(default_factory=lambda: [Layer()])
    interfaces: list[list[Defect]] = field(default_factory=list)
    left: Contact = field(default_factory=Contact)
    right: Contact = field(default_factory=Contact)

    def normalized_interfaces(self) -> list[list[Defect]]:
        """Lista de interfaces con exactamente un elemento por par de capas vecinas."""
        n = max(len(self.layers) - 1, 0)
        return (list(self.interfaces) + [[] for _ in range(n)])[:n]

    def validate(self) -> list[str]:
        """Problemas que impiden simular, en lenguaje claro. Vacía si todo está bien."""
        out = []
        if not self.layers:
            return ["El dispositivo no tiene capas."]
        for i, L in enumerate(self.layers, 1):
            who = f"Capa {i} ({L.name})"
            for key, label in (("thickness_um", "el espesor"), ("Eg", "el gap"), ("eps", "la permitividad"),
                               ("Nc", "Nc"), ("Nv", "Nv"), ("mu_n", "la movilidad de electrones"),
                               ("mu_p", "la movilidad de huecos"), ("vth_n", "la velocidad térmica de electrones"),
                               ("vth_p", "la velocidad térmica de huecos")):
                if not getattr(L, key) > 0:
                    out.append(f"{who}: {label} debe ser mayor que cero.")
            for key in ("Nd", "Na", "tau_n", "tau_p", "B_rad", "Cn_auger", "Cp_auger"):
                if getattr(L, key) < 0:
                    out.append(f"{who}: {key} no puede ser negativo.")
            if (L.tau_n > 0) != (L.tau_p > 0):
                out.append(f"{who}: indique los dos tiempos de vida, o deje ambos en cero.")
            for d in L.defects:
                if not 0 <= d.Et <= L.Eg:
                    out.append(f"{who}: hay un defecto con energía {d.Et:g} eV, fuera del gap (0 a {L.Eg:g} eV).")
        return out

    def to_core(self, T: float) -> _core.Device:
        c = _core.Device()
        c.T = T
        c.layers = [L.to_core() for L in self.layers]
        ifaces = []
        for defects in self.normalized_interfaces():
            i = _core.Interface()
            i.defects = [d.to_core() for d in defects]
            ifaces.append(i)
        c.interfaces = ifaces
        c.left, c.right = self.left.to_core(), self.right.to_core()
        return c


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
        return out


def _build(cls, data: dict):
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"campos desconocidos en {cls.__name__}: {', '.join(sorted(unknown))}")
    return cls(**data)


def _defects(items) -> list[Defect]:
    return [_build(Defect, d) for d in items]


def to_dict(device: Device, conditions: Conditions) -> dict:
    return {"sim1d": FORMAT_VERSION, "device": asdict(device), "conditions": asdict(conditions)}


def from_dict(data: dict) -> tuple[Device, Conditions]:
    if data.get("sim1d") != FORMAT_VERSION:
        raise ValueError("el archivo no es un dispositivo de SIM1D o es de una versión no compatible")
    d = dict(data["device"])
    d["layers"] = [_build(Layer, {**L, "defects": _defects(L.get("defects", []))}) for L in d.get("layers", [])]
    d["interfaces"] = [_defects(i) for i in d.get("interfaces", [])]
    d["left"] = _build(Contact, d.get("left", {}))
    d["right"] = _build(Contact, d.get("right", {}))
    return _build(Device, d), _build(Conditions, data.get("conditions", {}))


def save(path: str | Path, device: Device, conditions: Conditions) -> None:
    Path(path).write_text(json.dumps(to_dict(device, conditions), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load(path: str | Path) -> tuple[Device, Conditions]:
    return from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def load_example(name: str) -> tuple[Device, Conditions]:
    """Uno de los dispositivos incluidos: silicio_homounion, cds_cdte, perovskita_nip o union_pn_didactica."""
    return load(EXAMPLES / f"{name}.json")
