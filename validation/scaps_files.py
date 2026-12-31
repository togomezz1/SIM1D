"""Lee archivos de SCAPS-1D: definiciones (.def, .scaps), absorción (.abs), espectros (.spe) y resultados (.iv, .eb).

Si la definición usa algo que SIM1D no modela o que aquí no se sabe traducir (composición gradual, colas de
defectos, túnel hacia defectos...) lanza NotModelled en vez de ignorarlo, para no comparar cosas distintas.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from sim1d.model import Contact, Defect, Device, Interface, Layer
from sim1d.optics import HC_EV_NM, Q


class NotModelled(Exception):
    """La definición usa algo que no se puede llevar a SIM1D."""


@dataclass
class ScapsCase:
    """Una definición de SCAPS traducida a SIM1D."""

    device: Device
    light_side: str = "left"
    transmission: float = 1.0            # de la cara iluminada
    Rs: float = 0.0                      # [ohm cm^2]
    Gsh: float = 0.0                     # [S/cm^2]
    absorption_files: list[str | None] = field(default_factory=list)  # por capa
    generation: tuple[str, list[float]] | None = None                 # modelo G(x) y sus parámetros
    settings: dict[str, str] = field(default_factory=dict)            # condiciones guardadas (.scaps)


def _lines(path: str | Path) -> list[str]:
    return Path(path).read_text(encoding="latin-1").replace("\r", "").split("\n")


def _numbers(text: str) -> list[float]:
    """Los números con que empieza el texto; se detiene en la primera unidad o comentario."""
    out = []
    for word in text.split():
        try:
            out.append(float(word))
        except ValueError:
            break
    return out


SECTIONS = ("convergence", "back contact", "layer", "srhrecombination", "interface properties",
            "interface recombination", "front contact", "working point")


def _sections(path: str | Path) -> list[tuple[str, list[tuple[str, str]]]]:
    out: list[tuple[str, list[tuple[str, str]]]] = []
    for line in _lines(path):
        if line.startswith(">") or not line.strip():
            continue
        if line.strip() in SECTIONS:
            out.append((line.strip(), []))
        elif ":" in line and out:
            key, value = line.split(":", 1)
            out[-1][1].append((key.strip(), value.strip()))
    return out


def _uniform(value: str, what: str) -> float:
    """Una propiedad de capa son 9 números: valor A, valor B, 3 del gradiente, izquierda, derecha, y 2 códigos."""
    v = _numbers(value)
    if len(v) < 7:
        raise ValueError(f"{what}: se esperaban al menos 7 números y hay {len(v)}")
    if abs(v[5] - v[6]) > 1e-9 * max(abs(v[5]), abs(v[6])):
        raise NotModelled(f"{what} varía dentro de la capa ({v[5]:g} a {v[6]:g})")
    return v[5]


def _on(items: dict[str, str], key: str) -> bool:
    return bool(_numbers(items.get(key, "0"))[0])


def _masses(items: dict[str, str]) -> dict[str, float]:
    return {"mass_n": _numbers(items.get("Relative electron mass", "1"))[0],
            "mass_p": _numbers(items.get("Relative hole mass", "1"))[0]}


def _contact(items: dict[str, str]) -> Contact:
    phi = items.get("Fi_m", items.get("Phi_m", "0"))
    return Contact(flat_band=bool(_numbers(items["flatband"])[0]), work_function=_numbers(phi)[0],
                   Sn=100 * _numbers(items["Sn"])[0], Sp=100 * _numbers(items["Sp"])[0],
                   tunnel=_on(items, "Tunneling to contact"), **_masses(items))


KT300 = 0.0259  # kT/q a 300 K dentro de SCAPS [eV]


def _intrinsic_level(L: Layer) -> float:
    return L.Eg / 2 + KT300 / 2 * np.log(L.Nv / L.Nc)


def _spread(items: dict[str, str]) -> dict:
    """Cómo se reparte el defecto en energía, y cuántos hay en total por cada uno del máximo y por eV."""
    name = items["energy distribution"].split()[0]
    if name == "single":
        return {}
    if name not in ("uniform", "gauss"):
        raise NotModelled(f"defectos distribuidos en energía ({items['energy distribution']})")
    return {"distribution": name, "width": _numbers(items["Ekar"])[0]}


def _bulk_defect(items: dict[str, str], L: Layer) -> Defect:
    kind = items["type"].split()[0]
    if kind not in ("neutral", "donor", "acceptor") or "1 level" not in items["type"]:
        raise NotModelled(f"defecto de tipo '{items['type']}'")
    Nt = next(_uniform(v, "Nt") for k, v in items.items() if k.startswith("Nt("))
    E, ref = _numbers(items["Et"])[0], int(_numbers(items["Reference for defect energy"])[0])
    Et = {0: E, 1: _intrinsic_level(L) + E, 2: L.Eg - E}[ref]
    return Defect(kind, Nt * 1e-6, Et, _numbers(items["sigma_n"])[0] * 1e4, _numbers(items["sigma_p"])[0] * 1e4, **_spread(items))


def _trap_tunnel(face: Interface, defects: list[dict[str, str]]) -> None:
    """En SCAPS cada defecto tiene su casilla de túnel y sus masas; en SIM1D las comparten todos los de la interfaz."""
    on = [_on(items, "Tunneling to trap") for items in defects]
    if not any(on):
        return
    masses = [_masses(items) for items in defects]
    if face.tunnel:
        masses.append({"mass_n": face.mass_n, "mass_p": face.mass_p})
    if not all(on) or any(m != masses[0] for m in masses):
        raise NotModelled("túnel distinto hacia cada defecto de una interfaz")
    face.trap_tunnel = True
    face.mass_n, face.mass_p = masses[0]["mass_n"], masses[0]["mass_p"]


def _interface_defect(items: dict[str, str], a: Layer, b: Layer) -> Defect:
    spread = _spread(items)
    # Un defecto distribuido trae la densidad del máximo, por eV.
    total = {"uniform": 1.0, "gauss": np.sqrt(np.pi)}[spread["distribution"]] * spread["width"] if spread else 1.0
    s = {k: _numbers(items[k])[0] * 1e4 for k in ("sigma_nleft", "sigma_nright", "sigma_pleft", "sigma_pright")}
    if s["sigma_nleft"] != s["sigma_nright"] or s["sigma_pleft"] != s["sigma_pright"]:
        raise NotModelled("secciones de captura distintas a cada lado de la interfaz")
    ev_a, ev_b = -a.chi - a.Eg, -b.chi - b.Eg
    ev, ec = max(ev_a, ev_b), min(-a.chi, -b.chi)
    E, ref = _numbers(items["Et"])[0], int(_numbers(items["Reference for defect energy"])[0])
    absolute = {3: ev + E, 4: ec - E, 5: ev_a + _intrinsic_level(a) + E, 6: ev_b + _intrinsic_level(b) + E,
                7: ev_a + E, 8: ev_b + E, 9: (ev + ec) / 2 + E}[ref]
    return Defect(items["type"].split()[0], total * _numbers(items["N"])[0] * 1e-4, absolute - ev,
                  s["sigma_nleft"], s["sigma_pleft"], **spread)


def _layer(pairs: list[tuple[str, str]]) -> tuple[Layer, str | None]:
    items = dict(pairs)
    if _numbers(items.get("Tunneling in layer", "0"))[0]:
        raise NotModelled("túnel dentro de una capa")
    get = lambda key: _uniform(items[key], f"{key} de {items.get('name', '?')}")
    doping = {k[:2]: _uniform(v, k) for k, v in items.items() if k.startswith(("Na(", "Nd("))}
    L = Layer(name=items.get("name", "?"), thickness_um=_numbers(items["d"])[0] * 1e6,
              Eg=get("Eg"), chi=get("chi"), eps=get("eps"), Nc=get("Nc") * 1e-6, Nv=get("Nv") * 1e-6,
              mu_n=get("mu_n") * 1e4, mu_p=get("mu_p") * 1e4, vth_n=get("v_th_n") * 100, vth_p=get("v_th_p") * 100,
              Nd=doping["Nd"] * 1e-6, Na=doping["Na"] * 1e-6, B_rad=get("K_rad") * 1e6,
              Cn_auger=get("c_n_auger") * 1e12, Cp_auger=get("c_p_auger") * 1e12)
    # El modelo aparece dos veces: una línea para versiones viejas de SCAPS y la que vale, la última.
    kind = [v for k, v in pairs if k == "absorptionmodel pure A material (y=0)"][-1]
    if kind.startswith("from file"):
        L.absorption = {"model": "none"}
        return L, items["absorptionfile pure A material (y=0)"]
    extra = [v for k, v in pairs if k == "absorption model A, model" and not v.startswith("sqrt(hv-Eg)")]
    if extra:
        raise NotModelled(f"absorción con '{extra[0]}'")
    # A en 1/(m sqrt(eV)) y B en sqrt(eV)/m.
    L.absorption = {"model": "sqrt", "A": _numbers(items["A"])[0] / 100, "B": _numbers(items["B"])[0] / 100}
    return L, None


def read_definition(path: str | Path) -> ScapsCase:
    """Traduce una definición de SCAPS."""
    device = Device(name=Path(path).stem, layers=[])
    case = ScapsCase(device)
    pending: list[tuple[int, dict[str, str]]] = []  # defectos de interfaz: necesitan la capa siguiente
    fronts = {}
    for name, pairs in _sections(path):
        items = dict(pairs)
        if name in ("back contact", "front contact"):
            side = "left" if name == "back contact" else "right"
            setattr(device, side, _contact(items))
            fronts[side] = items
        elif name == "layer":
            L, file = _layer(pairs)
            device.layers.append(L)
            case.absorption_files.append(file)
        elif name == "srhrecombination":
            device.layers[-1].defects.append(_bulk_defect(items, device.layers[-1]))
        elif name == "interface properties":
            device.interfaces.append(Interface([], _on(items, "Intraband tunneling"), False, **_masses(items)))
        elif name == "interface recombination":
            pending.append((len(device.layers) - 1, items))
        elif name == "working point":
            case.light_side = items["illuminated from"]
            if _numbers(items["internal Rfront"])[0]:
                raise NotModelled("reflexión interna en el frente")
            if _numbers(items.get("Series resistance", "0"))[0]:
                case.Rs = _numbers(items["Rs [Ohm.m2]"])[0] * 1e4
            if _numbers(items.get("Shunt conductance", "0"))[0]:
                case.Gsh = _numbers(items["Gsh [S/m2]"])[0] * 1e-4
            case.settings = items
    device.interfaces = device.normalized_interfaces()
    for k, items in pending:
        device.interfaces[k].defects.append(_interface_defect(items, device.layers[k], device.layers[k + 1]))
    for k in {k for k, _ in pending}:
        _trap_tunnel(device.interfaces[k], [items for j, items in pending if j == k])

    for side, items in fronts.items():
        if "optical filter" not in items:
            continue
        if _numbers(items["wavelength independent"])[0] != 1:
            raise NotModelled("filtro óptico dependiente de la longitud de onda")
        value = _numbers(items["filter value"])[0]
        T = value if items["optical filter"] == "transmission" else 1 - value
        if side == case.light_side:
            case.transmission = T
        elif T != 1:
            raise NotModelled("reflexión en el contacto posterior")

    if "generation model" in case.settings:
        p = [(k, _numbers(v)[0]) for k, v in case.settings.items() if k.startswith("generation model, value")]
        case.generation = (case.settings["generation model"], [v for _, v in sorted(p)])
    return case


# ---------------------------------------------------------------- óptica

def read_two_columns(path: str | Path) -> np.ndarray:
    """Las líneas que empiezan con dos números; SCAPS trata las demás como comentario."""
    return np.array([v[:2] for v in map(_numbers, _lines(path)) if len(v) >= 2])


def read_spectrum(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Longitud de onda [nm] y flujo de fotones que cae en su intervalo [cm^-2 s^-1]."""
    wl, power = read_two_columns(path).T  # potencia por intervalo [W/m^2]
    return wl, power * 1e-4 * wl / (HC_EV_NM * Q)


def alpha_from_file(path: str | Path, wavelength_nm: np.ndarray) -> np.ndarray:
    """Absorción [1/cm] con interpolación logarítmica, como la hace SCAPS. El archivo está en 1/m."""
    wl, a = read_two_columns(path).T
    order = np.argsort(wl)
    tiny = 1e-30
    a = np.exp(np.interp(wavelength_nm, wl[order], np.log(np.maximum(a[order], tiny))))
    return np.where(a > 1e3 * tiny, a, 0.0) / 100


# ---------------------------------------------------------------- resultados

@dataclass
class IV:
    V: np.ndarray            # [V], positivo en directa
    J: np.ndarray            # [mA/cm^2], la fotocorriente es negativa
    columns: dict[str, np.ndarray]
    summary: dict[str, float]


def read_iv(path: str | Path) -> list[IV]:
    out: list[dict] = []
    for line in _lines(path):
        if line.strip().startswith("v(V)"):
            out.append({"names": [c.strip() for c in line.split("\t") if c.strip()], "rows": [], "summary": {}})
            continue
        if not out:
            continue
        row = _numbers(line)
        if len(row) == len(out[-1]["names"]):
            out[-1]["rows"].append(row)
        elif m := re.match(r"\s*(Voc|Jsc|FF|eta|V_MPP|J_MPP)\s*=\s*([-\d.eE+]+)", line):
            out[-1]["summary"][m[1]] = float(m[2])
    curves = []
    for c in out:
        table = np.array(c["rows"])
        V, J = table[:, 0], table[:, 1]
        if J[np.argmin(np.abs(V))] > 0 and c["summary"]:
            J = -J  # algunos archivos usan la celda como generador
        curves.append(IV(V, J, dict(zip(c["names"], table.T)), c["summary"]))
    return curves


def read_bands(path: str | Path) -> tuple[float, dict[str, np.ndarray]]:
    """Voltaje interno y perfiles del primer diagrama de bandas de un archivo .eb."""
    V, names, rows = None, None, []
    for line in _lines(path):
        if m := re.match(r"\s*Band diagramme at actual bias voltage\s+([-\d.eE+]+)", line):
            if rows:
                break
            V = float(m[1])
        elif line.strip().startswith("interface"):
            break
        elif names is None and re.match(r"\s*i\s+x\(um\)", line):
            names = [c.strip() for c in line.split("\t")]
        elif names and len(row := _numbers(line)) >= len(names) - 1:
            rows.append(row)
    return V, dict(zip(names, np.array(rows).T))
