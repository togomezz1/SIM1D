"""Compara SIM1D con 65 resultados de SCAPS-1D publicados en diez artículos de revista (60 celdas distintas).

    python validation/articles.py                 constantes físicas y espectro ASTM G173 de SIM1D
    python validation/articles.py ESPECTRO.spe    kT y espectro de SCAPS

Cada celda se construye solo con las tablas del artículo. Los artículos se eligieron por traer la tabla de
parámetros, no por coincidir, y están todos los que se probaron.

Un artículo nunca lo dice todo. Lo que falta se llenó con estas reglas, fijadas antes de simular:
  - sección de captura 1e-15 cm2, defecto neutro a 0.6 eV sobre la banda de valencia;
  - contactos de banda plana, con S = 1e7 cm/s para mayoritarios y 1e5 cm/s para minoritarios;
  - sin recombinación radiativa ni Auger, sin resistencias externas;
  - absorción por defecto de SCAPS: A = 1e5 cm-1 eV-1/2, o alfa0 = 1.095445e5 cm-1 si el artículo usa "Eg-sqrt";
  - los defectos distribuidos en energía se reemplazan por un nivel en el centro (repartirlos en 25 niveles cambia la
    eficiencia 0.1 % o menos).

Por eso una diferencia aquí puede venir del artículo y no del cálculo. La comparación que sí mide al programa es
la de los archivos originales de SCAPS: scaps_hamrouni.py y scaps_lecorre.py.
"""

from __future__ import annotations

import copy
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

from light import Light
from scaps_run import conditions, performance, solver
from sim1d import Contact, Defect, Device, Layer, optics

SOURCES = {
    "InPbI3": "Discover Nano (2026), doi 10.1186/s11671-026-04914-x",
    "CsSnI3/rGO": "Scientific Reports (2023), doi 10.1038/s41598-023-42447-w",
    "MASnI3": "RSC Advances (2026), doi 10.1039/d5ra07200j",
    "CsCdI3": "RSC Advances (2025), doi 10.1039/d5ra05441a",
    "FAPbI3/C60": "RSC Advances (2026), doi 10.1039/d6ra02657e",
    "CdTe / FeSi2": "Heliyon (2024), doi 10.1016/j.heliyon.2024.e27994",
    "3D/2D MAPbI3": "RSC Advances (2026), doi 10.1039/d6ra09961k",
    "C2N": "Heliyon (2024), doi 10.1016/j.heliyon.2023.e23197",
    "Sb2Se3": "RSC Advances (2026), doi 10.1039/d5ra04411a",
    "Cs2AgBiBr6": "Scientific Reports (2025), doi 10.1038/s41598-025-02203-8",
}
NAN = float("nan")


@dataclass
class Cell:
    article: str
    name: str
    device: Device                                # la luz entra por la izquierda
    published: tuple[float, float, float, float]  # Voc [V], Jsc [mA/cm2], FF [%], eficiencia [%]
    Rs: float = 0.0                               # [ohm cm2]
    Rsh: float = 0.0                              # [ohm cm2]; 0 = sin fuga


def layer(name, d, Eg, chi, eps, Nc, Nv, mu_n, mu_p, Nd=0.0, Na=0.0, Nt=0.0, sn=1e-15, sp=1e-15, Et=0.6, kind="neutral",
          A=1e5):
    """Espesor en um; lo demás en cm, eV y V."""
    return Layer(name, d, Eg=Eg, chi=chi, eps=eps, Nc=Nc, Nv=Nv, mu_n=mu_n, mu_p=mu_p, Nd=Nd, Na=Na,
                 absorption={"model": "sqrt", "A": A, "B": 0.0},
                 defects=[Defect(kind, Nt, Et, sn, sp)] if Nt else [])


def eg_sqrt(Eg):
    """El modelo "Eg-sqrt" de SCAPS con su alfa0 por defecto, escrito como A de la ley tradicional."""
    return 1.095445e5 / Eg**0.5


def traps(Nt, sn=1e-19, sp=1e-19, Et=0.6):
    return [Defect("neutral", Nt, Et, sn, sp)]


def front(phi=None, Sn=1e7, Sp=1e5):
    return Contact(phi is None, phi or 0.0, Sn, Sp)


def back(phi=None, Sn=1e5, Sp=1e7):
    return Contact(phi is None, phi or 0.0, Sn, Sp)


def cell(article, name, layers, interfaces, published, left=None, right=None, Rs=0.0, Rsh=0.0):
    device = Device(name, copy.deepcopy(layers), copy.deepcopy(interfaces), left or front(), right or back())
    return Cell(article, name, device, published, Rs, Rsh)


def stacked_perovskite():
    """3D/2D: el artículo cambia un parámetro por paso y conserva los anteriores."""
    def build(name, published, Nt=1.03e16, d=0.14, Na=1e16, mu_p=0.43, Nt2=2.22e15, d2=0.1, Na2=1e15, mu_p2=1.7e-2,
              with_sno2=1e13, with_2d=1e13, two=True):
        layers = [layer("SnO2", 0.05, 4.1, 4.39, 7.25, 2.2e18, 1.8e19, 265, 7.6, Nd=2.4e19, Nt=1e16),
                  layer("MAPbI3", d, 1.59, 3.9, 25, 1e19, 1e18, 0.66, mu_p, Na=Na, Nt=Nt)]
        interfaces = [traps(with_sno2)]
        if two:
            layers.append(layer("2DRP", d2, 1.8, 3.6, 12, 1e19, 1e18, 1.3e-2, mu_p2, Na=Na2, Nt=Nt2, sn=1e-16, sp=1e-16))
            interfaces.append(traps(with_2d))
        return cell("3D/2D MAPbI3", name, layers, interfaces, published, front(4.4), back(5.1), Rs=2.0, Rsh=3000.0)

    steps = [
        ("inicial", {}, (1.024, 15.505, 63.344, 10.058)),
        ("Nt MAPI 1e14", dict(Nt=1e14), (1.040, 17.913, 76.416, 14.249)),
        ("MAPI 800 nm", dict(d=0.8), (1.049, 23.975, 76.403, 19.221)),
        ("NA MAPI 1e16", dict(Na=1e16), (1.054, 24.127, 79.107, 20.126)),
        ("mup MAPI 10", dict(mu_p=10.0), (1.052, 24.128, 80.525, 20.451)),
        ("Nt 2D 1e14", dict(Nt2=1e14), (1.052, 24.129, 80.524, 20.452)),
        ("2D 100 nm", {}, (1.052, 24.129, 80.524, 20.452)),
        ("NA 2D 1e17", dict(Na2=1e17), (1.053, 24.150, 82.796, 21.067)),
        ("mup 2D 10", dict(mu_p2=10.0), (1.053, 24.150, 82.808, 21.070)),
        ("interfaz MAPI/2D 1e11", dict(with_2d=1e11), (1.116, 24.152, 83.210, 22.446)),
        ("interfaz SnO2/MAPI 1e11", dict(with_sno2=1e11), (1.184, 24.152, 83.027, 23.753)),
    ]
    state, out = {}, []
    for name, change, published in steps:
        state.update(change)
        out.append(build(name, published, **state))
    # Tabla 4: filas = defectos en MAPI/2D, columnas = defectos en SnO2/MAPI, de 1e11 a 1e15 cm-2.
    Jsc = (24.15, 24.15, 24.15, 24.13, 24.00)
    Voc = [(1.18, 1.12, 1.05, 0.99, 0.93)] * 4 + [(1.15, 1.11, 1.05, 0.99, 0.93)]
    FF = [(83.03, 83.21, 82.87, 82.28, 81.50), (83.02, 83.20, 82.86, 82.27, 81.50), (82.90, 83.12, 82.81, 82.23, 81.47),
          (81.82, 82.38, 82.30, 81.86, 81.18), (76.56, 78.15, 79.16, 79.50, 79.33)]
    eta = [(23.75, 22.45, 21.09, 19.72, 18.34), (23.75, 22.44, 21.09, 19.72, 18.34), (23.69, 22.42, 21.07, 19.71, 18.33),
           (23.23, 22.18, 20.92, 19.60, 18.25), (21.21, 20.80, 19.96, 18.90, 17.72)]
    for i in range(5):
        for j in range(5):
            grid = dict(state, with_2d=10.0 ** (11 + i), with_sno2=10.0 ** (11 + j))
            out.append(build(f"tabla 4: 1e{11 + i} y 1e{11 + j}", (Voc[i][j], Jsc[i], FF[i][j], eta[i][j]), **grid))
    return out + [build("sin capa 2D", (1.13, 23.46, 70.86, 18.90), **dict(state, two=False))]


def c2n():
    stack = [layer("TCO", 0.1, 3.5, 4.0, 10, 2.2e18, 1.8e18, 20, 10, Nd=2e19, Nt=1e14),
             layer("IGZO", 0.1, 3.05, 4.16, 10, 5e18, 5e18, 15, 0.1, Nd=1e18, Nt=1e15),
             layer("C2N", 0.6, 1.8, 4.42, 4.5, 1e19, 1e19, 13, 20.6, Na=1e17, Nt=1e15),
             layer("CZT", 0.4, 1.6, 4.5, 11, 1e16, 1e17, 960, 56, Na=7.5e19, Nt=1e14)]
    t, contacts = traps(1e11, 1e-14, 1e-17), dict(left=front(4.32), right=back(5.93))
    return [cell("C2N", "sin BSF", stack[:3], [[], t], (1.39, 17.82, 88.95, 22.10), **contacts),
            cell("C2N", "con BSF CZT", stack, [[], t, t], (1.40, 22.59, 89.02, 28.16), **contacts)]


def sb2se3():
    def stack(d_fto=0.5, Nd=1e17, buffer="CdS", d_buffer=0.05, d=0.54, Eg=1.03, Na=1e13, sn=2.3e-11, sp=4.39e-11):
        window = layer("FTO", d_fto, 3.6, 4.0, 9, 2.2e18, 1.8e19, 20, 10, Nd=Nd, Nt=1e16, sn=1e-12, sp=1e-14, kind="donor", A=eg_sqrt(3.6))
        if buffer == "CdS":
            b = layer("CdS", d_buffer, 2.4, 4.0, 10, 2.2e18, 1.8e19, 80, 25, Nd=1e18, Nt=1e18, sn=1.5e-12, sp=1.5e-12, kind="acceptor", A=eg_sqrt(2.4))
        else:
            b = layer("SnS2", d_buffer, 2.24, 4.2, 10, 2.2e18, 1.8e19, 50, 50, Nd=1e18, Nt=1e15, sn=1.5e-12, sp=1.5e-12, kind="acceptor", A=eg_sqrt(2.24))
        return [window, b, layer("Sb2Se3", d, Eg, 4.15, 14.5, 8e17, 1.8e19, 15, 15, Na=Na, Nt=1e13, sn=sn, sp=sp, kind="donor", A=eg_sqrt(Eg))]

    left, dirty, clean = front(4.4, 1e7, 1e7), traps(5e17, 1e-10, 1e-10), traps(1e10)
    best = stack(0.1, 1e20, "SnS2", 0.03, 0.4, 1.15, 1e16, 1e-15, 1e-15)
    sns = layer("SnS", 0.2, 1.2, 4.2, 13, 1.18e18, 4.76e18, 30, 90, Na=1e20, Nt=1e14, kind="donor", A=eg_sqrt(1.2))
    return [cell("Sb2Se3", "CdS (referencia)", stack(), [[], dirty], (0.358, 26.71, 54.05, 5.17), left, back(5.1, 1e7, 1e7)),
            cell("Sb2Se3", "SnS2", stack(buffer="SnS2"), [[], dirty], (0.362, 26.89, 54.02, 5.25), left, back(5.1, 1e7, 1e7)),
            cell("Sb2Se3", "optimizada sin BSF", best, [[], clean], (0.66, 25.59, 73.33, 12.31), left, back(5.1, 1e7, 1e7)),
            cell("Sb2Se3", "optimizada con SnS", best + [sns], [[], clean, clean], (0.94, 31.98, 83.09, 24.86), left, back(5.0, 1e7, 1e7))]


def masni3():
    fto = layer("FTO", 0.05, 3.6, 4.0, 9, 2.2e18, 1.8e19, 100, 25, Nd=1e18)
    cds = layer("CdS", 0.05, 2.4, 4.45, 9, 2.2e18, 1.8e19, 100, 25, Nd=1e18, Nt=1e15)
    ws2 = layer("WS2", 0.05, 2.1, 4.05, 13.6, 2e18, 2e18, 100, 25, Nd=1e18, Nt=1e15)
    absorber = layer("MASnI3", 1.0, 1.3, 4.2, 8.2, 1e18, 1e18, 1.6, 1.6, Na=1e17, Nt=1e14)
    htl = [("PEDOT:PSS", layer("PEDOT", 0.1, 2.2, 2.9, 3.0, 2.2e15, 1.8e18, 0.02, 0.004, Na=1e18, Nt=1e15), (1.0785, 32.81, 85.38, 30.21)),
           ("CuI", layer("CuI", 0.1, 3.1, 2.1, 6.5, 2.8e19, 1e19, 100, 43.9, Na=1e18, Nt=1e15), (1.08, 32.97, 86.80, 30.91)),
           ("Zn3P2", layer("Zn3P2", 0.1, 1.5, 3.8, 9, 2.2e18, 1.8e19, 1, 3.8, Na=1e19, Nt=1e15), (1.0815, 34.19, 87.35, 32.30))]
    t, contacts = traps(1e10), dict(left=front(4.06), right=back(5.35))
    return [cell("MASnI3", "CdS", [fto, cds, absorber], [[], t], (1.0342, 29.44, 83.14, 25.32), **contacts),
            cell("MASnI3", "WS2", [fto, ws2, absorber], [[], t], (1.0361, 31.16, 85.38, 27.57), **contacts)] + [
            cell("MASnI3", "WS2 y " + name, [fto, ws2, absorber, h], [[], t, t], published, **contacts) for name, h, published in htl]


def cscdi3():
    ito = layer("ITO", 0.5, 3.5, 4.0, 9, 2.2e18, 1.8e19, 20, 10, Nd=1e21, Nt=1e15, A=eg_sqrt(3.5))
    absorber = layer("CsCdI3", 0.5, 1.774, 4.0, 10, 2.2e18, 1.8e19, 100, 25, Nd=1.1e18, Nt=1e15, A=eg_sqrt(1.774))
    mos2 = layer("MoS2", 0.35, 1.29, 4.2, 3, 2.2e18, 1.8e19, 100, 150, Na=1e18, Nt=1e15, A=eg_sqrt(1.29))
    # d, Eg, chi, eps, Nc, Nv, mu_n, mu_p, Nd, Nt
    etl = {"PCBM": ((0.05, 2.0, 3.9, 3.9, 2.5e21, 2.5e21, 0.2, 0.2, 2.93e17, 1e15), (0.9336, 28.09513, 87.01, 22.82)),
           "LBSO": ((0.12, 3.12, 4.4, 22, 1.8e20, 1.8e20, 0.69, 0.69, 2e21, 1e14), (0.9341, 28.58713, 87.02, 23.24)),
           "SnS2": ((0.15, 1.85, 4.26, 17.7, 7.32e18, 1e19, 50, 25, 9.85e19, 1e14), (0.9357, 30.179453, 87.12, 24.6)),
           "IGZO": ((0.03, 3.05, 4.16, 10, 5e18, 5e18, 15, 0.1, 1e17, 1e15), (0.9359, 30.471072, 87.12, 24.85)),
           "WS2": ((0.1, 1.8, 3.95, 13.6, 1e18, 2.4e19, 100, 100, 1e18, 1e15), (0.9362, 30.7086, 87.14, 25.05)),
           "ZnO": ((0.05, 3.3, 4.0, 9, 3.7e18, 1.8e19, 100, 25, 1e18, 1e15), (0.9362, 30.71887, 87.14, 25.06))}
    interfaces = [[], traps(1e10, 1e-17, 1e-18), traps(1e10, 1e-18, 1e-19)]
    return [cell("CsCdI3", name, [ito, layer(name, *p[:8], Nd=p[8], Nt=p[9], A=eg_sqrt(p[1])), absorber, mos2], interfaces, published, front(3.5), back(5.5))
            for name, (p, published) in etl.items()]


def cs2agbibr6():
    stack = [layer("FTO", 0.5, 3.5, 4.0, 9, 2.2e18, 1.8e19, 20, 10, Nd=2e19, Nt=1e15),
             layer("TiO2", 0.03, 3.2, 4.0, 9, 1e18, 1.8e19, 20, 10, Nd=9e18, Nt=1e15),
             layer("Cs2AgBiBr6", 0.4, 2.25, 3.79, 5.8, 1.8e18, 1e18, 0.37, 0.37, Nd=1e15, Na=1e15, Nt=1e15),
             layer("Spiro", 0.2, 2.88, 2.05, 3, 2.2e18, 1.8e19, 2e-4, 2e-4, Na=2e19, Nt=1e15)]
    return [cell("Cs2AgBiBr6", "inicial", stack, [[], traps(1e16, 1e-15, 1e-19), traps(1e16, 1e-19, 1e-19)], (0.80, 5.21, 39.90, 1.67), right=back(5.1))]


def cssni3():
    fto = layer("FTO", 0.4, 3.5, 4.0, 9, 2.02e18, 1.8e19, 20, 0.1, Nd=2e19, Nt=1e15)
    absorber = layer("CsSnI3", 0.4, 1.3, 3.9, 18, 2.2e17, 1.8e19, 0.2, 0.2, Na=2e18, Nt=1e14)
    rgo = layer("rGO", 0.35, 1.69, 3.56, 13.3, 1e18, 1.8e19, 26, 123, Na=1e22, Nt=1e14)
    ws2 = (0.1, 1.8, 3.95, 13.6, 1e18, 1e18, 50, 50, 1e18, 1e14)
    etl = [("TiO2", (0.1, 3.15, 4.0, 10, 2.5e19, 3e19, 2e-4, 3e-6, 2e17, 1e14), (1.14, 29.49, 85.75, 29.00), 5.1),
           ("Li-TiO2", (0.1, 3.15, 4.0, 13.6, 3e20, 2e20, 30, 0.005, 8e17, 1e14), (1.15, 29.86, 87.88, 30.18), 5.1),
           ("ZnO", (0.1, 3.28, 4.0, 9, 2e18, 1.8e19, 43, 25, 2.9e15, 1e15), (1.14, 29.65, 88.87, 30.30), 5.1),
           ("Al-ZnO", (0.1, 3.1, 4.0, 9, 2e18, 1.8e19, 13.84, 25, 1.02e19, 1e15), (1.14, 30.11, 87.76, 30.36), 5.1),
           ("WS2", ws2, (1.16, 30.31, 87.54, 30.84), 5.1), ("WS2 y Pt", ws2, (1.15, 30.47, 88.48, 31.00), 5.7)]
    return [cell("CsSnI3/rGO", name, [fto, layer(name.split()[0], *p[:8], Nd=p[8], Nt=p[9]), absorber, rgo], [[], [], []], published, front(4.4), back(phi))
            for name, p, published, phi in etl]


def cdte_fesi2():
    cds = layer("CdS", 0.1, 2.4, 4.3, 10, 2.2e18, 1.8e19, 100, 25, Nd=1e18, Nt=1e14, Et=0.7, kind="acceptor", A=eg_sqrt(2.4))
    cdte = layer("CdTe", 0.55, 1.5, 4.28, 10.5, 2.9e17, 5.2e18, 320, 40, Na=1e16, Nt=1e14, A=eg_sqrt(1.5))
    mos2 = layer("MoS2", 0.1, 1.62, 3.8, 10.07, 2.8e19, 1e19, 12, 2.8, Na=1e19, Nt=1e14, A=eg_sqrt(1.62))
    fesi2 = layer("FeSi2", 0.45, 0.87, 4.16, 22.5, 5.6e19, 2.08e19, 100, 20, Na=1e18, Nt=1e13, kind="acceptor", A=eg_sqrt(0.87))
    cts = layer("CTS", 0.2, 1.07, 4.01, 13.6, 2.2e18, 1.8e19, 100, 25, Na=1e20, Nt=1e14, Et=0.65, kind="donor", A=eg_sqrt(1.07))
    cts.vth_p = 1e5
    return [cell("CdTe / FeSi2", "CdTe sola", [cds, cdte, mos2], [traps(1e11), traps(1e11)], (NAN, NAN, NAN, 26.13)),
            cell("CdTe / FeSi2", "FeSi2 sola", [cds, fesi2, cts], [traps(1e10), traps(1e10)], (NAN, NAN, NAN, 35.25))]


def fapbi3():
    stack = [layer("C60", 0.003, 2.3, 4.0, 4.4, 1e18, 1.8e19, 3.8e-3, 1e-5, Nd=1e18, Nt=1e16, A=eg_sqrt(2.3)),
             layer("FAPbI3", 0.55, 1.53, 4.0, 25, 1.8e19, 2.2e18, 27, 27, Na=1e15, Nt=1.8e15, A=eg_sqrt(1.53)),
             layer("Spiro", 0.2, 3.01, 2.18, 3, 2.2e18, 2e17, 7.9e-3, 7.9e-3, Na=1.2e17, Nt=1e15, A=eg_sqrt(3.01))]
    return [cell("FAPbI3/C60", "referencia", stack, [traps(1.02e12), traps(1.02e12)], (1.04, 24.46, 71.08, 18.25), right=back(5.1), Rs=4.0, Rsh=500.0)]


def inpbi3():
    stack = [layer("FTO", 0.05, 3.6, 4.5, 10, 2e18, 1.8e19, 100, 20, Nd=1e17, Nt=1e14),
             layer("WS2", 0.05, 1.8, 3.95, 13.6, 1e18, 1e18, 50, 50, Nd=1e18, Nt=1e14),
             layer("InPbI3", 1.2, 1.23, 3.714, 5.05, 7.905e18, 1.423e19, 60, 40, Na=1e17, Nt=1e14),
             layer("CuI", 0.35, 3.1, 2.1, 6.5, 2.2e19, 1.8e19, 100, 43.9, Na=1e18, Nt=1e14)]
    return [cell("InPbI3", "sin optimizar", stack, [[], traps(1e10), traps(1e10)], (0.8881, 38.04, 81.63, 27.58))]


def cells():
    return [*inpbi3(), *cssni3(), *masni3(), *cscdi3(), *fapbi3(), *cdte_fesi2(), *stacked_perovskite(), *c2n(), *sb2se3(), *cs2agbibr6()]


# ---------------------------------------------------------------- hipótesis para lo que no coincide

@dataclass
class Hypothesis:
    article: str
    text: str
    change: object  # función que recibe la celda y la modifica
    extra: list = field(default_factory=list)  # (nombre, espesor del absorbedor [um], Jsc publicada)


def _both_mobilities(c):
    for L in c.device.layers[1:]:
        if L.mu_p == 10.0:
            L.mu_n = 10.0


def _no_rear_loss(c):
    c.device.right.Sn = 0.0


def _weaker_absorption(c):
    c.device.layers[2].absorption["A"] *= 0.319


HYPOTHESES = [
    Hypothesis("3D/2D MAPbI3", "al subir la movilidad de los huecos a 10 cm2/Vs, el artículo subió también la de los electrones", _both_mobilities),
    Hypothesis("C2N", "el contacto trasero no recombina electrones, aunque el artículo declara 1e5 cm/s", _no_rear_loss),
    Hypothesis("Sb2Se3", "el Sb2Se3 absorbe 0.319 veces lo que da la opción por defecto. El factor sale de un solo dato, la Jsc de "
                         "9.63 mA/cm2 con 0.1 um", _weaker_absorption, [("0.6 um", 0.6, 26.88), ("1.5 um", 1.5, 13.13)]),
]


def simulate(c, spectrum=None):
    """Voc [V], Jsc [mA/cm2], FF [%], eficiencia [%]."""
    device, T, wl, flux = conditions(c.device, spectrum)
    alpha = [optics.alpha_for(L.absorption, wl, L.Eg) for L in device.layers]
    return performance(solver(device, T, Light(flux, alpha)), c.Rs, 1 / c.Rsh if c.Rsh else 0.0)


def _job(args):
    return simulate(*args)


if __name__ == "__main__":
    spectrum = sys.argv[1] if len(sys.argv) > 1 else None
    every = cells()
    second = []  # las celdas de los artículos con hipótesis, ya modificadas
    for h in HYPOTHESES:
        chosen = [copy.deepcopy(c) for c in every if c.article == h.article]
        for name, d, jsc in h.extra:
            c = copy.deepcopy(chosen[1])
            c.name, c.published, c.device.layers[2].thickness_um = name, (NAN, jsc, NAN, NAN), d
            chosen.append(c)
        for c in chosen:
            h.change(c)
        second.append(chosen)
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(_job, [(c, spectrum) for c in [*every, *sum(second, [])]]))

    def show(c, m):
        def f(v):
            return " ".join(f"{x:{w}}" if x == x else f"{'—':>{w[0]}s}" for x, w in zip(v, ("7.4f", "7.3f", "6.2f", "6.2f")))
        k = 3 if c.published[3] == c.published[3] else 1  # si no hay eficiencia publicada, se compara Jsc
        print(f"  {c.name:26s} {f(c.published)}  {f(m)}  {100 * (m[k] / c.published[k] - 1):+7.1f} %" + (" (Jsc)" if k == 1 else ""))

    print("Voc [V], Jsc [mA/cm2], FF [%] y eficiencia [%]" + (", con kT y espectro de SCAPS" if spectrum else ""))
    print(f"  {'':26s} {'publicado':>30s}  {'SIM1D':>30s}  {'error efic.':>9s}")
    for article, source in SOURCES.items():
        print(f"{article} — {source}")
        for c, m in zip(every, results):
            if c.article == article:
                show(c, m)
    rest = results[len(every):]
    print("\nTres artículos que coinciden al cambiar un dato. El cambio se buscó después de ver la diferencia:")
    for h, chosen in zip(HYPOTHESES, second):
        print(f"{h.article}: {h.text}.")
        for c, m in zip(chosen, rest):
            show(c, m)
        rest = rest[len(chosen):]
