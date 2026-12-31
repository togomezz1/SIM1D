"""Celdas CIGS de composición gradual, frente a la tesis doctoral de M. Gloeckler (Colorado State University, 2005).

    python validation/cigs_gloeckler.py

La tesis define una celda base ZnO/CdS/CIGS (tabla 3.2) y estudia qué pasa si el gap crece hacia el frente, hacia atrás
o hacia los dos lados (sección 4.1). Ese modelo aproxima el gradiente con 10 a 25 capas uniformes; aquí es continuo.
El texto completo es público: https://mountainscholar.org/bitstreams/5c444f91-5471-4e22-bcc7-d8928d77ffbe/download

Dos datos no están completos en la tesis y se fijan así:
  - La absorción del CIGS es una tabla medida; aquí es A raíz(hv - Eg), con A = 8.5e4 1/(cm eV^1/2) para acercarse a ella.
  - El estudio de los gradientes agrega centros de recombinación neutros sin decir cuántos. Con un tiempo de vida de
    10 ns, el único número ajustado, salen las eficiencias que da para gaps uniformes de 1.04 y 1.15 eV.
"""

from __future__ import annotations

from sim1d import Conditions, Contact, Defect, Device, Layer, run
from sim1d.model import Grading

CENTERS = 1e-8  # tiempo de vida que dan los centros neutros agregados [s]
WIDTH = 3.0     # espesor del CIGS [um]


def cell(Eg: float, front: float = 0.0, back: float = 0.0, notch: float = 0.0, tau: float = CENTERS) -> Device:
    """Celda de la tabla 3.2 con un CIGS de gap Eg que aumenta `front` y `back` [eV] hacia los contactos desde un mínimo
    a `notch` micras del CdS. Todo el cambio de gap ocurre en la banda de conducción, como en la tesis."""
    common = dict(mu_n=100.0, mu_p=25.0, Nc=2.2e18, Nv=1.8e19)
    edge = lambda A: {"model": "sqrt", "A": A, "B": 0.0}
    zno = Layer("ZnO", 0.2, Eg=3.3, chi=4.4, eps=9.0, Nd=1e18, absorption=edge(1e5),
                defects=[Defect("donor", 1e17, 1.65, 1e-12, 1e-15, "gauss", 0.1)], **common)
    cds = Layer("CdS", 0.05, Eg=2.4, chi=4.2, eps=10.0, Nd=1.1e18, absorption=edge(1.45e5),
                defects=[Defect("acceptor", 1e18, 1.2, 1e-17, 1e-12, "gauss", 0.1)], **common)
    chi, top = 4.5 - (Eg - 1.15), max(front, back)  # la banda de conducción sube 0.3 eV al pasar de 1.15 eV al CdS
    grading = None
    if top:
        profile = [[0.0, front / top], [notch / WIDTH, 0.0], [1.0, back / top]]
        grading = Grading(profile, {"Eg": Eg + top, "chi": chi - top})
    cigs = Layer("CIGS", WIDTH, Eg=Eg, chi=chi, eps=13.6, Na=2e16, tau_n=tau, tau_p=tau, absorption=edge(8.5e4), grading=grading,
                 defects=[Defect("donor", 1e14, Eg / 2, 5e-13, 1e-15, "gauss", 0.1)], **common)
    end = cigs.at(1.0)
    return Device("ZnO/CdS/CIGS", [zno, cds, cigs], [], Contact(), Contact(False, end.chi + end.Eg - 0.2))  # barrera de 0.2 eV


def simulate(device: Device) -> tuple[float, float, float, float]:
    m = run(device, Conditions(v_stop=1.1, reflectance=0.05, compute_dark=False, compute_qe=False)).metrics
    return m.Voc, m.Jsc, m.FF, m.eta


# (caso, celda, (Voc, Jsc, FF, eta) de la tesis; None si no da el número)
CASES = [
    ("Celda base (tabla 3.4)", cell(1.15, tau=0.0), (0.64, 34.6, 79.5, 17.7)),
    ("Con centros, gap uniforme de 1.15 eV", cell(1.15), (None, None, None, 16.8)),
    ("Con centros, gap uniforme de 1.04 eV", cell(1.04), (0.53, 38.0, 75.0, 15.1)),
    ("Con centros, gap uniforme de 1.35 eV", cell(1.35), (None, None, None, 18.3)),
    ("Hacia atrás: 0.4 eV desde 0.25 um", cell(1.04, 0.0, 0.4, 0.25), (0.54, 39.0, 75.4, None)),
    ("Hacia atrás: 0.4 eV desde 0.4 um", cell(1.04, 0.0, 0.4, 0.4), (None, 39.5, 75.4, None)),
    ("Hacia los dos lados: 0.3 y 0.6 eV desde 0.18 um", cell(1.04, 0.3, 0.6, 0.18), (None, None, 77.0, 17.0)),
]


if __name__ == "__main__":
    print(f"{'':49s}" + "".join(f"{n:>17s}" for n in ("Voc [V]", "Jsc [mA/cm2]", "FF [%]", "eficiencia [%]")))
    print(f"{'':49s}" + f"{'tesis':>10s}{'SIM1D':>7s}" * 4)
    for name, device, theirs in CASES:
        row = f"{name:49s}"
        for ours, ref, digits in zip(simulate(device), theirs, (3, 1, 1, 1)):
            row += f"{'' if ref is None else f'{ref:g}':>10s}{ours:7.{digits}f}"
        print(row)
