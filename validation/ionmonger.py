"""Histéresis de una celda de perovskita, frente a la simulación de referencia de IonMonger 2.

    pip install scipy
    python validation/ionmonger.py simulation_2.0.mat

IonMonger (Courtier et al., 2019; Clarke et al., 2022) resuelve en MATLAB el movimiento conjunto de electrones,
huecos y vacantes de yodo, con elementos finitos y otra integración en el tiempo. El archivo con su resultado y todos
los parámetros está en su repositorio, https://github.com/PerovskiteSCModelling/IonMonger, en Code/Tests/Data. No se
incluye aquí porque su licencia es otra (AGPL-3.0).

La celda es TiO2 / CH3NH3PbI3 / Spiro-OMeTAD. Desde 1.2 V el voltaje baja a 0 y vuelve a subir, a 0.1 V/s. El archivo
trae la corriente en 301 instantes, y en cada uno la densidad de vacantes en toda la perovskita.
"""

from __future__ import annotations

import sys

import numpy as np
from scipy.io import loadmat

from light import Light
from sim1d import Contact, Defect, Device, Layer, _core
from sim1d.model import Interface

FAST = 1e9  # velocidad térmica [cm/s]: así no hay emisión termoiónica que frene, y los niveles de Fermi son continuos


def cell(q) -> Device:
    """La celda de IonMonger en las unidades de SIM1D. `q` son sus parámetros, en el sistema internacional."""
    cold = 300.0 / q.T  # Nc, Nv y las velocidades de SIM1D se dan a 300 K

    def layer(name, d, Ec, Eg, Nc, Nv, D, eps, **more):
        return Layer(name, d * 1e6, Eg=Eg, chi=-Ec, eps=eps / q.eps0, Nc=Nc * 1e-6 * cold**1.5, Nv=Nv * 1e-6 * cold**1.5,
                     mu_n=D * 1e4 / q.VT, mu_p=D * 1e4 / q.VT, vth_n=FAST * cold**0.5, vth_p=FAST * cold**0.5, **more)

    # En las capas de transporte IonMonger solo tiene un portador: un gap de 3 eV deja al otro en nada.
    etl = layer("TiO2", q.bE, q.EcE, 3.5, q.gcE, q.gcE, q.DE, q.epsE, Nd=q.dE * 1e-6)
    perovskite = layer("perovskita", q.b, q.Ec, q.Ec - q.Ev, q.gc, q.gv, q.Dn, q.epsp, tau_n=q.tn, tau_p=q.tp,
                       ions=q.N0 * 1e-6, D_ion=q.DI * 1e4)
    htl = layer("Spiro", q.bH, q.EvH + 3.0, 3.0, q.gvH, q.gvH, q.DH, q.epsH, Na=q.dH * 1e-6)

    def surface(vn, vp):  # las velocidades de recombinación, como un defecto: v = sigma N vth
        return Interface([Defect("neutral", 1e10, 1.0, vn * 100 / (1e10 * FAST), vp * 100 / (1e10 * FAST))])

    ideal = Contact(True, 0.0, 1e9, 1e9)
    return Device("IonMonger", [etl, perovskite, htl], [surface(q.vnE, q.vpE), surface(q.vnH, q.vpH)], ideal, ideal)


def scan(sol):
    """Corriente [mA/cm^2], positiva en cortocircuito, y densidad de vacantes [cm^-3] en todos los instantes del archivo."""
    q = sol.params
    s = _core.Solver(cell(q).to_core(float(q.T)))
    s.solve_equilibrium()
    Light([q.Fph * 1e-4], [[0.0], [q.alpha * 1e-2], [0.0]]).shine(s)
    s.set_ions_follow(True)
    s.solve(float(sol.V[0]))  # empieza en estado estacionario
    x = (sol.vectors.x * 1e-7 + q.bE * 1e2)[1:-1]
    J, ions = [], []
    for i, V in enumerate(sol.V):
        if i:
            s.evolve(float(sol.time[i] - sol.time[i - 1]), float(V))
        p = s.profile()
        J.append(-1e3 * s.current())
        ions.append(np.interp(x, p["x"], p["ions"]))
    return np.array(J), np.array(ions)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sol = loadmat(sys.argv[1], squeeze_me=True, struct_as_record=False)["sol"]
    J, ions = scan(sol)
    print(f"{'':10s} {'':9s} {'Voc [V]':>9s} {'Jsc':>9s} {'Pmáx [mW/cm2]':>14s}   mayor diferencia de corriente, con J > -5 mA/cm2")
    for name, part in (("bajando", slice(100, 201)), ("subiendo", slice(200, 301))):  # antes solo se estabiliza en 1.2 V
        V, ours, theirs = sol.V[part], J[part], sol.J.astype(float)[part]
        up = np.argsort(V)
        for who, j in (("SIM1D", ours), ("IonMonger", theirs)):
            print(f"{name:10s} {who:9s} {np.interp(0, -j[up], V[up]):9.5f} {np.interp(0, V[up], j[up]):9.4f} {(V * j).max():14.4f}", end="")
            print(f"   {np.abs(ours - theirs)[theirs > -5].max():.4f} mA/cm2" if who == "IonMonger" else "")
    theirs = sol.dstrbns.P[:, 1:-1] * 1e-6
    print(f"Densidad de vacantes en los {ions.size} puntos: mayor diferencia {100 * np.abs(ions / theirs - 1).max():.2f} %, "
          f"mediana {100 * np.median(np.abs(ions / theirs - 1)):.4f} %")
