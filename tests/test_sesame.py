"""Comparación con Sesame (NIST), un simulador independiente, en dos heterouniones."""

from pathlib import Path

import numpy as np
import pytest

from sim1d import Device, Layer, _core


@pytest.mark.parametrize("chi, name", [(3.9, "cliff"), (4.3, "spike")])
def test_heterojunction_matches_sesame(chi, name):
    # Sesame no incluye emisión termoiónica en la interfaz. Con vth muy grande esa
    # barrera desaparece y los dos programas resuelven exactamente el mismo modelo.
    v = dict(vth_n=1e10, vth_p=1e10)
    d = Device("h", [
        Layer("ventana", 0.05, Eg=2.4, chi=4.2, eps=10, Nc=2.2e18, Nv=1.8e19, mu_n=100, mu_p=25, Nd=1e17,
              tau_n=1e-9, tau_p=1e-9, **v),
        Layer("absorbedor", 2.0, Eg=1.5, chi=chi, eps=9.4, Nc=8e17, Nv=1.8e19, mu_n=320, mu_p=40, Na=1e15,
              tau_n=1e-8, tau_p=1e-8, **v)])
    V, dark, light = np.loadtxt(Path(__file__).parent / "data" / f"sesame_{name}.csv", delimiter=",", encoding="utf-8").T

    s = _core.Solver(d.to_core(300.0))
    s.solve_equilibrium()
    ours = []
    for v_ in V:
        s.solve(v_)
        ours.append(1e3 * s.current())
    use = V >= 0.45  # por debajo, la corriente de Sesame está limitada por redondeo
    assert np.array(ours)[use] == pytest.approx(dark[use], rel=3e-3)

    beam = _core.Illumination()
    beam.flux, beam.alpha = [1e17], [[0.0], [3e4]]
    s.solve_equilibrium()
    s.set_illumination(beam)
    ours = []
    for v_ in V:
        s.solve(v_)
        ours.append(1e3 * s.current())
    # Cerca de Voc la corriente pasa por cero: ahí manda la tolerancia absoluta, 0.3 % de Jsc.
    assert np.array(ours) == pytest.approx(light, rel=3e-3, abs=3e-3 * abs(light[0]))
    assert np.interp(0, ours, V) == pytest.approx(np.interp(0, light, V), abs=1e-3)
