"""Dos dimensiones: lo mismo que en 1D si nada cambia a lo ancho, casos exactos, uno publicado y el uso desde Python."""

import json
from dataclasses import replace

import numpy as np
import pytest
import two_dimensions as two

from sim1d import (Conditions, Contact, Defect, Device, Grading, Grain, Interface, Lateral, Layer, Level, Span, Surface, _core, load, load_example, optics,
                   run, save)
from sim1d.simulation import make_solver, measure


@pytest.mark.parametrize("light", [False, True], ids=["oscuro", "luz"])
@pytest.mark.parametrize("name", two.UNIFORM)
def test_a_device_uniform_across_matches_1d(name, light):
    assert max(two.against_1d(*two.uniform_case(name), light)) < 1e-9


@pytest.mark.parametrize("light", [False, True], ids=["oscuro", "luz"])
def test_every_material_option_matches_1d(light):
    traps = [Defect("double_donor", 1e15, 0.6, more=[Level(0.9)]), Defect("acceptor", 1e15, 0.0, distribution="vb_tail", width=0.04),
             Defect("donor", 1e15, 0.8, distribution="gauss", width=0.1)]
    life = dict(tau_n=1e-8, tau_p=1e-8, varshni_a=5e-4, varshni_b=300.0, bgn_energy=0.009)
    d = Device("opciones", [Layer("n", 0.1, Eg=2.4, chi=4.0, eps=9, Nd=1e18, **life),
                            Layer("i", 1.0, Eg=1.5, chi=4.1, eps=10, Na=1e15, B_rad=1e-11, Cn_auger=1e-30, Cp_auger=1e-30, defects=traps,
                                  grading=Grading([[0.0, 0.0], [0.6, 0.2], [1.0, 1.0]], {"Eg": 1.7, "chi": 3.9}), **life),
                            Layer("p", 0.1, Eg=2.0, chi=3.6, eps=5, Na=1e18, **life)],
               [Interface([Defect("acceptor", 1e11, 0.7, distribution="uniform", width=0.2)]), Interface([Defect("neutral", 1e11, 0.7)])])
    assert max(two.against_1d(d, Conditions(T=330.0, fermi_dirac=True), light)) < 1e-9


@pytest.mark.parametrize("name, run, tol", two.CASES, ids=[c[0] for c in two.CASES])
def test_exact_law(name, run, tol):
    theory, ours = run()
    assert ours == pytest.approx(theory, rel=tol)


@pytest.mark.parametrize("same_face", [False, True])
def test_refining_the_mesh_converges(same_face):
    error = [abs(v / t - 1) for t, v in (two.slab(same_face, k) for k in (1.0, 2.0, 4.0))]
    assert error[1] < 0.6 * error[0] and error[2] < 0.6 * error[1]


def test_published_grain_boundary():
    J, _ = two.published_grain()
    assert J == pytest.approx(two.COMSOL_J, rel=0.01)  # lo que Sesame se exige a sí mismo


# Un dispositivo pequeño con todo lo que admite el 2D.
TRAP = Defect("acceptor", 1e15, 0.7)
CELL = Device("todo", [Layer("n", 0.1, Eg=2.4, chi=4.0, eps=9, Nd=1e17, tau_n=1e-9, tau_p=1e-9, mu_n=50, mu_p=10),
                       Layer("i", 0.5, Eg=1.5, chi=4.1, eps=10, Na=1e14, tau_n=1e-8, tau_p=1e-8, mu_n=20, mu_p=20, B_rad=1e-11, Cn_auger=1e-30, Cp_auger=1e-30, defects=[TRAP]),
                       Layer("p", 0.1, Eg=2.5, chi=3.0, eps=5, Na=1e17, tau_n=1e-9, tau_p=1e-9, mu_n=1, mu_p=5)],
              [Interface([replace(TRAP, Nt=1e10)]), Interface([replace(TRAP, Nt=1e10)])], Contact(), Contact(False, 5.3),
              lateral=Lateral(2.0, [Span(0.0, 0.3), Span(1.5, 1.6, transparent=True)], [Span(0.2, 2.0)], Surface(1e4, 1e3), Surface(1e2, 1e5),
                              [Grain(0.8, 0.15, 0.65, [Defect("donor", 1e12, 0.7)]), Grain(2.0, 0.0, 0.7, [Defect("neutral", 1e12, 0.7)])]))


def currents(device, light_side="left", method=0):
    s = two.solver_2d(device, fermi_dirac=True, light_side=light_side, finer=(0.4, 0.4), edge=(5e-8, 5e-7))
    s.set_linear_method(method)
    s.set_external(2.0, 1e-4)
    J = []
    for light in (False, True):
        if light:
            s.set_generation(optics.solar_generation(device, Conditions(light_side=light_side), s))
        for V in (0.05, 0.4):
            s.solve(V)
            assert s.current_nonuniformity() < 1e-6 * abs(s.current())
            J.append(s.current())
    return J


@pytest.fixture(scope="module")
def reference():
    return currents(CELL)


@pytest.mark.parametrize("method", [1, 2])
def test_every_linear_method_gives_the_same_current(reference, method):
    assert currents(CELL, method=method) == pytest.approx(reference, rel=1e-9)


def test_a_mirrored_device_gives_the_same_current(reference):
    lat, W, depth = CELL.lateral, CELL.lateral.width_um, sum(L.thickness_um for L in CELL.layers)
    across = replace(lat, left=[replace(s, from_um=W - s.to_um, to_um=W - s.from_um) for s in lat.left],
                     right=[replace(s, from_um=W - s.to_um, to_um=W - s.from_um) for s in lat.right], grains=[replace(g, at_um=W - g.at_um) for g in lat.grains])
    assert currents(replace(CELL, lateral=across)) == pytest.approx(reference, rel=1e-9)
    # De arriba abajo, cada contacto queda en la otra cara. La malla en la profundidad no es simétrica: por eso no da idéntico.
    down = replace(lat, left=[replace(s, face="right") for s in lat.left], right=[replace(s, face="left") for s in lat.right],
                   left_surface=lat.right_surface, right_surface=lat.left_surface, grains=[replace(g, from_um=depth - g.to_um, to_um=depth - g.from_um) for g in lat.grains])
    other = replace(CELL, layers=CELL.layers[::-1], interfaces=CELL.interfaces[::-1], lateral=down)
    assert currents(other, light_side="right") == pytest.approx(reference, rel=2e-3)


def test_half_a_period_gives_the_same_current():
    # Un borde de grano que cae en un lado de simetría se reparte con el vecino.
    half = replace(CELL.lateral, left=[Span(0.0, 0.3)], right=[], grains=[Grain(2.0, 0.0, 0.7, [Defect("donor", 1e12, 0.7)])])
    full = replace(half, width_um=4.0, left=[Span(0.0, 0.3), Span(3.7, 4.0)])
    J = []
    for lateral in (half, full):
        core = lateral.to_core(CELL, 300.0)
        for name, h_max in (("depth", 0.125), ("across", 0.25 / lateral.width_um)):  # los mismos pasos en los dos
            mesh = getattr(core, name)
            mesh.h_min, mesh.growth, mesh.h_max, mesh.max_drop = 5e-7, 2.5, h_max, 4.0
            setattr(core, name, mesh)
        s = _core.Solver2D(CELL.to_core(300.0), core)
        s.solve_equilibrium()
        s.solve(0.3)
        J.append(s.current())
    assert J[1] == pytest.approx(J[0], rel=1e-9)


def test_current_lines():
    # Entre el lado de abajo y cada nodo pasa una parte de la corriente, y hasta el otro lado, toda. Por la cara sin metal no sale nada.
    s = two.solver_2d(CELL, finer=(0.4, 0.4), edge=(5e-8, 5e-7))
    s.set_generation(optics.solar_generation(CELL, Conditions(), s))
    s.solve(0.4)
    p, total = s.profile(), (1 if s.forward_on_left else -1) * s.current() * CELL.lateral.width_um * 1e-4
    assert np.all(p["flow"][:, 0] == 0) and p["flow"][:, -1] == pytest.approx(total, rel=1e-9)
    bare = (p["y"] > 0.31e-4) & (p["y"] < 1.49e-4)
    assert np.ptp(p["flow"][0, bare]) < 1e-9 * abs(total)
    # Lo que aumenta de un nodo al siguiente es la corriente que pasa por ahí.
    i = len(p["x"]) // 2
    Jx = (p["Jn"] + p["Jp"])[i]
    assert np.diff(p["flow"][i]) == pytest.approx(0.5 * (Jx[1:] + Jx[:-1]) * np.diff(p["y"]), abs=0.01 * abs(total))


@pytest.mark.parametrize("name", ["silicio_homounion", "cds_cdte", "perovskita_nip"])
def test_a_shorter_search_finds_the_same_cell(name):
    device, cond = load_example(name)
    s = make_solver(device, cond)
    s.set_external(2.0, 1e-4)
    s.solve_equilibrium()
    s.set_generation(optics.solar_generation(device, cond, s))
    V, J = np.arange(0.0, cond.v_stop, 0.05), []
    for v in V:
        s.solve(float(v))
        J.append(1e3 * s.current())
    tries = []
    long = measure(s, V, np.array(J), 1.0)
    short = measure(s, V, np.array(J), 1.0, lambda: tries.append(1), few=True)
    assert len(tries) <= 15
    assert short.Voc == pytest.approx(long.Voc, abs=2e-6) and short.Jsc == pytest.approx(long.Jsc, rel=1e-9)
    assert short.eta == pytest.approx(long.eta, rel=1e-6)


def test_tiny_currents_through_an_isolated_layer():
    # El pozo del medio solo se comunica con los contactos por fugas ínfimas: ninguna factorización las ve.
    wide = dict(Eg=4.0, chi=2.6, eps=5.0, tau_n=1e-9, tau_p=1e-9)
    d = Device("pozo", [Layer("n", 0.1, Nd=1e17, **wide), Layer("pozo", 0.05, Eg=1.0, chi=4.1, tau_n=1e-9, tau_p=1e-9), Layer("p", 0.1, Na=1e17, **wide)])
    core = d.to_core(300.0)
    core.mesh = _core.Lateral().depth
    one = _core.Solver(core)
    one.solve_equilibrium()
    s = two.solver_2d(replace(d, lateral=Lateral(1.0, grains=[Grain(0.3, 0.0, 0.25)])), finer=(1.0, 0.5), edge=(1e-8, 5e-6))
    for V in (0.001, 0.1):
        one.solve(V)
        s.solve(V)
        assert 0 < one.current() < 1e-19
        assert s.current() == pytest.approx(one.current(), rel=1e-9)
    assert s.factorizations[1] > 0


# ------------------------------------------------------------------ archivo y uso desde Python

def test_file_round_trip(tmp_path):
    path = tmp_path / "d.json"
    save(path, CELL, Conditions())
    assert load(path) == (CELL, Conditions())
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["sim1d"] == 3 and data["device"]["lateral"]["left"][0]["to_um"] == 0.3


def test_a_1d_file_does_not_change(tmp_path):
    path = tmp_path / "d.json"
    save(path, replace(CELL, lateral=None), Conditions())
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["sim1d"] == 2 and "lateral" not in data["device"]


def test_run():
    device, cond = load_example("cds_cdte")
    cond = replace(cond, v_step=0.1, compute_dark=False)
    full = run(device, cond)
    device.lateral = Lateral(2.0, [Span(0.0, 0.2)])
    r = run(device, cond)
    assert not r.warnings
    assert r.metrics.Jsc == pytest.approx(0.9 * full.metrics.Jsc, rel=0.01)  # el dedo tapa una décima parte
    p = next(iter(r.profiles.values()))
    assert p["n"].shape == (len(p["x"]), len(p["y"]))
    assert np.all(p["G"][1:-1, 0] == 0) and np.any(p["G"][:, -1] > 0)
    # La luz se reparte por completo, y la que cae en el metal se pierde. La eficiencia cuántica, sumada sobre el espectro, es Jsc.
    assert np.sum(list(r.light_budget.values()), axis=0) == pytest.approx(100.0)
    assert r.light_budget["Sombra del metal"] == pytest.approx(10.0) and "Sombra del metal" not in full.light_budget
    assert np.all(r.eqe < r.absorbed + 1e-9) and r.absorbed == pytest.approx(0.9 * full.absorbed)
    assert 1e3 * two.Q * optics.photon_flux(r.wavelength) @ r.eqe / 100 == pytest.approx(r.metrics.Jsc, rel=0.01)


@pytest.mark.parametrize("message, device, cond", [
    ("curva C-V", {}, dict(compute_cv=True)),
    ("curva C-f", {}, dict(compute_cf=True)),
    ("barrido en el tiempo", {}, dict(compute_scan=True)),
    ("decaimiento", {}, dict(compute_decay=True)),
    ("no hay túnel", dict(left=Contact(tunnel=True)), {}),
    ("no hay túnel", dict(interfaces=[Interface(tunnel=True), Interface()]), {}),
    ("no hay iones", dict(layers=[replace(L, ions=1e17) for L in CELL.layers]), {}),
    ("tapa toda la cara", dict(lateral=Lateral(1.0, [Span(0.0, 1.0)])), {}),
    ("se tocan", dict(lateral=Lateral(1.0, [Span(0.0, 0.5)], [Span(0.5, 1.0, "left")])), {}),
    ("se montan", dict(lateral=Lateral(1.0, [Span(0.0, 0.5), Span(0.4, 0.6)])), {}),
    ("no cabe en el ancho", dict(lateral=Lateral(1.0, [Span(0.0, 1.5)])), {}),
    ("de una profundidad a otra mayor", dict(lateral=Lateral(1.0, grains=[Grain(0.5, 0.0, 9.0)])), {}),
    ("fuera del gap", dict(lateral=Lateral(1.0, grains=[Grain(0.5, 0.0, 0.7, [Defect(Et=2.0)])])), {}),
    ("con varias cargas", dict(lateral=Lateral(1.0, grains=[Grain(0.5, 0.0, 0.7, [Defect(more=[Level()])])])), {}),
    ("ancho debe ser mayor que cero", dict(lateral=Lateral(0.0)), {}),
])
def test_what_cannot_be_simulated_is_explained(message, device, cond):
    with pytest.raises(ValueError, match=message):
        run(replace(CELL, **device), Conditions(**cond))
