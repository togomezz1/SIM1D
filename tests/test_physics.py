"""Verificación del núcleo contra soluciones analíticas y leyes de conservación."""

import copy

import numpy as np
import pytest

from sim1d import Conditions, Contact, Defect, Device, Layer, _core, optics, run
from sim1d.model import Interface

Q = 1.602176634e-19
VT = 8.617333262e-5 * 300.0
EPS_SI = 11.7 * 8.8541878128e-14
SI = dict(Eg=1.12, chi=4.05, eps=11.7, Nc=2.8e19, Nv=2.65e19, mu_n=1000.0, mu_p=400.0)
NI2 = 2.8e19 * 2.65e19 * np.exp(-1.12 / VT)


def solver_for(device, T=300.0, **mesh):
    core = device.to_core(T)
    opts = _core.MeshOptions()
    for k, v in mesh.items():
        setattr(opts, k, v)
    core.mesh = opts
    s = _core.Solver(core)
    s.solve_equilibrium()
    return s


def pn(Na=1e17, Nd=1e16, wp=2.0, wn=2.0, **kw):
    return Device("pn", [Layer("p", wp, Na=Na, **SI, **kw), Layer("n", wn, Nd=Nd, **SI, **kw)])


def depletion_widths(Na, Nd, V):
    """Aproximación de agotamiento con la corrección 2kT/q por las colas de mayoritarios."""
    vbi = VT * np.log(Na * Nd / NI2)
    W = np.sqrt(2 * EPS_SI / Q * (vbi - V - 2 * VT) * (1 / Na + 1 / Nd))
    return W * Nd / (Na + Nd), W * Na / (Na + Nd)  # lado p, lado n [cm]


def test_built_in_voltage_and_peak_field():
    s = solver_for(pn())
    vbi = VT * np.log(1e17 * 1e16 / NI2)
    assert s.built_in_voltage == pytest.approx(vbi, rel=1e-6)
    xp, _ = depletion_widths(1e17, 1e16, 0.0)
    assert np.abs(s.profile()["field"]).max() == pytest.approx(Q * 1e17 * xp / EPS_SI, rel=0.01)


def test_law_of_mass_action_in_equilibrium():
    p = solver_for(pn()).profile()
    assert p["n"] * p["p"] == pytest.approx(NI2, rel=1e-6)


def test_short_diode_matches_shockley():
    """Sin recombinación interna, toda la corriente es difusión hacia los contactos."""
    s = solver_for(pn())
    for V in (0.1, 0.3, 0.5):
        s.solve(V)
        xp, xn = depletion_widths(1e17, 1e16, V)
        j0 = Q * NI2 * (1000 * VT / (1e17 * (2e-4 - xp)) + 400 * VT / (1e16 * (2e-4 - xn)))
        assert s.current() == pytest.approx(j0 * np.expm1(V / VT), rel=0.02)


def test_long_diode_matches_shockley_with_bulk_recombination():
    B = 1e-9  # tiempo de vida de minoritarios 1/(B N): 10 ns en p, 100 ns en n
    s = solver_for(pn(wp=60.0, wn=60.0, B_rad=B))
    V = 0.4
    s.solve(V)
    Ln = np.sqrt(1000 * VT / (B * 1e17))
    Lp = np.sqrt(400 * VT / (B * 1e16))
    j0 = Q * NI2 * (1000 * VT / (Ln * 1e17) + 400 * VT / (Lp * 1e16))
    xp, xn = depletion_widths(1e17, 1e16, V)
    j = (j0 + Q * B * NI2 * (xp + xn)) * np.expm1(V / VT)  # suma la recombinación en la zona de carga
    assert s.current() == pytest.approx(j, rel=0.02)


def test_depletion_recombination_has_ideality_two():
    s = solver_for(pn(wp=5.0, wn=5.0, tau_n=1e-9, tau_p=1e-9))
    s.solve(0.20)
    j1 = s.current()
    s.solve(0.30)
    ideality = 0.10 / (VT * np.log(s.current() / j1))
    assert 1.7 < ideality < 2.05


def test_perfect_collection_gives_eqe_equal_to_absorption():
    """Sin recombinación y con contactos selectivos, cada fotón absorbido es un electrón."""
    d = pn(absorption={"model": "silicon"})
    d.left.Sn = d.right.Sp = 0.0
    r = run(d, Conditions(v_stop=0.1, wl_start=300, wl_stop=1100, wl_step=50))
    assert r.eqe == pytest.approx(r.absorbed, rel=1e-6)
    assert -r.J_light[0] == pytest.approx(r.J_generated, rel=1e-6)


def test_radiative_limit_voc():
    """Con solo recombinación radiativa y contactos ideales, Voc tiene forma cerrada."""
    B, um = 1e-12, 1.0
    d = Device("rad", [Layer("p", um / 2, Na=1e16, absorption={"model": "silicon"}, **{**SI, "mu_n": 1e5, "mu_p": 1e5}, B_rad=B),
                       Layer("n", um / 2, Nd=1e16, absorption={"model": "silicon"}, **{**SI, "mu_n": 1e5, "mu_p": 1e5}, B_rad=B)])
    d.left.Sn = d.right.Sp = 0.0
    r = run(d, Conditions(v_stop=0.9, v_step=0.005, compute_qe=False, compute_dark=False))
    j0 = 1e3 * Q * B * NI2 * um * 1e-4
    assert r.metrics.Voc == pytest.approx(VT * np.log(r.J_generated / j0 + 1), abs=2e-4)


def test_eqe_integrates_to_jsc():
    d = pn(Na=1e18, wp=0.3, wn=50.0, tau_n=1e-6, tau_p=1e-6, absorption={"model": "silicon"})
    r = run(d, Conditions(v_stop=0.8, wl_start=280, wl_stop=1300, wl_step=2))
    jsc = 1e3 * Q * np.sum(r.eqe / 100 * optics.photon_flux(r.wavelength))
    assert jsc == pytest.approx(r.metrics.Jsc, rel=5e-3)


def test_metrics_do_not_depend_on_voltage_step():
    d = pn(Na=1e18, wp=0.3, wn=50.0, tau_n=1e-6, tau_p=1e-6, absorption={"model": "silicon"})
    fine, coarse = (run(d, Conditions(v_stop=0.8, v_step=h, compute_qe=False, compute_dark=False)).metrics for h in (0.005, 0.4))
    for key in ("Voc", "Jsc", "FF", "eta"):
        assert getattr(coarse, key) == pytest.approx(getattr(fine, key), rel=1e-5)


def heterojunction():
    window = Layer("ventana", 0.05, Eg=2.4, chi=4.2, eps=10, Nc=2.2e18, Nv=1.8e19, mu_n=100, mu_p=25, Nd=1e17,
                   tau_n=1e-9, tau_p=1e-9)
    absorber = Layer("absorbedor", 2.0, Eg=1.5, chi=3.9, eps=9.4, Nc=8e17, Nv=1.8e19, mu_n=320, mu_p=40, Na=2e14,
                     defects=[Defect("donor", 1e14, 0.75, 1e-12, 1e-14)])
    iface = [Defect("acceptor", 1e10, 0.7, 1e-14, 1e-14)]
    return Device("hetero", [window, absorber], [iface], Contact(), Contact(Sn=1e5))


def test_no_dark_current_in_equilibrium():
    s = solver_for(heterojunction())
    s.solve(0.0)
    assert abs(s.current()) < 1e-18
    p = s.profile()
    assert np.abs(p["EFn"]).max() < 1e-9 and np.abs(p["EFp"]).max() < 1e-9


def test_total_current_is_uniform():
    s = solver_for(heterojunction())
    wl = np.arange(300.0, 900.0, 5.0)
    s.set_generation(optics.photon_flux(wl) @ optics.absorbed_fraction(heterojunction(), Conditions(), s, wl))
    for V in (0.0, 0.5, 0.9):
        s.solve(V)
        assert s.current_nonuniformity() < 1e-6 * max(abs(s.current()), 1e-2)


def test_profile_current_is_the_same_everywhere():
    """También en las caras de una interfaz con muchos defectos, donde la corriente cambia de banda."""
    d = heterojunction()
    d.interfaces[0].defects[0].Nt = 1e13
    s = solver_for(d)
    wl = np.arange(300.0, 900.0, 5.0)
    s.set_generation(optics.photon_flux(wl) @ optics.absorbed_fraction(d, Conditions(), s, wl))
    for V in (0.0, 0.5):
        s.solve(V)
        p = s.profile()
        assert np.abs(p["Jn"] + p["Jp"]) == pytest.approx(abs(s.current()), rel=1e-6)


def test_mirrored_device_gives_same_results():
    d = heterojunction()
    m = copy.deepcopy(d)
    m.layers.reverse()
    m.left, m.right = m.right, m.left
    a = run(d, Conditions(v_stop=1.2, v_step=0.05))
    b = run(m, Conditions(v_stop=1.2, v_step=0.05, light_side="right"))
    assert b.J_light == pytest.approx(a.J_light, rel=1e-6, abs=1e-9)
    assert b.eqe == pytest.approx(a.eqe, rel=1e-6, abs=1e-9)


def test_thermionic_interface_is_transparent_in_a_homojunction():
    """Un defecto de interfaz insignificante obliga a usar el nodo doble; nada debe cambiar.

    Se prueba hasta ~1 A/cm^2. Muy por encima, la velocidad de emisión finita (vth) sí
    añade una resistencia real y las dos curvas se separan.
    """
    d = pn(tau_n=1e-7, tau_p=1e-7)
    plain, split = solver_for(d), copy.deepcopy(d)
    split.interfaces = [Interface([Defect("neutral", 1.0, 0.56)])]
    split = solver_for(split)
    assert split.num_nodes == plain.num_nodes + 1
    for V in (0.2, 0.4, 0.55):
        plain.solve(V)
        split.solve(V)
        assert split.current() == pytest.approx(plain.current(), rel=2e-3)


def test_interface_defects_lower_voc():
    vocs = []
    for Nt in (1e8, 1e11, 1e13):
        d = heterojunction()
        d.interfaces[0].defects[0].Nt = Nt
        d.interfaces[0].defects[0].type = "neutral"
        vocs.append(run(d, Conditions(v_stop=1.4, compute_qe=False, compute_dark=False)).metrics.Voc)
    assert vocs[0] > vocs[1] > vocs[2]


@pytest.mark.parametrize("build", [pn, heterojunction])
def test_mesh_convergence(build):
    coarse = solver_for(build())
    fine = solver_for(build(), h_min=2e-10, growth=1.04, h_max=1 / 200, max_drop=0.1)
    assert fine.num_nodes > 4 * coarse.num_nodes
    for V in (0.3, 0.6):
        coarse.solve(V)
        fine.solve(V)
        assert coarse.current() == pytest.approx(fine.current(), rel=2e-3)
