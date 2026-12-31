"""Opciones de run(): resistencias, reparto de la luz, capacitancia, medidas en el tiempo y formato de los archivos."""

import numpy as np
import pytest

from sim1d import Conditions, Contact, Defect, Device, Layer, Level, _core, load, load_example, optics, run, save
from sim1d.model import Grading, Interface, OpticalLayer, from_dict

SI = dict(Eg=1.12, chi=4.05, eps=11.7, Nc=2.8e19, Nv=2.65e19, mu_n=1000.0, mu_p=400.0)
ONLY_LIGHT = dict(compute_dark=False, compute_qe=False)


def test_series_and_shunt_resistance():
    device, cond = load_example("perovskita_nip")
    cond.compute_dark = cond.compute_qe = False
    ideal = run(device, cond)
    cond.Rs, cond.Rsh = 4.0, 500.0
    real = run(device, cond)
    # La corriente que se mide, J, pasa por Rs; adentro queda V - J Rs, y Rsh toma su parte.
    inside = real.V[: len(real.J_light)] - 1e-3 * real.J_light * cond.Rs
    cell = np.interp(inside, ideal.V[: len(ideal.J_light)], ideal.J_light)
    shunt = 1e3 * inside / cond.Rsh
    use = inside < 0.8  # más allá la curva es muy empinada para interpolarla
    assert (cell + shunt)[use] == pytest.approx(real.J_light[use], abs=2e-3)
    assert real.metrics.FF < ideal.metrics.FF - 5
    assert real.metrics.Voc == pytest.approx(ideal.metrics.Voc, abs=5e-3)


@pytest.mark.parametrize("interference", [False, True])
def test_every_photon_is_accounted_for(interference):
    device, cond = load_example("perovskita_nip")
    device.left_optics = [OpticalLayer("Vidrio", 1000.0, "Vidrio"), OpticalLayer("ITO", 0.1, "ITO")]
    device.right_optics = [OpticalLayer("Ag", 0.1, "Ag")]
    cond.interference, cond.reflectance, cond.compute_dark = interference, 0.07, False
    r = run(device, cond)
    names = [L.name for L in device.layers]
    assert sum(r.light_budget.values()) == pytest.approx(np.full(len(r.wavelength), 100.0))
    assert sum(r.light_budget[n] for n in names) == pytest.approx(r.absorbed)
    assert (r.eqe <= r.absorbed + 1e-9).all()
    if interference:
        assert list(r.light_budget) == ["Vidrio", "ITO", *names, "Ag", "Transmitida", "Reflejada"]
        assert np.ptp(r.reflected) > 5  # la reflectancia sale del cálculo, no de las condiciones
    else:
        assert list(r.light_budget) == [*names, "Transmitida", "Reflejada"]
        assert r.reflected == pytest.approx(7.0)


def test_the_library_of_materials():
    assert len(optics.materials()) == 18
    for name, source in optics.materials().items():
        wl, n, k = optics.material_table(name).T
        assert source and (np.diff(wl) > 0).all() and (n > 0).all() and (k >= 0).all(), name
        assert wl[0] <= 400 and wl[-1] >= 800, name


def test_capacitance_of_a_diode():
    diode = Device("Schottky", [Layer("n", 3.0, Nd=1e16, **SI)], [], Contact(False, 4.85), Contact())
    r = run(diode, Conditions(illuminated=False, compute_qe=False, compute_cv=True, compute_cf=True, cv_start=-2.0, cv_stop=0.2, cv_step=0.1))
    assert not r.warnings
    line = r.cv.junction(SI["eps"], 300.0)
    assert line.doping == pytest.approx(1e16, rel=5e-3)
    assert line.built_in == pytest.approx(0.8 - 0.025852 * np.log(2.8e19 / 1e16), abs=5e-3)
    # Sin defectos, la capacitancia no depende de la frecuencia y coincide con la de la curva C-V.
    assert r.cf.C == pytest.approx(np.interp(0.0, r.cv.x, r.cv.C), rel=2e-3)
    inverse, width, doping = r.cv.mott_schottky(SI["eps"])
    assert width == pytest.approx(1e4 * SI["eps"] * 8.8541878128e-14 / (1e-9 * r.cv.C))
    assert doping[2:-4] == pytest.approx(1e16, rel=0.02)


def test_slow_scan_of_a_cell_without_ions_is_the_steady_curve():
    device, cond = load_example("perovskita_nip")
    cond = Conditions(v_stop=1.2, v_step=0.05, compute_scan=True, scan_from=1.2, scan_rate=0.1, **ONLY_LIGHT)
    r = run(device, cond)
    assert r.scan.J_down == pytest.approx(r.scan.J_up, abs=1e-3)
    steady = r.J_light
    assert r.scan.J_up[: len(steady)] == pytest.approx(steady, abs=1e-3)
    assert r.scan.up.Voc == pytest.approx(r.metrics.Voc, abs=2e-3)


def tunnel_diode():
    side = dict(SI, tau_n=1e-7, tau_p=1e-7)
    return Device("diodo túnel", [Layer("p", 0.05, Na=8e19, **side), Layer("n", 0.05, Nd=8e19, **side)],
                  [Interface(band_to_band=True, mass_n=0.2, mass_p=0.2)])


def test_tunnel_current_has_no_steps():
    """La corriente de túnel cambia poco a poco con el voltaje, sin importar dónde caen los nodos de la malla."""
    s = _core.Solver(tunnel_diode().to_core(300.0, True))
    s.solve_equilibrium()
    J = []
    for v in np.arange(0.02, 0.09, 1e-4):
        s.solve(float(v))
        J.append(s.current())
    assert np.abs(np.diff(J, 2)).max() < 0.01 * max(J)


@pytest.mark.parametrize("doping", [3.5e19, 5e19])
def test_a_tandem_stays_on_its_branch(doping):
    """Con esta unión túnel el tándem tiene dos soluciones estables y una inestable. Se sigue la que conduce, que
    es a la que llega el dispositivo al encender la luz."""
    device, cond = load_example("tandem_perovskita_silicio")
    device.layers[3].Na = device.layers[4].Nd = doping
    cond.compute_dark = cond.compute_qe = False
    r = run(device, cond)
    P = -r.V[: len(r.J_light)] * r.J_light
    assert not r.warnings
    assert P.max() <= r.metrics.eta < 1.01 * P.max()
    assert r.metrics.Jsc == pytest.approx(-r.J_light[0], abs=1e-3)


@pytest.mark.parametrize("open_circuit", [True, False])
def test_decay_starts_at_the_working_point(open_circuit):
    device, _ = load_example("perovskita_nip")
    r = run(device, Conditions(v_stop=1.3, compute_decay=True, decay_open=open_circuit, decay_time=1e-6, **ONLY_LIGHT))
    start = r.metrics.Voc if open_circuit else -r.metrics.Jsc
    assert r.decay.open is open_circuit
    assert r.decay.y[0] == pytest.approx(start, rel=0.01)  # al cabo de 1 ps
    assert (np.diff(np.abs(r.decay.y)) < 1e-9 * abs(start)).all()
    assert abs(r.decay.y[-1]) < (0.95 if open_circuit else 0.01) * abs(start)


def test_a_stricter_time_tolerance_gives_a_smaller_error():
    device, cond = load_example("union_pn_didactica")
    core = _core.Solver(device.to_core(cond.T))
    core.solve_equilibrium()
    light = optics.solar_generation(device, cond, core)
    voltages = []
    for tol in (0.1, 0.01, 0.0015):  # con la última, el redondeo no debe tomarse por un cambio de la solución
        core.set_generation(light)
        core.solve(0.0)
        core.set_time_tolerance(0.05)
        core.evolve_open_circuit(1.0)
        core.set_dark()
        core.set_time_tolerance(tol)
        core.evolve_open_circuit(1e-6)
        voltages.append(core.voltage())
    assert abs(voltages[1] - voltages[2]) < 2e-6
    assert abs(voltages[0] - voltages[2]) > 30 * abs(voltages[1] - voltages[2])


BLAND = dict(Nc=1e18, Nv=1e18, mu_n=100, mu_p=10, tau_n=1e-7, tau_p=1e-7)
# Voltaje al que se apaga la luz, y la celda. En la primera, la ocupación del defecto cae más rápido de lo que sigue la
# fórmula de segundo orden; en la segunda, los electrones bajan 13 órdenes de magnitud junto a un defecto con varias
# cargas; en la tercera, caen de golpe los huecos de la capa delgada.
EMPTYING = [
    (0.6, [Layer("n", 0.09, Eg=1.2, chi=4.6, eps=9, Nd=2e18, trap_tunnel=True, mass_n=0.2, mass_p=0.05, defects=[Defect("acceptor", 4e15, 0.28, 3e-17, 3e-16)], **BLAND),
           Layer("p", 0.04, Eg=2.5, chi=4.1, eps=15, Na=2e17, **BLAND)]),
    (0.6, [Layer("n", 0.02, Eg=2.3, chi=4.0, eps=10, Nd=3e15, defects=[Defect("amphoteric", 6e15, 1.0, 6e-14, 9e-16, more=[Level(1.3, 3e-15, 2e-17)])], **BLAND),
           Layer("p", 0.03, Eg=1.0, chi=4.3, eps=10, Na=9e16, **BLAND)]),
    (0.2, [Layer("p", 0.65, Eg=1.2, chi=3.6, eps=6, Na=3e15, defects=[Defect("donor", 1.4e16, 0.54, 1.4e-18, 5e-17)], **BLAND),
           Layer("tapa", 0.01, Eg=1.7, chi=4.3, eps=8, Na=2e15, trap_tunnel=True, mass_n=0.05, mass_p=0.04, **{**BLAND, "tau_p": 3e-8})]),
]


@pytest.mark.parametrize("V, layers", EMPTYING)
def test_a_cell_left_in_the_dark_ends_in_its_steady_state(V, layers):
    core = Device("", layers).to_core(300.0)

    def at_work(light):
        s = _core.Solver(core)
        s.solve_equilibrium()
        layer, left, right = map(np.asarray, s.half_boxes())
        s.set_generation(np.where(layer < 0, 0.0, light * (right - left)))
        for step in np.arange(0.0, V + 0.1, 0.2):
            s.solve(step)
        return s

    s, dark = at_work(1e21), at_work(0.0)
    s.set_dark()
    for t in (1e-9, 1e-7, 1e-5, 1e8):
        s.evolve(t, V)
    assert s.current() == pytest.approx(dark.current(), rel=1e-7, abs=0)


def everything():
    graded = Layer("gradual", 1.0, grading=Grading([[0, 0.2], [0.4, 0.0], [1, 1]], {"Eg": 1.5, "Nc": 1e18}, {"Eg": 0.1}, {"model": "material", "name": "GaAs"}),
                   defects=[Defect("donor", 1e15, 0.3, distribution="gauss", width=0.05, Nt_end=1e16)], varshni_a=4.73e-4, varshni_b=636, bgn_energy=6.92e-3)
    ionic = Layer("iones", 0.3, ions=1e18, D_ion=1e-11, trap_tunnel=True, mass_n=0.2, mass_p=0.4,
                  defects=[Defect("amphoteric", 1e14, 0.4, more=[Level(0.7, 1e-14, 1e-16)]),
                           Defect("custom", 1e13, 0.2, more=[Level(0.5), Level(0.8)], top_charge=2, degeneracy=False)])
    return Device("Todo ñ", [graded, ionic], [Interface([Defect("acceptor", 1e10, 0.4)], True, True, 0.1, 0.2, True)], Contact(False, 4.7, tunnel=True, mass_n=0.3), Contact(),
                  [OpticalLayer("Vidrio", 1000.0, "Vidrio"), OpticalLayer("propio", 0.1, "", 1.8, 0.01)], [OpticalLayer("Ag", 0.1, "Ag")])


def test_new_options_survive_a_file(tmp_path):
    cond = Conditions(Rs=1.0, Rsh=300.0, fermi_dirac=True, interference=True, compute_cv=True, compute_scan=True, decay_open=False)
    save(tmp_path / "d.json", everything(), cond)
    assert load(tmp_path / "d.json") == (everything(), cond)


def test_degeneracy_shifts_the_levels():
    """De las cuatro maneras de llenar dos niveles, dos tienen un solo electrón: es como subir kT ln 2 el primero y bajar
    lo mismo el segundo."""
    base = dict(Eg=1.5, chi=4.0, eps=10.0, Nc=2e18, Nv=1.8e19, tau_n=1e-8, tau_p=1e-8)
    shift = 0.025852 * np.log(2)

    def current(*defects):
        return run(Device("n", [Layer("n", 0.5, Nd=2e16, defects=list(defects), **base)], [], Contact(), Contact(False, 5.2)),
                   Conditions(v_stop=0.8, v_step=0.1, **ONLY_LIGHT)).J_light

    plain = current(Defect("double_acceptor", 1e15, 0.3, more=[Level(1.0)], degeneracy=False))
    counted = current(Defect("double_acceptor", 1e15, 0.3 + shift, more=[Level(1.0 - shift)]))
    ignored = current(Defect("double_acceptor", 1e15, 0.3, more=[Level(1.0)]))
    assert counted == pytest.approx(plain, rel=1e-6)
    assert abs(ignored[0] / plain[0] - 1) > 1e-4


@pytest.mark.parametrize("where", ["capa", "interfaz"])
def test_tunnelling_to_defects_vanishes_for_heavy_carriers(where):
    """Con masas enormes nadie cruza la barrera: queda la celda sin túnel. Con masas pequeñas se pierde voltaje."""
    device, cond = load_example("cds_cdte")
    device.interfaces = device.normalized_interfaces()
    device.interfaces[1].defects = [Defect("neutral", 1e12, 0.6)]
    cond.compute_dark = cond.compute_qe = False
    plain = run(device, cond).metrics
    for thing in device.layers if where == "capa" else device.interfaces:
        thing.trap_tunnel, thing.mass_n, thing.mass_p = True, 1e30, 1e30
    heavy = run(device, cond).metrics
    for thing in device.layers if where == "capa" else device.interfaces:
        thing.mass_n = thing.mass_p = 0.05
    light = run(device, cond).metrics
    assert (heavy.Voc, heavy.Jsc, heavy.FF) == pytest.approx((plain.Voc, plain.Jsc, plain.FF), rel=1e-9)
    assert light.eta < plain.eta - 0.01


def test_files_of_the_first_version_are_read():
    old = {"sim1d": 1, "device": {"name": "viejo", "layers": [{"name": "a"}, {"name": "b"}],
                                  "interfaces": [[{"type": "neutral", "Nt": 1e10, "Et": 0.5, "sigma_n": 1e-15, "sigma_p": 1e-15}]]}, "conditions": {"T": 310.0}}
    device, cond = from_dict(old)
    assert device.interfaces == [Interface([Defect("neutral", 1e10, 0.5, 1e-15, 1e-15)])]
    assert cond == Conditions(T=310.0)


@pytest.mark.parametrize("change, message", [
    (lambda d, c: d.layers[0].grading.profile.reverse(), "perfil de composición"),
    (lambda d, c: d.layers[0].grading.end.update(Eg=-1.0), "donde y ="),
    (lambda d, c: setattr(d.interfaces[0], "mass_n", 0.0), "Interfaz 1"),
    (lambda d, c: setattr(d.left, "mass_p", -1.0), "Contacto izquierdo"),
    (lambda d, c: setattr(d.layers[1], "ions", -1.0), "ions"),
    (lambda d, c: setattr(d.layers[1], "mass_n", 0.0), "masas de túnel"),
    (lambda d, c: setattr(d.layers[1].defects[0].more[0], "Et", 1.3), "1.3 eV, fuera del gap"),
    (lambda d, c: d.layers[1].defects[0].more.clear(), "'amphoteric' no puede tener 1 nivel"),
    (lambda d, c: setattr(d.layers[1].defects[1], "type", "donante"), "no existe el tipo de defecto 'donante'"),
    (lambda d, c: d.interfaces[0].defects[0].more.append(Level()), "solo pueden ir dentro de una capa"),
    (lambda d, c: setattr(c, "Rs", -1.0), "resistencias"),
    (lambda d, c: (setattr(c, "compute_cv", True), setattr(c, "cv_step", 0.0)), "C-V"),
    (lambda d, c: (setattr(c, "compute_cf", True), setattr(c, "cf_start", 0.0)), "C-f"),
    (lambda d, c: (setattr(c, "compute_scan", True), setattr(c, "scan_rate", 0.0)), "barrido en el tiempo"),
    (lambda d, c: (setattr(c, "compute_decay", True), setattr(c, "decay_time", 0.0)), "decaimiento"),
])
def test_wrong_options_are_explained(change, message):
    device, cond = everything(), Conditions()
    assert not device.validate() + cond.validate()
    change(device, cond)
    with pytest.raises(ValueError, match=message):
        run(device, cond)


def test_strong_tunnelling_does_not_drown_a_blocked_layer():
    """Los huecos de una capa n de gap ancho son del orden de 1e-26 por cm3 y el túnel los mueve muchísimo más rápido de lo
    que se recombinan. Si esa parte del sistema se resuelve con 16 cifras, queda ruido: Newton gastaba 46 iteraciones."""
    common = dict(eps=10.0, mu_n=100.0, mu_p=20.0, B_rad=1e-11, tau_n=1e-8, tau_p=1e-8)
    layers = [Layer("a", 0.014, Eg=2.9, chi=4.3, Nc=3e19, Nv=2e19, Nd=2e15, **common), Layer("b", 0.033, Eg=2.7, chi=4.4, Nc=5e17, Nv=2e19, Nd=1e18, **common),
              Layer("c", 1.9, Eg=2.3, chi=4.4, Nc=1.4e19, Nv=2.7e19, Na=1e14, **common), Layer("d", 0.1, Eg=1.9, chi=4.45, Nc=7e18, Nv=1.2e19, Na=1e16, **common)]
    faces = [Interface([], tunnel, False, 0.2, 0.2) for tunnel in (True, True, False)]
    s = _core.Solver(Device("gap ancho", layers, faces).to_core(300.0))
    s.solve_equilibrium()
    s.solve(0.05)
    assert s.newton_iterations <= 8
