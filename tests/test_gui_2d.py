"""La ventana con dispositivos en dos dimensiones: editar la dirección lateral, los mapas y los cortes."""

import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QCheckBox, QComboBox, QFileDialog, QPushButton

from sim1d import Conditions, Contact, Defect, Device, Grain, Lateral, Layer, Span, Surface, load, run
from sim1d.gui.app import EXAMPLES, stops
from sim1d.gui.plots import MapTab
from test_gui import edit, open_tab, spin, visible_tabs, wait, window  # noqa: F401

LIFE = dict(tau_n=1e-8, tau_p=1e-8, absorption={"model": "sqrt", "A": 1e5, "B": 0.0})
CELL = Device("celda", [Layer("n", 0.1, Eg=1.5, chi=4.1, Nd=1e17, **LIFE), Layer("p", 0.6, Eg=1.5, chi=4.1, Na=1e16, **LIFE)], [], Contact(), Contact(),
              lateral=Lateral(2.0, [Span(0.0, 0.3)], [], Surface(1e4, 1e4), grains=[Grain(1.2, 0.2, 0.7, [Defect("neutral", 1e11, 0.8)])]))
COND = Conditions(v_stop=1.0, v_step=0.2, wl_step=100.0, wl_stop=900.0)


@pytest.fixture(scope="module")
def result():
    return run(CELL, COND)


def show(window, result):  # noqa: F811
    window._load(result.device, result.conditions, None)
    window._result = result
    window._show_result()


def press(window, text, kind=QPushButton):  # noqa: F811
    button = next(b for b in window.panel.findChildren(kind) if text in (b.text(), b.accessibleName()) and not b.isHidden())
    # Una casilla solo responde en su cuadro y en su texto, que con una letra angosta no llega a la mitad del renglón.
    place = QPoint(8, button.height() // 2) if kind is QCheckBox else button.rect().center()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton, pos=place)


def point(tab, name, across, up):
    """Un suceso del ratón sobre el mapa, en una fracción del ancho y de la altura."""
    box = tab.figure.axes[0].bbox
    MouseEvent(name, tab.canvas, box.x0 + across * box.width, box.y0 + up * box.height, 1 if "press" in name else None)._process()


def test_edit_the_lateral_direction(window, tmp_path, monkeypatch):  # noqa: F811
    device = window.panel.device
    assert device.lateral is None and "Mapa" not in [window.tabs.tabText(i) for i in visible_tabs(window)]
    window.panel._select(("lateral", None))
    press(window, "Simular en dos dimensiones", QCheckBox)
    assert device.lateral == Lateral(200.0) and "200 µm" in window.panel.stack.selected_button().text()  # parecido al espesor
    assert "Mapa" in [window.tabs.tabText(i) for i in visible_tabs(window)]

    edit(window, "Ancho", "1000")
    press(window, "Agregar tramo")
    press(window, "Agregar tramo")
    assert device.lateral.left == [Span(0.0, 50.0), Span(500.0, 550.0)] and not device.validate()  # el segundo, en medio de lo libre
    edit(window, "Hasta (µm), tramo 2", "600")
    press(window, "Pasa la luz por el tramo 2", QCheckBox)
    face = next(c for c in window.panel.findChildren(QComboBox) if c.accessibleName() == "Cara del tramo 2")
    face.setCurrentIndex(face.findData("right"))
    face.activated.emit(face.currentIndex())
    assert device.lateral.left[1] == Span(500.0, 600.0, "right", True)
    press(window, "Quitar este tramo 2")
    assert device.lateral.left == [Span(0.0, 50.0)]
    edit(window, "Cara izquierda, electrones", "1e4")
    assert device.lateral.left_surface == Surface(1e4, 0.0)

    for _ in range(3):
        press(window, "Agregar borde de grano")
    assert [g.at_um for g in device.lateral.grains] == [500.0, 250.0, 750.0]
    assert all((g.from_um, g.to_um) == (0.3, 180.3) for g in device.lateral.grains) and not device.validate()  # cruzan la capa más gruesa
    edit(window, "Posición a lo ancho", "400")
    press(window, "Quitar el borde de grano 2")
    assert [g.at_um for g in device.lateral.grains] == [400.0, 750.0]
    assert "2 bordes de grano" in window.panel.stack.selected_button().text()

    # Al apagarla se simula en 1D, y al encenderla de nuevo vuelve lo que había.
    before = device.lateral
    press(window, "Simular en dos dimensiones", QCheckBox)
    assert device.lateral is None and "apagada" in window.panel.stack.selected_button().text()
    press(window, "Simular en dos dimensiones", QCheckBox)
    assert device.lateral is before
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "celda.json"), ""))
    assert window.save() and load(tmp_path / "celda.json")[0] == device


def test_simulate_and_look_at_everything(window):  # noqa: F811
    window._load(CELL, COND, None)
    window.simulate()
    wait(window, 120)
    assert not window._result.warnings and window._result.metrics.eta > 1
    titles = [window.tabs.tabText(i) for i in visible_tabs(window)]
    assert titles == ["Curva J-V", "Mapa", "Bandas", "Portadores", "Campo", "Corrientes", "Recombinación", "EQE", "Luz", "J oscura"]
    for title in titles:
        tab = open_tab(window, title)
        assert window._cut.isHidden() == (title in ("Curva J-V", "EQE", "Luz", "J oscura"))
        for direction in (0, 1):
            window._cut._direction.setCurrentIndex(direction)
            assert window._cut.isHidden() or window._expanded.isEnabled() == (direction == 0 or title == "Mapa")
            for k in (0, 1, window._slider.maximum()):
                window._slider.setValue(k)
            for place in (0, window._cut._slider.maximum() // 2, window._cut._slider.maximum()):
                window._cut._slider.setValue(place)
            window._expanded.setChecked(direction == 0)
            tab.canvas.draw()
            assert tab.figure.axes, title
            point(tab, "motion_notify_event", 0.5, 0.5)
            assert "=" in tab.readout.text()


def test_every_map(window, result):  # noqa: F811
    show(window, result)
    tab = open_tab(window, "Mapa")
    names = [tab.quantity.itemText(k) for k in range(tab.quantity.count())]
    for k, name in enumerate(names):
        tab.quantity.setCurrentIndex(k)
        for lines in (False, True):
            tab.lines.setChecked(lines)
            tab.canvas.draw()
            assert len(tab.figure.axes) == 2, name  # el mapa y su escala de colores
    # En equilibrio no circula corriente ni pasa nada, pero sí hay portadores, bandas y campo.
    window._slider.setValue(0)
    empty = []
    for k, name in enumerate(names):
        tab.quantity.setCurrentIndex(k)
        if not tab.figure.axes:
            empty.append(name.split(",")[0])
    assert empty == ["Corriente total", "Corriente de electrones", "Corriente de huecos", "Generación", "Recombinación", "Separación de los cuasi-Fermi"]


def test_a_click_on_the_map_moves_the_cut(window, result):  # noqa: F811
    show(window, result)
    tab = open_tab(window, "Mapa")
    tab.canvas.draw()
    point(tab, "button_press_event", 0.75, 0.5)
    cut, p = window._cut.cut(), result.profiles[0.0]
    x, y = 1e4 * p["x"][cut.i], 1e4 * p["y"][cut.j]
    assert 0.1 < x < 0.7 and y == pytest.approx(1.0, abs=0.1)
    assert window._cut._label.text() == f"en y = {y:.4g} µm"
    window._cut._direction.setCurrentIndex(1)
    assert window._cut._label.text() == f"en x = {x:.4g} µm, capa p"
    # Con la lupa activa, el clic es para ampliar.
    tab.toolbar.zoom()
    point(tab, "button_press_event", 0.2, 0.2)
    assert window._cut.cut() == type(cut)(True, cut.i, cut.j)


def test_cuts_are_lines_of_the_map(window, result, monkeypatch, tmp_path):  # noqa: F811
    def export(title):
        open_tab(window, title)
        path = tmp_path / f"{title}.csv"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(path), ""))
        window.export()
        head = path.read_text(encoding="utf-8").splitlines()[0].split(",")
        return head, np.loadtxt(path, delimiter=",", skiprows=1)

    show(window, result)
    p = result.profiles[0.0]
    nx, ny = p["n"].shape
    i, j = nx // 2, ny // 3
    window._cut.pick(i, j)
    head, data = export("Corrientes")
    assert head[:2] == ["x [um]", "Jn [A/cm2]"] and data[:, 1] == pytest.approx(p["Jn"][:, j], rel=1e-7)
    window._cut._direction.setCurrentIndex(1)
    head, data = export("Corrientes")  # a lo ancho cuenta la corriente que va en esa dirección
    assert head[0] == "y [um]" and data[:, 0] == pytest.approx(1e4 * p["y"], rel=1e-7) and data[:, 1] == pytest.approx(p["Jn_y"][i], rel=1e-7, abs=1e-30)
    head, data = export("Mapa")
    assert head == ["x [um]", "y [um]", "|J| [mA/cm2]"] and len(data) == nx * ny
    assert data[i * ny + j] == pytest.approx([1e4 * p["x"][i], 1e4 * p["y"][j], 1e3 * np.hypot(p["Jn"] + p["Jp"], p["Jn_y"] + p["Jp_y"])[i, j]])


def test_the_cut_keeps_its_place(window, result):  # noqa: F811
    show(window, result)
    window._cut.pick(5, 7)
    x, y = (1e4 * result.equilibrium[k][n] for k, n in (("x", 5), ("y", 7)))
    coarse = result.__class__(**{**vars(result), "equilibrium": {k: v[::3] if v.ndim == 1 else v[::3, ::3] for k, v in result.equilibrium.items()}, "profiles": {}})
    window._cut.set_result(coarse)
    cut = window._cut.cut()
    assert abs(1e4 * coarse.equilibrium["x"][cut.i] - x) < 0.05 and abs(1e4 * coarse.equilibrium["y"][cut.j] - y) < 0.1
    flat = run(Device(layers=CELL.layers), COND)  # una dimensión: no hay corte
    window._result = flat
    window._show_result()
    open_tab(window, "Bandas")
    assert window._cut.cut() is None and window._cut.isHidden()


def test_slider_stops():
    x = np.concatenate([np.linspace(0, 1, 1001), np.linspace(1, 10, 10)[1:]])
    at = x[stops(x, [0.5, 1.0], 0.1)]
    assert at[0] == 0 and at[-1] == 10 and {0.5, 1.0} <= set(at)
    steps = np.diff(at)
    assert steps.min() > 0.0999 and steps[at[:-1] < 1].max() < 0.2  # ni muchas ni pocas


def test_what_2d_lacks_is_explained(window):  # noqa: F811
    window.open_path(EXAMPLES / "silicio_dedos.json", as_template=True)
    window.panel.conditions.compute_cv = True
    window.simulate()
    assert window._worker is None and "todavía no se calcula la curva C-V" in window._notice.text()


def test_an_old_result_is_not_mistaken_for_a_map(window):  # noqa: F811
    window.simulate()
    wait(window)
    window.panel.device.lateral = Lateral(100.0)
    window._on_edit()
    tab = open_tab(window, "Mapa")
    assert "una sola dimensión" in tab.figure.texts[0].get_text() and tab.table() is None


def test_2d_fits_a_laptop_screen(window, result):  # noqa: F811
    show(window, result)
    window.panel._select(("lateral", None))
    for size in ((1240, 660), (1000, 560)):
        window.resize(*size)
        for i in visible_tabs(window):
            window.tabs.setCurrentIndex(i)
            spin(20)
            window.tabs.currentWidget().canvas.draw()
            assert window.width() <= 1240 and window.height() <= 660  # al pedir 1000 x 560 queda en su mínimo, que depende de la letra
            figure = window.tabs.currentWidget().figure
            title = figure.axes[0].xaxis.label.get_window_extent()
            assert title.y0 >= 0 and title.x1 <= figure.bbox.x1
    form, view = window.panel._editor_area.widget(), window.panel._editor_area.viewport()
    assert form.width() <= view.width()


def test_contacts_that_share_a_face_are_named(window, result):  # noqa: F811
    lateral = Lateral(2.0, [Span(0.0, 0.3)], [Span(1.0, 1.5, "left")])
    show(window, type(result)(**{**vars(result), "device": Device("x", CELL.layers, lateral=lateral)}))
    texts = [t.get_text() for t in open_tab(window, "Mapa").figure.axes[0].texts]
    assert {"izq.", "der."} <= set(texts)


def test_map_quantities_have_their_own_scale():
    assert {q[1] for q in MapTab.QUANTITIES if q[3] == "log"} == set(MapTab.DECADES)
