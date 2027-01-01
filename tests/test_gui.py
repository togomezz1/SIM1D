"""Recorre la interfaz sin pantalla, como lo haría una persona."""

import copy
import os
import sys
import time
import traceback

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.name == "nt":  # sin pantalla, Qt no encuentra por su cuenta las letras de Windows
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ["SystemRoot"], "Fonts"))

import numpy as np
import pytest
from matplotlib.image import imread
from PySide6.QtCore import QEventLoop, QPoint, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QFileDialog, QLineEdit, QMessageBox, QPushButton
from shiboken6 import isValid

from sim1d import Conditions, Defect, Device, Grading, Interface, Layer, Level, OpticalLayer, load
from sim1d.gui import app as gui
from sim1d.gui import theme
from sim1d.gui.widgets import DefectTable, NumberEdit, ProfileTable, fmt


def spin(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def wait(window, timeout=20):
    start = time.time()
    while window._worker or window._auto_timer.isActive() or window._rerun:
        assert time.time() - start < timeout, "la simulación no terminó"
        spin(10)


@pytest.fixture
def window(monkeypatch):
    app = QApplication.instance() or QApplication([])
    theme.apply(app, theme.LIGHT)
    monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.StandardButton.Discard)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: pytest.fail(f"aviso inesperado: {a[2:]}"))
    errors = []  # Qt sigue adelante cuando algo falla en medio de un clic: sin esto, la prueba no se entera
    monkeypatch.setattr(sys, "excepthook", lambda *e: errors.append("".join(traceback.format_exception(*e))))
    w = gui.MainWindow()
    w.show()
    yield w
    w.close()
    w.deleteLater()  # si no, cada ventana nueva se demora en cambiar el estilo de las anteriores
    app.sendPostedEvents(None, 0)
    assert not errors, "\n".join(errors)


def edit(window, name, text):
    field = next(e for e in window.panel.findChildren(NumberEdit) if e.accessibleName().startswith(name))
    field.setFocus()
    field.selectAll()
    QTest.keyClicks(field, text)
    QTest.keyClick(field, Qt.Key.Key_Return)
    return field


def pick(combo, key):
    """Elige con el ratón una opción de una lista."""
    combo.showPopup()
    spin(5)
    view = combo.view()
    at = view.visualRect(view.model().index(combo.findData(key), 0)).center()
    QTest.mouseMove(view.viewport(), at)
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=at)


def click_on(window, widget):
    """Un clic como los del ratón: al soltar, lo recibe lo que haya entonces en ese lugar de la ventana."""
    for area in (window.panel._stack_area, window.panel._editor_area):
        if area.isAncestorOf(widget):
            area.ensureWidgetVisible(widget)
    at = widget.mapTo(window, widget.rect().center())
    assert window.childAt(at) is widget, "no está a la vista"
    for half in (QTest.mousePress, QTest.mouseRelease):
        half(window.windowHandle(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at)
        spin(0)


def find_field(window, name):
    return next(e for e in window.panel.findChildren(QLineEdit) if e.accessibleName().startswith(name) and e.isVisible())


def half_type(window, field, text):
    """Escribe en un campo sin pulsar Enter ni salir de él."""
    window.activateWindow()
    spin(20)
    field.setFocus()
    field.selectAll()
    QTest.keyClicks(field, text)


@pytest.mark.parametrize("value, text", [(1e17, "1e17"), (2.65e19, "2.65e19"), (0.3, "0.3"), (0, "0"), (1200, "1200"),
                                         (9.9e-32, "9.9e-32"), (1e6, "1e6"), (4.05, "4.05"), (-0.5, "-0.5")])
def test_number_format(value, text):
    assert fmt(value) == text
    assert float(fmt(value)) == value


def visible_tabs(window):
    return [i for i in range(window.tabs.count()) if window.tabs.isTabVisible(i)]


@pytest.mark.parametrize("everything", [False, True])
def test_simulate_and_show_every_plot(window, everything):
    if everything:
        c = window.panel.conditions
        c.compute_cv = c.compute_cf = c.compute_scan = c.compute_decay = c.interference = True
        c.scan_from, c.v_step, c.cv_step, c.wl_step = 0.7, 0.05, 0.1, 50.0
        window.panel.refresh()
        window._show_tabs()
    QTest.mouseClick(window._run, Qt.MouseButton.LeftButton)
    wait(window)
    assert not window._result.warnings
    if not everything:
        assert window._result.metrics.eta == pytest.approx(19.9, abs=0.2)
    assert len(visible_tabs(window)) == (13 if everything else 9)
    for i in visible_tabs(window):
        window.tabs.setCurrentIndex(i)
        for k in (0, 1, window._slider.maximum()):
            window._slider.setValue(k)
        for expanded in (True, False):
            window._expanded.setChecked(expanded)
        tab = window.tabs.currentWidget()
        assert tab._series is not None, tab.title
        ax = tab.figure.axes[0]
        tab._hover(type("E", (), {"inaxes": ax, "xdata": np.mean(ax.get_xlim())})())
        assert "=" in tab.readout.text()


def test_editing_a_field_changes_the_model_and_the_result(window):
    window.simulate()
    wait(window)
    before = window._result.metrics.Voc
    window.panel._select(("layer", 1))
    edit(window, "Aceptores", "1,5e17")  # con coma decimal
    assert window.panel.device.layers[1].Na == 1.5e17
    assert window.isWindowModified()
    window.simulate()
    wait(window)
    assert window._result.metrics.Voc > before


def test_invalid_text_restores_last_value(window):
    field = edit(window, "Espesor", "abc")
    assert field.text() == "0.3" and window.panel.device.layers[0].thickness_um == 0.3


def test_layers_and_interfaces_stay_aligned(window):
    p = window.panel
    window.open_path(gui.EXAMPLES / "cds_cdte.json", as_template=True)
    defect = p.device.interfaces[1].defects[0]          # CdS / CdTe
    p._select(("layer", 1))
    p._add()                                    # SnO2, CdS, nueva, CdTe
    assert [L.name for L in p.device.layers] == ["SnO2", "CdS", "Capa nueva", "CdTe"]
    assert [i.defects for i in p.device.interfaces] == [[], [], [defect]]
    p._delete()
    assert [L.name for L in p.device.layers] == ["SnO2", "CdS", "CdTe"]
    assert len(p.device.interfaces) == 2
    p._select(("layer", 0))
    p._duplicate()
    p._move(1)
    assert [L.name for L in p.device.layers] == ["SnO2", "CdS", "SnO2 (copia)", "CdTe"]
    p._select(("contact", "left"))
    p._add()
    assert p.device.layers[0].name == "Capa nueva" and len(p.device.interfaces) == 4
    while len(p.device.layers) > 1:
        p._select(("layer", 0))
        p._delete()
    assert p.device.interfaces == [] and not p._tools["del"].isEnabled()


def test_a_form_outlives_its_own_click(window):
    """Algunas casillas y listas rehacen el formulario donde están. Qt las sigue usando hasta que termina el clic: si se
    borran antes, el programa se cierra."""
    window.panel._select(("layer", 1))
    form = window.panel._editor_area.widget
    before, combo = form(), next(c for c in form().findChildren(QComboBox) if c.findData("sqrt") >= 0)
    combo.setCurrentIndex(combo.findData("sqrt"))
    combo.activated.emit(combo.currentIndex())
    assert window.panel.device.layers[1].absorption["model"] == "sqrt"
    assert form() is not before and isValid(combo)
    end = time.time() + 10
    while isValid(combo) and time.time() < end:
        spin(5)
    assert not isValid(combo)


def test_a_defect_with_several_charges(window):
    """Al elegir un tipo con varias cargas aparece un renglón por nivel, y se pueden agregar y quitar."""
    window.panel._select(("layer", 1))
    layer, table = window.panel.device.layers[1], lambda: window.panel.findChild(DefectTable)
    layer.defects.clear()
    window.panel._rebuild_editor()

    def press(text, kind=QPushButton):
        QTest.mouseClick(next(b for b in table().findChildren(kind) if text in (b.text(), b.accessibleName())), Qt.MouseButton.LeftButton)

    def choose(kind):
        combo = next(c for c in table().findChildren(QComboBox) if c.findData("neutral") >= 0)
        combo.setCurrentIndex(combo.findData(kind))
        combo.activated.emit(combo.currentIndex())

    press("Agregar defecto")
    rows = table()._table.rowCount
    assert rows() == 2 and layer.defects[0].more == []
    choose("amphoteric")
    d = layer.defects[0]
    assert rows() == 4 and len(d.more) == 1 and d.charges() == [1, 0, -1] and not window.panel.device.validate()
    edit(window, "Et (eV), nivel 0/−", "0.9")
    assert d.more[0].Et == 0.9
    choose("custom")
    press("Agregar nivel")
    assert rows() == 6 and len(d.more) == 2 and not window.panel.device.validate()
    press("Quitar el nivel 0/−")
    assert rows() == 5 and d.more == [Level(1.02, d.sigma_n, d.sigma_p)]
    QTest.mouseClick(next(b for b in table().findChildren(QCheckBox)), Qt.MouseButton.LeftButton)
    assert d.degeneracy is False
    choose("donor")
    assert rows() == 2 and d.more == []


@pytest.mark.parametrize("form", [("layer", 1), ("iface", 0), ("contact", "left"), ("conditions", None)])
def test_no_form_is_deleted_during_a_click_on_it(window, monkeypatch, form):
    """Un clic en cada casilla, botón y lista de un formulario. Mientras dura, no se borra ninguno de sus controles."""
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: ("", ""))
    # Usa todas las secciones de los formularios, que así quedan abiertas.
    defects = [Defect("custom", more=[Level(0.7), Level(0.8)]), Defect("donor", distribution="gauss")]
    layer = Layer("Absorbente", Na=1e16, defects=defects, varshni_a=4.73e-4, trap_tunnel=True, ions=1e15,
                  absorption={"model": "material", "name": "MAPbI3"}, grading=Grading([[0.0, 0.0], [0.5, 0.4], [1.0, 1.0]]))
    device = Device("De todo", [Layer("Ventana", 0.1, Nd=1e17), layer], [Interface([Defect("neutral", 1e10)], tunnel=True)],
                    left_optics=[OpticalLayer()])
    conditions = Conditions(interference=True, Rs=1.0, fermi_dirac=True, compute_cv=True, compute_cf=True, compute_scan=True,
                            compute_decay=True)
    p = window.panel
    p.tabs.setCurrentIndex(form[0] == "conditions")
    area = p._cond_area if form[0] == "conditions" else p._editor_area

    def controls():
        """Los de un formulario recién hecho: el clic anterior pudo cambiarlo."""
        p.device, p.conditions = copy.deepcopy(device), copy.deepcopy(conditions)
        p._selection = ("layer", 0) if form[0] == "conditions" else form
        p.refresh()
        spin(0)
        root = area.widget()
        return [c for kind in (QPushButton, QCheckBox, QComboBox) for c in root.findChildren(kind) if c.isVisibleTo(root)]

    for k in range(len(controls())):
        before = controls()
        control = before[k]
        if isinstance(control, QComboBox):
            name = control.currentText()
            pick(control, control.itemData((control.currentIndex() + 1) % control.count()))
        else:
            name = control.text()
            QTest.mouseClick(control, Qt.MouseButton.LeftButton, pos=QPoint(8, control.height() // 2))
        assert all(map(isValid, before)), f"el clic en «{name}» borró su formulario antes de terminar"


def test_the_form_can_change_while_a_table_is_chosen(window, monkeypatch, tmp_path):
    """Con el diálogo abierto, el sistema puede pasar a modo oscuro y la ventana rehace entonces el formulario. Por eso el
    diálogo espera a que termine el clic en la lista que lo abre."""
    (tmp_path / "a.txt").write_text("300 1e5\n800 1e3\n", encoding="utf-8")
    window.panel._select(("layer", 1))
    layer, opened = window.panel.device.layers[1], []

    def models():
        return next(c for c in window.panel._editor_area.findChildren(QComboBox) if c.findData("sqrt") >= 0)

    def dialog(*a):
        opened.append("en medio del clic" if clicking else "después")
        if not clicking:  # si no, la prueba se cerraría aquí en vez de fallar
            window.retheme()
            spin(20)
        return path, ""

    monkeypatch.setattr(QFileDialog, "getOpenFileName", dialog)
    for path, model in (("", "silicon"), (str(tmp_path / "a.txt"), "table")):  # primero se cancela
        clicking = True
        pick(models(), "table")
        clicking = False
        spin(20)
        assert opened == ["después"]
        assert layer.absorption["model"] == models().currentData() == model
        assert window.isWindowModified() == (model == "table")
        opened.clear()


def test_half_typed_values_are_kept(window):
    """Si el formulario se rehace sin haber salido de un campo, lo escrito se guarda y el campo muestra lo que tiene el modelo."""
    p = window.panel
    for text, action in (("0.5", lambda: QTest.mouseClick(p._tools["down"], Qt.MouseButton.LeftButton)),
                         ("0.7", lambda: QTest.mouseClick(p._tools["dup"], Qt.MouseButton.LeftButton)),
                         ("0.9", window.retheme)):
        layer = p.device.layers[p._selection[1]]
        half_type(window, find_field(window, "Espesor"), text)
        action()
        assert layer.thickness_um == p.device.layers[p._selection[1]].thickness_um == float(text)
        assert find_field(window, "Espesor").text() == text
        focus = QApplication.focusWidget()
        assert focus is None or not p.stack.isAncestorOf(focus), "la tecla siguiente cambiaría de capa"

    p.tabs.setCurrentIndex(1)
    half_type(window, find_field(window, "Temperatura"), "321.5")
    window.retheme()
    assert p.conditions.T == 321.5 and find_field(window, "Temperatura").text() == "321.5"


def test_unmarking_the_grading_is_an_edit(window):
    """Al desmarcar la composición gradual, el cambio queda registrado y la celda se vuelve a simular."""
    window.panel._select(("layer", 1))
    layer = window.panel.device.layers[1]

    def click():
        box = next(b for b in window.panel._editor_area.findChildren(QCheckBox) if b.text().startswith("La composición cambia"))
        QTest.mouseClick(box, Qt.MouseButton.LeftButton, pos=QPoint(8, box.height() // 2))

    click()
    assert layer.grading is not None
    window._auto.setChecked(True)
    wait(window)
    graded = window._result
    window.setWindowModified(False)
    click()
    assert layer.grading is None and window.isWindowModified()
    wait(window)
    assert window._result is not graded and window._result.device.layers[1].grading is None


def test_the_click_that_ends_the_typing_counts(window):
    """Con un valor a medio escribir, un clic en otro elemento guarda el valor, y eso rehace la lista en medio del clic. Aun
    así, el elemento queda elegido."""
    p = window.panel
    layer, places = p.device.layers[1], [("contact", "left"), ("layer", 0), ("iface", 0), ("layer", 1), ("iface", 1), ("layer", 2),
                                         ("contact", "right")]
    for k, place in enumerate(places):
        p._select(("layer", 1))
        half_type(window, find_field(window, "Espesor"), f"0.{k + 1}")
        click_on(window, p.stack._group.buttons()[k])
        assert layer.thickness_um == float(f"0.{k + 1}") and p._selection == place
        assert QApplication.focusWidget() is p.stack.selected_button()


def test_removing_a_point_ends_the_typing(window):
    """Lo mismo con el «×» de los puntos de una capa gradual. Si al guardar la posición los puntos cambian de orden, el clic no
    cuenta: bajo el cursor ya hay otro."""
    p = window.panel
    grading = p.device.layers[1].grading = Grading([[0.0, 0.0], [0.3, 0.1], [0.6, 0.2], [1.0, 1.0]])
    p._select(("layer", 1))
    table = p.findChild(ProfileTable)._table
    for text, left in (("0.8", [[0.0, 0.0], [0.6, 0.2], [0.8, 0.1], [1.0, 1.0]]), ("0.7", [[0.0, 0.0], [0.7, 0.2], [1.0, 1.0]])):
        half_type(window, table.cellWidget(1, 0), text)
        click_on(window, table.cellWidget(2, 2))
        assert grading.profile == left


@pytest.mark.parametrize("name, texts, read", [
    ("Espesor", ("0.123456789", "0.2", "0.4"), lambda device, conditions: device.layers[0].thickness_um),
    ("Temperatura", ("321.5", "310.5", "305.5"), lambda device, conditions: conditions.T),
    ("Nombre del dispositivo", ("Una", "Otra", "La tercera"), lambda device, conditions: device.name)],
    ids=["capa", "condiciones", "nombre"])
def test_saving_includes_what_is_half_typed(window, monkeypatch, tmp_path, name, texts, read):
    """Ni los botones de guardar ni el atajo sacan el cursor del campo. Aun así, el archivo lleva lo que se ve escrito."""
    p, path, suggested = window.panel, tmp_path / "celda.json", []
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: suggested.append(a[2]) or (str(path), ""))
    p.tabs.setCurrentIndex(name == "Temperatura")
    field, buttons = find_field(window, name), {b.text(): b for b in window.findChildren(gui.QToolButton)}
    for text, save in zip(texts, (lambda: click_on(window, buttons["Guardar como…"]), lambda: click_on(window, buttons["Guardar"]),
                                  lambda: QTest.keyClick(field, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier))):
        half_type(window, field, text)
        save()
        assert str(read(*load(path))) == text
        assert QApplication.focusWidget() is field and not window.isWindowModified()
        field.clearFocus()  # el campo solo muestra seis cifras, pero salir de él no cambia lo que se guardó
        assert str(read(p.device, p.conditions)) == text and not window.isWindowModified()
        assert len(suggested) == 1 and (name != "Nombre del dispositivo" or suggested[0].endswith("Una.json"))


def test_what_is_half_typed_is_not_discarded_without_asking(window, monkeypatch):
    """Lo que está a medio escribir también es un cambio sin guardar."""
    asked = []
    monkeypatch.setattr(QMessageBox, "exec", lambda self: asked.append(self.text()) or QMessageBox.StandardButton.Cancel)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: ("", ""))
    device, buttons = window.panel.device, {b.text(): b for b in window.findChildren(gui.QToolButton)}
    for text, leave in (("0.4", lambda: click_on(window, buttons["Nuevo"])), ("0.5", lambda: click_on(window, buttons["Abrir…"])),
                        ("0.6", window.close)):
        half_type(window, find_field(window, "Espesor"), text)
        leave()
        assert len(asked) == 1 and window.isVisible()
        assert window.panel.device is device and device.layers[0].thickness_um == float(text)
        asked.clear()
        window.setWindowModified(False)


def test_the_simulate_shortcut(window):
    """Sirve siempre, no solo la primera vez, y usa lo que está a medio escribir. Si ya hay un cálculo, lo repite con lo nuevo."""
    field, conditions = find_field(window, "Espesor"), window.panel.conditions

    def press(text):
        half_type(window, field, text)
        QTest.keyClick(field, Qt.Key.Key_R, Qt.KeyboardModifier.ControlModifier)
        spin(150)  # si el atajo fuera de un botón, Qt esperaría 100 ms

    for text in ("0.4", "0.5"):
        press(text)
        wait(window)
        assert window._result.device.layers[0].thickness_um == float(text)

    quick, conditions.v_step = conditions.v_step, 1e-4  # con este paso se demora
    press("0.6")
    assert window._worker
    conditions.v_step = quick
    press("0.7")
    wait(window)
    assert window._result.device.layers[0].thickness_um == 0.7


def test_auto_simulation_reruns_after_edits(window):
    window._auto.setChecked(True)
    wait(window)
    first = window._result
    window.panel._select(("layer", 1))
    edit(window, "Espesor", "50")
    wait(window)
    assert window._result is not first and window._result.device.layers[1].thickness_um == 50


def test_stop(window):
    window.panel.conditions.v_step = 1e-4
    window.simulate()
    spin(30)
    QTest.mouseClick(window._run, Qt.MouseButton.LeftButton)
    wait(window)
    assert window._result is None and window._run.text() == "Simular"


def test_problems_are_reported_in_the_window(window):
    window.panel.device.layers[0].Eg = 0.0
    window.simulate()
    assert window._worker is None
    assert "el gap debe ser mayor que cero" in window._notice.text() and window._notice.isVisibleTo(window)


def test_save_and_export(window, monkeypatch, tmp_path):
    window.simulate()
    wait(window)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "celda.json"), ""))
    assert window.save()
    assert load(tmp_path / "celda.json")[0] == window.panel.device and not window.isWindowModified()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "jv.csv"), ""))
    window.export()
    data = np.genfromtxt(tmp_path / "jv.csv", delimiter=",", names=True, encoding="utf-8")
    assert len(data) == len(window._result.V)


def test_save_a_plot(window, tmp_path):
    """El disquete guarda con la extensión del formato elegido, y el PNG, a 300 puntos por pulgada."""
    window.simulate()
    wait(window)
    tab = window.tabs.currentWidget()

    def save(name, kind):
        def fill():
            dialog = QApplication.activeModalWidget()
            dialog.setDirectory(str(tmp_path))
            dialog.selectNameFilter(kind)
            dialog.filterSelected.emit(kind)
            dialog.findChild(QLineEdit).setText(name)
            dialog.accept()
        QTimer.singleShot(0, fill)
        tab.toolbar.save_figure()

    save("curva", "PDF (*.pdf)")
    save("celda de 0.5 um", "SVG (*.svg)")
    save("curva", "PNG (*.png)")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["celda de 0.5 um.svg", "curva.pdf", "curva.png"]
    assert imread(tmp_path / "curva.png").shape[1] >= 290 * tab.figure.get_figwidth()


def test_absorption_table_from_file(window, monkeypatch, tmp_path):
    (tmp_path / "a.txt").write_text("nm alpha\n300; 1e5\n800; 1e3\n", encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(tmp_path / "a.txt"), ""))
    assert window.panel._load_alpha() == {"model": "table", "wavelength_nm": [300.0, 800.0], "alpha": [1e5, 1e3]}


def test_many_layers_stay_usable(window):
    layers = [Layer(f"Capa {i + 1}", 0.1, Nd=1e16 if i < 2 else 0, Na=0 if i < 2 else 1e16) for i in range(40)]
    window._load(Device("40 capas", layers), Conditions(v_stop=0.4, v_step=0.2, compute_qe=False), None)
    # La capa nueva queda al final de la lista: hay que desplazarla para que se vea.
    window.panel._select(("layer", 39))
    QTest.mouseClick(window.panel._tools["dup"], Qt.MouseButton.LeftButton)
    spin(50)
    assert window.panel._selection == ("layer", 40)
    assert not window.panel.stack.selected_button().visibleRegion().isEmpty()
    # Elegir una capa que ya se ve no mueve la lista.
    bar = window.panel._stack_area.verticalScrollBar()
    before = bar.value()
    assert before > 0
    QTest.mouseClick(window.panel.stack.selected_button(), Qt.MouseButton.LeftButton)
    spin(50)
    assert bar.value() == before
    # Si está cortada, sí la mueve hasta mostrarla completa.
    bar.setValue(before - 60)
    spin(50)
    assert window.panel.stack.selected_button().visibleRegion().boundingRect().height() < 46
    window.panel._select(("layer", 40))
    spin(50)
    assert window.panel.stack.selected_button().visibleRegion().boundingRect().height() == 46

    window.simulate()
    wait(window)
    window.tabs.setCurrentIndex(1)
    tab = window.tabs.currentWidget()
    tab.canvas.draw()
    labels = [t for t in tab.figure.axes[0].get_xticklabels() if t.get_text()]
    boxes = [t.get_window_extent() for t in labels]
    assert all(a.x1 < b.x0 for a, b in zip(boxes, boxes[1:])), "los números del eje se enciman"
    assert float(labels[-1].get_text()) == pytest.approx(4.1)


def test_keyboard_walks_the_stack(window):
    """El foco sigue en la lista después de elegir una capa, y las flechas pasan a la siguiente."""
    window.activateWindow()
    spin(50)
    window.panel.stack.selected_button().setFocus()
    QTest.mouseClick(window.panel.stack.selected_button(), Qt.MouseButton.LeftButton)
    assert QApplication.focusWidget() is window.panel.stack.selected_button()
    QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Down)
    assert window.panel._selection == ("iface", 0)
    QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Down)
    assert window.panel._selection == ("layer", 1)


def test_fits_a_laptop_screen(window):
    """La ventana cabe en un portátil de 1280 x 720, aunque las capas tengan nombres largos."""
    device, conditions = load(gui.EXAMPLES / "perovskita_nip.json")
    for L in device.layers:
        L.name = "Spiro-OMeTAD dopado con Li-TFSI y tBP, recocido al aire"
    window._load(device, conditions, None)
    window.simulate()
    wait(window)
    window.resize(1240, 660)
    for i in visible_tabs(window):
        window.tabs.setCurrentIndex(i)
        spin(20)
        assert window.width() <= 1240 and window.height() <= 660
    assert window.panel._stack_area.widget().width() <= window.panel._stack_area.viewport().width()
    assert window.panel.stack.selected_button().toolTip() == device.layers[0].name

    window.tabs.setCurrentIndex(1)
    figure = window.tabs.currentWidget().figure
    window.tabs.currentWidget().canvas.draw()
    names = [t.get_window_extent() for t in figure.axes[0].texts if t.get_text()]
    assert len(names) == 3 and all(a.x1 < b.x0 for a, b in zip(names, names[1:])), "los nombres de las capas se enciman"

    window.resize(1000, 560)
    for i in visible_tabs(window):
        window.tabs.setCurrentIndex(i)
        spin(20)
        figure = window.tabs.currentWidget().figure
        window.tabs.currentWidget().canvas.draw()
        axis_title = figure.axes[0].xaxis.label.get_window_extent()
        legends = [*figure.legends, *(a.get_legend() for a in figure.axes if a.get_legend())]
        assert not any(legend.get_window_extent().overlaps(axis_title) for legend in legends), "la leyenda tapa el título del eje"
