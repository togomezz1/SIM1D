"""Ventana principal de SIM1D."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import QLibraryInfo, QObject, Qt, QThread, QTimer, QTranslator, Signal
from PySide6.QtGui import QAction, QCloseEvent, QIcon, QKeySequence
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QMainWindow, QMenu,
                               QMessageBox, QProgressBar, QPushButton, QSizePolicy, QSlider, QSplitter, QTabWidget,
                               QToolBar, QToolButton, QVBoxLayout, QWidget)

from .. import __version__, model
from ..model import EXAMPLES
from ..simulation import Cancelled, Result, problems, run
from . import theme
from .editor import DevicePanel
from .plots import ALL_TABS, Cut, MapTab, layer_edges, nodes_by_layer
from .widgets import Elided, card


class Worker(QObject):
    """Corre la simulación en otro hilo para que la ventana siga respondiendo."""

    progress = Signal(float, str)
    finished = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, device: model.Device, conditions: model.Conditions):
        super().__init__()
        self._job = model.from_dict(model.to_dict(device, conditions))  # copia: la edición puede continuar
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def work(self) -> None:
        def tick(fraction: float, message: str) -> bool:
            self.progress.emit(fraction, message)
            return not self._stop

        try:
            self.finished.emit(run(*self._job, progress=tick))
        except Cancelled:
            self.cancelled.emit()
        except Exception as e:  # cualquier fallo del cálculo se muestra; no debe cerrar la ventana
            self.failed.emit(str(e))


class Metric(QWidget):
    def __init__(self, name: str, unit: str, decimals: int):
        super().__init__()
        self._unit, self._decimals = unit, decimals
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        label = Elided(name, Qt.TextElideMode.ElideMiddle)
        label.setObjectName("muted")
        self._value = QLabel("–")
        self._value.setObjectName("metric")
        box.addWidget(label)
        box.addWidget(self._value)

    def set(self, v: float | None) -> None:
        unit = f' <span style="font-size:13px; font-weight:400;">{self._unit}</span>'
        self._value.setText("–" if v is None else f"{v:.{self._decimals}f}{unit}")


def stops(x: np.ndarray, marks, least: float) -> np.ndarray:
    """Nodos donde se detiene el deslizador: los extremos, los que están en `marks` y, entre ellos, otros separados al
    menos `least`. La malla junta muchos nodos donde algo cambia, y pasar por todos sería eterno."""
    fixed = sorted({0, len(x) - 1, *(int(np.argmin(np.abs(x - m))) for m in marks)})
    out = fixed[:1]
    for end in fixed[1:]:
        for k in range(out[-1] + 1, end):
            if x[k] - x[out[-1]] >= least and x[end] - x[k] >= least:
                out.append(k)
        out.append(end)
    return np.array(out)


class CutBar(QWidget):
    """Elige por dónde se corta un resultado en dos dimensiones para ver sus perfiles."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self._device: model.Device | None = None
        self._at = [0, 0]  # nodo en la profundidad y nodo a lo ancho
        self._direction = QComboBox()
        self._direction.addItems(["En profundidad", "A lo ancho"])
        self._direction.setAccessibleName("Dirección del corte")
        self._direction.currentIndexChanged.connect(lambda _: (self._show(), self.changed.emit()))
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setMinimumWidth(80)
        self._slider.setMaximumWidth(220)
        self._slider.setAccessibleName("Posición del corte")
        self._slider.valueChanged.connect(self._slid)
        self._label = Elided("")
        box = QHBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(QLabel("Corte"))
        box.addWidget(self._direction)
        box.addWidget(self._slider, 100)
        box.addWidget(self._label, 200)

    def _across(self) -> int:
        return self._direction.currentIndex()

    def set_result(self, result: Result | None) -> None:
        """Conserva el lugar del corte, aunque la malla sea otra, si todavía está dentro del dispositivo."""
        lateral = result.device.lateral if result else None
        before = [float(self._x[self._at[0]]), float(self._y[self._at[1]])] if self._device else None
        self._device = result.device if lateral else None
        if lateral is None:
            return
        self._x, self._y = (1e4 * result.equilibrium[k] for k in ("x", "y"))
        layers = nodes_by_layer(self._device, self._x)
        sizes = [L.thickness_um for L in self._device.layers]
        marks = [*(um for _, s, _ in lateral.spans() for um in (s.from_um, s.to_um)), *(g.at_um for g in lateral.grains)]
        self._stops = (stops(self._y, marks, 0.01 * lateral.width_um),
                       np.unique(np.concatenate([idx[stops(self._x[idx], [], size / 30)] for idx, size in zip(layers, sizes)])))
        if before is None or before[0] > self._x[-1] or before[1] > self._y[-1]:
            # Al comienzo, en medio de la capa más gruesa y del mayor espacio sin bordes de contactos ni de granos.
            k, free = int(np.argmax(sizes)), sorted({0.0, *marks, lateral.width_um})
            a, b = max(zip(free, free[1:]), key=lambda gap: gap[1] - gap[0])
            before = [layer_edges(self._device)[k] + 0.5 * sizes[k], 0.5 * (a + b)]
        self._at = [int(np.argmin(np.abs(a - b))) for a, b in zip((self._x, self._y), before)]
        self._show()

    def cut(self) -> Cut | None:
        return Cut(bool(self._across()), *self._at) if self._device else None

    def pick(self, i: int, j: int) -> None:
        self._at = [i, j]
        self._show()
        self.changed.emit()

    def _slid(self, value: int) -> None:
        across = self._across()
        self._at[0 if across else 1] = int(self._stops[across][value])
        self._tell()
        self.changed.emit()

    def _show(self) -> None:
        """Pone el deslizador donde está el corte."""
        if self._device is None:
            return
        across = self._across()
        nodes = self._stops[across]
        self._slider.blockSignals(True)
        self._slider.setRange(0, len(nodes) - 1)
        self._slider.setValue(int(np.argmin(np.abs(nodes - self._at[0 if across else 1]))))
        self._slider.blockSignals(False)
        self._tell()

    def _tell(self) -> None:
        i, j = self._at
        if self._across():
            k = next(k for k, idx in enumerate(nodes_by_layer(self._device, self._x)) if i in idx)
            text = f"en x = {self._x[i]:.4g} µm, capa {self._device.layers[k].name}"
        else:
            text = f"en y = {self._y[j]:.4g} µm"
        self._label.setText(text)
        self._label.setToolTip(text + ". En el mapa también se puede elegir con un clic")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        screen = self.screen().availableGeometry()
        self.resize(min(1360, screen.width() - 20), min(860, screen.height() - 40))  # deja lugar a la barra de título
        self._path: Path | None = None
        self._result: Result | None = None
        self._thread: QThread | None = None
        self._worker: Worker | None = None
        self._rerun = False

        self.panel = DevicePanel()
        self.panel.changed.connect(self._on_edit)
        self._auto_timer = QTimer(self, singleShot=True, interval=250)
        self._auto_timer.timeout.connect(self.simulate)

        self._build_toolbar()
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self.panel)
        split.addWidget(self._build_results())
        split.setStretchFactor(1, 1)
        split.setSizes([450, 910])
        split.setChildrenCollapsible(False)
        self.panel.setMinimumWidth(420)
        self.setCentralWidget(split)
        self.statusBar().showMessage("Listo")

        self.open_path(EXAMPLES / "silicio_homounion.json", as_template=True)
        QTimer.singleShot(0, self._run.setFocus)  # al abrirse la ventana, no antes: si no, Qt resalta "Nuevo"

    # ------------------------------------------------------------ construcción

    def _build_toolbar(self) -> None:
        bar = QToolBar("Principal")
        bar.setMovable(False)
        bar.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        self.addToolBar(bar)

        def button(text: str, slot, shortcut: QKeySequence.StandardKey | None = None, tip: str = "") -> QToolButton:
            action = QAction(text, self)
            if shortcut is not None:
                action.setShortcut(QKeySequence(shortcut))
            action.triggered.connect(lambda _=False: slot())
            self.addAction(action)
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip or text)
            b.clicked.connect(lambda _=False: slot())
            bar.addWidget(b)
            return b

        button("Nuevo", self.new, QKeySequence.StandardKey.New, "Empezar un dispositivo vacío")
        button("Abrir…", self.open, QKeySequence.StandardKey.Open)
        button("Guardar", self.save, QKeySequence.StandardKey.Save)
        button("Guardar como…", self.save_as, QKeySequence.StandardKey.SaveAs)
        examples = QToolButton()
        examples.setText("Ejemplos ▾")
        examples.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(examples)
        included = [(path, model.load(path)[0]) for path in sorted(EXAMPLES.glob("*.json"))]
        for title, wide in (("En una dimensión", False), ("En dos dimensiones", True)):
            menu.addAction(title).setEnabled(False)
            for path, device in included:
                if (device.lateral is not None) == wide:
                    menu.addAction(device.name, lambda p=path: self._confirm_discard() and self.open_path(p, as_template=True))
        examples.setMenu(menu)
        bar.addWidget(examples)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(spacer)
        self._bar = QProgressBar()
        self._bar.setRange(0, 1000)
        self._bar.setTextVisible(False)
        self._bar.setFixedWidth(140)
        self._bar_action = bar.addWidget(self._bar)
        self._bar_action.setVisible(False)
        self._auto = QCheckBox("Simular al editar")
        self._auto.setToolTip("Vuelve a calcular cada vez que cambia un parámetro")
        self._auto.toggled.connect(lambda on: on and self.simulate())
        bar.addWidget(self._auto)
        self._run = QPushButton("Simular")
        self._run.setObjectName("primary")
        self._run.setShortcut(QKeySequence("Ctrl+R"))
        self._run.setToolTip("Calcular el dispositivo (Ctrl+R; en Mac, ⌘R)")
        self._run.clicked.connect(self._run_or_stop)
        bar.addWidget(self._run)

    def _build_results(self) -> QWidget:
        holder = QWidget()
        box = QVBoxLayout(holder)
        box.setContentsMargins(12, 12, 14, 10)
        box.setSpacing(10)

        tiles, inner = card()
        row = QHBoxLayout()
        inner.addLayout(row)
        self._metrics = {"Voc": Metric("Voltaje de circuito abierto, Voc", "V", 3),
                         "Jsc": Metric("Corriente de cortocircuito, Jsc", "mA/cm²", 2),
                         "FF": Metric("Factor de forma, FF", "%", 1), "eta": Metric("Eficiencia, η", "%", 2)}
        for m in self._metrics.values():
            row.addWidget(m, 1)
        tiles.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        box.addWidget(tiles)

        self._notice = QLabel()
        self._notice.setObjectName("notice")
        self._notice.setWordWrap(True)
        self._notice.hide()
        box.addWidget(self._notice)

        plots, inner = card()
        self.tabs = QTabWidget()
        self.tabs.setUsesScrollButtons(True)
        for cls in ALL_TABS:
            tab = cls()
            self.tabs.addTab(tab, tab.title)
            if cls is MapTab:
                tab.picked.connect(lambda i, j: self._cut.pick(i, j))
        self.tabs.currentChanged.connect(lambda _: self._redraw())
        inner.addWidget(self.tabs, 1)

        self._cut = CutBar()
        self._cut.changed.connect(self._redraw)
        inner.addWidget(self._cut)
        controls = QHBoxLayout()
        self._bias = QWidget()
        bias = QHBoxLayout(self._bias)
        bias.setContentsMargins(0, 0, 0, 0)
        bias.addWidget(Elided("Punto de operación"))
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setMinimumWidth(80)
        self._slider.setMaximumWidth(220)
        self._slider.setAccessibleName("Voltaje del perfil mostrado")
        self._slider.valueChanged.connect(lambda _: self._redraw())
        self._bias_label = QLabel()
        self._expanded = QCheckBox("Expandir capas delgadas")
        self._expanded.setToolTip("Da el mismo ancho a cada capa, para ver a la vez capas de nanómetros y de micras")
        self._expanded.setChecked(True)
        self._expanded.toggled.connect(lambda _: self._redraw())
        bias.addWidget(self._slider, 100)  # se encoge antes que lo demás si la ventana es angosta
        bias.addWidget(self._bias_label)
        bias.addStretch(1)
        bias.addWidget(self._expanded)
        controls.addWidget(self._bias, 100)
        controls.addStretch(1)
        self._export = QPushButton("Exportar datos…")
        self._export.setToolTip("Guardar en CSV los datos de la gráfica visible")
        self._export.clicked.connect(self.export)
        controls.addWidget(self._export)
        inner.addLayout(controls)
        box.addWidget(plots, 1)
        return holder

    # ------------------------------------------------------------ archivos

    def _title(self) -> None:
        self.setWindowTitle(f"{self._path.name if self._path else 'Sin guardar'}[*] – SIM1D")

    def _confirm_discard(self) -> bool:
        if not self.isWindowModified():
            return True
        B = QMessageBox.StandardButton
        box = QMessageBox(QMessageBox.Icon.Question, "Cambios sin guardar",
                          f"¿Guardar los cambios de «{self.panel.device.name}»?", B.Save | B.Discard | B.Cancel, self)
        for which, text in ((B.Save, "Guardar"), (B.Discard, "Descartar"), (B.Cancel, "Cancelar")):
            box.button(which).setText(text)
        answer = box.exec()
        return self.save() if answer == B.Save else answer == B.Discard

    def _show_tabs(self) -> None:
        """Deja a la vista las gráficas de lo que se pidió calcular."""
        for i in range(self.tabs.count()):
            self.tabs.setTabVisible(i, self.tabs.widget(i).wanted(self.panel.device, self.panel.conditions))

    def _load(self, device: model.Device, conditions: model.Conditions, path: Path | None) -> None:
        self._path = path
        self.panel.set_model(device, conditions)
        self._show_tabs()
        self.setWindowModified(False)
        self._title()
        self._result = None
        self._show_result()
        self._set_notice([])
        if self._auto.isChecked():
            self.simulate()

    def new(self) -> None:
        if self._confirm_discard():
            self._load(model.Device(), model.Conditions(), None)

    def open(self) -> None:
        if not self._confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(self, "Abrir dispositivo", str(self._path or Path.home()), "SIM1D (*.json)")
        if path:
            self.open_path(Path(path))

    def open_path(self, path: Path, as_template: bool = False) -> None:
        try:
            device, conditions = model.load(path)
        except (OSError, ValueError, KeyError, TypeError) as e:
            QMessageBox.warning(self, "No se pudo abrir el archivo", f"{path.name}: {e}")
            return
        self._load(device, conditions, None if as_template else path)

    def save(self) -> bool:
        return self._write(self._path) if self._path else self.save_as()

    def save_as(self) -> bool:
        suggested = self._path or Path.home() / f"{self.panel.device.name.replace('/', '-')}.json"
        path, _ = QFileDialog.getSaveFileName(self, "Guardar dispositivo", str(suggested), "SIM1D (*.json)")
        return self._write(Path(path)) if path else False

    def _write(self, path: Path) -> bool:
        try:
            model.save(path, self.panel.device, self.panel.conditions)
        except OSError as e:
            QMessageBox.warning(self, "No se pudo guardar", str(e))
            return False
        self._path = path
        self.setWindowModified(False)
        self._title()
        self.statusBar().showMessage(f"Guardado en {path}", 5000)
        return True

    def export(self) -> None:
        tab = self.tabs.currentWidget()
        table = tab.table() if self._result else None
        if table is None:
            self.statusBar().showMessage("Esta gráfica no tiene datos para exportar.", 5000)
            return
        path, _ = QFileDialog.getSaveFileName(self, "Exportar datos", str(Path.home() / f"{tab.title}.csv"), "CSV (*.csv)")
        if not path:
            return
        header, data = table
        try:
            np.savetxt(path, data, delimiter=",", header=",".join(header), comments="", fmt="%.8g", encoding="utf-8")
        except OSError as e:
            QMessageBox.warning(self, "No se pudo exportar", str(e))
            return
        self.statusBar().showMessage(f"Datos exportados a {path}", 5000)

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._confirm_discard():
            event.ignore()
            return
        if self._worker:
            self._worker.stop()
        if self._thread:
            self._thread.quit()
            self._thread.wait(5000)
        event.accept()

    # ------------------------------------------------------------ simulación

    def _on_edit(self) -> None:
        self.setWindowModified(True)
        self._show_tabs()
        if self._auto.isChecked():
            self._auto_timer.start()
        elif self._result is not None:
            self.statusBar().showMessage("Los resultados son de antes del último cambio. Pulse Simular para actualizarlos.")

    def _run_or_stop(self) -> None:
        if self._worker:
            self._worker.stop()
        else:
            self.simulate()

    def simulate(self) -> None:
        if self._worker:  # ya hay un cálculo en marcha: se cancela y se repite con los datos nuevos
            self._rerun = True
            self._worker.stop()
            return
        wrong = problems(self.panel.device, self.panel.conditions)
        if wrong:
            self._set_notice(wrong)
            self.statusBar().showMessage("Corrija los parámetros marcados para simular.")
            return
        self._worker = Worker(self.panel.device, self.panel.conditions)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.work)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.cancelled.connect(self._on_cancelled)
        self._run.setText("Detener")
        self._bar.setValue(0)
        self._bar_action.setVisible(True)
        self._thread.start()

    def _on_progress(self, fraction: float, message: str) -> None:
        self._bar.setValue(int(1000 * fraction))
        self.statusBar().showMessage(message)

    def _on_finished(self, result: Result) -> None:
        self._result = result
        self._end("Simulación terminada")
        self._set_notice(result.warnings)
        self._show_result()

    def _on_failed(self, message: str) -> None:
        self._end("La simulación falló")
        self._set_notice([f"No se pudo simular: {message}"])

    def _on_cancelled(self) -> None:
        self._end("Simulación detenida")

    def _end(self, message: str) -> None:
        self._thread.quit()
        self._thread.wait()
        self._thread.deleteLater()
        self._thread = self._worker = None
        self._run.setText("Simular")
        self._bar_action.setVisible(False)
        self.statusBar().showMessage(message)
        if self._rerun:
            self._rerun = False
            self._auto_timer.start()

    # ------------------------------------------------------------ resultados

    def _set_notice(self, lines: list[str]) -> None:
        self._notice.setText("\n".join(lines))
        self._notice.setVisible(bool(lines))

    def _show_result(self) -> None:
        r = self._result
        m = r.metrics if r else None
        for key, tile in self._metrics.items():
            tile.set(getattr(m, key) if m else None)
        keys = sorted(r.profiles) if r else []
        self._keys: list[float | None] = [None, *keys]
        self._slider.blockSignals(True)
        self._slider.setRange(0, len(self._keys) - 1)
        zero = next((i for i, v in enumerate(self._keys) if v is not None and v >= -1e-9), 0)
        self._slider.setValue(zero)
        self._slider.setEnabled(bool(keys))
        self._slider.blockSignals(False)
        self._export.setEnabled(r is not None)
        self._cut.set_result(r)
        self._redraw()

    def _redraw(self) -> None:
        tab, cut = self.tabs.currentWidget(), self._cut.cut()
        self._bias.setVisible(tab.uses_voltage)
        self._cut.setVisible(tab.uses_voltage and cut is not None)
        self._expanded.setEnabled(cut is None or not cut.across or isinstance(tab, MapTab))  # a lo ancho no hay capas que expandir
        key = self._keys[self._slider.value()]
        if key is None:
            self._bias_label.setText("Equilibrio (0 V, oscuridad)")
        else:
            lit = self._result.J_light is not None
            self._bias_label.setText(f"{key:.3f} V, {'con luz' if lit else 'oscuridad'}")
        tab.show_result(self._result, key, self._expanded.isChecked(), cut)

    def retheme(self) -> None:
        theme.apply(QApplication.instance(), theme.current())
        self.panel.refresh()
        for i in range(self.tabs.count()):
            self.tabs.widget(i).toolbar.restyle()
        self._redraw()


def start() -> tuple[QApplication, MainWindow]:
    """Abre la ventana, sin quedarse esperando a que se cierre."""
    if sys.platform == "win32":  # para que la barra de tareas muestre el icono de SIM1D y no el de Python
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("SIM1D")
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("SIM1D")
    app.setApplicationVersion(__version__)
    app.setWindowIcon(QIcon(str(Path(__file__).parent / "icons" / "sim1d.svg")))
    spanish = QTranslator(app)  # los textos que pone Qt: copiar, pegar, abrir, cancelar...
    if spanish.load("qtbase_es", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
        app.installTranslator(spanish)
    theme.apply(app, theme.current())
    window = MainWindow()
    app.styleHints().colorSchemeChanged.connect(lambda _: window.retheme())
    window.show()
    return app, window


def main() -> int:
    app, _window = start()
    return app.exec()
