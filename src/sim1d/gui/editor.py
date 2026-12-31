"""Panel izquierdo: pila de capas, editor del elemento elegido y condiciones."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, Qt, Signal
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel,
                               QLineEdit, QMessageBox, QPushButton, QScrollArea, QTabWidget, QToolButton, QVBoxLayout,
                               QWidget)

from ..model import Conditions, Contact, Defect, Device, Layer
from . import theme
from .widgets import DefectTable, Elided, Form, NumberEdit, fmt


def doping_type(L: Layer) -> tuple[str, float]:
    net = L.Nd - L.Na
    return ("n" if net > 0 else "p" if net < 0 else "i"), abs(net)


def thickness_text(um: float) -> str:
    return f"{fmt(um * 1000)} nm" if um < 1 else f"{fmt(um)} µm"


class LayerRow(QPushButton):
    def __init__(self, L: Layer, t: theme.Theme):
        super().__init__()
        self.setObjectName("row")
        self.setCheckable(True)
        self.setFixedHeight(46)
        kind, net = doping_type(L)
        self.setAccessibleName(f"Capa {L.name}, tipo {kind}, {thickness_text(L.thickness_um)}")
        self.setToolTip(L.name)  # el nombre puede salir recortado
        row = QHBoxLayout(self)
        row.setContentsMargins(6, 6, 12, 6)
        row.setSpacing(10)
        chip = QLabel(kind)
        chip.setFixedSize(30, 32)
        chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        color = {"n": t.electrons, "p": t.holes, "i": t.muted}[kind]
        chip.setStyleSheet(f"background: {theme.tint(color, 0.22)}; border-radius: 4px; font-weight: 600; font-size: 14px;")
        name = Elided(L.name)
        name.setStyleSheet("font-weight: 600;")
        detail = QLabel(thickness_text(L.thickness_um) + (f"  ·  {fmt(net)} cm⁻³" if net else ""))
        detail.setObjectName("badge")
        for w in (chip, name, detail):
            w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        row.addWidget(chip)
        row.addWidget(name, 1)
        row.addWidget(detail)


class StackView(QWidget):
    """Capas en el orden en que se apilan, con contactos e interfaces seleccionables."""

    selected = Signal(tuple)

    def __init__(self):
        super().__init__()
        self._box = QVBoxLayout(self)
        self._box.setContentsMargins(0, 0, 0, 0)
        self._box.setSpacing(1)
        self._group: QButtonGroup | None = None

    def rebuild(self, device: Device, conditions: Conditions, selection: tuple) -> None:
        while self._box.count():
            w = self._box.takeAt(0).widget()
            if w:
                w.hide()
                w.deleteLater()
        self._group = QButtonGroup(self)
        t = theme.current()

        def add(button: QPushButton, key: tuple) -> None:
            button.setCheckable(True)
            button.setChecked(key == selection)
            button.clicked.connect(lambda: self.selected.emit(key))
            self._group.addButton(button)
            self._box.addWidget(button)
            button.show()  # Qt no ubica los botones nuevos hasta que se muestran

        def contact(side: str, label: str) -> None:
            lit = conditions.illuminated and conditions.light_side == side
            b = QPushButton(f"Contacto {label}" + ("   ☀ entra la luz" if lit else ""))
            b.setObjectName("iface")
            b.setFixedHeight(26)
            add(b, ("contact", side))

        contact("left", "izquierdo")
        ifaces = device.normalized_interfaces()
        for i, L in enumerate(device.layers):
            add(LayerRow(L, t), ("layer", i))
            if i < len(ifaces):
                n = len(ifaces[i])
                b = QPushButton("Interfaz" + (f"  ·  {n} defecto{'s' if n > 1 else ''}" if n else "  ·  sin defectos"))
                b.setObjectName("iface")
                b.setFixedHeight(22)
                add(b, ("iface", i))
        contact("right", "derecho")

    def selected_button(self) -> QPushButton | None:
        return self._group.checkedButton() if self._group else None


class DevicePanel(QWidget):
    """Pestañas "Dispositivo" y "Condiciones". Modifica los objetos del modelo en el sitio."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.device, self.conditions = Device(), Conditions()
        self._selection: tuple = ("layer", 0)

        self.stack = StackView()
        self.stack.selected.connect(self._select)
        self._editor_area = QScrollArea()
        self._editor_area.setWidgetResizable(True)
        self._editor_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        stack_area = self._stack_area = QScrollArea()
        stack_area.setWidgetResizable(True)
        stack_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        holder = QWidget()
        hb = QVBoxLayout(holder)
        hb.setContentsMargins(0, 0, 6, 0)
        hb.addWidget(self.stack)
        hb.addStretch()
        stack_area.setWidget(holder)

        self.name = QLineEdit()
        self.name.setAccessibleName("Nombre del dispositivo")
        self.name.editingFinished.connect(self._rename)

        tools = QHBoxLayout()
        tools.setSpacing(4)
        self._tools = {}
        for key, text, tip, slot in (("add", "Agregar capa", "Agregar una capa después de la seleccionada", self._add),
                                     ("dup", "Duplicar", "Duplicar la capa seleccionada", self._duplicate),
                                     ("up", "↑", "Mover la capa hacia la izquierda del dispositivo", lambda: self._move(-1)),
                                     ("down", "↓", "Mover la capa hacia la derecha del dispositivo", lambda: self._move(1)),
                                     ("del", "Eliminar", "Eliminar la capa seleccionada", self._delete)):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setAccessibleName(tip)
            b.clicked.connect(slot)
            tools.addWidget(b)
            self._tools[key] = b
        tools.addStretch()

        device_tab = QWidget()
        box = QVBoxLayout(device_tab)
        box.setContentsMargins(12, 12, 6, 0)
        box.setSpacing(8)
        box.addWidget(self.name)
        box.addWidget(stack_area, 4)
        box.addLayout(tools)
        box.addWidget(self._editor_area, 6)

        self._cond_area = QScrollArea()
        self._cond_area.setWidgetResizable(True)
        self._cond_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self.tabs = QTabWidget()
        self.tabs.addTab(device_tab, "Dispositivo")
        self.tabs.addTab(self._cond_area, "Condiciones")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.tabs)

    # ------------------------------------------------------------ modelo

    def set_model(self, device: Device, conditions: Conditions) -> None:
        device.interfaces = device.normalized_interfaces()
        self.device, self.conditions = device, conditions
        self.name.setText(device.name)
        self._selection = ("layer", 0)
        self.refresh()

    def refresh(self) -> None:
        self._rebuild_stack()
        self._rebuild_editor()
        self._cond_area.setWidget(self._conditions_form())

    def _rebuild_stack(self) -> None:
        # Al borrar un botón que tiene el foco, Qt lo pasa a otro control y desplaza la lista: se deja todo donde estaba.
        bar, focus = self._stack_area.verticalScrollBar(), QApplication.focusWidget()
        position, focused = bar.value(), focus is not None and self.stack.isAncestorOf(focus)
        self.stack.rebuild(self.device, self.conditions, self._selection)
        bar.setValue(position)
        if focused and (button := self.stack.selected_button()):
            button.setFocus()
        is_layer = self._selection[0] == "layer"
        i = self._selection[1] if is_layer else -1
        n = len(self.device.layers)
        self._tools["dup"].setEnabled(is_layer)
        self._tools["del"].setEnabled(is_layer and n > 1)
        self._tools["up"].setEnabled(is_layer and i > 0)
        self._tools["down"].setEnabled(is_layer and i < n - 1)

    def _rename(self) -> None:
        if self.name.text() != self.device.name:
            self.device.name = self.name.text()
            self.changed.emit()

    def _select(self, key: tuple) -> None:
        self._selection = key
        self._rebuild_stack()
        self._rebuild_editor()
        self._show_selected()

    def _show_selected(self) -> None:
        """Desplaza la lista hasta el elemento elegido, que con varias capas puede quedar oculto. Si ya se ve, no la mueve."""
        # Los botones se acaban de crear: esto les da ya su posición definitiva.
        QCoreApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest.value)
        if button := self.stack.selected_button():
            view = self._stack_area.viewport()
            top = button.mapTo(view, QPoint(0, 0)).y()
            if top < 0 or top + button.height() > view.height():
                self._stack_area.ensureWidgetVisible(button, 0, 24)

    def _edited(self) -> None:
        self._rebuild_stack()
        self.changed.emit()

    def _structure_changed(self, select: int) -> None:
        self.device.interfaces = self.device.normalized_interfaces()
        self._select(("layer", select))
        self.changed.emit()

    def _insert(self, layer: Layer) -> None:
        i = self._selection[1] if self._selection[0] in ("layer", "iface") else (
            -1 if self._selection[1] == "left" else len(self.device.layers) - 1)
        self.device.layers.insert(i + 1, layer)
        if len(self.device.layers) > 1:
            # La interfaz que había queda del lado derecho de la capa nueva.
            self.device.interfaces.insert(max(i, 0), [])
        self._structure_changed(i + 1)

    def _add(self) -> None:
        self._insert(Layer("Capa nueva"))

    def _duplicate(self) -> None:
        L = copy.deepcopy(self.device.layers[self._selection[1]])
        L.name += " (copia)"
        self._insert(L)

    def _move(self, step: int) -> None:
        i = self._selection[1]
        layers = self.device.layers
        layers[i], layers[i + step] = layers[i + step], layers[i]
        self._structure_changed(i + step)

    def _delete(self) -> None:
        i = self._selection[1]
        del self.device.layers[i]
        if self.device.interfaces:
            del self.device.interfaces[min(i, len(self.device.interfaces) - 1)]
        self._structure_changed(min(i, len(self.device.layers) - 1))

    # ------------------------------------------------------------ editores

    def _rebuild_editor(self) -> None:
        kind, which = self._selection
        if kind == "layer":
            w = self._layer_form(self.device.layers[which])
        elif kind == "iface":
            w = self._interface_form(which)
        else:
            w = self._contact_form(getattr(self.device, which), "izquierdo" if which == "left" else "derecho")
        self._editor_area.setWidget(self._padded(w))

    @staticmethod
    def _padded(w: QWidget) -> QWidget:
        holder = QWidget()
        box = QVBoxLayout(holder)
        box.setContentsMargins(0, 0, 10, 12)
        box.addWidget(w)
        box.addStretch()
        return holder

    def _layer_form(self, L: Layer) -> Form:
        f, ch = Form(), self._edited
        name = QLineEdit(L.name)

        def rename() -> None:
            if name.text() != L.name:
                L.name = name.text()
                ch()

        name.editingFinished.connect(rename)
        f.field("Nombre", name)
        f.number(L, "thickness_um", "Espesor", "µm", ch)
        f.section("Dopaje")
        f.number(L, "Nd", "Donores, Nd", "cm⁻³", ch)
        f.number(L, "Na", "Aceptores, Na", "cm⁻³", ch)
        f.section("Bandas")
        f.number(L, "Eg", "Gap, Eg", "eV", ch)
        f.number(L, "chi", "Afinidad electrónica, χ", "eV", ch)
        f.number(L, "eps", "Permitividad relativa, εr", "", ch)
        f.number(L, "Nc", "Densidad efectiva, Nc", "cm⁻³", ch, tip="Valor a 300 K; escala como T^1.5")
        f.number(L, "Nv", "Densidad efectiva, Nv", "cm⁻³", ch, tip="Valor a 300 K; escala como T^1.5")
        f.section("Transporte")
        f.number(L, "mu_n", "Movilidad de electrones", "cm²/Vs", ch)
        f.number(L, "mu_p", "Movilidad de huecos", "cm²/Vs", ch)
        f.number(L, "vth_n", "Velocidad térmica, electrones", "cm/s", ch, tip="Interviene en la captura por defectos y en la emisión termoiónica")
        f.number(L, "vth_p", "Velocidad térmica, huecos", "cm/s", ch, tip="Interviene en la captura por defectos y en la emisión termoiónica")
        f.section("Recombinación (0 = apagada)")
        f.number(L, "tau_n", "Tiempo de vida SRH, τn", "s", ch, tip="Nivel a mitad del gap")
        f.number(L, "tau_p", "Tiempo de vida SRH, τp", "s", ch, tip="Nivel a mitad del gap")
        f.number(L, "B_rad", "Radiativa, B", "cm³/s", ch)
        f.number(L, "Cn_auger", "Auger, Cn", "cm⁶/s", ch)
        f.number(L, "Cp_auger", "Auger, Cp", "cm⁶/s", ch)
        f.section("Defectos")
        table = DefectTable(L.defects, "cm⁻³", "Energía sobre la banda de valencia", Defect(Et=round(L.Eg / 2, 3)))
        table.changed.connect(ch)
        f.full(table)
        f.section("Absorción de luz")
        self._absorption_fields(f, L)
        return f

    def _absorption_fields(self, f: Form, L: Layer) -> None:
        combo = QComboBox()
        for key, label in (("none", "Transparente"), ("sqrt", "Borde directo"), ("silicon", "Silicio cristalino"),
                           ("table", "Tabla propia")):
            combo.addItem(label, key)
        combo.setCurrentIndex(combo.findData(L.absorption.get("model", "none")))
        f.field("Modelo", combo, tip="Borde directo: α = (A + B/hν)·√(hν − Eg)")
        if L.absorption.get("model") == "sqrt":
            for key, unit in (("A", "cm⁻¹eV⁻½"), ("B", "cm⁻¹eV½")):
                edit = NumberEdit(L.absorption.get(key, 0.0), 0.0)
                edit.valueChanged.connect(lambda v, k=key: (L.absorption.__setitem__(k, v), self._edited()))
                f.field(f"Coeficiente {key}", edit, unit)
        elif L.absorption.get("model") == "table":
            wl = L.absorption["wavelength_nm"]
            info = QLabel(f"{len(wl)} puntos, de {min(wl):g} a {max(wl):g} nm")
            info.setObjectName("muted")
            f.full(info)

        def choose() -> None:
            key = combo.currentData()
            if key == "table":
                table = self._load_alpha()
                if table is None:
                    combo.setCurrentIndex(combo.findData(L.absorption.get("model", "none")))
                    return
                L.absorption = table
            elif key == L.absorption.get("model"):
                return
            else:
                L.absorption = {"model": key, "A": 1e5, "B": 0.0} if key == "sqrt" else {"model": key}
            self._edited()
            self._rebuild_editor()

        combo.activated.connect(choose)

    def _load_alpha(self) -> dict | None:
        path, _ = QFileDialog.getOpenFileName(self, "Tabla de absorción: longitud de onda (nm) y α (1/cm)", "",
                                              "Datos (*.txt *.csv *.dat *.abs);;Todos (*)")
        if not path:
            return None
        try:
            rows = []
            for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.replace(";", " ").replace(",", " ").split()
                try:
                    rows.append((float(parts[0]), float(parts[1])))
                except (ValueError, IndexError):
                    continue  # encabezados y comentarios
            a = np.array(rows)
            if len(a) < 2 or (a[:, 0] <= 0).any() or (a[:, 1] < 0).any():
                raise ValueError("se necesitan al menos dos filas con longitud de onda positiva y α no negativa")
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "No se pudo leer la tabla", str(e))
            return None
        return {"model": "table", "wavelength_nm": a[:, 0].tolist(), "alpha": a[:, 1].tolist()}

    def _interface_form(self, i: int) -> Form:
        f = Form()
        a, b = self.device.layers[i], self.device.layers[i + 1]
        title = QLabel(f"{a.name} / {b.name}")
        title.setObjectName("title")
        title.setWordWrap(True)
        f.full(title)
        dEc, dEv = a.chi - b.chi, (a.chi + a.Eg) - (b.chi + b.Eg)
        info = QLabel(f"ΔEc = {dEc:+.3f} eV,  ΔEv = {dEv:+.3f} eV (derecha menos izquierda)")
        info.setObjectName("muted")
        info.setWordWrap(True)
        f.full(info)
        f.section("Defectos de interfaz")
        table = DefectTable(self.device.interfaces[i], "cm⁻²", "Energía sobre la banda de valencia más alta de los dos lados",
                            Defect("neutral", 1e10, 0.6, 1e-15, 1e-15))
        table.changed.connect(self._edited)
        f.full(table)
        return f

    def _contact_form(self, c: Contact, side: str) -> Form:
        f = Form()
        title = QLabel(f"Contacto {side}")
        title.setObjectName("title")
        f.full(title)
        flat = QCheckBox("Banda plana (contacto óhmico ideal)")
        flat.setChecked(c.flat_band)
        f.full(flat)
        wf = f.number(c, "work_function", "Función de trabajo, Φ", "eV", self._edited)
        wf.setEnabled(not c.flat_band)
        flat.toggled.connect(lambda on: (setattr(c, "flat_band", on), wf.setEnabled(not on), self._edited()))
        f.section("Recombinación superficial")
        f.number(c, "Sn", "Electrones, Sn", "cm/s", self._edited)
        f.number(c, "Sp", "Huecos, Sp", "cm/s", self._edited)
        return f

    def _conditions_form(self) -> QWidget:
        f, c = Form(), self.conditions
        ch = self.changed.emit

        def check(attr: str, text: str) -> None:
            box = QCheckBox(text)
            box.setChecked(getattr(c, attr))
            box.toggled.connect(lambda on: (setattr(c, attr, on), self._rebuild_stack(), ch()))
            f.full(box)

        f.number(c, "T", "Temperatura", "K", ch)
        f.section("Iluminación")
        check("illuminated", "Iluminar con el espectro AM1.5G")
        f.number(c, "suns", "Concentración", "soles", ch)
        side = QComboBox()
        side.addItem("Izquierda", "left")
        side.addItem("Derecha", "right")
        side.setCurrentIndex(side.findData(c.light_side))
        side.activated.connect(lambda: (setattr(c, "light_side", side.currentData()), self._rebuild_stack(), ch()))
        f.field("La luz entra por la", side)
        f.number(c, "reflectance", "Reflectancia", "0 a 1", ch, tip="Fracción de la luz que se refleja en la cara iluminada")
        f.section("Curva J-V")
        f.number(c, "v_start", "Voltaje inicial", "V", ch, None)
        f.number(c, "v_stop", "Voltaje final", "V", ch, None)
        f.number(c, "v_step", "Paso", "V", ch)
        check("compute_dark", "Calcular también en oscuridad")
        f.section("Eficiencia cuántica")
        check("compute_qe", "Calcular la EQE")
        f.number(c, "wl_start", "Desde", "nm", ch)
        f.number(c, "wl_stop", "Hasta", "nm", ch)
        f.number(c, "wl_step", "Paso", "nm", ch)
        holder = QWidget()
        box = QVBoxLayout(holder)
        box.setContentsMargins(12, 12, 16, 12)
        box.addWidget(f)
        box.addStretch()
        return holder
