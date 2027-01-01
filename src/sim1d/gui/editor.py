"""Panel izquierdo: pila de capas, editor del elemento elegido y condiciones."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, Qt, QTimer, Signal
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPushButton, QScrollArea, QTabWidget, QToolButton, QVBoxLayout, QWidget)

from .. import optics
from ..model import Conditions, Contact, Defect, Device, Grading, Grain, Interface, Lateral, Layer
from . import theme
from .widgets import (DefectTable, Elided, Form, GradingTable, NumberEdit, OpticsTable, ProfileTable, SectionView,
                      SpanTable, fmt)


ABSORPTION = (("none", "Transparente"), ("sqrt", "Borde directo"), ("silicon", "Silicio cristalino"),
              ("material", "De la biblioteca"), ("table", "Tabla propia"))
# Thurmond (1975) para la temperatura y Klaassen et al. (1992) para el dopaje.
SILICON_GAP = {"varshni_a": 4.73e-4, "varshni_b": 636.0, "bgn_energy": 6.92e-3, "bgn_density": 1.3e17}


def doping_type(L: Layer) -> tuple[str, float]:
    net = L.Nd - L.Na
    return ("n" if net > 0 else "p" if net < 0 else "i"), abs(net)


def thickness_text(um: float) -> str:
    return f"{fmt(um * 1000)} nm" if um < 1 else f"{fmt(um)} µm"


def count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def numbers(line: str) -> list[float]:
    """Hasta tres números al comienzo de un renglón. Los encabezados y comentarios no dan ninguno."""
    out = []
    for word in line.replace(";", " ").replace(",", " ").split()[:3]:
        try:
            out.append(float(word))
        except ValueError:
            break
    return out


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
        detail = QLabel("  ·  ".join([thickness_text(L.thickness_um), *([f"{fmt(net)} cm⁻³"] if net else []),
                                      *(["gradual"] if L.grading else [])]))
        detail.setObjectName("badge")
        for w in (chip, name, detail):
            w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        row.addWidget(chip)
        row.addWidget(name, 1)
        row.addWidget(detail)


class StackView(QWidget):
    """Capas en el orden en que se apilan, con contactos e interfaces seleccionables. Al final, la dirección lateral."""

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
            optical = len(getattr(device, f"{side}_optics")) if conditions.interference else 0
            spans = len(getattr(device.lateral, side)) if device.lateral else 0
            b = QPushButton("  ·  ".join([f"Contacto {label}", *([count(spans, "tramo", "tramos")] if spans else []),
                                          *([count(optical, "capa óptica", "capas ópticas")] if optical else [])])
                            + ("   ☀ entra la luz" if lit else ""))
            b.setObjectName("iface")
            b.setFixedHeight(26)
            add(b, ("contact", side))

        contact("left", "izquierdo")
        ifaces = device.normalized_interfaces()
        for i, L in enumerate(device.layers):
            add(LayerRow(L, t), ("layer", i))
            if i < len(ifaces):
                n = len(ifaces[i].defects)
                tunnel = "  ·  unión túnel" if ifaces[i].band_to_band else "  ·  túnel" if ifaces[i].tunnel or ifaces[i].trap_tunnel else ""
                b = QPushButton("Interfaz" + (f"  ·  {n} defecto{'s' if n > 1 else ''}" if n else "  ·  sin defectos") + tunnel)
                b.setObjectName("iface")
                b.setFixedHeight(22)
                add(b, ("iface", i))
        contact("right", "derecho")

        lat = device.lateral
        b = QPushButton("  ·  ".join(["Dirección lateral", *(["apagada"] if lat is None else [
            f"{fmt(lat.width_um)} µm", *([count(len(lat.grains), "borde de grano", "bordes de grano")] if lat.grains else [])])]))
        b.setObjectName("iface")
        b.setFixedHeight(26)
        b.setToolTip("Para simular en dos dimensiones: contactos que cubren una parte de la cara y bordes de grano")
        add(b, ("lateral", None))

    def selected_button(self) -> QPushButton | None:
        return self._group.checkedButton() if self._group else None


class DevicePanel(QWidget):
    """Pestañas "Dispositivo" y "Condiciones". Modifica los objetos del modelo en el sitio."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.device, self.conditions = Device(), Conditions()
        self._selection: tuple = ("layer", 0)
        self._open: dict[str, bool] = {}  # secciones plegables que se dejaron abiertas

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
            self.device.interfaces.insert(max(i, 0), Interface())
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
        elif kind == "lateral":
            w = self._lateral_form()
        else:
            w = self._contact_form(which)
        # El formulario anterior puede tener la casilla o la lista que pidió el cambio, y Qt la sigue usando hasta que termina
        # el clic. Por eso se borra después.
        before = self._editor_area.takeWidget()
        self._editor_area.setWidget(self._padded(w))
        if before is not None:
            QTimer.singleShot(0, lambda: before.deleteLater())

    def _refresh_editor(self) -> None:
        """Rehace el formulario sin moverse de donde estaba el usuario."""
        bar = self._editor_area.verticalScrollBar()
        position = bar.value()
        self._rebuild_editor()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest.value)
        bar.setValue(position)

    def _fold(self, f: Form, title: str, used: bool) -> Form:
        """Sección plegable. Se abre sola si algo de ella está en uso."""
        return f.fold(title, used or self._open.get(title, False), lambda on: self._open.__setitem__(title, on))

    @staticmethod
    def _padded(w: QWidget) -> QWidget:
        holder = QWidget()
        box = QVBoxLayout(holder)
        box.setContentsMargins(0, 0, 10, 12)
        box.addWidget(w)
        box.addStretch()
        return holder

    def _layer_form(self, L: Layer) -> Form:
        f = Form()
        graded: list[GradingTable] = []

        def ch() -> None:
            for table in graded:
                table.refresh()
            self._edited()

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
        f.number(L, "Eg", "Gap, Eg", "eV", ch, tip="Valor a 300 K y sin el efecto del dopaje")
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
        table = DefectTable(L.defects, "cm⁻³", "Energía sobre la banda de valencia", Defect(Et=round(L.Eg / 2, 3)), L.grading is not None,
                            multivalent=True)
        table.changed.connect(ch)
        f.full(table)
        f.section("Absorción de luz")
        self._absorption_fields(f, L, "Modelo")
        self._index_field(f, L)
        self._grading_fields(self._fold(f, "Composición gradual", L.grading is not None), L, graded, ch)

        gap = self._fold(f, "Gap según la temperatura y el dopaje", bool(L.varshni_a or L.bgn_energy))
        gap.number(L, "varshni_a", "Varshni, a", "eV/K", ch, tip="Eg(T) = Eg(300 K) + a·[300²/(300 + b) − T²/(T + b)]. 0 = el gap no cambia")
        gap.number(L, "varshni_b", "Varshni, b", "K", ch)
        gap.number(L, "bgn_energy", "Estrechamiento, E", "eV", ch,
                   tip="El dopaje N quita al gap E·[ln(N/N₀) + √(ln²(N/N₀) + ½)]. Es el valor aparente: con Fermi-Dirac se corrige. 0 = no lo cambia")
        gap.number(L, "bgn_density", "Dopaje de referencia, N₀", "cm⁻³", ch)
        silicon = QPushButton("Poner los valores del silicio")
        silicon.clicked.connect(lambda: (L.__dict__.update(SILICON_GAP), ch(), self._refresh_editor()))
        gap.full(silicon)

        tunnel = self._fold(f, "Túnel hacia los defectos", L.trap_tunnel)
        masses = tunnel.switch("La captura aumenta con el campo eléctrico", L.trap_tunnel, lambda on: (setattr(L, "trap_tunnel", on), ch()),
                               "Las bandas alcanzan los defectos por túnel (modelo de Hurkx). Cuenta también para los tiempos de vida")
        masses.number(L, "mass_n", "Masa de túnel, electrones", "m₀", ch, tip="En masas del electrón")
        masses.number(L, "mass_p", "Masa de túnel, huecos", "m₀", ch, tip="En masas del electrón")

        ions = self._fold(f, "Iones móviles", L.ions > 0)
        ions.number(L, "ions", "Densidad media", "cm⁻³", ch, tip="Iones positivos, sobre un fondo negativo fijo que los compensa. 0 = no hay")
        ions.number(L, "D_ion", "Coeficiente de difusión", "cm²/s", ch, tip="Movilidad de los iones por kT/q")
        return f

    def _grading_fields(self, f: Form, L: Layer, graded: list, ch) -> None:
        def turn(on: bool) -> None:
            if on:
                L.grading = getattr(L, "unused_grading", None) or Grading()
            else:
                L.unused_grading, L.grading = L.grading, None  # por si se vuelve a marcar
            ch()
            self._refresh_editor()

        inner = f.switch("La composición cambia dentro de la capa", L.grading is not None, turn,
                         "Entre dos materiales: y = 0, que son los valores de arriba, y y = 1")
        if L.grading is None:
            return
        profile = ProfileTable(L.grading.profile)
        profile.changed.connect(ch)
        inner.full(profile)
        table = GradingTable(L)
        table.changed.connect(ch)
        graded.append(table)
        inner.full(table)
        self._absorption_fields(inner, L.grading, "Absorción en y = 1", follow=True)

    def _index_field(self, f: Form, L: Layer) -> None:
        model = L.absorption.get("model", "none")
        if model in ("material", "silicon") or "n" in L.absorption:
            f.note("El índice de refracción sale de los mismos datos.")
        else:
            f.number(L, "refractive_index", "Índice de refracción, n", "", self._edited, tip="Solo se usa al calcular la interferencia")

    def _absorption_fields(self, f: Form, owner: Layer | Grading, title: str, follow: bool = False) -> None:
        """Campos de `owner.absorption`. Con `follow` se puede dejar sin modelo propio, siguiendo al de la capa."""
        current = owner.absorption or {"model": "same"}
        model = current.get("model", "none")

        def choose(key: str) -> None:
            if key == "table":
                table = self._load_alpha()
                if table is None:
                    combo.setCurrentIndex(combo.findData(model))
                    return
                owner.absorption = table
            elif key == model:
                return
            else:
                owner.absorption = {"same": None, "sqrt": {"model": "sqrt", "A": 1e5, "B": 0.0},
                                    "material": {"model": "material", "name": "MAPbI3"}}.get(key, {"model": key})
            self._edited()
            self._refresh_editor()

        options = ((("same", "Como en y = 0"),) if follow else ()) + ABSORPTION
        combo = f.choice(title, options, model, choose,
                         "Borde directo: α = (A + B/hν)·√(hν − Eg)" + (". Como en y = 0: la de la capa, corrida con el gap" if follow else ""))
        if model == "sqrt":
            for key, unit in (("A", "cm⁻¹eV⁻½"), ("B", "cm⁻¹eV½")):
                edit = NumberEdit(current.get(key, 0.0), 0.0)
                edit.valueChanged.connect(lambda v, k=key: (current.__setitem__(k, v), self._edited()))
                f.field(f"Coeficiente {key}", edit, unit)
        elif model == "material":
            def pick(name: str) -> None:
                current["name"] = name
                source.setText(optics.materials()[name])
                self._edited()

            f.choice("Material", [(m, m) for m in optics.materials()], current["name"], pick)
            source = f.note(optics.materials().get(current["name"], ""))
        elif model == "table":
            wl = current["wavelength_nm"]
            f.note(f"{len(wl)} puntos, de {min(wl):g} a {max(wl):g} nm")

    def _load_alpha(self) -> dict | None:
        path, _ = QFileDialog.getOpenFileName(self, "Tabla: longitud de onda (nm), α (1/cm) y, si se conoce, índice n", "",
                                              "Datos (*.txt *.csv *.dat *.abs);;Todos (*)")
        if not path:
            return None
        try:
            rows = [r for r in map(numbers, Path(path).read_text(encoding="utf-8", errors="replace").splitlines()) if len(r) > 1]
            columns = min(map(len, rows), default=0)
            a = np.array([r[:columns] for r in rows])
            if len(a) < 2 or (a[:, 0] <= 0).any() or (a[:, 1] < 0).any():
                raise ValueError("se necesitan al menos dos filas con longitud de onda positiva y α no negativa")
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "No se pudo leer la tabla", str(e))
            return None
        index = {"n": a[:, 2].tolist()} if columns > 2 and (a[:, 2] > 0).all() else {}
        return {"model": "table", "wavelength_nm": a[:, 0].tolist(), "alpha": a[:, 1].tolist(), **index}

    def _interface_form(self, i: int) -> Form:
        f = Form()
        a, b, face = self.device.layers[i].at(1.0), self.device.layers[i + 1].at(0.0), self.device.interfaces[i]
        title = QLabel(f"{a.name} / {b.name}")
        title.setObjectName("title")
        title.setWordWrap(True)
        f.full(title)
        dEc, dEv = a.chi - b.chi, (a.chi + a.Eg) - (b.chi + b.Eg)
        f.note(f"ΔEc = {dEc:+.3f} eV,  ΔEv = {dEv:+.3f} eV (derecha menos izquierda)")
        f.section("Defectos de interfaz")
        table = DefectTable(face.defects, "cm⁻²", "Energía sobre la banda de valencia más alta de los dos lados",
                            Defect("neutral", 1e10, 0.6, 1e-15, 1e-15))
        table.changed.connect(self._edited)
        f.full(table)
        self._tunnel_fields(f, face, (("tunnel", "A través de las barreras de esta unión",
                                       "Túnel dentro de una misma banda: picos entre materiales y capas de pocos nanómetros"),
                                      ("band_to_band", "De banda a banda (unión túnel)",
                                       "Entre la banda de valencia de un lado y la de conducción del otro, como en una celda tándem"),
                                      ("trap_tunnel", "Hacia los defectos de la interfaz",
                                       "Los capturan portadores de las dos bandas que no alcanzan a llegar hasta la interfaz")))
        return f

    def _tunnel_fields(self, f: Form, owner: Interface | Contact, options) -> None:
        f.section("Túnel")
        masses = Form()

        def store(attr: str, on: bool) -> None:
            setattr(owner, attr, on)
            masses.setHidden(not any(getattr(owner, key) for key, _, _ in options))
            self._edited()

        for attr, text, tip in options:
            f.check(text, getattr(owner, attr), lambda on, a=attr: store(a, on), tip)
        f.full(masses)
        masses.setHidden(not any(getattr(owner, key) for key, _, _ in options))
        tip = "En masas del electrón. En el túnel de banda a banda se usa la masa reducida de las dos"
        masses.number(owner, "mass_n", "Masa de túnel, electrones", "m₀", self._edited, tip=tip)
        masses.number(owner, "mass_p", "Masa de túnel, huecos", "m₀", self._edited, tip=tip)

    def _contact_form(self, side: str) -> Form:
        f, c = Form(), getattr(self.device, side)
        title = QLabel(f"Contacto {'izquierdo' if side == 'left' else 'derecho'}")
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
        self._tunnel_fields(f, c, (("tunnel", "A través de la barrera con el metal",
                                    "Hace óhmico un contacto con barrera si el semiconductor está muy dopado"),))
        f.section("Capas ópticas por fuera del contacto")
        f.note(("De afuera hacia la celda. " if side == "left" else "De la celda hacia afuera. ")
               + "Solo actúan sobre la luz: vidrio, antirreflejo, electrodo transparente o metal."
               + ("" if self.conditions.interference else " Para que cuenten, active «Calcular la reflexión y la interferencia» en Condiciones."))
        optical = OpticsTable(getattr(self.device, f"{side}_optics"))
        optical.changed.connect(self._edited)
        f.full(optical)
        return f

    def _lateral_form(self) -> Form:
        f, device = Form(), self.device
        title = QLabel("Dirección lateral")
        title.setObjectName("title")
        f.full(title)

        def turn(on: bool) -> None:
            if on:
                depth = sum(L.thickness_um for L in device.layers)
                device.lateral = getattr(device, "unused_lateral", None) or Lateral(float(f"{depth:.1g}"))
            else:
                device.unused_lateral, device.lateral = device.lateral, None  # por si se vuelve a marcar
            self._edited()
            self._refresh_editor()

        f.check("Simular en dos dimensiones", device.lateral is not None, turn,
                "La profundidad y una dirección lateral. Tarda bastante más que en una sola")
        lat = device.lateral
        if lat is None:
            f.note("Sirve para contactos que cubren solo una parte de la cara, bordes de grano y corriente a lo largo de las capas. "
                   "Todavía no admite túnel, iones móviles, capacitancia ni cálculos en el tiempo.")
            return f

        sketch = SectionView(device, self.conditions)

        def ch() -> None:
            sketch.update()
            self._edited()

        f.full(sketch)
        f.number(lat, "width_um", "Ancho", "µm", ch)
        f.note("Los dos lados son espejos: basta con medio periodo, por ejemplo desde el centro de un dedo metálico hasta la mitad de "
               "la distancia al siguiente. Las capas son iguales en todo el ancho.")
        for side, name in (("left", "izquierdo"), ("right", "derecho")):
            f.section(f"Contacto {name}")
            whole = f.note("Cubre toda la cara y deja pasar la luz.")
            table = SpanTable(lat, side)
            table.changed.connect(lambda spans=getattr(lat, side), w=whole: (w.setHidden(bool(spans)), ch()))
            whole.setHidden(bool(getattr(lat, side)))
            f.full(table)
        f.section("Recombinación donde no hay metal (0 = no hay)")
        for side, name in (("left", "Cara izquierda"), ("right", "Cara derecha")):
            surface = getattr(lat, f"{side}_surface")
            f.number(surface, "Sn", f"{name}, electrones", "cm/s", ch, tip="Velocidad de un nivel neutro a mitad del gap. Hacen falta las dos")
            f.number(surface, "Sp", f"{name}, huecos", "cm/s", ch, tip="Velocidad de un nivel neutro a mitad del gap. Hacen falta las dos")

        def change(action) -> None:
            action()
            ch()
            self._refresh_editor()

        for k, g in enumerate(lat.grains, 1):
            f.section(f"Borde de grano {k}")
            f.number(g, "at_um", "Posición a lo ancho", "µm", ch)
            f.number(g, "from_um", "Desde la profundidad", "µm", ch, tip="Contada desde la cara izquierda")
            f.number(g, "to_um", "Hasta la profundidad", "µm", ch, tip="Contada desde la cara izquierda")
            table = DefectTable(g.defects, "cm⁻²", "Energía sobre la banda de valencia de cada capa que cruza", self._grain_defect())
            table.changed.connect(ch)
            f.full(table)
            remove = QPushButton(f"Quitar el borde de grano {k}")
            remove.clicked.connect(lambda _, at=k - 1: change(lambda: lat.grains.pop(at)))
            f.full(remove)
        f.section("Otro borde de grano" if lat.grains else "Bordes de grano")
        more = QPushButton("Agregar borde de grano")
        more.clicked.connect(lambda _: change(lambda: lat.grains.append(self._new_grain())))
        f.full(more)
        return f

    def _absorber(self) -> tuple[Layer, float]:
        """La capa más gruesa y dónde empieza [um]."""
        layers = self.device.layers
        k = max(range(len(layers)), key=lambda k: layers[k].thickness_um)
        return layers[k], sum(L.thickness_um for L in layers[:k])

    def _grain_defect(self) -> Defect:
        return Defect("neutral", 1e12, round(0.5 * self._absorber()[0].Eg, 3), 1e-15, 1e-15)

    def _new_grain(self) -> Grain:
        """Cruza la capa más gruesa, en medio del ancho o del mayor espacio libre."""
        layer, start = self._absorber()
        stops = [0.0, *sorted(g.at_um for g in self.device.lateral.grains), self.device.lateral.width_um]
        a, b = max(zip(stops, stops[1:]), key=lambda gap: gap[1] - gap[0])
        return Grain(float(f"{0.5 * (a + b):.4g}"), start, start + layer.thickness_um, [self._grain_defect()])

    def _conditions_form(self) -> QWidget:
        f, c = Form(), self.conditions
        ch = self.changed.emit

        def store(attr: str, redraw: bool = False):
            return lambda value: (setattr(c, attr, value), redraw and self._rebuild_stack(), ch())

        def check(form: Form, attr: str, text: str, tip: str = "", redraw: bool = False) -> QCheckBox:
            box = QCheckBox(text)
            box.setChecked(getattr(c, attr))
            box.setToolTip(tip)
            box.toggled.connect(store(attr, redraw))
            form.full(box)
            return box

        def number(form: Form, attr: str, name: str, unit: str, minimum: float | None = 0.0, tip: str = "") -> NumberEdit:
            return form.number(c, attr, name, unit, ch, minimum, tip)

        number(f, "T", "Temperatura", "K")
        f.section("Iluminación")
        check(f, "illuminated", "Iluminar con el espectro AM1.5G", redraw=True)
        number(f, "suns", "Concentración", "soles")
        f.choice("La luz entra por la", (("left", "Izquierda"), ("right", "Derecha")), c.light_side, store("light_side", True))
        fringes = check(f, "interference", "Calcular la reflexión y la interferencia", redraw=True,
                        tip="Con el índice de refracción de cada capa y las capas ópticas de los contactos. Si no, la luz solo se atenúa")
        reflectance = number(f, "reflectance", "Reflectancia", "0 a 1", tip="Fracción de la luz que se refleja en la cara iluminada")
        reflectance.setEnabled(not c.interference)
        fringes.toggled.connect(lambda on: (reflectance.setEnabled(not on), self._selection[0] == "contact" and self._refresh_editor()))
        f.section("Curva J-V")
        number(f, "v_start", "Voltaje inicial", "V", None)
        number(f, "v_stop", "Voltaje final", "V", None)
        number(f, "v_step", "Paso", "V")
        check(f, "compute_dark", "Calcular también en oscuridad")
        f.section("Eficiencia cuántica")
        eqe = f.switch("Calcular la EQE", c.compute_qe, store("compute_qe"))
        number(eqe, "wl_start", "Desde", "nm")
        number(eqe, "wl_stop", "Hasta", "nm")
        number(eqe, "wl_step", "Paso", "nm")

        circuit = self._fold(f, "Resistencias externas", c.Rs > 0 or c.Rsh > 0)
        number(circuit, "Rs", "En serie, Rs", "Ω·cm²", tip="Rejilla, electrodos y cables. Los voltajes de las curvas son los de afuera")
        number(circuit, "Rsh", "En paralelo, Rsh", "Ω·cm²", tip="Fugas. 0 = no hay")

        physics = self._fold(f, "Modelos físicos", c.fermi_dirac or not c.ions_follow)
        check(physics, "fermi_dirac", "Estadística de Fermi-Dirac",
              "Para dopajes de más de 1e19 cm⁻³. Si no, se usa la de Boltzmann, como SCAPS-1D")
        check(physics, "ions_follow", "En la curva J-V, los iones se acomodan a cada voltaje",
              "Curva lenta, en estado estacionario. Si no, se quedan donde estaban en equilibrio, como en una medida muy rápida")

        capacitance = self._fold(f, "Capacitancia", c.compute_cv or c.compute_cf)
        cv = capacitance.switch("Según el voltaje (C-V)", c.compute_cv, store("compute_cv"))
        number(cv, "cv_start", "Voltaje inicial", "V", None)
        number(cv, "cv_stop", "Voltaje final", "V", None)
        number(cv, "cv_step", "Paso", "V")
        number(cv, "cv_frequency", "Frecuencia", "Hz")
        cf = capacitance.switch("Según la frecuencia (C-f)", c.compute_cf, store("compute_cf"))
        number(cf, "cf_voltage", "Voltaje", "V", None)
        number(cf, "cf_start", "Desde", "Hz")
        number(cf, "cf_stop", "Hasta", "Hz")
        check(capacitance, "capacitance_light", "Medirla con la luz encendida")

        time = self._fold(f, "En el tiempo", c.compute_scan or c.compute_decay)
        scan = time.switch("Curva J-V de ida y vuelta (histéresis)", c.compute_scan, store("compute_scan"),
                           "El voltaje baja desde el de espera y vuelve a subir")
        number(scan, "scan_rate", "Rapidez", "V/s")
        number(scan, "scan_from", "Voltaje de espera", "V", tip="La celda se estabiliza aquí antes de empezar")
        decay = time.switch("Decaimiento al apagar la luz", c.compute_decay, store("compute_decay"))
        decay.choice("Se sigue", ((True, "Voltaje (abierto)"), (False, "Corriente (corto)")), c.decay_open, store("decay_open"))
        number(decay, "decay_time", "Durante", "s")

        holder = QWidget()
        box = QVBoxLayout(holder)
        box.setContentsMargins(12, 12, 16, 12)
        box.addWidget(f)
        box.addStretch()
        return holder
