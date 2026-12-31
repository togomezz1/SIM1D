"""Controles reutilizables: campo numérico, formulario por secciones y tablas que editan listas del modelo."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QPushButton, QSizePolicy, QTableWidget, QVBoxLayout, QWidget)

from .. import optics
from ..model import LINEAR, Defect, Layer, OpticalLayer


def fmt(value: float) -> str:
    """Notación corta: 0.3, 1200, 1e+17 -> 1e17."""
    s = f"{value:.6g}" if value == 0 or 1e-3 <= abs(value) < 1e6 else f"{value:.5e}"
    if "e" in s:
        mantissa, exp = s.split("e")
        s = f"{mantissa.rstrip('0').rstrip('.') if '.' in mantissa else mantissa}e{int(exp)}"
    return s


class Elided(QLabel):
    """Etiqueta que recorta con «…» el texto que no cabe, en vez de ensanchar la ventana. El texto completo queda en la ayuda."""

    def __init__(self, text: str, mode: Qt.TextElideMode = Qt.TextElideMode.ElideRight):
        super().__init__(text)
        self._mode = mode
        self.setToolTip(text)

    def minimumSizeHint(self) -> QSize:
        return QSize(0, super().minimumSizeHint().height())

    def paintEvent(self, _event) -> None:
        text = self.fontMetrics().elidedText(self.text(), self._mode, self.width())
        if text != self.text() and len(text) < 5:
            return  # «P…» no dice nada: mejor el espacio en blanco
        painter = QPainter(self)
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.drawText(self.contentsRect(), self.alignment(), text)


class NumberEdit(QLineEdit):
    """Campo numérico que acepta notación científica y coma decimal."""

    valueChanged = Signal(float)

    def __init__(self, value: float = 0.0, minimum: float | None = None):
        super().__init__()
        self._value, self._minimum = float(value), minimum
        self.setText(fmt(self._value))
        self.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.editingFinished.connect(self._commit)
        self.textEdited.connect(lambda _: self._mark(self._parse() is None))

    def _parse(self) -> float | None:
        try:
            v = float(self.text().strip().replace(",", "."))
        except ValueError:
            return None
        if v != v or v in (float("inf"), float("-inf")) or (self._minimum is not None and v < self._minimum):
            return None
        return v

    def _mark(self, invalid: bool) -> None:
        self.setProperty("invalid", invalid)
        self.style().unpolish(self)
        self.style().polish(self)

    def _commit(self) -> None:
        v = self._parse()
        if v is None:  # texto no válido: se recupera el último valor bueno
            v = self._value
        self._mark(False)
        self.setText(fmt(v))
        if v != self._value:
            self._value = v
            self.valueChanged.emit(v)

    def value(self) -> float:
        return self._value

    def set_value(self, v: float) -> None:
        self._value = float(v)
        self._mark(False)
        self.setText(fmt(self._value))


class Form(QWidget):
    """Formulario de tres columnas: nombre, campo y unidad."""

    def __init__(self):
        super().__init__()
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(8)
        self._grid.setVerticalSpacing(6)
        self._grid.setColumnStretch(0, 1)
        self._row = 0

    def section(self, text: str) -> None:
        label = QLabel(text)
        label.setObjectName("section")
        label.setIndent(0)
        self.full(label)

    def full(self, widget: QWidget) -> None:
        self._grid.addWidget(widget, self._row, 0, 1, 3)
        self._row += 1

    def note(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("muted")
        label.setWordWrap(True)
        self.full(label)
        return label

    def fold(self, title: str, is_open: bool, remember=lambda on: None) -> "Form":
        """Sección que se pliega con un clic en su título. Devuelve el formulario de adentro."""
        head, inner = QPushButton(), Form()
        head.setObjectName("fold")
        head.setCheckable(True)

        def show(on: bool) -> None:
            head.setText(f"{'▾' if on else '▸'}  {title}")
            inner.setHidden(not on)

        head.toggled.connect(lambda on: (show(on), remember(on)))
        self.full(head)
        self.full(inner)
        head.setChecked(is_open)
        show(is_open)
        return inner

    def switch(self, text: str, on: bool, store, tip: str = "") -> "Form":
        """Casilla con un formulario debajo, que solo se ve si está marcada."""
        box, inner = QCheckBox(text), Form()
        box.setChecked(on)
        box.setToolTip(tip)
        self.full(box)
        self.full(inner)
        inner.setHidden(not on)
        box.toggled.connect(lambda on: (inner.setHidden(not on), store(on)))
        return inner

    def choice(self, name: str, options, current, store, tip: str = "") -> QComboBox:
        """Lista desplegable; `options` son pares (valor, texto)."""
        combo = QComboBox()
        for key, label in options:
            combo.addItem(label, key)
        combo.setCurrentIndex(max(combo.findData(current), 0))
        combo.activated.connect(lambda: store(combo.currentData()))
        self.field(name, combo, tip=tip)
        return combo

    def field(self, name: str, widget: QWidget, unit: str = "", tip: str = "") -> None:
        label = QLabel(name)
        label.setBuddy(widget)
        widget.setAccessibleName(f"{name} ({unit})" if unit else name)
        for w in (label, widget):
            w.setToolTip(tip)
        widget.setFixedWidth(150)
        self._grid.addWidget(label, self._row, 0)
        self._grid.addWidget(widget, self._row, 1)
        unit_label = QLabel(unit)
        unit_label.setObjectName("unit")
        unit_label.setFixedWidth(62)  # el mismo en todos, para que los formularios anidados queden alineados
        self._grid.addWidget(unit_label, self._row, 2)
        self._row += 1

    def number(self, obj, attr: str, name: str, unit: str, changed, minimum: float | None = 0.0, tip: str = "") -> NumberEdit:
        """Campo enlazado a obj.attr; llama a changed() al editarlo."""
        edit = NumberEdit(getattr(obj, attr), minimum)

        def store(v: float) -> None:
            setattr(obj, attr, v)
            changed()

        edit.valueChanged.connect(store)
        self.field(name, edit, unit, tip)
        return edit


class RowTable(QWidget):
    """Edita en el sitio una lista del modelo, con botones para agregar y quitar elementos."""

    changed = Signal()
    HEAD: tuple[str, ...] = ()
    FIXED: dict[int, int] = {}  # ancho en píxeles de las columnas que no se estiran
    ADD, REMOVE = "Agregar", "Quitar"
    LINES = 1  # renglones de cada elemento
    MINIMUM = 0  # elementos que no se pueden quitar

    def __init__(self, items: list):
        super().__init__()
        self._items = items
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        self._table = QTableWidget(0, len(self.HEAD) + 1)
        self._table.setHorizontalHeaderLabels([*self.HEAD, ""])
        self._table.verticalHeader().hide()
        self._table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)  # siempre cabe entera
        head = self._table.horizontalHeader()
        head.setMinimumSectionSize(20)
        head.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for column, width in {**self.FIXED, len(self.HEAD): 30}.items():
            head.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
            self._table.setColumnWidth(column, width)
        box.addWidget(self._table)
        add = QPushButton(self.ADD)
        add.clicked.connect(self._add)
        row = QHBoxLayout()
        row.addWidget(add)
        row.addStretch()
        box.addLayout(row)
        self._rebuild()

    def new(self):
        """El elemento que pone el botón de agregar."""
        raise NotImplementedError

    def fill(self, row: int, item) -> None:
        """Pone los controles de un elemento."""
        raise NotImplementedError

    def tips(self, **by_column: str) -> None:
        for column, text in by_column.items():
            self._table.horizontalHeaderItem(int(column[1:])).setToolTip(text)

    def number(self, row: int, column: int, value: float, store, minimum: float | None = 0.0) -> NumberEdit:
        edit = NumberEdit(value, minimum)
        edit.valueChanged.connect(lambda v: (store(v), self.changed.emit()))
        self._table.setCellWidget(row, column, edit)
        return edit

    def combo(self, options, current, store) -> QComboBox:
        combo = QComboBox()
        for key, label in options:
            combo.addItem(label, key)
        combo.setCurrentIndex(max(combo.findData(current), 0))
        combo.activated.connect(lambda: (store(combo.currentData()), self.changed.emit()))
        return combo

    def _add(self) -> None:
        self._items.append(self.new())
        self._rebuild()
        self.changed.emit()

    def _remove(self, i: int) -> None:
        del self._items[i]
        self._rebuild()
        self.changed.emit()

    def _rebuild(self) -> None:
        n = self.LINES * len(self._items)
        self._table.setRowCount(0)
        self._table.setRowCount(n)
        for i, item in enumerate(self._items):
            row = self.LINES * i
            self.fill(row, item)
            for line in range(self.LINES):
                self._table.setRowHeight(row + line, 32)
            if len(self._items) > self.MINIMUM:
                remove = QPushButton("×")
                remove.setToolTip(self.REMOVE)
                remove.setAccessibleName(f"{self.REMOVE} {i + 1}")
                remove.setStyleSheet("padding: 0; border: none;")
                remove.clicked.connect(lambda _, i=i: self._remove(i))
                self._table.setCellWidget(row, len(self.HEAD), remove)
        self._table.setVisible(bool(self._items))
        self._table.setFixedHeight(32 * n + self._table.horizontalHeader().sizeHint().height() + 2 * self._table.frameWidth())


class DefectTable(RowTable):
    """Defectos de una capa o de una interfaz. Cada uno ocupa dos renglones: el segundo dice cómo se reparten sus niveles."""

    TYPES = (("neutral", "Neutro"), ("donor", "Donor"), ("acceptor", "Aceptor"))
    SPREAD = (("single", "Un solo nivel"), ("uniform", "Niveles repartidos"), ("gauss", "Gaussiana"),
              ("cb_tail", "Cola hacia Ec"), ("vb_tail", "Cola hacia Ev"))
    WIDTH_TIP = ("Energía característica w. Niveles repartidos: ancho total. Gaussiana: exp(−((E − Et)/w)²). "
                 "Colas: exp(−|E − Et|/w), que empieza en Et y entra en el gap.")
    FIXED = {0: 88}
    ADD, REMOVE = "Agregar defecto", "Quitar este defecto"
    LINES = 2

    def __init__(self, defects: list[Defect], density_unit: str, et_tip: str, new_defect: Defect, graded: bool = False):
        self.HEAD = ("Tipo", f"Nt ({density_unit})", "Et (eV)", "σn (cm²)", "σp (cm²)")
        self._template, self._graded = new_defect, graded
        super().__init__(defects)
        self.tips(_1="Densidad total del defecto", _2=et_tip)

    def new(self) -> Defect:
        t = self._template
        return Defect(t.type, t.Nt, t.Et, t.sigma_n, t.sigma_p)

    def fill(self, row: int, d: Defect) -> None:
        put = lambda attr: lambda v: setattr(d, attr, v)
        self._table.setCellWidget(row, 0, self.combo(self.TYPES, d.type, put("type")))
        for column, attr in ((1, "Nt"), (2, "Et"), (3, "sigma_n"), (4, "sigma_p")):
            self.number(row, column, getattr(d, attr), put(attr))

        line = QWidget()
        box = QHBoxLayout(line)
        box.setContentsMargins(0, 0, 4, 0)
        box.setSpacing(6)
        spread = self.combo(self.SPREAD, d.distribution, put("distribution"))
        spread.setAccessibleName("Energía de los niveles")
        spread.setFixedWidth(150)
        spread.activated.connect(self._rebuild)
        box.addWidget(spread)

        def small(name: str, value: float, store, tip: str) -> None:
            label, edit = QLabel(name), NumberEdit(value, 0.0)
            label.setObjectName("badge")
            edit.setFixedWidth(62)
            edit.setAccessibleName(name)
            for w in (label, edit):
                w.setToolTip(tip)
            edit.valueChanged.connect(lambda v: (store(v), self.changed.emit()))
            box.addWidget(label)
            box.addWidget(edit)

        if d.distribution != "single":
            small("w (eV)", d.width, put("width"), self.WIDTH_TIP)
        if self._graded:
            small("Nt en y = 1", d.Nt if d.Nt_end is None else d.Nt_end, put("Nt_end"), "Densidad donde la composición es y = 1")
        box.addStretch()
        self._table.setSpan(row + 1, 0, 1, len(self.HEAD) + 1)
        self._table.setCellWidget(row + 1, 0, line)


class ProfileTable(RowTable):
    """Puntos (posición, composición) del perfil de una capa graduada."""

    HEAD = ("Posición (0 a 1)", "Composición, y")
    ADD, REMOVE = "Agregar punto", "Quitar este punto"
    MINIMUM = 2

    def __init__(self, points: list):
        super().__init__(points)
        self.tips(_0="0 es el borde izquierdo de la capa y 1, el derecho", _1="Entre dos puntos la composición cambia en línea recta")

    def new(self) -> list[float]:
        (x0, y0), (x1, y1) = self._items[-2:]
        return [0.5 * (x0 + x1), 0.5 * (y0 + y1)]

    def _add(self) -> None:
        super()._add()
        self._sort()

    def _sort(self) -> None:
        self._items.sort(key=lambda p: p[0])
        self._rebuild()

    def fill(self, row: int, point: list[float]) -> None:
        for column in (0, 1):
            edit = self.number(row, column, point[column], lambda v, c=column: point.__setitem__(c, v))
            if column == 0:
                edit.valueChanged.connect(lambda _: self._sort())


class OpticsTable(RowTable):
    """Capas que solo actúan sobre la luz."""

    HEAD = ("Nombre", "Material", "µm", "n", "k")
    FIXED = {1: 104, 2: 58, 3: 48, 4: 48}
    ADD, REMOVE = "Agregar capa óptica", "Quitar esta capa"

    def __init__(self, layers: list[OpticalLayer]):
        super().__init__(layers)
        self.tips(_2="Espesor", _3="Índice de refracción", _4="Coeficiente de extinción")

    def new(self) -> OpticalLayer:
        return OpticalLayer("Vidrio", 1000.0, "Vidrio")

    def fill(self, row: int, o: OpticalLayer) -> None:
        name = QLineEdit(o.name)
        name.setAccessibleName("Nombre de la capa óptica")
        name.editingFinished.connect(lambda: name.text() != o.name and (setattr(o, "name", name.text()), self.changed.emit()))
        self._table.setCellWidget(row, 0, name)

        def choose(material: str) -> None:
            if o.name in ("", o.material):  # sigue llamándose como su material
                o.name = material
            o.material = material

        combo = self.combo([("", "n y k fijos"), *((m, m) for m in optics.materials())], o.material, choose)
        combo.setToolTip(optics.materials().get(o.material, ""))
        combo.activated.connect(self._rebuild)
        self._table.setCellWidget(row, 1, combo)
        self.number(row, 2, o.thickness_um, lambda v: setattr(o, "thickness_um", v))
        for column, attr in ((3, "n"), (4, "k")):
            edit = self.number(row, column, getattr(o, attr), lambda v, a=attr: setattr(o, a, v))
            edit.setEnabled(not o.material)
            if o.material:
                edit.setText("–")


class GradingTable(QWidget):
    """Propiedades de los dos materiales puros entre los que cambia una capa graduada."""

    changed = Signal()
    ROWS = (("Eg", "Gap, Eg (eV)"), ("chi", "Afinidad, χ (eV)"), ("eps", "Permitividad, εr"), ("Nc", "Nc (cm⁻³)"),
            ("Nv", "Nv (cm⁻³)"), ("mu_n", "Movilidad, n (cm²/Vs)"), ("mu_p", "Movilidad, p (cm²/Vs)"), ("Nd", "Donores (cm⁻³)"),
            ("Na", "Aceptores (cm⁻³)"), ("tau_n", "τn (s)"), ("tau_p", "τp (s)"), ("B_rad", "Radiativa, B (cm³/s)"),
            ("Cn_auger", "Auger, Cn (cm⁶/s)"), ("Cp_auger", "Auger, Cp (cm⁶/s)"), ("vth_n", "Vel. térmica, n (cm/s)"),
            ("vth_p", "Vel. térmica, p (cm/s)"), ("refractive_index", "Índice de refracción"))

    def __init__(self, layer: Layer):
        super().__init__()
        self._layer = layer
        g = layer.grading
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(0, 1)
        for column, (text, tip) in enumerate((("", ""), ("y = 0", "El valor de la capa, que se edita arriba"),
                                              ("y = 1", "Valor en el otro material"),
                                              ("Curvatura", "Con curvatura b: P(y) = P₀(1 − y) + P₁y − b·y(1 − y)"))):
            label = QLabel(text)
            label.setObjectName("badge")
            label.setToolTip(tip)
            label.setAlignment(Qt.AlignmentFlag.AlignRight)
            grid.addWidget(label, 0, column)
        self._start: dict[str, QLabel] = {}
        self._end: dict[str, NumberEdit] = {}
        for row, (key, text) in enumerate(self.ROWS, 1):
            name, start = QLabel(text), QLabel()
            start.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            start.setObjectName("badge")
            start.setFixedWidth(64)
            end = NumberEdit(g.end.get(key, getattr(layer, key)), 0.0)
            end.setFixedWidth(76)
            end.setAccessibleName(f"{text} en y = 1")
            end.valueChanged.connect(lambda v, k=key: (g.end.__setitem__(k, v), self.changed.emit()))
            for column, w in ((0, name), (1, start), (2, end)):
                grid.addWidget(w, row, column)
            self._start[key], self._end[key] = start, end
            if key in LINEAR:
                bow = NumberEdit(g.bowing.get(key, 0.0), None)
                bow.setFixedWidth(62)
                bow.setAccessibleName(f"{text}, curvatura")
                bow.valueChanged.connect(lambda v, k=key: (g.bowing.__setitem__(k, v), self.changed.emit()))
                grid.addWidget(bow, row, 3)
        self.refresh()

    def refresh(self) -> None:
        """Vuelve a leer los valores de la capa. Lo que no se ha cambiado en y = 1 los sigue."""
        for key, label in self._start.items():
            value = getattr(self._layer, key)
            label.setText(fmt(value))
            if key not in self._layer.grading.end:
                self._end[key].set_value(value)


def card() -> tuple[QFrame, QVBoxLayout]:
    f = QFrame()
    f.setObjectName("card")
    box = QVBoxLayout(f)
    box.setContentsMargins(14, 12, 14, 12)
    return f, box
