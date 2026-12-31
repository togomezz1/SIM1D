"""Controles reutilizables: campo numérico, tabla de defectos, formulario por secciones."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (QComboBox, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QPushButton, QSizePolicy, QTableWidget, QVBoxLayout, QWidget)

from ..model import Defect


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
        unit_label.setMinimumWidth(52)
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


class DefectTable(QWidget):
    """Edita en el sitio una lista de defectos."""

    changed = Signal()
    TYPES = (("neutral", "Neutro"), ("donor", "Donor"), ("acceptor", "Aceptor"))

    def __init__(self, defects: list[Defect], density_unit: str, et_tip: str, new_defect: Defect):
        super().__init__()
        self._defects, self._template = defects, new_defect
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        self._table = QTableWidget(0, 6)
        self._table.setHorizontalHeaderLabels(["Tipo", f"Nt ({density_unit})", "Et (eV)", "σn (cm²)", "σp (cm²)", ""])
        self._table.horizontalHeaderItem(2).setToolTip(et_tip)
        self._table.verticalHeader().hide()
        head = self._table.horizontalHeader()
        head.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        head.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        head.setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)
        self._table.setColumnWidth(0, 88)
        self._table.setColumnWidth(5, 30)
        box.addWidget(self._table)
        add = QPushButton("Agregar defecto")
        add.clicked.connect(self._add)
        row = QHBoxLayout()
        row.addWidget(add)
        row.addStretch()
        box.addLayout(row)
        self._rebuild()

    def _add(self) -> None:
        t = self._template
        self._defects.append(Defect(t.type, t.Nt, t.Et, t.sigma_n, t.sigma_p))
        self._rebuild()
        self.changed.emit()

    def _remove(self, i: int) -> None:
        del self._defects[i]
        self._rebuild()
        self.changed.emit()

    def _rebuild(self) -> None:
        self._table.setRowCount(0)
        self._table.setRowCount(len(self._defects))
        for i, d in enumerate(self._defects):
            combo = QComboBox()
            for key, label in self.TYPES:
                combo.addItem(label, key)
            combo.setCurrentIndex(combo.findData(d.type))
            combo.activated.connect(lambda _, d=d, c=combo: (setattr(d, "type", c.currentData()), self.changed.emit()))
            self._table.setCellWidget(i, 0, combo)
            for col, attr in ((1, "Nt"), (2, "Et"), (3, "sigma_n"), (4, "sigma_p")):
                edit = NumberEdit(getattr(d, attr), 0.0)
                edit.valueChanged.connect(lambda v, d=d, a=attr: (setattr(d, a, v), self.changed.emit()))
                self._table.setCellWidget(i, col, edit)
            remove = QPushButton("×")
            remove.setToolTip("Quitar este defecto")
            remove.setAccessibleName(f"Quitar defecto {i + 1}")
            remove.setStyleSheet("padding: 0; border: none;")
            remove.clicked.connect(lambda _, i=i: self._remove(i))
            self._table.setCellWidget(i, 5, remove)
            self._table.setRowHeight(i, 32)
        self._table.setVisible(bool(self._defects))
        self._table.setFixedHeight(32 * len(self._defects) + 30)


def card() -> tuple[QFrame, QVBoxLayout]:
    f = QFrame()
    f.setObjectName("card")
    box = QVBoxLayout(f)
    box.setContentsMargins(14, 12, 14, 12)
    return f, box
