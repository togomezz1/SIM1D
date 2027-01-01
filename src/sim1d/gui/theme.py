"""Colores y estilo de la interfaz, en versión clara y oscura.

Las gráficas usan siempre el mismo color para lo mismo: azul = electrones,
naranja = huecos. La paleta está verificada para daltonismo en ambos modos.

En los mapas, una magnitud va en un solo tono, del más cercano al fondo al más
lejano. Lo que tiene signo va de azul a rojo, con gris en cero.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QGuiApplication, QPalette
from PySide6.QtWidgets import QApplication


@dataclass(frozen=True)
class Theme:
    dark: bool
    page: str
    surface: str
    raised: str
    border: str
    text: str
    muted: str
    accent: str
    accent_text: str
    grid: str
    band: str       # sombreado alterno de capas en las gráficas
    electrons: str
    holes: str
    series: tuple[str, ...]
    danger: str
    warn_bg: str


LIGHT = Theme(False, "#f4f5f7", "#ffffff", "#f8f9fb", "#dcdfe4", "#191919", "#5f6368", "#1f6fd0", "#ffffff",
              "#ebecef", "#f3f5f8", "#257de0", "#f47230",
              ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"), "#c62f30", "#fff4d6")
DARK = Theme(True, "#111112", "#191919", "#212123", "#343437", "#efefef", "#a3a3a6", "#338ced", "#ffffff",
             "#2a2a2c", "#212124", "#338ced", "#e76624",
             ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"), "#eb6263", "#3b3118")


# De claro a oscuro. Las tres tienen la misma claridad en cada paso.
RAMPS = {
    "blue": ("#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"),
    "orange": ("#fbd8c9", "#f5c6b1", "#f3b397", "#ed9f7d", "#e88b62", "#e17746", "#dd6019", "#cc5303", "#b94a03", "#a84200", "#953a00", "#803100", "#6b2801"),
    "red": ("#ffd5d1", "#fdc0bb", "#fcaca5", "#f7958e", "#f47f78", "#ee6762", "#eb4949", "#dd363a", "#c92d33", "#ba2129", "#a71420", "#920b19", "#7a0913"),
}


@lru_cache
def colormap(name: str, dark: bool) -> LinearSegmentedColormap:
    """Colores de un mapa: "blue", "orange" o, para lo que tiene signo, "signed"."""
    step = -1 if dark else 1
    if name != "signed":
        return LinearSegmentedColormap.from_list(name, RAMPS[name][::step])
    arm = slice(1, 11)  # sin los extremos: el cero es gris y no debe confundirse con ellos
    negative, positive = RAMPS["blue"][arm][::step], RAMPS["red"][arm][::step]
    return LinearSegmentedColormap.from_list(name, [*negative[::-1], "#383838" if dark else "#efefef", *positive])


def current() -> Theme:
    return DARK if QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark else LIGHT


def tint(color: str, alpha: float) -> str:
    """Color translúcido en la sintaxis de las hojas de estilo de Qt."""
    c = QColor(color)
    return f"rgba({c.red()}, {c.green()}, {c.blue()}, {alpha})"


def mix(color: str, background: str, share: float) -> str:
    """Color opaco: `share` de `color` sobre el fondo."""
    a, b = QColor(color), QColor(background)
    return QColor(*(round(share * x + (1 - share) * y) for x, y in zip(a.getRgb()[:3], b.getRgb()[:3]))).name()


def apply(app: QApplication, t: Theme) -> None:
    app.setStyle("Fusion")
    p = QPalette()
    for role, color in ((QPalette.ColorRole.Window, t.page), (QPalette.ColorRole.Base, t.surface),
                        (QPalette.ColorRole.AlternateBase, t.raised), (QPalette.ColorRole.Button, t.surface),
                        (QPalette.ColorRole.WindowText, t.text), (QPalette.ColorRole.Text, t.text),
                        (QPalette.ColorRole.ButtonText, t.text), (QPalette.ColorRole.PlaceholderText, t.muted),
                        (QPalette.ColorRole.Highlight, t.accent), (QPalette.ColorRole.HighlightedText, t.accent_text),
                        (QPalette.ColorRole.ToolTipBase, t.raised), (QPalette.ColorRole.ToolTipText, t.text)):
        p.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText, QPalette.ColorRole.WindowText):
        p.setColor(QPalette.ColorGroup.Disabled, role, QColor(t.muted))
    app.setPalette(p)
    app.setStyleSheet(QSS.format(icons=(Path(__file__).parent / "icons").as_posix(), **t.__dict__))
    mpl.rcParams.update({
        "figure.facecolor": t.surface, "axes.facecolor": t.surface, "savefig.facecolor": t.surface,
        "savefig.dpi": 300,  # el PNG que se guarda sirve para imprimir, sin importar el tamaño de la ventana
        "axes.edgecolor": t.border, "axes.labelcolor": t.muted, "text.color": t.text,
        "xtick.color": t.muted, "ytick.color": t.muted, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.labelsize": 10, "font.size": 10, "axes.grid": True, "grid.color": t.grid, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.fontsize": 9, "axes.formatter.useoffset": False,
    })


QSS = """
QWidget {{ font-size: 13px; }}
QToolBar {{ background: {surface}; border: none; border-bottom: 1px solid {border}; padding: 6px 10px; spacing: 6px; }}
QStatusBar {{ background: {surface}; border-top: 1px solid {border}; color: {muted}; }}
QSplitter::handle {{ background: {border}; }}
QFrame#card {{ background: {surface}; border: 1px solid {border}; border-radius: 8px; }}
QLabel#muted, QLabel#unit {{ color: {muted}; }}
QLabel#unit {{ font-size: 12px; }}
QLabel#section {{ color: {muted}; font-weight: 600; font-size: 12px; padding-top: 10px; }}
QPushButton#fold {{ text-align: left; color: {muted}; font-weight: 600; font-size: 12px; padding: 5px 2px; margin-top: 6px; background: transparent; border: 1px solid transparent; border-radius: 5px; }}
QPushButton#fold:hover {{ color: {text}; }}
QPushButton#fold:focus {{ border-color: {accent}; }}
QLabel#title {{ font-size: 15px; font-weight: 600; }}
QLabel#metric {{ font-size: 24px; font-weight: 600; }}
QLabel#notice {{ background: {warn_bg}; color: {text}; border-radius: 6px; padding: 8px 10px; }}
QLabel#badge {{ color: {muted}; font-size: 12px; }}
QPushButton, QToolButton {{ background: {surface}; border: 1px solid {border}; border-radius: 6px; padding: 5px 12px; color: {text}; }}
QToolButton {{ padding: 5px 9px; }}
QPushButton:hover, QToolButton:hover {{ background: {raised}; border-color: {muted}; }}
QPushButton:focus, QToolButton:focus {{ border-color: {accent}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {muted}; background: {page}; }}
QPushButton#primary {{ background: {accent}; border-color: {accent}; color: {accent_text}; font-weight: 600; padding: 6px 18px; }}
QPushButton#primary:disabled {{ background: {border}; border-color: {border}; color: {muted}; }}
QToolButton::menu-indicator {{ image: none; }}
QPushButton#row {{ text-align: left; border-radius: 6px; padding: 0; background: {surface}; }}
QPushButton#row:checked {{ border: 2px solid {accent}; }}
QPushButton#iface {{ text-align: left; border: 1px solid transparent; border-radius: 5px; padding: 1px 12px; color: {muted}; background: transparent; font-size: 12px; }}
QPushButton#iface:hover {{ background: {raised}; }}
QPushButton#iface:checked {{ border: 2px solid {accent}; color: {text}; }}
QLineEdit, QComboBox {{ background: {surface}; border: 1px solid {border}; border-radius: 5px; padding: 4px 7px; color: {text}; selection-background-color: {accent}; }}
QLineEdit:focus, QComboBox:focus {{ border-color: {accent}; }}
QLineEdit[invalid="true"] {{ border-color: {danger}; }}
QLineEdit:disabled, QComboBox:disabled {{ color: {muted}; background: {page}; }}
QComboBox {{ padding-right: 2px; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox::down-arrow {{ image: url("{icons}/chevron.svg"); width: 12px; height: 12px; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 14px; height: 14px; border: 1px solid {muted}; border-radius: 4px; background: {surface}; }}
QCheckBox::indicator:checked {{ background: {accent}; border-color: {accent}; image: url("{icons}/check.svg"); }}
QCheckBox:focus {{ color: {accent}; }}
QSlider::groove:horizontal {{ height: 4px; background: {border}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; background: {accent}; }}
QSlider::handle:horizontal:focus {{ border: 2px solid {text}; width: 12px; height: 12px; margin: -6px 0; border-radius: 8px; }}
QSlider::handle:horizontal:disabled, QSlider::sub-page:horizontal:disabled {{ background: {muted}; }}
QScrollBar:vertical {{ width: 10px; background: transparent; margin: 0; }}
QScrollBar::handle:vertical {{ background: {border}; border-radius: 4px; min-height: 30px; margin: 0 1px; }}
QScrollBar::handle:vertical:hover {{ background: {muted}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ height: 0; background: transparent; }}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ background: transparent; color: {muted}; padding: 8px 10px; border: none; border-bottom: 2px solid transparent; }}
QTabBar::tab:hover {{ color: {text}; }}
QTabBar::tab:selected {{ color: {text}; border-bottom: 2px solid {accent}; font-weight: 600; }}
QTabBar::scroller {{ width: 52px; }}
QTabBar QToolButton {{ padding: 0; border: none; background: {surface}; }}
QTabBar QToolButton::left-arrow {{ image: url("{icons}/left.svg"); width: 14px; height: 14px; }}
QTabBar QToolButton::right-arrow {{ image: url("{icons}/right.svg"); width: 14px; height: 14px; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
QTableWidget {{ background: {surface}; border: 1px solid {border}; border-radius: 6px; gridline-color: {border}; }}
QHeaderView::section {{ background: {raised}; color: {muted}; border: none; border-bottom: 1px solid {border}; padding: 4px 6px; font-size: 12px; }}
QProgressBar {{ background: {border}; border: none; border-radius: 3px; max-height: 6px; }}
QProgressBar::chunk {{ background: {accent}; border-radius: 3px; }}
"""
