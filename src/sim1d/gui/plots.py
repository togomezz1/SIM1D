"""Gráficas de resultados. Cada una sabe dibujarse, leer valores con el cursor y exportarse a CSV."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from contourpy import contour_generator
from matplotlib import rcParams
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, Normalize, SymLogNorm
from matplotlib.figure import Figure
from matplotlib.image import NonUniformImage
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.patheffects import withStroke
from matplotlib.text import Text
from matplotlib.transforms import IdentityTransform
from PySide6.QtCore import QSize, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QVBoxLayout, QWidget

from ..model import Conditions, Device
from ..simulation import Result
from . import theme
from .widgets import CONTACTS, fmt


class Toolbar(NavigationToolbar2QT):
    toolitems = [t for t in NavigationToolbar2QT.toolitems if t[0] in ("Home", "Pan", "Zoom", "Save")]
    TIPS = {"home": "Ver todo", "pan": "Mover la gráfica", "zoom": "Ampliar un recuadro", "save_figure": "Guardar la gráfica"}
    FORMATS = {"PNG (*.png)": "png", "PDF (*.pdf)": "pdf", "SVG (*.svg)": "svg"}

    def __init__(self, canvas, parent):
        super().__init__(canvas, parent, coordinates=False)
        self.setIconSize(QSize(18, 18))
        for key, action in self._actions.items():
            action.setToolTip(self.TIPS.get(key, ""))
        self.restyle()

    def restyle(self) -> None:
        # Fondo opaco: matplotlib elige iconos claros u oscuros según el color de fondo.
        bg = theme.current().surface
        self.setStyleSheet(f"QToolBar {{ border: none; padding: 0; background: {bg}; }}"
                           f"QToolButton {{ border: none; padding: 4px; background: {bg}; }}")

    def save_figure(self, *args) -> None:
        """En vez del diálogo de Matplotlib, que está en inglés y ofrece formatos que no siempre se pueden guardar."""
        folder = Path(rcParams["savefig.directory"]).expanduser()  # la última que se usó
        dialog = QFileDialog(self, "Guardar la gráfica", str(folder), ";;".join(self.FORMATS))
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix("png")
        dialog.filterSelected.connect(lambda kind: dialog.setDefaultSuffix(self.FORMATS[kind]))
        dialog.selectFile(self.parent().title)
        if not dialog.exec():
            return
        path = Path(dialog.selectedFiles()[0])
        if path.suffix[1:].lower() not in self.FORMATS.values():  # «celda de 0.5 um» no tiene extensión
            path = path.with_name(f"{path.name}.{dialog.defaultSuffix()}")
        try:
            self.canvas.figure.savefig(path)
            rcParams["savefig.directory"] = str(path.parent)
        except OSError as e:
            QMessageBox.warning(self, "No se pudo guardar", str(e))


@dataclass(frozen=True)
class Cut:
    """Línea por donde se corta un resultado en dos dimensiones, dada por los nodos de la malla."""

    across: bool  # a lo ancho, a la profundidad del nodo i; si no, en profundidad, en el nodo lateral j
    i: int
    j: int

    def of(self, p: dict) -> dict:
        """Los perfiles a lo largo de la línea, con los mismos nombres que en una dimensión. El campo y las corrientes son
        los que van en su dirección."""
        line = {k: v[self.i] if self.across else v[:, self.j] for k, v in p.items() if v.ndim == 2}
        if self.across:
            line.update({k: line[f"{k}_y"] for k in ("field", "Jn", "Jp")})
        return {**line, "x": p["y"] if self.across else p["x"], "ions": np.zeros(len(line["n"]))}


class PlotTab(QWidget):
    """Base: lienzo de matplotlib con barra de herramientas y lectura con el cursor."""

    title = ""
    uses_voltage = False   # True si depende del voltaje elegido en el deslizador
    empty_text = "Aún no hay resultados. Pulse Simular."

    def __init__(self):
        super().__init__()
        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumSize(320, 240)
        self.readout = QLabel(" ")
        self.readout.setObjectName("muted")
        self.toolbar = Toolbar(self.canvas, self)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.readout, 1)
        top.addWidget(self.toolbar)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 4, 0, 0)
        box.setSpacing(2)
        box.addLayout(top)
        box.addWidget(self.canvas, 1)
        self._cursors: list = []
        self._series: tuple[np.ndarray, str, list[tuple[str, np.ndarray, str]]] | None = None
        self.canvas.mpl_connect("motion_notify_event", self._hover)
        self.canvas.mpl_connect("axes_leave_event", lambda _: self._leave())
        self.result: Result | None = None
        self.profile_key: float | None = None  # None = equilibrio
        self.cut: Cut | None = None  # solo en dos dimensiones

    # --- para las subclases
    @staticmethod
    def wanted(device: Device, cond: Conditions) -> bool:
        """False para no mostrar la pestaña: nadie ha pedido ese cálculo."""
        return True

    def draw(self, ax) -> str | None:
        """Dibuja en ax. Devuelve un texto si no hay nada que mostrar."""
        raise NotImplementedError

    def below(self, ax, name: str):
        """Otra gráfica debajo de ax, con el mismo eje horizontal, que pasa a llamarse `name`."""
        grid = ax.get_subplotspec().subgridspec(2, 1)
        ax.set_subplotspec(grid[0])
        other = self.figure.add_subplot(grid[1], sharex=ax)
        ax.tick_params(labelbottom=False)
        other.set_xlabel(name)
        return other

    def table(self) -> tuple[list[str], np.ndarray] | None:
        """Encabezados y columnas para exportar."""
        return None

    # --- comunes
    def show_result(self, result: Result | None, profile_key: float | None, expanded: bool, cut: Cut | None = None) -> None:
        self.result, self.profile_key, self.expanded, self.cut = result, profile_key, expanded, cut
        self.figure.clear()
        self._cursors, self._series = [], None
        self.readout.setText(" ")
        ax = self.figure.add_subplot()
        message = self.empty_text if result is None else self.draw(ax)
        if message:
            self.figure.clear()
            self.figure.text(0.5, 0.5, message, ha="center", va="center", color=theme.current().muted, fontsize=11)
            self._series = None
        else:
            self._cursors = self.cursors()
        self.toolbar.update()
        self.canvas.draw_idle()

    def cursors(self) -> list:
        return [a.axvline(np.nan, color=theme.current().muted, lw=0.8) for a in self.figure.axes]

    def readable(self, x, x_format: str, series) -> None:
        """Registra las curvas que se leen con el cursor: (nombre, valores, formato)."""
        self._series = (np.asarray(x), x_format, series)

    def _hover(self, event) -> None:
        if self._series is None or not self._cursors or event.inaxes is None:
            return
        x, x_format, series = self._series
        i = int(np.argmin(np.abs(x - event.xdata)))
        for cursor in self._cursors:
            cursor.set_xdata([x[i], x[i]])
        self.readout.setText(self._x_text(i, x[i], x_format) + "".join(
            f"     {name} = {format(v[i], fm)}" for name, v, fm in series if i < len(v)))
        self.canvas.draw_idle()

    def _x_text(self, i: int, x: float, x_format: str) -> str:
        return x_format.format(x)

    def _leave(self) -> None:
        if self._cursors:
            for cursor in self._cursors:
                cursor.set_xdata([np.nan, np.nan])
            self.readout.setText(" ")
            self.canvas.draw_idle()


class JVTab(PlotTab):
    title = "Curva J-V"

    def draw(self, ax):
        t, r = theme.current(), self.result
        ax.axhline(0, color=t.muted, lw=0.8)
        ax.axvline(0, color=t.muted, lw=0.8)
        series = []
        ylim = None
        if r.J_light is not None and len(r.J_light):
            V = r.V[:len(r.J_light)]
            ax.plot(V, r.J_light, color=t.series[0], label="Con luz")
            series.append(("J con luz", r.J_light, ".3f"))
            j0 = abs(r.J_light[0]) or 1.0
            ylim = (-1.15 * j0, 0.5 * j0)
            if r.metrics:
                m = r.metrics
                ax.plot([m.Vmp], [-m.Jmp], "o", ms=8, color=t.series[0], mec=t.surface, mew=2, clip_on=False)
                ax.annotate(f"Máxima potencia\n{m.Vmp:.3f} V, {m.Vmp * m.Jmp:.2f} mW/cm²", (m.Vmp, -m.Jmp),
                            xytext=(-14, 14), textcoords="offset points", ha="right", color=t.text, fontsize=9)
        if r.J_dark is not None and len(r.J_dark):
            ax.plot(r.V[:len(r.J_dark)], r.J_dark, color=t.muted, ls=(0, (5, 3)), label="Oscuridad")
            series.append(("J en oscuridad", r.J_dark, ".4g"))
        if not series:
            return "No se calculó ninguna curva J-V."
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_xlim(r.V[0], r.V[-1])
        ax.set_xlabel("Voltaje (V)")
        ax.set_ylabel("Densidad de corriente (mA/cm²)")
        if len(series) > 1:
            ax.legend(loc="upper left")
        self.readable(r.V, "V = {:.3f} V", series)

    def table(self):
        r = self.result
        head, cols = ["V [V]"], [r.V]
        for name, J in (("J con luz [mA/cm2]", r.J_light), ("J oscuridad [mA/cm2]", r.J_dark)):
            if J is not None:
                head.append(name)
                cols.append(np.concatenate([J, np.full(len(r.V) - len(J), np.nan)]))
        return head, np.column_stack(cols)


class DarkTab(PlotTab):
    title = "J oscura"

    def draw(self, ax):
        t, r = theme.current(), self.result
        if r.J_dark is None or not (np.abs(r.J_dark) > 0).any():
            return "Active «Calcular también en oscuridad» en Condiciones."
        V, J = r.V[:len(r.J_dark)], np.abs(r.J_dark)
        ax.semilogy(V, np.where(J > 1e-25, J, np.nan), color=t.series[0])
        ax.set_xlabel("Voltaje (V)")
        ax.set_ylabel("|J| en oscuridad (mA/cm²)")
        self.readable(V, "V = {:.3f} V", [("|J|", J, ".4g")])

    def table(self):
        return JVTab.table(self)


class LayerName(Text):
    """Nombre de una capa encima de su franja. Se recorta con «…» si no cabe y, al ampliar, sigue a la parte visible."""

    def __init__(self, ax, start: float, end: float, name: str, color):
        super().__init__(0, 0, name, ha="center", va="bottom", fontsize=9, color=color, parse_math=False)
        self._band, self._name = (start, end), name
        self.set_in_layout(False)  # un nombre largo no debe encoger la gráfica
        ax.add_artist(self)
        self.set_transform(IdentityTransform())
        self.set_clip_on(False)

    def draw(self, renderer) -> None:
        box, x_axis = self.axes.bbox, self.axes.get_xaxis_transform()
        left, right = (min(max(x_axis.transform((x, 0))[0], box.x0), box.x1) for x in self._band)
        room, text = right - left - renderer.points_to_pixels(4), self._name

        def width(s: str) -> float:
            return renderer.get_text_width_height_descent(s, self.get_fontproperties(), ismath=False)[0]

        while width(text) > room and len(text) > 1:
            text = text.rstrip("…")[:-1].rstrip() + "…"
        fits = text == self._name or len(text) > 3
        self.set_text(text if fits and width(text) <= room else "")
        self.set_position(((left + right) / 2, box.y1 + renderer.points_to_pixels(3)))
        super().draw(renderer)


def layer_edges(device: Device) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum([L.thickness_um for L in device.layers])])


def nodes_by_layer(device: Device, x: np.ndarray) -> list[np.ndarray]:
    """Los nodos de cada capa, contando los de sus bordes. De los nodos dobles de una interfaz, cada capa tiene el suyo."""
    edges, out = layer_edges(device), []
    for k in range(len(edges) - 1):
        idx = np.flatnonzero((x >= edges[k] - 1e-9) & (x <= edges[k + 1] + 1e-9))
        if k > 0 and len(idx) > 1 and x[idx[0]] == x[idx[1]]:
            idx = idx[1:]
        if k < len(edges) - 2 and len(idx) > 1 and x[idx[-1]] == x[idx[-2]]:
            idx = idx[:-1]
        out.append(idx)
    return out


def depth_axis(ax, device: Device, x: np.ndarray, expanded: bool, color: str) -> tuple[np.ndarray, np.ndarray]:
    """Pone la profundidad en el eje horizontal, con los nombres de las capas encima. Devuelve dónde queda cada nodo de `x`
    [um] y dónde, cada borde de capa.

    Con `expanded` cada capa ocupa el mismo ancho y dentro de ella se avanza por nodo de malla: se ven a la vez una ventana
    de 25 nm y una oblea de 180 µm.
    """
    edges = layer_edges(device)
    if expanded:
        X = np.empty_like(x)
        for k, idx in enumerate(nodes_by_layer(device, x)):
            X[idx] = k + np.linspace(0, 1, len(idx))
        shown = np.arange(len(edges), dtype=float)
        # Caben unos 14 números: con más capas se rotula una de cada tantas, y siempre la última.
        keep = np.arange(0, len(edges), -(-len(edges) // 14))
        keep[-1] = len(edges) - 1
        ax.set_xticks(shown[keep], [f"{e:.4g}" for e in edges[keep]])
        ax.set_xlabel("Posición en los bordes de capa (µm); escala expandida")
    else:
        X, shown = x, edges
        ax.set_xlabel("Posición (µm)")
    ax.set_title(" ", fontsize=9)  # reserva el renglón de los nombres
    for k, L in enumerate(device.layers):
        LayerName(ax, shown[k], shown[k + 1], L.name, color)
    ax.set_xlim(shown[0], shown[-1])
    return X, shown


class ProfileTab(PlotTab):
    """Magnitudes en función de la posición, con las capas marcadas al fondo."""

    uses_voltage = True

    def profile(self) -> dict | None:
        r = self.result
        p = r.equilibrium if self.profile_key is None else r.profiles.get(self.profile_key)
        return p if p is None or self.cut is None else self.cut.of(p)

    def draw(self, ax):
        p = self.profile()
        if p is None:
            return "No hay solución para este voltaje."
        t, device = theme.current(), self.result.device
        self._at = p["x"] * 1e4
        if self.cut is not None and self.cut.across:
            X = self._across(ax, t)
        else:
            X, shown = depth_axis(ax, device, self._at, self.expanded, t.muted)
            for k in range(1, len(device.layers), 2):
                ax.axvspan(shown[k], shown[k + 1], color=t.band, lw=0, zorder=0)
        ax.grid(axis="x", visible=False)
        return self.curves(ax, X, p, t)

    def _across(self, ax, t) -> np.ndarray:
        """El ancho en el eje horizontal, con los contactos de la cara más cercana y los bordes de grano que cruza el corte."""
        r, lat = self.result, self.result.device.lateral
        x, depth = r.equilibrium["x"][self.cut.i] * 1e4, layer_edges(r.device)[-1]
        near = "left" if x < 0.5 * depth else "right"
        ax.set_title(" ", fontsize=9)
        for side, s, face in lat.spans():
            if face == near:
                ax.axvspan(s.from_um, s.to_um, color=t.band, lw=0, zorder=0)
                LayerName(ax, s.from_um, s.to_um, f"Contacto {'izquierdo' if side == 'left' else 'derecho'}", t.muted)
        for g in lat.grains:
            if g.from_um <= x <= g.to_um:
                ax.axvline(g.at_um, color=t.muted, lw=0.8, ls=(0, (2, 2)), zorder=0)
        ax.set_xlabel("Posición a lo ancho (µm)")
        ax.set_xlim(0, lat.width_um)
        return self._at

    def _x_text(self, i, x, x_format):
        return f"{'y' if self.cut is not None and self.cut.across else 'x'} = {self._at[i]:.4g} µm"

    def curves(self, ax, x, p, t) -> str | None:
        raise NotImplementedError

    COLUMNS: tuple[tuple[str, str], ...] = ()

    def table(self):
        p = self.profile()
        if p is None:
            return None
        across = self.cut is not None and self.cut.across
        return ["y [um]" if across else "x [um]"] + [h for h, _ in self.COLUMNS], np.column_stack([p["x"] * 1e4] + [p[k] for _, k in self.COLUMNS])


class BandsTab(ProfileTab):
    title = "Bandas"
    COLUMNS = (("Ec [eV]", "Ec"), ("Ev [eV]", "Ev"), ("EFn [eV]", "EFn"), ("EFp [eV]", "EFp"))

    def curves(self, ax, x, p, t):
        dash = (0, (4, 2.5))
        ax.plot(x, p["Ec"], color=t.electrons, label="Ec")
        ax.plot(x, p["EFn"], color=t.electrons, ls=dash, lw=1.6, label="EFn")
        ax.plot(x, p["EFp"], color=t.holes, ls=dash, lw=1.6, label="EFp")
        ax.plot(x, p["Ev"], color=t.holes, label="Ev")
        ax.set_ylabel("Energía (eV)")
        self.figure.legend(loc="outside lower center", ncol=4)
        self.readable(x, "", [(k, p[k], ".3f") for k in ("Ec", "EFn", "EFp", "Ev")])


class CarriersTab(ProfileTab):
    title = "Portadores"
    COLUMNS = (("n [cm-3]", "n"), ("p [cm-3]", "p"), ("iones [cm-3]", "ions"), ("carga/q [cm-3]", "rho"),
               ("campo [V/cm]", "field"))

    def curves(self, ax, x, p, t):
        ax.semilogy(x, p["n"], color=t.electrons, label="Electrones, n")
        ax.semilogy(x, p["p"], color=t.holes, label="Huecos, p")
        shown = [("n", p["n"], ".3g"), ("p", p["p"], ".3g")]
        if (p["ions"] > 0).any():
            ax.semilogy(x, np.where(p["ions"] > 0, p["ions"], np.nan), color=t.series[2], label="Iones móviles")
            shown.append(("iones", p["ions"], ".3g"))
        top = max(v.max() for _, v, _ in shown)
        ax.set_ylim(max(min(p["n"].min(), p["p"].min()), top * 1e-22) / 3, top * 5)
        ax.set_ylabel("Densidad (cm⁻³)")
        self.figure.legend(loc="outside lower center", ncol=3)
        self.readable(x, "", shown)


class FieldTab(ProfileTab):
    title = "Campo"
    COLUMNS = CarriersTab.COLUMNS

    def curves(self, ax, x, p, t):
        ax.axhline(0, color=t.muted, lw=0.8)
        ax.plot(x, p["field"] / 1e3, color=t.series[0])
        ax.set_ylabel("Campo eléctrico (kV/cm)")
        self.readable(x, "", [("E", p["field"] / 1e3, ".4g")])


class CurrentsTab(ProfileTab):
    title = "Corrientes"
    COLUMNS = (("Jn [A/cm2]", "Jn"), ("Jp [A/cm2]", "Jp"))

    def curves(self, ax, x, p, t):
        jn, jp = 1e3 * p["Jn"], 1e3 * p["Jp"]
        if self.profile_key is None:
            return "En equilibrio no circula corriente. Elija un voltaje."
        ax.axhline(0, color=t.muted, lw=0.8)
        ax.plot(x, jn, color=t.electrons, label="Electrones, Jn")
        ax.plot(x, jp, color=t.holes, label="Huecos, Jp")
        ax.plot(x, jn + jp, color=t.text, ls=(0, (4, 2.5)), lw=1.6, label="Total")
        ax.set_ylabel(f"Corriente hacia +{'y' if self.cut is not None and self.cut.across else 'x'} (mA/cm²)")
        self.figure.legend(loc="outside lower center", ncol=3)
        self.readable(x, "", [("Jn", jn, ".4g"), ("Jp", jp, ".4g"), ("Total", jn + jp, ".4g")])


class RecombinationTab(ProfileTab):
    title = "Recombinación"
    COLUMNS = (("G [cm-3 s-1]", "G"), ("SRH [cm-3 s-1]", "R_srh"), ("radiativa [cm-3 s-1]", "R_rad"), ("Auger [cm-3 s-1]", "R_aug"))

    def curves(self, ax, x, p, t):
        items = [("Generación", "G"), ("SRH", "R_srh"), ("Radiativa", "R_rad"), ("Auger", "R_aug")]
        colors = dict(zip(("G", "R_srh", "R_rad", "R_aug"), t.series))
        top = max(p[k].max() for _, k in items)
        if not top > 1.0:
            return "En equilibrio no hay generación ni recombinación neta."
        drawn = []
        for name, k in items:
            if p[k].max() > top * 1e-12:
                ax.semilogy(x, np.where(p[k] > 0, p[k], np.nan), color=colors[k], label=name)
                drawn.append((name, p[k], ".3g"))
        ax.set_ylim(top * 1e-10, top * 5)
        ax.set_ylabel("Tasa (cm⁻³ s⁻¹)")
        self.figure.legend(loc="outside lower center", ncol=4)
        self.readable(x, "", drawn)


class EQETab(PlotTab):
    title = "EQE"

    @staticmethod
    def wanted(device, cond):
        return cond.compute_qe

    def draw(self, ax):
        t, r = theme.current(), self.result
        if r.eqe is None:
            return "Active «Calcular la EQE» en Condiciones."
        ax.plot(r.wavelength, r.absorbed, color=t.muted, ls=(0, (5, 3)), label="Luz absorbida")
        ax.plot(r.wavelength, r.eqe, color=t.series[0], label="EQE")
        ax.set_xlabel("Longitud de onda (nm)")
        ax.set_ylabel("Fotones incidentes (%)")
        ax.set_ylim(0, 103)
        ax.set_xlim(r.wavelength[0], r.wavelength[-1])
        self.figure.legend(loc="outside lower center", ncol=2)
        self.readable(r.wavelength, "λ = {:.0f} nm", [("EQE", r.eqe, ".1f"), ("Absorbida", r.absorbed, ".1f")])

    def table(self):
        r = self.result
        if r.eqe is None:
            return None
        return ["lambda [nm]", "EQE [%]", "absorbida [%]"], np.column_stack([r.wavelength, r.eqe, r.absorbed])


class LightTab(PlotTab):
    title = "Luz"
    COLORS = 5  # capas con color propio: las que más absorben

    @staticmethod
    def wanted(device, cond):
        return cond.compute_qe

    def draw(self, ax):
        t, r = theme.current(), self.result
        if r.light_budget is None:
            return "Active «Calcular la EQE» en Condiciones."
        parts = {k.strip(): v for k, v in r.light_budget.items() if v.max() > 0.3}
        out = {k: parts.pop(k) for k in ("Transmitida", "Reflejada", "Sombra del metal") if k in parts}
        largest = sorted(parts, key=lambda k: -parts[k].sum())[: self.COLORS]
        areas = [(k, parts[k], c) for k, c in zip((k for k in parts if k in largest), t.series)]
        rest = [v for k, v in parts.items() if k not in largest]
        if rest:
            areas.append(("Otras capas", np.sum(rest, axis=0), t.muted))
        grays = {"Transmitida": 0.55, "Reflejada": 0.25, "Sombra del metal": 0.85}
        areas += [(k, v, theme.mix(t.muted, t.surface, grays[k])) for k, v in out.items()]
        ax.stackplot(r.wavelength, [v for _, v, _ in areas], colors=[c for *_, c in areas], labels=[k for k, *_ in areas],
                     edgecolor=t.surface, lw=1)
        ax.set_xlabel("Longitud de onda (nm)")
        ax.set_ylabel("Fotones incidentes (%)")
        ax.set_ylim(0, 100)
        ax.set_xlim(r.wavelength[0], r.wavelength[-1])
        ax.grid(False)
        self.figure.legend(loc="outside lower center", ncol=4)
        self.readable(r.wavelength, "λ = {:.0f} nm", [(k, v, ".1f") for k, v, _ in areas])

    def table(self):
        r = self.result
        if r.light_budget is None:
            return None
        return ["lambda [nm]"] + [f"{k.strip()} [%]" for k in r.light_budget], np.column_stack([r.wavelength, *r.light_budget.values()])


class CapacitanceVoltageTab(PlotTab):
    title = "C-V"

    @staticmethod
    def wanted(device, cond):
        return cond.compute_cv

    def absorber(self):
        """La capa más gruesa, donde suele estar la zona de carga."""
        return max(self.result.device.layers, key=lambda L: L.thickness_um).at(0.5)

    def draw(self, ax):
        t, c = theme.current(), self.result.cv
        if c is None or len(c.x) < 3:
            return "No hay una curva C-V. Pulse Simular."
        L = self.absorber()
        inverse, _, _ = c.mott_schottky(L.eps)
        ax.plot(c.x, c.C, color=t.series[0], marker="o", ms=3.5)
        ax.set_ylabel("C (nF/cm²)")
        ax.set_ylim(0, None)
        low = self.below(ax, "Voltaje (V)")
        low.plot(c.x, 1e-15 * inverse, color=t.series[0], marker="o", ms=3.5)
        low.set_ylabel("1/C² (10¹⁵ cm⁴/F²)")
        low.set_ylim(0, None)
        fit = c.junction(L.eps, self.result.conditions.T)
        if fit is not None:
            line = np.array([c.x[0], min(fit.intercept, c.x[-1])])
            low.plot(line, 1e-15 * fit.slope * (line - fit.intercept), color=t.muted, ls=(0, (5, 3)), lw=1.4, zorder=1)
            low.text(0.98, 0.94, f"Dopaje: {fmt(float(f'{fit.doping:.3g}'))} cm⁻³\nPotencial interno: {fit.built_in:.3f} V\n(con la permitividad de «{L.name}»)",
                     transform=low.transAxes, ha="right", va="top", fontsize=9, color=t.text, parse_math=False)
        self.readable(c.x, "V = {:.3f} V", [("C", c.C, ".4g"), ("1/C²", inverse, ".4g")])

    def table(self):
        c = self.result.cv
        if c is None or len(c.x) < 3:
            return None
        return ["V [V]", "C [nF/cm2]", "G [S/cm2]", "1/C2 [cm4/F2]", "ancho [um]", "dopaje aparente [cm-3]"], np.column_stack(
            [c.x, c.C, c.G, *c.mott_schottky(self.absorber().eps)])


class CapacitanceFrequencyTab(PlotTab):
    title = "C-f"

    @staticmethod
    def wanted(device, cond):
        return cond.compute_cf

    def draw(self, ax):
        t, c = theme.current(), self.result.cf
        if c is None or len(c.x) < 3:
            return "No hay una curva C-f. Pulse Simular."
        ax.semilogx(c.x, c.C, color=t.series[0])
        ax.set_ylabel("C (nF/cm²)")
        ax.set_ylim(0, None)
        ax.set_xlim(c.x[0], c.x[-1])
        low = self.below(ax, "Frecuencia (Hz)")
        low.semilogx(c.x, c.step(), color=t.series[0])
        low.set_ylabel("−f dC/df (nF/cm²)")
        self.readable(c.x, "f = {:.3g} Hz", [("C", c.C, ".4g"), ("−f dC/df", c.step(), ".3g"), ("G", c.G, ".3g")])

    def table(self):
        c = self.result.cf
        return None if c is None else (["f [Hz]", "C [nF/cm2]", "G [S/cm2]", "-f dC/df [nF/cm2]"],
                                       np.column_stack([c.x, c.C, c.G, c.step()]))


class HysteresisTab(PlotTab):
    title = "Histéresis"

    @staticmethod
    def wanted(device, cond):
        return cond.compute_scan

    def draw(self, ax):
        t, r = theme.current(), self.result
        s = r.scan
        if s is None:
            return "No hay una curva de ida y vuelta. Pulse Simular."
        ax.axhline(0, color=t.muted, lw=0.8)
        eta = lambda m: f", η = {m.eta:.2f} %" if m else ""
        ax.plot(s.V, s.J_down, color=t.series[0], label=f"Bajando{eta(s.down)}")
        ax.plot(s.V, s.J_up, color=t.series[1], label=f"Subiendo{eta(s.up)}")
        if r.J_light is not None and len(r.J_light):
            ax.plot(r.V[: len(r.J_light)], r.J_light, color=t.muted, ls=(0, (5, 3)), label="Estado estacionario")
        if s.down or s.up:
            top = max(abs(m.Jsc) for m in (s.down, s.up) if m)
            ax.set_ylim(-1.15 * top, 0.5 * top)
        ax.set_xlim(s.V[0], s.V[-1])
        ax.set_xlabel("Voltaje (V)")
        ax.set_ylabel("Densidad de corriente (mA/cm²)")
        ax.legend(loc="upper left")
        self.readable(s.V, "V = {:.3f} V", [("Bajando", s.J_down, ".3f"), ("Subiendo", s.J_up, ".3f")])

    def table(self):
        s = self.result.scan
        return None if s is None else (["V [V]", "J bajando [mA/cm2]", "J subiendo [mA/cm2]"], np.column_stack([s.V, s.J_down, s.J_up]))


class DecayTab(PlotTab):
    title = "Decaimiento"

    @staticmethod
    def wanted(device, cond):
        return cond.compute_decay

    def draw(self, ax):
        t, r = theme.current(), self.result
        d = r.decay
        if d is None:
            return "No hay un decaimiento. Pulse Simular con la luz encendida."
        if not d.open:
            y = np.abs(d.y)
            ax.loglog(d.t, np.where(y > 0, y, np.nan), color=t.series[0])
            ax.set_xlabel("Tiempo desde que se apaga la luz (s)")
            ax.set_ylabel("|J| en cortocircuito (mA/cm²)")
            self.readable(d.t, "t = {:.3g} s", [("J", d.y, ".4g")])
            return None
        life = d.lifetime(r.conditions.T)
        ax.semilogx(d.t, d.y, color=t.series[0])
        ax.set_ylabel("Voltaje (V)")
        low = self.below(ax, "Tiempo desde que se apaga la luz (s)")
        low.loglog(d.t, np.where(np.isfinite(life), life, np.nan), color=t.series[0])
        low.set_ylabel("Tiempo de vida (s)")
        self.readable(d.t, "t = {:.3g} s", [("V", d.y, ".4f"), ("(kT/q)/|dV/dt|", life, ".3g")])
        return None

    def table(self):
        d = self.result.decay
        if d is None:
            return None
        if not d.open:
            return ["t [s]", "J [mA/cm2]"], np.column_stack([d.t, d.y])
        return ["t [s]", "V [V]", "tiempo de vida [s]"], np.column_stack([d.t, d.y, d.lifetime(self.result.conditions.T)])


class MapTab(PlotTab):
    """Una magnitud en todo el dispositivo, con las líneas por donde va la corriente."""

    title = "Mapa"
    uses_voltage = True
    picked = Signal(int, int)  # nodo de la malla donde se hizo clic
    SMALLEST = 1e-25  # [mA/cm^2]: por debajo no hay corriente que mostrar
    # (texto, símbolo, unidad, escala, colores, valores a partir del perfil)
    QUANTITIES = (
        ("Corriente total", "|J|", "mA/cm²", "log", "blue", lambda p: 1e3 * np.hypot(p["Jn"] + p["Jp"], p["Jn_y"] + p["Jp_y"])),
        ("Corriente de electrones", "|Jn|", "mA/cm²", "log", "blue", lambda p: 1e3 * np.hypot(p["Jn"], p["Jn_y"])),
        ("Corriente de huecos", "|Jp|", "mA/cm²", "log", "orange", lambda p: 1e3 * np.hypot(p["Jp"], p["Jp_y"])),
        ("Electrones", "n", "cm⁻³", "log", "blue", lambda p: p["n"]),
        ("Huecos", "p", "cm⁻³", "log", "orange", lambda p: p["p"]),
        ("Generación", "G", "cm⁻³ s⁻¹", "log", "blue", lambda p: p["G"]),
        ("Recombinación", "R", "cm⁻³ s⁻¹", "log", "blue", lambda p: p["R_srh"] + p["R_rad"] + p["R_aug"]),
        ("Banda de conducción", "Ec", "eV", "linear", "blue", lambda p: p["Ec"]),
        ("Separación de los cuasi-Fermi", "EFn − EFp", "eV", "linear", "blue", lambda p: p["EFn"] - p["EFp"]),
        ("Campo eléctrico", "|E|", "kV/cm", "linear", "blue", lambda p: 1e-3 * np.hypot(p["field"], p["field_y"])),
        ("Carga", "ρ/q", "cm⁻³", "signed", "signed", lambda p: p["rho"]),
    )
    DECADES = {"|J|": 4, "|Jn|": 4, "|Jp|": 4, "n": 22, "p": 22, "G": 8, "R": 8}  # las que se muestran, desde el máximo
    PLAIN = str.maketrans({"²": "2", "³": "3", "¹": "1", "⁻": "-", "−": "-", "ρ": "carga"})  # para los encabezados al exportar

    def __init__(self):
        super().__init__()
        self.quantity = QComboBox()
        self.quantity.setAccessibleName("Magnitud del mapa")
        for name, symbol, *_ in self.QUANTITIES:
            self.quantity.addItem(f"{name}, {symbol}")
        self.quantity.currentIndexChanged.connect(lambda _: self._again())
        self.lines = QCheckBox("Líneas de corriente")
        self.lines.setToolTip("Entre dos líneas vecinas pasa siempre la misma corriente")
        self.lines.setChecked(True)
        self.lines.toggled.connect(lambda _: self._again())
        row = QHBoxLayout()
        row.addWidget(self.quantity)
        row.addWidget(self.lines)
        row.addStretch(1)
        self.layout().insertLayout(1, row)
        self.canvas.setMinimumSize(320, 205)  # el renglón de más cabe porque aquí no hay leyenda
        self.canvas.mpl_connect("button_press_event", self._click)

    @staticmethod
    def wanted(device, cond):
        return device.lateral is not None

    def _again(self) -> None:
        self.show_result(self.result, self.profile_key, self.expanded, self.cut)

    def cursors(self):
        return []

    def _field(self) -> tuple[dict, np.ndarray] | None:
        r = self.result
        p = r.equilibrium if self.profile_key is None else r.profiles.get(self.profile_key)
        return None if p is None or self.cut is None else (p, self.QUANTITIES[self.quantity.currentIndex()][5](p))

    def _norm(self, symbol: str, scale: str, v: np.ndarray):
        top = np.abs(v).max()
        if scale == "linear":
            return Normalize(v.min(), v.max())
        if scale == "signed":  # en línea recta cerca de cero y logarítmica en las cuatro décadas de arriba
            return SymLogNorm(1e-4 * top, vmin=-top, vmax=top)
        return LogNorm(max(v[v > 0].min(), top * 10.0 ** -self.DECADES[symbol]), top)

    def draw(self, ax):
        if self.cut is None:
            return "Este resultado es de una sola dimensión. Pulse Simular para ver el mapa."
        found = self._field()
        if found is None:
            return "No hay solución para este voltaje."
        p, v = found
        _, symbol, unit, scale, color, _ = self.QUANTITIES[self.quantity.currentIndex()]
        if not np.abs(v).max() > (self.SMALLEST if unit.startswith("mA") else 0.0):
            return "En equilibrio no circula corriente. Elija un voltaje." if unit.startswith("mA") else "Aquí vale cero en todo el dispositivo."
        t, lat = theme.current(), self.result.device.lateral
        x, y = 1e4 * p["x"], 1e4 * p["y"]
        X, shown = depth_axis(ax, self.result.device, x, self.expanded, t.muted)
        norm = self._norm(symbol, scale, v)
        image = NonUniformImage(ax, interpolation="bilinear", extent=(X[0], X[-1], y[0], y[-1]), norm=norm, cmap=theme.colormap(color, t.dark))
        image.set_data(X, y, np.maximum(v, norm.vmin).T if scale == "log" else v.T)
        ax.add_image(image)
        image.set_clip_path(Rectangle((shown[0], 0), shown[-1] - shown[0], lat.width_um, transform=ax.transData))
        bar = self.figure.colorbar(image, ax=ax, pad=0.015, aspect=32)
        bar.outline.set_visible(False)
        if scale == "signed":
            powers = 10.0 ** np.arange(np.ceil(np.log10(norm.vmax)) - 3, np.ceil(np.log10(norm.vmax)))
            bar.set_ticks([*-powers[::-1], 0, *powers])
            bar.minorticks_off()
        bar.set_label(f"{symbol} ({unit})")
        for edge in shown[1:-1]:
            ax.axvline(edge, color=t.surface, lw=1)
        if self.lines.isChecked() and self.profile_key is not None:
            self._draw_lines(ax, X, y, p, t)
        for g in lat.grains:
            ends = [X[np.argmin(np.abs(x - um))] for um in (g.from_um, g.to_um)]
            ax.plot(ends, [g.at_um, g.at_um], color=t.text, lw=1.4, path_effects=[withStroke(linewidth=3.4, foreground=t.surface)], solid_capstyle="butt")
        self._draw_contacts(ax, shown, lat, t)
        draw, at = (ax.axvline, X[self.cut.i]) if self.cut.across else (ax.axhline, y[self.cut.j])
        draw(at, color=t.surface, lw=3)
        draw(at, color=t.text, lw=1, ls=(0, (5, 4)))
        ax.set_ylabel("Posición a lo ancho (µm)")
        ax.grid(False)
        self._map = X, x, y, v, symbol, unit
        return None

    @staticmethod
    def _draw_contacts(ax, shown, lat, t) -> None:
        """Los contactos, al lado de la cara donde están. Los que dejan pasar la luz van sin relleno."""
        room = 0.022 * (shown[-1] - shown[0])
        contacts = lat.contacts()
        mixed = any(face != side for side, _, face in contacts)  # entonces hay que decir cuál es cuál
        for side, s, face in contacts:
            left = face == "left"
            ax.add_patch(Rectangle((shown[0] - room if left else shown[-1], s.from_um), room, s.to_um - s.from_um, lw=0.8,
                                   edgecolor=t.text, facecolor=t.surface if s.transparent else t.text))
            if mixed:
                ax.annotate(CONTACTS[side], (shown[0] if left else shown[-1], 0.5 * (s.from_um + s.to_um)), (4 if left else -4, 0),
                            textcoords="offset points", ha="left" if left else "right", va="center", fontsize=9, color=t.text,
                            path_effects=[withStroke(linewidth=2.5, foreground=t.surface)])
        ax.set_xlim(shown[0] - 1.3 * room, shown[-1] + 1.3 * room)
        ax.set_ylim(0, lat.width_um)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)

    @staticmethod
    def _draw_lines(ax, X, y, p, t) -> None:
        """Las líneas de corriente son las de nivel de la corriente que cruza entre el borde de abajo y cada nodo."""
        flow = p["flow"]
        low, high = flow.min(), flow.max()
        if not high - low > 0:
            return
        contours = contour_generator(X, y, flow.T)
        lines = [line for level in np.linspace(low, high, 14)[1:-1] for line in contours.lines(level) if len(line) > 2]
        halo = [withStroke(linewidth=2.2, foreground=t.surface, alpha=0.35)]
        ax.add_collection(LineCollection(lines, colors=t.text, linewidths=0.8, alpha=0.8, path_effects=halo), autolim=False)
        Jx, Jy = p["Jn"] + p["Jp"], p["Jn_y"] + p["Jp_y"]
        for line in lines:  # una flecha en la mitad de cada una, medida como se ve
            run = np.cumsum(np.hypot(*(np.diff(line, axis=0) / (X[-1], y[-1])).T))
            k = np.searchsorted(run, 0.5 * run[-1])
            a, b = line[k], line[k + 1]
            i, j = np.argmin(np.abs(X - b[0])), np.argmin(np.abs(y - b[1]))
            if (b - a) @ (Jx[i, j], Jy[i, j]) < 0:
                a, b = b, a
            ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=0, color=t.text, path_effects=halo))

    def _node(self, event) -> tuple[int, int] | None:
        if self.result is None or not self.figure.axes or event.inaxes is not self.figure.axes[0] or self.cut is None:
            return None
        X, _, y, *_ = self._map
        return int(np.argmin(np.abs(X - event.xdata))), int(np.argmin(np.abs(y - event.ydata)))

    def _hover(self, event) -> None:
        if node := self._node(event):
            X, x, y, v, symbol, unit = self._map
            self.readout.setText(f"x = {x[node[0]]:.4g} µm,  y = {y[node[1]]:.4g} µm     {symbol} = {v[node]:.4g} {unit}")

    def _leave(self) -> None:
        self.readout.setText(" ")

    def _click(self, event) -> None:
        if event.button == 1 and not self.toolbar.mode and (node := self._node(event)):
            self.picked.emit(*node)

    def table(self):
        found = self._field()
        if found is None:
            return None
        p, v = found
        _, symbol, unit, *_ = self.QUANTITIES[self.quantity.currentIndex()]
        x, y = np.meshgrid(1e4 * p["x"], 1e4 * p["y"], indexing="ij")
        return ["x [um]", "y [um]", f"{symbol} [{unit}]".translate(self.PLAIN)], np.column_stack([x.ravel(), y.ravel(), v.ravel()])


ALL_TABS = (JVTab, MapTab, BandsTab, CarriersTab, FieldTab, CurrentsTab, RecombinationTab, EQETab, LightTab, DarkTab, HysteresisTab,
            CapacitanceVoltageTab, CapacitanceFrequencyTab, DecayTab)
