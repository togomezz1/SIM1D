"""Gráficas de resultados. Cada una sabe dibujarse, leer valores con el cursor y exportarse a CSV."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib import rcParams
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.transforms import IdentityTransform
from PySide6.QtCore import QSize
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QMessageBox, QVBoxLayout, QWidget

from ..simulation import Result
from . import theme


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
        self._cursor = None
        self._series: tuple[np.ndarray, str, list[tuple[str, np.ndarray, str]]] | None = None
        self.canvas.mpl_connect("motion_notify_event", self._hover)
        self.canvas.mpl_connect("axes_leave_event", lambda _: self._leave())
        self.result: Result | None = None
        self.profile_key: float | None = None  # None = equilibrio

    # --- para las subclases
    def draw(self, ax) -> str | None:
        """Dibuja en ax. Devuelve un texto si no hay nada que mostrar."""
        raise NotImplementedError

    def table(self) -> tuple[list[str], np.ndarray] | None:
        """Encabezados y columnas para exportar."""
        return None

    # --- comunes
    def show_result(self, result: Result | None, profile_key: float | None, expanded: bool) -> None:
        self.result, self.profile_key, self.expanded = result, profile_key, expanded
        self.figure.clear()
        self._cursor, self._series = None, None
        self.readout.setText(" ")
        ax = self.figure.add_subplot()
        message = self.empty_text if result is None else self.draw(ax)
        if message:
            self.figure.clear()
            self.figure.text(0.5, 0.5, message, ha="center", va="center", color=theme.current().muted, fontsize=11)
            self._series = None
        else:
            self._cursor = ax.axvline(np.nan, color=theme.current().muted, lw=0.8)
        self.toolbar.update()
        self.canvas.draw_idle()

    def readable(self, x, x_format: str, series) -> None:
        """Registra las curvas que se leen con el cursor: (nombre, valores, formato)."""
        self._series = (np.asarray(x), x_format, series)

    def _hover(self, event) -> None:
        if self._series is None or self._cursor is None or event.inaxes is None:
            return
        x, x_format, series = self._series
        i = int(np.argmin(np.abs(x - event.xdata)))
        self._cursor.set_xdata([x[i], x[i]])
        self.readout.setText(self._x_text(i, x[i], x_format) + "".join(
            f"     {name} = {format(v[i], fm)}" for name, v, fm in series if i < len(v)))
        self.canvas.draw_idle()

    def _x_text(self, i: int, x: float, x_format: str) -> str:
        return x_format.format(x)

    def _leave(self) -> None:
        if self._cursor is not None:
            self._cursor.set_xdata([np.nan, np.nan])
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
    title = "J oscura (log)"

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


class ProfileTab(PlotTab):
    """Magnitudes en función de la posición, con las capas marcadas al fondo."""

    uses_voltage = True

    def profile(self) -> dict | None:
        r = self.result
        return r.equilibrium if self.profile_key is None else r.profiles.get(self.profile_key)

    def draw(self, ax):
        p = self.profile()
        if p is None:
            return "No hay solución para este voltaje."
        self._p, r = p, self.result
        x = p["x"] * 1e4
        edges = np.concatenate([[0.0], np.cumsum([L.thickness_um for L in r.device.layers])])
        if self.expanded:
            # Cada capa ocupa el mismo ancho y dentro de ella se avanza por nodo de malla:
            # se ven a la vez una ventana de 25 nm y una oblea de 180 µm.
            X = np.empty_like(x)
            for k in range(len(edges) - 1):
                inside = (x >= edges[k] - 1e-9) & (x <= edges[k + 1] + 1e-9)
                idx = np.flatnonzero(inside)
                # Los nodos dobles de una interfaz caen en las dos capas: cada uno va a su lado.
                if k > 0 and len(idx) > 1 and x[idx[0]] == x[idx[1]]:
                    idx = idx[1:]
                if k < len(edges) - 2 and len(idx) > 1 and x[idx[-1]] == x[idx[-2]]:
                    idx = idx[:-1]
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
        self._x_um = x
        t = theme.current()
        ax.set_title(" ", fontsize=9)  # reserva el renglón de los nombres
        for k, L in enumerate(r.device.layers):
            if k % 2:
                ax.axvspan(shown[k], shown[k + 1], color=t.band, lw=0, zorder=0)
            LayerName(ax, shown[k], shown[k + 1], L.name, t.muted)
        ax.set_xlim(shown[0], shown[-1])
        ax.grid(axis="x", visible=False)
        return self.curves(ax, X, p, t)

    def _x_text(self, i, x, x_format):
        return f"x = {self._x_um[i]:.4g} µm"

    def curves(self, ax, x, p, t) -> str | None:
        raise NotImplementedError

    COLUMNS: tuple[tuple[str, str], ...] = ()

    def table(self):
        p = self.profile()
        if p is None:
            return None
        return ["x [um]"] + [h for h, _ in self.COLUMNS], np.column_stack([p["x"] * 1e4] + [p[k] for _, k in self.COLUMNS])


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
    COLUMNS = (("n [cm-3]", "n"), ("p [cm-3]", "p"), ("carga/q [cm-3]", "rho"), ("campo [V/cm]", "field"))

    def curves(self, ax, x, p, t):
        ax.semilogy(x, p["n"], color=t.electrons, label="Electrones, n")
        ax.semilogy(x, p["p"], color=t.holes, label="Huecos, p")
        top = max(p["n"].max(), p["p"].max())
        ax.set_ylim(max(min(p["n"].min(), p["p"].min()), top * 1e-22) / 3, top * 5)
        ax.set_ylabel("Densidad (cm⁻³)")
        self.figure.legend(loc="outside lower center", ncol=2)
        self.readable(x, "", [("n", p["n"], ".3g"), ("p", p["p"], ".3g")])


class FieldTab(ProfileTab):
    title = "Campo eléctrico"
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
        ax.set_ylabel("Corriente hacia +x (mA/cm²)")
        self.figure.legend(loc="outside lower center", ncol=3)
        self.readable(x, "", [("Jn", jn, ".4g"), ("Jp", jp, ".4g"), ("Total", jn + jp, ".4g")])


class RecombinationTab(ProfileTab):
    title = "Generación y recombinación"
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


ALL_TABS = (JVTab, BandsTab, CarriersTab, FieldTab, CurrentsTab, RecombinationTab, EQETab, DarkTab)
