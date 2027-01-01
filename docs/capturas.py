"""Toma las capturas de la interfaz que usan la documentación y el README, sin abrir ninguna ventana en pantalla.

    python docs/capturas.py [carpeta]     por defecto, docs/latex/capturas

Con la variable QT_QPA_PLATFORM (windows, cocoa o xcb) usa las ventanas y las letras del sistema.
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.name == "nt":  # sin pantalla, Qt no encuentra por su cuenta las letras de Windows
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ["SystemRoot"], "Fonts"))
os.environ.setdefault("QT_SCALE_FACTOR", "2")

from PIL import Image, ImageChops, ImageOps  # noqa: E402
from PySide6.QtCore import QEventLoop, QPoint, QRect, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton, QScrollArea  # noqa: E402

from sim1d import Defect, Level, load  # noqa: E402
from sim1d.gui import app as gui, theme  # noqa: E402
from sim1d.gui.widgets import DefectTable  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "latex" / "capturas"
# Las pestañas de resultados, en su orden. Las que no se pidieron están ocultas.
TABS = ("jv", "mapa", "bandas", "portadores", "campo", "corrientes", "recombinacion", "eqe", "luz", "oscuridad", "histeresis", "cv", "cf", "decaimiento")


def wait(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def shoot(window, name, widget=None, trim=False, to=None, margin=(-10, -6, 10, 10)):
    """Guarda la ventana, o la parte que ocupa `widget`; con `to`, hasta él y con un margen. Con `trim` quita lo que sobra debajo del contenido."""
    path = OUT / f"{name}.png"
    area = window.rect()
    if widget is not None:
        area = QRect(widget.mapTo(window, QPoint(0, 0)), widget.size())
    if to is not None:
        area = area.united(QRect(to.mapTo(window, QPoint(0, 0)), to.size())).adjusted(*margin)
    window.grab(area).save(str(path))
    image = Image.open(path).convert("RGB")
    if trim:
        empty = Image.new("RGB", image.size, image.getpixel((2, image.height - 2)))
        bottom = ImageChops.difference(image, empty).getbbox()[3]
        image = ImageOps.expand(image.crop((0, 0, image.width, bottom)), 24, image.getpixel((2, image.height - 2)))
    # Con 256 colores pesa menos. En RGB y sin canal alfa, LaTeX lo copia tal cual y compila más rápido.
    image.quantize(256, dither=Image.Dither.NONE).convert("RGB").save(path, optimize=True)
    print(f"{path.name}: {path.stat().st_size // 1024} kB", flush=True)


def window(name, width, height, light=theme.LIGHT, change=lambda device, conditions: None, simulate=True):
    theme.apply(app, light)
    w = gui.MainWindow()
    w.resize(width, height)
    device, conditions = load(gui.EXAMPLES / f"{name}.json")
    change(device, conditions)
    w._load(device, conditions, None)
    w.show()
    if simulate:
        w.simulate()
    start = time.time()
    while w._worker or time.time() - start < 1:
        wait(20)
        if time.time() - start > 60:
            sys.exit("la simulación tardó demasiado")
    return w


def tab(w, name):
    w.tabs.setCurrentIndex(TABS.index(name))
    wait(200)
    shoot(w, f"grafica_{name}", w.tabs.currentWidget())


def form(w, key, name):
    w.panel._select(key)
    wait(200)
    shoot(w, name, w.panel._editor_area.viewport(), trim=True)


def reveal(first, last):
    """En una pantalla baja, lo que se va a capturar puede haber quedado fuera de la vista."""
    area = first
    while not isinstance(area, QScrollArea):
        area = area.parentWidget()
    area.ensureWidgetVisible(last)
    area.ensureWidgetVisible(first)
    wait(100)


def fold(w, titles, name):
    """Las secciones plegables con esos títulos, abiertas."""
    parts = []
    for title in titles:
        head = next(b for b in w.panel.findChildren(QPushButton) if b.objectName() == "fold" and b.text().endswith(title) and b.isVisible())
        head.setChecked(True)
        grid = head.parentWidget()._grid
        parts += [head, grid.itemAt(grid.indexOf(head) + 1).widget()]
    wait(200)
    reveal(parts[0], parts[-1])
    shoot(w, name, parts[0], to=parts[-1])


def everything(device, conditions):
    conditions.Rs, conditions.Rsh, conditions.fermi_dirac = 1.0, 5000.0, True
    conditions.compute_cv = conditions.compute_cf = conditions.compute_scan = conditions.compute_decay = True


def trapped(device, conditions):
    layer = device.layers[2]
    layer.defects = [Defect("amphoteric", 1e15, 0.45, 1e-17, 1e-13, more=[Level(0.65, 1e-13, 1e-17)])]
    layer.trap_tunnel, layer.mass_n, layer.mass_p = True, 0.1, 0.3


def fading(device, conditions):
    conditions.compute_decay, conditions.decay_time = True, 5e-4


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    app = QApplication([])
    w = window("perovskita_nip", 1360, 820)
    shoot(w, "ventana")
    w.tabs.setCurrentIndex(TABS.index("bandas"))
    wait(200)
    shoot(w, "ventana_bandas")

    # Los resultados, cada uno con un ejemplo donde se note.
    w = window("perovskita_nip", 1372, 720)
    for name in ("jv", "bandas", "portadores", "campo", "corrientes", "recombinacion", "eqe", "oscuridad"):
        tab(w, name)
    w = window("perovskita_iones", 1372, 720)
    for name in ("luz", "histeresis"):
        tab(w, name)
    w = window("diodo_schottky", 1372, 720)
    for name in ("cv", "cf"):
        tab(w, name)
    tab(window("silicio_homounion", 1372, 720, change=fading), "decaimiento")

    # En dos dimensiones, con la barra que elige el corte.
    w = window("silicio_dedos", 1372, 760)
    w.tabs.setCurrentIndex(TABS.index("mapa"))
    wait(200)
    shoot(w, "grafica_mapa", w.tabs.currentWidget(), to=w._cut, margin=(-8, 0, 8, 4))
    w = window("cdte_borde_de_grano", 1372, 760)
    w._cut._direction.setCurrentText("A lo ancho")
    w.tabs.setCurrentIndex(TABS.index("bandas"))
    wait(200)
    shoot(w, "grafica_corte", w.tabs.currentWidget(), to=w._cut, margin=(-8, 0, 8, 4))
    form(window("silicio_dedos", 1360, 2500, simulate=False), ("lateral", None), "panel_lateral")

    # Los formularios, en una ventana alta para que se vean completos.
    w = window("cds_cdte", 1360, 2500, simulate=False)
    for key, name in ((("layer", 2), "panel_capa"), (("iface", 1), "panel_interfaz"), (("contact", "right"), "panel_contacto")):
        form(w, key, name)
    w.panel._select(("layer", 2))
    wait(100)
    shoot(w, "panel_capas", w.panel.stack)
    w.panel.tabs.setCurrentIndex(1)
    wait(200)
    shoot(w, "panel_condiciones", w.panel._cond_area.viewport(), trim=True)

    w = window("cigs_gradual", 1360, 3400, simulate=False)
    w.panel._select(("layer", 2))
    wait(200)
    fold(w, ["Composición gradual"], "panel_gradual")
    w = window("cigs_gradual", 1360, 3400, change=trapped, simulate=False)
    w.panel._select(("layer", 2))
    wait(200)
    table = next(t for t in w.panel.findChildren(DefectTable) if t.isVisible())
    reveal(table, table)
    shoot(w, "panel_multivalente", table)
    fold(w, ["Túnel hacia los defectos"], "panel_tunel_defectos")
    w = window("tandem_perovskita_silicio", 1360, 1900, simulate=False)
    form(w, ("iface", 3), "panel_tunel")
    shoot(w, "panel_capas_tandem", w.panel.stack)
    w = window("perovskita_iones", 1360, 2300, simulate=False)
    form(w, ("contact", "left"), "panel_optica")
    w.panel._select(("layer", 1))
    wait(200)
    fold(w, ["Iones móviles"], "panel_iones")
    w = window("silicio_homounion", 1360, 2600, change=everything, simulate=False)
    w.panel._select(("layer", 0))
    wait(200)
    next(b for b in w.panel.findChildren(QPushButton) if b.text() == "Poner los valores del silicio").click()
    wait(200)
    fold(w, ["Gap según la temperatura y el dopaje"], "panel_gap")
    w.panel.tabs.setCurrentIndex(1)
    wait(200)
    fold(w, ["Resistencias externas", "Modelos físicos", "Capacitancia", "En el tiempo"], "panel_opciones")
    os._exit(0)
