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
from PySide6.QtWidgets import QApplication  # noqa: E402

from sim1d import Defect, load  # noqa: E402
from sim1d.gui import app as gui, theme  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "latex" / "capturas"
TABS = ("jv", "bandas", "portadores", "campo", "corrientes", "recombinacion", "eqe", "oscuridad")


def wait(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def shoot(window, name, widget=None, trim=False):
    """Guarda la ventana, o la parte que ocupa `widget`. Con `trim` quita lo que sobra debajo del contenido."""
    path = OUT / f"{name}.png"
    area = window.rect() if widget is None else QRect(widget.mapTo(window, QPoint(0, 0)), widget.size())
    window.grab(area).save(str(path))
    image = Image.open(path).convert("RGB")
    if trim:
        empty = Image.new("RGB", image.size, image.getpixel((2, image.height - 2)))
        bottom = ImageChops.difference(image, empty).getbbox()[3]
        image = ImageOps.expand(image.crop((0, 0, image.width, bottom)), 24, image.getpixel((2, image.height - 2)))
    # Con 256 colores pesa menos. En RGB y sin canal alfa, LaTeX lo copia tal cual y compila más rápido.
    image.quantize(256, dither=Image.Dither.NONE).convert("RGB").save(path, optimize=True)
    print(f"{path.name}: {path.stat().st_size // 1024} kB", flush=True)


def window(name, width, height, light=theme.LIGHT):
    theme.apply(app, light)
    w = gui.MainWindow()
    w.resize(width, height)
    device, conditions = load(gui.EXAMPLES / f"{name}.json")
    w._load(device, conditions, None)
    w.show()
    w.simulate()
    start = time.time()
    while w._worker or time.time() - start < 1:
        wait(20)
        if time.time() - start > 60:
            sys.exit("la simulación tardó demasiado")
    return w


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    app = QApplication([])
    w = window("perovskita_nip", 1360, 820)
    shoot(w, "ventana")
    w.tabs.setCurrentIndex(1)
    wait(200)
    shoot(w, "ventana_bandas")

    w = window("perovskita_nip", 1372, 720)
    for i, name in enumerate(TABS):
        w.tabs.setCurrentIndex(i)
        wait(200)
        shoot(w, f"grafica_{name}", w.tabs.currentWidget())

    w = window("cds_cdte", 1360, 1900)  # alto, para que cada formulario se vea completo
    for key, name in ((("layer", 2), "panel_capa"), (("iface", 1), "panel_interfaz"), (("contact", "right"), "panel_contacto")):
        w.panel._select(key)
        wait(200)
        shoot(w, name, w.panel._editor_area.viewport(), trim=True)
    w.panel._select(("layer", 2))
    wait(100)
    shoot(w, "panel_capas", w.panel.stack)
    w.panel.tabs.setCurrentIndex(1)
    wait(200)
    shoot(w, "panel_condiciones", w.panel._cond_area.viewport(), trim=True)
    os._exit(0)
