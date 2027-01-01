"""Punto de entrada del programa empaquetado.

Con `--comprobar carpeta` hace solo lo que haría una persona: abre cada ejemplo, lo simula, mira y guarda las gráficas,
exporta los datos y guarda el dispositivo. El resultado queda en la carpeta. Así se prueba en cada sistema el programa
ya empaquetado, al que le podría faltar una biblioteca o un archivo de datos.
"""

import os
import shutil
import sys
import time
import traceback
from pathlib import Path

START = time.time()
if getattr(sys, "frozen", False):  # la lista de fuentes que hace sim1d.spec, para que Matplotlib no las busque al abrir
    for f in Path(sys._MEIPASS, "fuentes").iterdir():
        shutil.copy(f, os.environ["MPLCONFIGDIR"])

import matplotlib
from matplotlib.font_manager import fontManager
from PySide6.QtCore import QCoreApplication, QEventLoop, QTimer
from PySide6.QtWidgets import QFileDialog

from sim1d import load
from sim1d.gui import app as gui


def wait(ms: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def check(out: Path) -> None:
    app, window = gui.start()
    lines = [f"Ventana ({app.platformName()}) lista en {time.time() - START:.1f} s"]
    assert all(f.fname.startswith(matplotlib.get_data_path()) for f in fontManager.ttflist), "Matplotlib buscó las fuentes del sistema"
    assert QCoreApplication.translate("QPlatformTheme", "Cancel") == "Cancelar", "faltan los textos de Qt en español"
    assert not app.windowIcon().pixmap(64, 64).isNull(), "falta el icono"
    for example in sorted(gui.EXAMPLES.glob("*.json")):
        window.open_path(example, as_template=True)
        window.simulate()
        start = time.time()
        while window._worker:
            wait(20)
            assert time.time() - start < 120, f"{example.stem}: la simulación no terminó"
        assert window._result, f"{example.stem}: no hubo resultado"
        lines.append(f"{example.stem}: {window._result.metrics}")
        for i in filter(window.tabs.isTabVisible, range(window.tabs.count())):
            window.tabs.setCurrentIndex(i)
            wait(50)
            data = out / f"{example.stem}_{i + 1}.csv"
            QFileDialog.getSaveFileName = lambda *a, **k: (str(data), "")
            window.export()
            assert data.stat().st_size > 100, f"{example.stem}: la pestaña {window.tabs.tabText(i)} no exportó"
            if example.stem == "perovskita_nip":
                for kind in ("png", "pdf", "svg"):
                    window.tabs.currentWidget().figure.savefig(out / f"grafica_{i + 1}.{kind}")
        if example.stem == "perovskita_nip":
            window.tabs.setCurrentIndex([window.tabs.tabText(i) for i in range(window.tabs.count())].index("Bandas"))
            wait(100)
            window.grab().save(str(out / "ventana.png"))
            QFileDialog.getSaveFileName = lambda *a, **k: (str(out / "dispositivo.json"), "")
            assert window.save_as() and load(out / "dispositivo.json")[0].name == window.panel.device.name
    (out / "resultado.txt").write_text("\n".join([*lines, "Todo bien"]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:2] != ["--comprobar"]:
        sys.exit(gui.main())
    folder = Path(sys.argv[2]).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    try:
        check(folder)
    except BaseException:  # sin consola, el error solo se puede leer en un archivo
        (folder / "resultado.txt").write_text(traceback.format_exc(), encoding="utf-8")
        sys.exit(1)
