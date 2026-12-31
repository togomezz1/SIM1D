"""Arma SIM1D con Python y sus bibliotecas dentro, para usarlo sin instalar nada más.

    python -m pip install . pybind11 pyinstaller
    pyinstaller --noconfirm instaladores/sim1d.spec

Deja `dist/SIM1D` en Windows y Linux, y `dist/SIM1D.app` en macOS.
"""

import os
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from matplotlib import font_manager, get_data_path
from packaging.requirements import Requirement
from PIL import Image
from PyInstaller.utils.hooks import collect_data_files
from PyInstaller.utils.hooks.qt import QtLibraryInfo
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

HERE, BUILD = Path(SPECPATH), Path(workpath)
MAC, WINDOWS = sys.platform == "darwin", sys.platform == "win32"
VERSION = metadata.version("sim1d")

# En Linux, las bibliotecas que debe poner el sistema, porque leen su configuración o las usan sus controladores. Todo escritorio las trae.
# Son las de https://github.com/AppImageCommunity/pkg2appimage/blob/master/excludelist
FROM_SYSTEM = tuple(f"lib{name}.so" for name in ("X11", "X11-xcb", "com_err", "expat", "fontconfig", "freetype", "gbm", "gcc_s",
                                                 "gpg-error", "stdc++", "uuid", "z"))


def icon() -> str:
    """Dibuja el icono en el formato del sistema. El de macOS lleva un margen, como los demás."""
    image, margin = QImage(1024, 1024, QImage.Format.Format_ARGB32), 100 if MAC else 0
    image.fill(0)
    painter = QPainter(image)
    svg = HERE.parent / "src/sim1d/gui/icons/sim1d.svg"
    QSvgRenderer(str(svg)).render(painter, QRectF(margin, margin, 1024 - 2 * margin, 1024 - 2 * margin))
    painter.end()
    png, path = BUILD / "sim1d.png", BUILD / ("sim1d.icns" if MAC else "sim1d.ico")
    image.save(str(png))
    Image.open(png).save(path, **({} if MAC else {"sizes": [(s, s) for s in (16, 24, 32, 48, 64, 128, 256)]}))
    return str(path)


def fonts() -> str:
    """La lista de las fuentes que trae Matplotlib, las únicas que usa SIM1D. Sin ella buscaría las de todo el sistema cada vez
    que se abre el programa, y en macOS eso puede tomar 20 s."""
    manager = font_manager.fontManager
    manager.ttflist, manager.afmlist = ([f for f in fonts if f.fname.startswith(get_data_path())]
                                        for fonts in (manager.ttflist, manager.afmlist))
    path = BUILD / f"fontlist-v{manager.__version__}.json"
    font_manager.json_dump(manager, path)
    return str(path)


def packages(name: str, found: dict) -> dict:
    """El paquete y todo lo que necesita, con sus versiones."""
    if name.lower() not in found:
        found[name.lower()] = metadata.distribution(name)
        for text in metadata.requires(name) or []:
            need = Requirement(text)
            if need.marker is None or need.marker.evaluate({"extra": ""}):
                packages(need.name, found)
    return found


def system_libraries(binaries: list) -> list[tuple[str, str]]:
    """En Linux se copian también bibliotecas del sistema. Debian y Ubuntu guardan la licencia de cada una."""
    if not shutil.which("dpkg-query"):
        return []
    owners = {subprocess.run(["dpkg-query", "-S", "*/" + "/".join(Path(source).parts[-2:])], capture_output=True, text=True,
                             check=True).stdout.split(":")[0] for _, source, _ in binaries if source.startswith(("/lib/", "/usr/lib/"))}
    return [(o, Path("/usr/share/doc", o, "copyright").read_text(encoding="utf-8", errors="replace")) for o in sorted(owners)]


def licenses(binaries: list) -> str:
    """Un solo archivo con las licencias de lo que va dentro: casi todas piden acompañar el programa con su texto."""
    python = Path(os.__file__).with_name("LICENSE.txt")
    parts = [("SIM1D " + VERSION, (HERE.parent / "LICENSE").read_text(encoding="utf-8")),
             ("Python " + sys.version.split()[0],
              (python if python.exists() else Path(sys.base_prefix) / "LICENSE.txt").read_text(encoding="utf-8")
              + "\n\nLicencias de lo que Python incluye a su vez: https://docs.python.org/3/license.html")]
    for name, dist in sorted((packages("sim1d", {}) | packages("pybind11", {})).items()):
        if name == "sim1d":
            continue
        texts = [f.read_text(encoding="utf-8") for f in dist.files or [] if ".dist-info" in str(f)
                 and f.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE"))]
        if name.startswith(("pyside6", "shiboken6")):
            texts = [(HERE / "licencia_qt.txt").read_text(encoding="utf-8").format(version=dist.version)]
        assert texts, f"{name} no trae el texto de su licencia"
        parts.append((f"{dist.metadata['Name']} {dist.version}", "\n".join(texts)))
    parts += system_libraries(binaries)
    parts += [(f.stem, f.read_text(encoding="utf-8")) for f in (HERE / "LGPL-3.0.txt", HERE / "GPL-3.0.txt")]
    path = BUILD / "LICENCIAS.txt"
    path.write_text("Programas incluidos en SIM1D y sus licencias\n\n" + "\n\n".join(
        f"{'=' * 100}\n{title}\n{'=' * 100}\n\n{text.strip()}" for title, text in parts) + "\n", encoding="utf-8")
    return str(path)


if sys.platform == "linux":  # el complemento de GTK arrastra las bibliotecas de GNOME de este equipo, que chocan con las de otros
    collect_plugins = QtLibraryInfo.collect_plugins
    QtLibraryInfo.collect_plugins = lambda self, kind: [f for f in collect_plugins(self, kind) if "gtk" not in f[0]]

a = Analysis([str(HERE / "sim1d_app.py")], datas=[*collect_data_files("sim1d"), (fonts(), "fuentes")],
             hooksconfig={"matplotlib": {"backends": ["QtAgg", "PDF", "SVG", "PS"]}}, excludes=["tkinter"])
if sys.platform == "linux":
    a.binaries = [b for b in a.binaries if not b[0].startswith(FROM_SYSTEM)]
a.datas.append(("LICENCIAS.txt", licenses(a.binaries), "DATA"))
exe = EXE(PYZ(a.pure), a.scripts, exclude_binaries=True, name="SIM1D", console=False, icon=icon())
folder = COLLECT(exe, a.binaries, a.datas, name="SIM1D")
if MAC:
    BUNDLE(folder, name="SIM1D.app", icon=icon(), version=VERSION, bundle_identifier="io.github.togomezz1.sim1d", info_plist={
        "LSMinimumSystemVersion": "15.0", "LSApplicationCategoryType": "public.app-category.education",
        "NSHumanReadableCopyright": "© 2026 Tomás Gómez Zuleta. Licencia MIT.",
        "CFBundleDevelopmentRegion": "es", "CFBundleLocalizations": ["es"], "CFBundleAllowMixedLocalizations": True})
