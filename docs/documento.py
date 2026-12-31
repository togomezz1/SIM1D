"""Compila la documentación: deja el PDF y el ZIP para Overleaf en docs/. Requiere LaTeX con latexmk.

    python docs/documento.py
"""

import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

DOCS = Path(__file__).resolve().parent
LATEX = DOCS / "latex"


def main() -> None:
    sources = [f for f in sorted(LATEX.rglob("*")) if f.suffix in (".tex", ".bib", ".pdf", ".png") and f != LATEX / "main.pdf"]
    sources.append(LATEX / "latexmkrc")
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for f in sources:
            target = work / f.relative_to(LATEX)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, target)
        run = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=work, capture_output=True)
        log = (work / "main.log").read_text(encoding="utf-8", errors="replace")
        if run.returncode:
            raise SystemExit("LaTeX se detuvo:\n" + log[log.find("\n!"):][:1500])
        for line in log.split("\n"):
            if "Overfull" in line or "undefined" in line:
                print(line)
        shutil.copy(work / "main.pdf", DOCS / "SIM1D_documentacion.pdf")
        with zipfile.ZipFile(DOCS / "SIM1D_overleaf.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for f in sources:
                z.write(f, f.relative_to(LATEX))
            for x in ("aux", "bbl", "out", "toc"):
                z.write(work / f"main.{x}", f"previo/main-{x}.txt")
    print(next(line for line in log.split("\n") if line.startswith("Output written")))


if __name__ == "__main__":
    main()
