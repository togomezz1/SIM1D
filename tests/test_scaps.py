"""Celdas calculadas en SCAPS-1D por Hamrouni et al. (2026), con los archivos originales de los autores."""

import pytest
import scaps_files as sf
from scaps_hamrouni import DATA, cells, compare, full_curves

CELLS = [(g, i) for g in ("base", "1A", "3A") for i in range(len(list(cells(g))))]


@pytest.mark.parametrize("group, index", CELLS)
def test_published_cell(group, index):
    name, cell, Rs, Rsh, ref = list(cells(group))[index]
    dV, dJ, dFF, _ = compare(cell, Rs, Rsh, ref)
    # Con las constantes físicas y el espectro de SIM1D. La diferencia sistemática viene del kT (0.0259 eV) y del
    # espectro de SCAPS; con ellos baja a 0.1 mV y 0.1 % (scaps_hamrouni.py).
    assert abs(dV) < 1.5, name  # mV
    assert abs(dJ) < 0.6, name  # %
    assert abs(dFF) < 0.15, name  # puntos


@pytest.mark.parametrize("code", ["S0", "S1", "S2", "S3"])
def test_published_quantum_efficiency(code):
    _, worst, rms = full_curves(code)
    assert worst < 0.6 and rms < 0.25  # puntos porcentuales


def test_reader_refuses_what_is_not_modelled():
    with pytest.raises(sf.NotModelled, match="intrabanda"):
        sf.read_definition(DATA / "def" / "GoldMaster_S3.def")
