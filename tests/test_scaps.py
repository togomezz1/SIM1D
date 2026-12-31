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


@pytest.mark.parametrize("before, after, reason", [
    ("Tunneling to trap: 0 (0: no tunneling, 1: with tunneling)\nRelative electron mass :  1.00",
     "Tunneling to trap: 1 (0: no tunneling, 1: with tunneling)\nRelative electron mass :  0.50", "defecto de una interfaz"),
    ("Tunneling in layer: 0", "Tunneling in layer: 1", "dentro de una capa"),
    ("1.550000\t  1.550000\t 0\t 0\t[eV]", "1.550000\t  1.650000\t 0\t 0\t[eV]", "varía dentro de la capa"),
    ("energy distribution : single", "energy distribution : CB tail", "distribuidos"),
])
def test_reader_refuses_what_is_not_modelled(tmp_path, before, after, reason):
    text = (DATA / "def" / "GoldMaster_S3.def").read_text(encoding="latin-1")
    assert before in text
    (tmp_path / "otra.def").write_text(text.replace(before, after), encoding="latin-1")
    with pytest.raises(sf.NotModelled, match=reason):
        sf.read_definition(tmp_path / "otra.def")


def test_reader_understands_tunnelling_to_interface_defects(tmp_path):
    text = (DATA / "def" / "GoldMaster_S3.def").read_text(encoding="latin-1")
    (tmp_path / "otra.def").write_text(text.replace("Tunneling to trap: 0", "Tunneling to trap: 1"), encoding="latin-1")
    before, after = (sf.read_definition(p).device.interfaces for p in (DATA / "def" / "GoldMaster_S3.def", tmp_path / "otra.def"))
    assert [f.trap_tunnel for f in before] == [False, False] and [f.trap_tunnel for f in after] == [True, True]
    assert [(f.defects, f.tunnel, f.mass_n, f.mass_p) for f in before] == [(f.defects, f.tunnel, f.mass_n, f.mass_p) for f in after]
