"""Dispositivos de muchas capas."""

import copy
from pathlib import Path

import pytest

from sim1d import load, run
from sim1d.gui.app import EXAMPLES


@pytest.mark.parametrize("count", [15, 30])
def test_stacks_of_different_materials_converge(count):
    # Pilas al azar de materiales creíbles. Con el sistema lineal en 16 cifras no convergían.
    device, conditions = load(Path(__file__).parent / "data" / f"capas_{count}.json")
    assert len(device.layers) == count
    r = run(device, conditions)
    assert not r.warnings
    assert len(r.J_dark) == len(r.V)
    assert r.J_light[0] < 0 < r.J_light[-1]  # el barrido con luz termina después de Voc


def test_splitting_a_layer_changes_nothing():
    device, conditions = load(EXAMPLES / "silicio_homounion.json")
    conditions.compute_qe = conditions.compute_dark = False
    whole = run(device, conditions).metrics
    parts = [copy.deepcopy(device.layers[1]) for _ in range(12)]
    for p in parts:
        p.thickness_um /= len(parts)
    device.layers[1:2] = parts
    device.interfaces = []
    split = run(device, conditions).metrics
    for key in ("Voc", "Jsc", "FF", "eta"):
        assert getattr(split, key) == pytest.approx(getattr(whole, key), rel=1e-4)
