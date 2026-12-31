"""SIM1D frente a otra solución de las mismas ecuaciones, hecha con scipy (validation/independent_solver.py)."""

import numpy as np
import pytest

pytest.importorskip("scipy")
from independent_solver import compare, random_device  # noqa: E402


@pytest.mark.parametrize("index", range(8))
def test_random_device(index):
    device, T, light = random_device(np.random.default_rng([4, index]))
    for V in (0.0, 0.5):
        ours, other = compare(device, T, V, light)
        assert other is not None, "solve_bvp no convergió"
        assert ours == pytest.approx(other, rel=5e-4)
