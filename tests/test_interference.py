"""Interferencia de la luz, frente al paquete tmm de S. J. Byrnes (validation/interference.py)."""

import numpy as np
import pytest

pytest.importorskip("tmm")
from interference import compare, random_stack  # noqa: E402


@pytest.mark.parametrize("thick, tolerance", [(False, 1e-12), (True, 1e-6)])
def test_random_stacks(thick, tolerance):
    # Con capas gruesas tmm redondea lo que casi no absorben (sus índices se apartan un poco de los pedidos).
    rng = np.random.default_rng(1)
    for _ in range(20):
        assert compare(*random_stack(rng, thick)).max() < tolerance
