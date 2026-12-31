"""Casos con solución exacta: el valor de SIM1D debe coincidir con la fórmula."""

import pytest
from exact_laws import CASES


@pytest.mark.parametrize("name, run, tol", CASES, ids=[c[0] for c in CASES])
def test_exact_law(name, run, tol):
    theory, ours = run()
    assert ours == pytest.approx(theory, rel=tol)
