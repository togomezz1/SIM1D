"""Casos con solución exacta: el valor de SIM1D debe coincidir con la fórmula."""

import exact_laws
import exact_laws_defects
import exact_laws_dynamic
import exact_laws_steady
import pytest

CASES = [*exact_laws.CASES, *exact_laws_steady.CASES, *exact_laws_dynamic.CASES, *exact_laws_defects.CASES]


@pytest.mark.parametrize("name, run, tol", CASES, ids=[c[0] for c in CASES])
def test_exact_law(name, run, tol):
    theory, ours = run()
    assert ours == pytest.approx(theory, rel=tol)
