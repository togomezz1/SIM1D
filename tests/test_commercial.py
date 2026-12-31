"""Programas comerciales (COMSOL, Sentaurus, Lumerical, nextnano) y modelos de SCAPS: la mayor diferencia de cada caso."""

import commercial
import commercial_tunnel
import pytest

CASES = [*commercial.CASES, *commercial_tunnel.CASES]


@pytest.mark.parametrize("case", CASES, ids=[f"{c.program}: {c.name}" for c in CASES])
def test_commercial_program(case):
    worst, points = case.worst()
    assert points > 0 and abs(worst) <= case.tolerance
