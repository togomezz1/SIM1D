"""Setfos, un programa comercial con iones móviles: transitorios, capacitancia y luz de una celda de perovskita."""

import pytest
import setfos


@pytest.mark.parametrize("case", setfos.CASES, ids=[c.name for c in setfos.CASES])
def test_setfos(case):
    worst, points = case.worst()
    assert points > 0 and abs(worst) <= case.tolerance
