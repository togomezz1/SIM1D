"""La aplicación calcula lo mismo que las comparaciones de validation/."""

import pytest
from articles import cells, simulate

from sim1d import Conditions, run


@pytest.mark.parametrize("article, name", [("InPbI3", "sin optimizar"), ("CsSnI3/rGO", "WS2"), ("Sb2Se3", "optimizada con SnS")])
def test_app_and_validation_agree(article, name):
    cell = next(c for c in cells() if (c.article, c.name) == (article, name))
    m = run(cell.device, Conditions(v_stop=1.3, compute_qe=False, compute_dark=False)).metrics
    assert (m.Voc, m.Jsc, m.FF, m.eta) == pytest.approx(simulate(cell), rel=1e-5)
