import json

import pytest

from sim1d import Conditions, Defect, Device, Layer, load, load_example, run, save
from sim1d.model import EXAMPLES


def test_round_trip(tmp_path):
    d = Device("Prueba ñ", [Layer("a", Nd=1e17, defects=[Defect("donor", 1e15, 0.3)]), Layer("b", Na=1e16)], [[Defect()]])
    c = Conditions(T=310, suns=2)
    save(tmp_path / "d.json", d, c)
    assert load(tmp_path / "d.json") == (d, c)


def test_unknown_fields_are_rejected(tmp_path):
    save(tmp_path / "d.json", Device(), Conditions())
    data = json.loads((tmp_path / "d.json").read_text(encoding="utf-8"))
    data["device"]["layers"][0]["Egg"] = 1.0
    (tmp_path / "d.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Egg"):
        load(tmp_path / "d.json")


def test_invalid_parameters_are_explained():
    with pytest.raises(ValueError, match="el gap debe ser mayor que cero"):
        run(Device("x", [Layer(Eg=0.0)]), Conditions())


@pytest.mark.parametrize("name", sorted(p.stem for p in EXAMPLES.glob("*.json")))
def test_examples_run_without_warnings(name):
    device, conditions = load_example(name)
    r = run(device, conditions)
    assert not r.warnings
    if conditions.illuminated:
        assert 5 < r.metrics.eta < 33 and 50 < r.metrics.FF < 90
        assert r.metrics.Jsc <= r.J_generated
