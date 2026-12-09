"""Tests for simlab.sweep: run, summary, baseline update, and the regression gate."""

import json
from pathlib import Path

import pytest

from simlab import sweep

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "testdata" / "toy_biped_sweep.json"
BASELINE = ROOT / "baselines" / "toy_biped.json"


@pytest.fixture(scope="module")
def nominal_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("sweep") / "nominal"
    assert sweep.main(["run", "--spec", str(SPEC), "--out", str(out)]) == 0
    return out


def test_run_writes_episodes_and_summary(nominal_run):
    rows = sweep.load_rows(nominal_run)
    spec = sweep.load_spec(SPEC)
    assert len(rows) == len(spec["conditions"]) * spec["seeds"]["count"]
    summary = json.loads((nominal_run / "summary.json").read_text())
    block = summary["conditions"]["push_1.0"]
    lo, hi = block["success_wilson95"]
    assert lo <= block["success_rate"] <= hi
    assert set(block["upright_time"]) == {"mean", "bootstrap95", "n"}
    assert summary["overall"]["n"] == len(rows)


def test_compare_against_committed_baseline_passes(nominal_run):
    assert sweep.main(["compare", str(nominal_run), "--baseline", str(BASELINE)]) == 0
    result = json.loads((nominal_run / "compare.json").read_text())
    assert not result["regressed"] and result["tests"] == 6


def test_compare_against_itself_passes(nominal_run, tmp_path):
    baseline = tmp_path / "self.json"
    assert sweep.main(["compare", str(nominal_run), "--baseline", str(baseline), "--update"]) == 0
    assert sweep.main(["compare", str(nominal_run), "--baseline", str(baseline)]) == 0


def test_planted_regression_fails(tmp_path):
    out = tmp_path / "weak_gains"
    assert sweep.main(["run", "--spec", str(SPEC), "--out", str(out), "--param", "kp_scale=0.2"]) == 0
    assert sweep.main(["compare", str(out), "--baseline", str(BASELINE)]) == 1
    result = json.loads((out / "compare.json").read_text())
    statuses = {m["status"] for c in result["conditions"].values() for m in c["metrics"]}
    assert "regression" in statuses


def test_missing_condition_fails(nominal_run, tmp_path):
    baseline = json.loads(BASELINE.read_text())
    baseline["conditions"]["push_9.9"] = baseline["conditions"]["push_0.3"]
    result = sweep.compare(nominal_run, baseline)
    assert result["regressed"] and result["missing_conditions"] == ["push_9.9"]


def test_missing_baseline_exits_2(nominal_run, tmp_path):
    assert sweep.main(["compare", str(nominal_run), "--baseline", str(tmp_path / "none.json")]) == 2


def test_toy_evaluator_depends_only_on_seed():
    cond = {"name": "c", "push": 1.0}
    batch = sweep.toy_evaluate(cond, [3, 4, 5])
    single = sweep.toy_evaluate(cond, [5])
    assert batch[2] == single[0]


def test_evaluator_contract_is_enforced(tmp_path):
    spec = {"suite": "bad", "evaluator": "simlab.tests.test_sweep:_bad_evaluator",
            "seeds": [0], "conditions": [{"name": "x"}]}
    with pytest.raises(ValueError, match="success"):
        sweep.run(spec, tmp_path / "bad")


def _bad_evaluator(condition, seeds):
    return [{"seed": s, "score": 1.0} for s in seeds]


def test_params_precedence_and_parsing(tmp_path, monkeypatch):
    assert sweep.parse_params(["a=1", "b=x", "c=[1,2]"]) == {"a": 1, "b": "x", "c": [1, 2]}
    seen = {}

    def evaluate(condition, seeds):
        seen.update(condition)
        return [{"success": True} for _ in seeds]

    monkeypatch.setattr(sweep, "resolve", lambda target: evaluate)
    spec = {"suite": "s", "evaluator": "x:y", "seeds": [0], "params": {"k": 1, "j": 1},
            "conditions": [{"name": "c", "k": 0, "i": 0}]}
    sweep.run(spec, tmp_path / "p", {"j": 2})
    assert seen == {"name": "c", "i": 0, "k": 1, "j": 2}
