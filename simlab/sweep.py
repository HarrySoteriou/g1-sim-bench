"""Generic evaluation sweep: conditions x seeds -> per-episode JSONL, interval summary, and a
regression check against a stored baseline.

Spec (JSON)
-----------
::

    {
      "suite": "toy_biped",                          # baseline file name stem
      "evaluator": "simlab.sweep:toy_evaluate",      # module:function
      "seeds": [0, 1, 2] | {"start": 0, "count": 200},
      "params": {"horizon_s": 2.0},                  # merged into every condition
      "conditions": [{"name": "push_0.6", "push": 0.6}, ...],
      "metrics": {"upright_time": "higher"},         # extra metrics to compare; success is implicit
      "margin": {"success": 0.0}                     # optional practical tolerance per metric
    }

Evaluator contract (stable; the G1 environment plugs in here)
-------------------------------------------------------------
``evaluate(condition: dict, seeds: list[int]) -> list[dict]``

* ``condition`` is the spec's condition merged over ``params`` and the CLI ``--param``
  overrides (precedence: condition < spec params < CLI); it always has ``name``.
* Return one dict per episode; each must contain a boolean ``success``. Include ``seed``
  when an episode maps to a seed. Other numeric values are metrics. Results must depend
  only on (condition, seed), never on batch size or order.

Commands
--------
``python -m simlab.sweep run --spec S.json --out DIR [--param key=value ...]``
    Writes ``DIR/episodes.jsonl`` (one row per episode, with ``condition``) and
    ``DIR/summary.json`` (per condition: Wilson interval for success, bootstrap intervals
    for metric means; overall: pooled Wilson and condition-stratified bootstrap).
``python -m simlab.sweep compare DIR --baseline simlab/baselines/<suite>.json [--update] [--conf 0.95]``
    ``--update`` stores DIR as the baseline (per-episode values) and exits 0. Otherwise each
    (condition, metric) is compared with ``simlab.stats.compare`` at a Bonferroni-adjusted
    confidence so the family-wise level is ``--conf``. Exit 1 when any comparison is a
    statistically supported regression or a baseline condition is missing; exit 2 when the
    baseline file is missing.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from simlab import stats

TINY_BIPED = Path(__file__).parent / "testdata" / "tiny_biped.xml"
N_BOOT = 2000


# --------------------------------------------------------------------------- spec


def load_spec(path) -> dict:
    spec = json.loads(Path(path).read_text())
    for key in ("suite", "evaluator", "seeds", "conditions"):
        if key not in spec:
            raise ValueError(f"spec is missing {key!r}")
    names = [c.get("name") for c in spec["conditions"]]
    if None in names or len(set(names)) != len(names):
        raise ValueError("every condition needs a unique 'name'")
    return spec


def seed_list(seeds) -> list[int]:
    if isinstance(seeds, dict):
        return list(range(int(seeds.get("start", 0)), int(seeds.get("start", 0)) + int(seeds["count"])))
    return [int(s) for s in seeds]


def resolve(target: str):
    module, _, func = target.partition(":")
    if not func:
        raise ValueError(f"evaluator must be 'module:function', got {target!r}")
    return getattr(importlib.import_module(module), func)


def parse_params(items: list[str]) -> dict:
    """``key=value`` pairs; values are parsed as JSON when possible, else kept as strings."""
    out = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--param needs key=value, got {item!r}")
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def metric_names(spec: dict) -> dict[str, bool]:
    """Metric -> higher_is_better, with ``success`` always included."""
    directions = {"success": True}
    for name, direction in spec.get("metrics", {}).items():
        if direction not in ("higher", "lower"):
            raise ValueError(f"metric {name!r}: direction must be 'higher' or 'lower'")
        directions[name] = direction == "higher"
    return directions


# --------------------------------------------------------------------------- run


def _check_rows(rows, condition_name: str) -> None:
    if not rows:
        raise ValueError(f"evaluator returned no episodes for {condition_name!r}")
    for row in rows:
        if not isinstance(row.get("success"), (bool, np.bool_)):
            raise ValueError(f"episode in {condition_name!r} lacks a boolean 'success': {row}")


def _jsonable(value):
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def summarize(rows: list[dict], metrics: dict[str, bool]) -> dict:
    """Per-condition and overall interval summary of episode rows."""
    out = {"conditions": {}, "overall": {}}
    names = sorted({r["condition"] for r in rows})
    for name in names:
        sub = [r for r in rows if r["condition"] == name]
        out["conditions"][name] = _summary_block(sub, metrics, strata=None)
    out["overall"] = _summary_block(rows, metrics, strata=[r["condition"] for r in rows])
    return out


def _summary_block(rows, metrics, strata) -> dict:
    k, n = sum(bool(r["success"]) for r in rows), len(rows)
    lo, hi = stats.wilson(k, n)
    block = {"n": n, "successes": k, "success_rate": k / n, "success_wilson95": [lo, hi]}
    for name in metrics:
        if name == "success":
            continue
        values = [r[name] for r in rows if name in r]
        if values:
            mean, blo, bhi = stats.bootstrap_ci(values, np.mean, N_BOOT, seed=0,
                                                strata=strata if len(values) == len(rows) else None)
            block[name] = {"mean": mean, "bootstrap95": [blo, bhi], "n": len(values)}
    return block


def run(spec: dict, out: Path, overrides: dict | None = None) -> dict:
    """Run every condition, write ``episodes.jsonl`` and ``summary.json``, return the summary."""
    out = Path(out)
    out.mkdir(parents=True)
    evaluate = resolve(spec["evaluator"])
    seeds = seed_list(spec["seeds"])
    metrics = metric_names(spec)
    rows = []
    for cond in spec["conditions"]:
        condition = {**cond, **spec.get("params", {}), **(overrides or {}), "name": cond["name"]}
        episodes = evaluate(dict(condition), list(seeds))
        _check_rows(episodes, cond["name"])
        rows += [{"condition": cond["name"], **{k: _jsonable(v) for k, v in ep.items()}} for ep in episodes]
    with (out / "episodes.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    spec_text = json.dumps(spec, sort_keys=True)
    summary = {"suite": spec["suite"], "evaluator": spec["evaluator"], "spec": spec,
               "spec_sha256": hashlib.sha256(spec_text.encode()).hexdigest(),
               "overrides": overrides or {}, "seeds": len(seeds), **summarize(rows, metrics)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


# --------------------------------------------------------------------------- compare


def load_rows(out: Path) -> list[dict]:
    return [json.loads(line) for line in (Path(out) / "episodes.jsonl").read_text().splitlines() if line]


def _by_condition(rows: list[dict], metrics) -> dict[str, dict[str, list]]:
    table: dict[str, dict[str, list]] = {}
    for row in rows:
        cond = table.setdefault(row["condition"], {m: [] for m in metrics})
        for m in metrics:
            if m in row:
                cond[m].append(row[m])
    return table


def make_baseline(out: Path) -> dict:
    summary = json.loads((Path(out) / "summary.json").read_text())
    spec = summary["spec"]
    metrics = metric_names(spec)
    return {"suite": summary["suite"], "evaluator": summary["evaluator"], "spec_sha256": summary["spec_sha256"],
            "overrides": summary["overrides"], "metrics": {m: "higher" if hb else "lower" for m, hb in metrics.items()},
            "margin": spec.get("margin", {}), "conditions": _by_condition(load_rows(out), metrics)}


def dump_compact(obj) -> str:
    """Indented JSON with every list of scalars on one line (diff-friendly baselines)."""
    text = json.dumps(obj, indent=1)
    return re.sub(r"\[\s*([^\[\]{}]*?)\s*\]", lambda m: "[" + re.sub(r"\s+", " ", m.group(1)) + "]", text) + "\n"


def compare(out: Path, baseline: dict, conf: float = 0.95) -> dict:
    """Compare a sweep directory with a baseline dict; see the module docstring."""
    directions = {m: d == "higher" for m, d in baseline["metrics"].items()}
    new = _by_condition(load_rows(out), directions)
    tests = sum(len([m for m in directions if baseline["conditions"][c].get(m)]) for c in baseline["conditions"])
    per_test_conf = 1 - (1 - conf) / max(tests, 1)
    result = {"familywise_conf": conf, "per_test_conf": per_test_conf, "tests": tests,
              "missing_conditions": sorted(set(baseline["conditions"]) - set(new)), "conditions": {}}
    regressed = bool(result["missing_conditions"])
    for cond, base_metrics in baseline["conditions"].items():
        if cond not in new:
            continue
        verdict = stats.compare({m: v for m, v in new[cond].items() if v},
                                {m: v for m, v in base_metrics.items() if v},
                                margin=baseline.get("margin", {}), higher_is_better=directions,
                                conf=per_test_conf, n_boot=N_BOOT, seed=0)
        result["conditions"][cond] = verdict.to_dict()
        regressed |= verdict.regressed
    result["regressed"] = regressed
    return result


def format_compare(result: dict) -> str:
    lines = [f"compare: {result['tests']} tests, family-wise {result['familywise_conf']:.0%} "
             f"(per test {result['per_test_conf']:.4f})"]
    for cond, verdict in result["conditions"].items():
        for m in verdict["metrics"]:
            lines.append(f"  {cond:18} {m['metric']:14} new {m['new']:.4f} base {m['baseline']:.4f} "
                         f"diff {m['diff']:+.4f} [{m['lo']:+.4f}, {m['hi']:+.4f}] {m['method']:9} {m['status']}")
    if result["missing_conditions"]:
        lines.append(f"  missing conditions: {result['missing_conditions']}")
    lines.append("REGRESSION" if result["regressed"] else "no statistically supported regression")
    return "\n".join(lines)


# --------------------------------------------------------------------------- toy evaluator


@lru_cache(maxsize=1)
def _tiny_biped_xml() -> str:
    return TINY_BIPED.read_text()


def toy_evaluate(condition: dict, seeds: list[int]) -> list[dict]:
    """Push-recovery episodes on ``testdata/tiny_biped.xml`` under a PD hold of ``home``.

    Condition keys: ``push`` (max push speed, m/s; each episode draws U(0, push) in a random
    horizontal direction at t = 0.3 s), ``horizon_s`` (default 2), ``kp_scale`` (default 1),
    ``foot_friction`` (default 1). Success: the pelvis stays upright (z-axis tilt < 45.6 deg)
    and above 0.3 m for the whole horizon. The random draws depend only on the seed, so
    conditions share common random numbers.
    """
    model = mujoco.MjModel.from_xml_string(_tiny_biped_xml())
    kp = model.actuator_gainprm[:, 0] * float(condition.get("kp_scale", 1.0))
    model.actuator_gainprm[:, 0] = kp
    model.actuator_biasprm[:, 1] = -kp
    for g in range(model.ngeom):
        if model.geom_contype[g]:
            model.geom_friction[g, 0] *= float(condition.get("foot_friction", 1.0))
    horizon = float(condition.get("horizon_s", 2.0))
    push_max = float(condition.get("push", 0.5))
    data = mujoco.MjData(model)
    push_step = int(round(0.3 / model.opt.timestep))
    n_steps = int(round(horizon / model.opt.timestep))
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        speed, angle = rng.uniform(0, push_max), rng.uniform(0, 2 * np.pi)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.qpos[7:] += rng.normal(0, 0.01, size=model.nq - 7)
        upright_time, min_cos = horizon, 1.0
        for step in range(n_steps):
            if step == push_step:
                data.qvel[0] += speed * np.cos(angle)
                data.qvel[1] += speed * np.sin(angle)
            mujoco.mj_step(model, data)
            cos_tilt = data.xmat[1][8]
            min_cos = min(min_cos, cos_tilt)
            if cos_tilt < 0.7 or data.xpos[1][2] < 0.3:
                upright_time = (step + 1) * model.opt.timestep
                break
        rows.append({"seed": int(seed), "success": upright_time >= horizon, "upright_time": upright_time,
                     "push_speed": float(speed), "max_tilt_deg": float(np.degrees(np.arccos(np.clip(min_cos, -1, 1))))})
    return rows


# --------------------------------------------------------------------------- CLI


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m simlab.sweep", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("--spec", required=True)
    pr.add_argument("--out", required=True, type=Path)
    pr.add_argument("--param", action="append", default=[], help="key=value merged into every condition")
    pc = sub.add_parser("compare")
    pc.add_argument("out", type=Path)
    pc.add_argument("--baseline", required=True, type=Path)
    pc.add_argument("--update", action="store_true")
    pc.add_argument("--conf", type=float, default=0.95)
    args = parser.parse_args(argv)

    if args.cmd == "run":
        summary = run(load_spec(args.spec), args.out, parse_params(args.param))
        for name, block in summary["conditions"].items():
            lo, hi = block["success_wilson95"]
            print(f"{name:18} success {block['successes']}/{block['n']} = {block['success_rate']:.3f} "
                  f"[{lo:.3f}, {hi:.3f}]")
        print(f"wrote {args.out / 'episodes.jsonl'} and {args.out / 'summary.json'}")
        return 0

    if args.update:
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        with args.baseline.open("x") as stream:
            stream.write(dump_compact(make_baseline(args.out)))
        print(f"baseline written to {args.baseline}")
        return 0
    if not args.baseline.is_file():
        print(f"no baseline at {args.baseline}; run with --update to create it", file=sys.stderr)
        return 2
    result = compare(args.out, json.loads(args.baseline.read_text()), args.conf)
    (args.out / "compare.json").write_text(json.dumps(result, indent=1))
    print(format_compare(result))
    return 1 if result["regressed"] else 0


if __name__ == "__main__":
    sys.exit(main())
