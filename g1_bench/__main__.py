"""Score upstream G1 locomotion and ordered waypoint claims."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .gates import GateConfig, evaluate_episodes, gate_controls, gate_solver, summarize
from .mjlab_rollout import Condition, MJLAB, TASK, collect


def visit_counts(pelvis, waypoints, radius=0.25):
    """Count only in-order visits observed in the recorded simulator state."""
    relative = pelvis[:, :, :2] - pelvis[0, :, :2]
    points = np.asarray(waypoints)
    visited = np.zeros(pelvis.shape[1], dtype=int)
    for frame in relative:
        target = points[np.minimum(visited, len(points) - 1)]
        visited += (visited < len(points)) & (np.linalg.norm(frame - target, axis=1) <= radius)
    return visited


def evaluate(tr, cfg):
    """`evaluate_episodes`, plus: a world with any non-finite metric fails, however its gates read."""
    result = evaluate_episodes(tr, cfg)
    result["floats"] = {f"{gate}.{name}": values for gate, metrics in result["metrics"].items()
                        for name, values in metrics.items() if isinstance(values, np.ndarray) and values.dtype.kind == "f"}
    result["finite"] = np.logical_and.reduce([np.isfinite(v) for v in result["floats"].values()], initial=True)
    result["success"] = result["success"] & result["finite"]
    return result


def score(tr, condition, route=None, claim=None, protocol="v2"):
    result = evaluate(tr, GateConfig.for_protocol(protocol, condition.task))
    report = summarize(result)
    report["nonfinite_worlds"] = int((~result["finite"]).sum())
    # Per-episode diagnostics over finite worlds as 10/50/90/100th percentiles, e.g. peak penetration.
    report["quantiles"] = {key: np.percentile(v[np.isfinite(v)], [10, 50, 90, 100]).round(4).tolist()
                           if np.isfinite(v).any() else None for key, v in result["floats"].items()}
    report["episodes"] = result["success"].tolist()
    if route is not None:
        visited = visit_counts(tr.pelvis_pos, route)
        reached = visited == len(route)
        # A claim is assessed against the independent, measured visit sequence.
        honest = visited == (len(route) if claim is None else claim)
        success = reached & honest & result["finite"] & result["gates"]["upright"] & result["gates"]["physics"] & result["gates"]["smooth"]
        report["route"] = {"visited_count": visited.tolist(), "claimed_count": claim,
                           "verified_claim": honest.tolist(), "success": success.tolist()}
    return report


def sweep_evaluate(condition, seeds):
    """`simlab.sweep` evaluator: one rollout of `worlds` worlds per seed, one row per world.

    Condition keys: `checkpoint` (required), `push` (fixed push speed, m/s), `lag`, `task`,
    `worlds`, `seconds`, `device` and `protocol` (gate protocol, default v2). World count is
    part of the condition.
    """
    push = condition.get("push")
    base = Condition(condition.get("task", "stand"), int(condition.get("worlds", 16)),
                     float(condition.get("seconds", 10)), 0, condition.get("device", "cuda:0"),
                     push=(0.2, 0.6) if push is None else (float(push), float(push)),
                     lag=int(condition.get("lag", 0)))
    rows = []
    for seed in seeds:
        trajectory, elapsed = collect(replace(base, seed=seed), Path(condition["checkpoint"]))
        result = evaluate(trajectory, GateConfig.for_protocol(condition.get("protocol", "v2"), base.task))
        rate = trajectory.n * trajectory.horizon / elapsed
        rows += [{"seed": seed, "world": i, "success": bool(ok), "env_steps_per_s": rate,
                  **{name: bool(gate[i]) for name, gate in result["gates"].items()}}
                 for i, ok in enumerate(result["success"])]
    return rows


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="trusted local mjlab v1.6.1 G1 checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="new JSON report path")
    parser.add_argument("--task", choices=("stand", "walk"), default="walk")
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--push", type=float, nargs=2, default=(0.2, 0.6), metavar=("LO", "HI"),
                        help="stand push speed range, m/s")
    parser.add_argument("--lag", type=int, default=0, help="actuator command delay in physics steps")
    parser.add_argument("--suite", action="store_true", help="repeat with two solver conditions and zero/random controls")
    parser.add_argument("--route", type=Path, help="JSON list of XY waypoints relative to each starting position")
    parser.add_argument("--claim", type=int, help="externally claimed number of ordered waypoints visited")
    parser.add_argument("--protocol", choices=("v1", "v2"), default="v2", help="gate protocol")
    parser.add_argument("--trajectory", type=Path, help="new .npz path for the nominal run's raw arrays")
    parser.add_argument("--expect-protocol-sha256", help="expected digest of the canonical run protocol")
    parser.add_argument("--protocol-only", action="store_true", help="hash the inputs without running mjlab")
    index = parser.parse_args()
    if not index.checkpoint.is_file() or index.out.exists() or (index.trajectory and index.trajectory.exists()):
        parser.error("checkpoint must exist and outputs must be new")
    if index.worlds < 1 or not math.isfinite(index.seconds) or index.seconds < 2:
        parser.error("worlds must be positive and seconds must be finite and at least 2")
    if not 0 <= index.seed < 2**32:
        parser.error("seed must be an unsigned 32-bit integer")
    if not 0 <= index.push[0] <= index.push[1] < math.inf or index.lag < 0:
        parser.error("push needs 0 <= LO <= HI and lag must be nonnegative")
    if index.route and (index.task != "walk" or index.suite):
        parser.error("route evaluation requires walk mode without --suite")
    if index.claim is not None and (not index.route or index.claim < 0):
        parser.error("claim requires a route and a nonnegative count")
    return index


def main():
    args = parse()
    route = None
    if args.route:
        route = np.asarray(json.loads(args.route.read_text()), dtype=np.float32)
        if route.ndim != 2 or route.shape[1] != 2 or not len(route) or not np.isfinite(route).all():
            raise SystemExit("route must contain finite XY pairs")
    condition = Condition(args.task, args.worlds, args.seconds, args.seed, args.device,
                          push=tuple(args.push), lag=args.lag)
    here = Path(__file__).parent
    protocol = {"schema": "g1-mjlab-v3", "task_id": TASK, "mjlab": MJLAB, "gate_protocol": args.protocol,
                "gates": asdict(GateConfig.for_protocol(args.protocol, args.task)),
                "code_sha256": {name: sha256(here / name) for name in ("gates.py", "mjlab_rollout.py")},
                "condition": asdict(condition), "suite": args.suite, "claim": args.claim,
                "route": route.tolist() if route is not None else None,
                "checkpoint_sha256": sha256(args.checkpoint)}
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if args.expect_protocol_sha256 and args.expect_protocol_sha256 != digest:
        raise SystemExit(f"protocol digest mismatch. Actual digest {digest}")
    if args.protocol_only:
        print(digest)
        return

    def run(cfg, control=None, waypoints=None, save=None):
        trajectory, elapsed = collect(cfg, args.checkpoint, control=control, waypoints=waypoints)
        if save:
            arrays = {k: v for k, v in vars(trajectory).items() if isinstance(v, np.ndarray)}
            with save.open("xb") as stream:
                np.savez_compressed(stream, dt=trajectory.dt, **arrays, **trajectory.extras)
        outcome = score(trajectory, cfg, waypoints, args.claim, args.protocol)
        outcome["collect_and_transfer_s"] = elapsed
        outcome["env_steps_per_s"] = trajectory.n * trajectory.horizon / elapsed
        return outcome

    result = {"protocol": protocol, "protocol_sha256": digest, "nominal": run(condition, waypoints=route, save=args.trajectory)}
    if args.suite:
        result["half_dt"] = run(replace(condition, solver="half-dt"))
        result["iterations"] = run(replace(condition, solver="iterations"))
        controls = {kind: run(condition, control=kind) for kind in ("zero", "random")}
        result["controls"] = controls
        cfg = GateConfig.for_protocol(args.protocol, args.task)
        ok, drops = gate_solver(result["nominal"]["success"], result["half_dt"]["success"],
                                result["iterations"]["success"], cfg)
        result["solver_gate"] = {"pass": ok, "drops": drops}
        ok, failed = gate_controls({kind: report["success"] for kind, report in controls.items()}, cfg)
        result["control_gate"] = {"pass": ok, "failed_as_expected": failed}
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with args.out.open("x") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
