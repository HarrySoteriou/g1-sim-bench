"""System identification of a fixed-base G1 leg with ``mujoco.sysid`` on SYNTHETIC data.

There is no robot here. A hidden "true" model (the Menagerie G1 left leg with perturbed
armature, damping, friction loss and position gain kp on each of its six joints) is
simulated under multi-sine position targets, and Gaussian encoder noise is added. Those
trajectories stand in for "real" logs and are labelled synthetic everywhere. The
identification starts from the nominal Menagerie values and never sees the hidden ones.

Pipeline
--------
1. ``leg_spec``: ``MjSpec`` of ``g1_mjx.xml`` with the free joint removed (pelvis welded
   1 m above the origin), the right leg and the torso subtree deleted, and jointpos/jointvel
   sensors on the six left-leg joints.
2. ``excitation``: sum of sines around the ``home`` pose, clipped to the control range.
3. Training data: two excitation trajectories from the hidden model, plus noise.
4. ``mujoco.sysid.optimize`` (MuJoCo's bounded Levenberg-Marquardt) on residuals whitened
   by the known noise standard deviations, so the pooled variance estimate in
   ``mujoco.sysid.calculate_intervals`` is meaningful.
5. 95% intervals from a central-difference Jacobian at the optimum (marginal t-intervals,
   and Bonferroni-simultaneous ones over all parameters).
6. Held-out trajectory (different excitation seed): joint-position RMSE of the nominal and
   the identified model against the noisy held-out data and against the noise-free truth.

Fallback from the plan: if J^T J at the optimum is ill-conditioned (> 1e12) or an interval
is unbounded, identify armature, damping and kp only (friction loss fixed at nominal).

CLI::

    python -m simlab.sysid_demo --out DIR [--model XML] [--seed 0] [--duration 8] [--replicates 0]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from mujoco import rollout, sysid
from scipy import stats as sstats

G1_XML = Path("~/.cache/g1-sim-bench/g1_menagerie-526cc49/g1_mjx.xml").expanduser()
LEG = ("left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
       "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint")
HOME = {"left_hip_pitch_joint": -0.1, "left_knee_joint": 0.3, "left_ankle_pitch_joint": -0.2}
AMPLITUDE = {"left_hip_pitch_joint": 0.5, "left_hip_roll_joint": 0.3, "left_hip_yaw_joint": 0.4,
             "left_knee_joint": 0.5, "left_ankle_pitch_joint": 0.3, "left_ankle_roll_joint": 0.15}
SIGMA_POS = 1e-3    # rad, encoder noise of the synthetic "real" data
SIGMA_VEL = 2e-2    # rad/s
KINDS = ("armature", "damping", "frictionloss", "kp")
REDUCED_KINDS = ("armature", "damping", "kp")
COND_LIMIT = 1e12
THREADS = 4         # CPU rollout threads; leave cores for other work on this host


# --------------------------------------------------------------------------- model


def leg_spec(g1_xml: Path = G1_XML) -> mujoco.MjSpec:
    """Fixed-base left-leg sub-model of the Menagerie G1 (see module docstring)."""
    spec = mujoco.MjSpec.from_file(str(g1_xml))
    for sensor in list(spec.sensors):
        spec.delete(sensor)
    for actuator in list(spec.actuators):
        if actuator.target not in LEG:
            spec.delete(actuator)
    spec.delete(spec.joint("floating_base_joint"))
    for name in ("right_hip_pitch_link", "waist_yaw_link"):
        spec.delete(spec.body(name))
    spec.body("pelvis").pos = [0, 0, 1.0]
    for joint in LEG:
        spec.add_sensor(name=f"{joint}_pos", type=mujoco.mjtSensor.mjSENS_JOINTPOS,
                        objtype=mujoco.mjtObj.mjOBJ_JOINT, objname=joint)
    for joint in LEG:
        spec.add_sensor(name=f"{joint}_vel", type=mujoco.mjtSensor.mjSENS_JOINTVEL,
                        objtype=mujoco.mjtObj.mjOBJ_JOINT, objname=joint)
    return spec


def get_value(spec: mujoco.MjSpec, kind: str, joint: str) -> float:
    if kind == "kp":
        return float(spec.actuator(joint).gainprm[0])
    if kind == "kd":  # position-actuator velocity gain, stored as -biasprm[2]
        return -float(spec.actuator(joint).biasprm[2])
    if kind == "damping":  # MuJoCo 4 stores polynomial damping; [0] is the linear term
        return float(spec.joint(joint).damping[0])
    return float(getattr(spec.joint(joint), kind))


def set_value(spec: mujoco.MjSpec, kind: str, joint: str, value: float) -> None:
    if kind == "kp":
        sysid.apply_pgain(spec, joint, float(value))
    elif kind == "kd":
        sysid.apply_dgain(spec, joint, float(value))
    elif kind == "damping":
        spec.joint(joint).damping[0] = float(value)
    else:
        setattr(spec.joint(joint), kind, float(value))


def nominal_values(spec) -> dict[str, float]:
    return {f"{joint}.{kind}": get_value(spec, kind, joint) for kind in KINDS for joint in LEG}


def hidden_values(nominal: dict[str, float], seed: int) -> dict[str, float]:
    """The hidden "true" parameters: armature x1.3-1.7, damping 0.3-1.0 N m s/rad,
    friction loss 0.2-0.4 N m, kp x0.8-0.9 (e.g. a torque-constant error)."""
    rng = np.random.default_rng(10_000 + seed)
    out = {}
    for key, value in nominal.items():
        kind = key.split(".")[1]
        if kind == "armature":
            out[key] = value * rng.uniform(1.3, 1.7)
        elif kind == "damping":
            out[key] = rng.uniform(0.3, 1.0)
        elif kind == "frictionloss":
            out[key] = rng.uniform(0.2, 0.4)
        else:
            out[key] = value * rng.uniform(0.8, 0.9)
    return out


def bounds_for(key: str, nominal: float) -> tuple[float, float]:
    kind = key.split(".")[1]
    if kind == "armature":
        return 0.2 * nominal, 5.0 * nominal
    if kind == "damping":
        return 0.0, 3.0
    if kind == "frictionloss":
        return 0.0, 2.0
    return 0.5 * nominal, 1.5 * nominal


def scale_for(key: str, nominal: float) -> float:
    kind = key.split(".")[1]
    return {"damping": 0.5, "frictionloss": 0.2}.get(kind, abs(nominal))


def with_values(spec: mujoco.MjSpec, values: dict[str, float]) -> mujoco.MjSpec:
    out = spec.copy()
    for key, value in values.items():
        joint, kind = key.split(".")
        set_value(out, kind, joint, value)
    return out


# --------------------------------------------------------------------------- data


def excitation(model: mujoco.MjModel, duration: float, seed: int) -> np.ndarray:
    """Multi-sine position targets around ``HOME`` (5 sines per joint, 0.2-3 Hz)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(round(duration / model.opt.timestep))) * model.opt.timestep
    ctrl = np.zeros((t.size, model.nu))
    for a in range(model.nu):
        joint = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[a, 0])
        freqs = rng.uniform(0.2, 3.0, size=5)
        phases = rng.uniform(0, 2 * np.pi, size=5)
        wave = np.sin(2 * np.pi * freqs[:, None] * t[None] + phases[:, None]).sum(0) / np.sqrt(5)
        ramp = np.minimum(1.0, t / 0.5)
        ctrl[:, a] = HOME.get(joint, 0.0) + AMPLITUDE[joint] * ramp * wave
        lo, hi = model.actuator_ctrlrange[a]
        ctrl[:, a] = np.clip(ctrl[:, a], lo, hi)
    return ctrl


def simulate(model: mujoco.MjModel, ctrl: np.ndarray):
    """Roll out from the home pose at rest; returns (initial_state, times, sensordata)."""
    data = mujoco.MjData(model)
    for joint, angle in HOME.items():
        data.qpos[model.jnt_qposadr[model.joint(joint).id]] = angle
    initial = sysid.create_initial_state(model, data.qpos, data.qvel, data.act)
    state, sensor = rollout.rollout(model, data, initial, ctrl[:-1])
    return initial, np.squeeze(state, 0)[:, 0], np.squeeze(sensor, 0)


def noise_sigma(model: mujoco.MjModel) -> np.ndarray:
    sigma = np.empty(model.nsensordata)
    for s in range(model.nsensor):
        kind = model.sensor_type[s]
        sigma[model.sensor_adr[s]] = SIGMA_POS if kind == mujoco.mjtSensor.mjSENS_JOINTPOS else SIGMA_VEL
    return sigma


def make_trajectory(true_model, duration, seed, noise_seed):
    """Synthetic "real" trajectory: (initial_state, control_ts, measured_ts, clean sensordata)."""
    ctrl = excitation(true_model, duration, seed)
    initial, times, clean = simulate(true_model, ctrl)
    rng = np.random.default_rng(noise_seed)
    noisy = clean + rng.normal(size=clean.shape) * noise_sigma(true_model)
    t_ctrl = np.arange(ctrl.shape[0]) * true_model.opt.timestep
    return (initial, sysid.TimeSeries(t_ctrl, ctrl),
            sysid.TimeSeries.from_names(times, noisy, true_model), clean)


# --------------------------------------------------------------------------- identification


def whitened_residual(sigma: np.ndarray):
    """``modify_residual`` callback: (measured - predicted) / sigma on matching time stamps."""
    def modify(params, predicted, measured, model, return_pred_all, state=None, **_):
        del params, model, return_pred_all, state
        if predicted.data.shape != measured.data.shape or not np.allclose(predicted.times, measured.times):
            measured = sysid.apply_delayed_ts_window(measured, predicted, 0.0, 0.0)
            predicted = predicted.resample(measured.times)
        return (measured.data - predicted.data) / sigma, predicted, measured
    return modify


def build_params(keys, nominal, start) -> sysid.ParameterDict:
    params = sysid.ParameterDict()
    for key in keys:
        joint, kind = key.split(".")
        lo, hi = bounds_for(key, nominal[key])
        params.add(sysid.Parameter(
            key, nominal=nominal[key], min_value=lo, max_value=hi,
            modifier=lambda spec, p, j=joint, k=kind: set_value(spec, k, j, p.value[0])))
        params[key].value[:] = start[key]
    return params


def central_jacobian(residual_vec, x: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Central differences, all 2p perturbations evaluated in one batched call."""
    p = x.size
    cols = np.concatenate([x[:, None] + np.diag(steps), x[:, None] - np.diag(steps)], axis=1)
    r = residual_vec(cols)
    return (r[:, :p] - r[:, p:]) / (2 * steps)


def identify(spec, keys, nominal, trajectories, sigma, max_iters=60, threads=THREADS):
    """Run ``mujoco.sysid.optimize`` and return (estimates, half-widths, diagnostics)."""
    fixed = {k: v for k, v in nominal.items() if k not in keys}
    base = with_values(spec, fixed)
    seqs = [sysid.ModelSequences("leg", base, [f"train{i}" for i in range(len(trajectories))],
                                 [t[0] for t in trajectories], [t[1] for t in trajectories],
                                 [t[2] for t in trajectories])]
    residual_fn = sysid.build_residual_fn(models_sequences=seqs, modify_residual=whitened_residual(sigma),
                                          n_threads=threads)
    params = build_params(keys, nominal, nominal)
    scale = np.array([scale_for(k, nominal[k]) for k in keys])
    t0 = time.time()
    log = io.StringIO()
    opt, result = sysid.optimize(params, residual_fn, optimizer="mujoco", verbose=False,
                                 max_iters=max_iters, x_scale=scale, output=log)
    seconds = time.time() - t0
    x_hat = opt.as_vector()

    def residual_vec(x):
        res, _, _ = residual_fn(x, opt.copy())
        return np.concatenate(res)

    residuals, _, _ = residual_fn(x_hat, opt.copy())
    jac = central_jacobian(residual_vec, x_hat, 1e-4 * scale)
    _, half = sysid.calculate_intervals(residuals, jac)
    r = np.concatenate(residuals)
    dof = r.size - x_hat.size
    termination = [line for line in log.getvalue().splitlines() if line.startswith("Terminated")]
    diag = {"optimizer_seconds": round(seconds, 2), "termination": termination[-1] if termination else "", "n_residuals": int(r.size), "n_params": int(x_hat.size),
            "cost": float(r @ r), "s2": float(r @ r / dof), "cond_JtJ": float(np.linalg.cond(jac.T @ jac)),
            "t_quantile_95": float(sstats.t.ppf(0.975, dof)),
            "t_quantile_simultaneous": float(sstats.t.ppf(1 - 0.025 / x_hat.size, dof))}
    return dict(zip(keys, x_hat.tolist())), dict(zip(keys, half.tolist())), diag


def heldout_rmse(spec, values, trajectory, clean) -> dict[str, float]:
    model = with_values(spec, values).compile()
    _, _, predicted = simulate(model, trajectory[1].data)
    npos = len(LEG)
    measured = trajectory[2].data[:, :npos]
    return {"vs_measured_rad": float(np.sqrt(np.mean((predicted[:, :npos] - measured) ** 2))),
            "vs_clean_truth_rad": float(np.sqrt(np.mean((predicted[:, :npos] - clean[:, :npos]) ** 2)))}


def run(seed: int = 0, data_seed: int = 0, duration: float = 8.0, n_train: int = 2,
        kinds=KINDS, model: Path = G1_XML) -> dict:
    """``seed`` picks the hidden model; ``data_seed`` picks excitation and noise."""
    spec = leg_spec(model)
    nominal = nominal_values(spec)
    true = hidden_values(nominal, seed)
    true_model = with_values(spec, true).compile()
    sigma = noise_sigma(true_model)
    train = [make_trajectory(true_model, duration, seed=100 * data_seed + i, noise_seed=1000 + 100 * data_seed + i)[:3]
             for i in range(n_train)]
    held_out = make_trajectory(true_model, duration, seed=100 * data_seed + 99,
                               noise_seed=1000 + 100 * data_seed + 99)

    keys = [f"{j}.{k}" for k in kinds for j in LEG]
    estimate, half, diag = identify(spec, keys, nominal, train, sigma)
    fallback = None
    if diag["cond_JtJ"] > COND_LIMIT or not all(np.isfinite(list(half.values()))):
        fallback = {"reason": f"cond(J^T J)={diag['cond_JtJ']:.2e} or unbounded interval",
                    "full_estimate": estimate, "full_half": half, "full_diag": diag}
        keys = [f"{j}.{k}" for k in REDUCED_KINDS for j in LEG]
        estimate, half, diag = identify(spec, keys, nominal, train, sigma)

    simul = diag["t_quantile_simultaneous"] / diag["t_quantile_95"]
    rows = []
    for key in keys:
        h = half[key]
        rows.append({"parameter": key, "nominal": nominal[key], "true_hidden": true[key],
                     "identified": estimate[key], "half_width_95": h,
                     "lo_95": estimate[key] - h, "hi_95": estimate[key] + h,
                     "true_inside_95": bool(abs(estimate[key] - true[key]) <= h),
                     "half_width_simultaneous_95": h * simul,
                     "true_inside_simultaneous_95": bool(abs(estimate[key] - true[key]) <= h * simul)})
    identified = dict(nominal) | estimate
    before = heldout_rmse(spec, nominal, held_out, held_out[3])
    after = heldout_rmse(spec, identified, held_out, held_out[3])
    ratio = before["vs_measured_rad"] / after["vs_measured_rad"]
    inside = sum(r["true_inside_95"] for r in rows)
    inside_sim = sum(r["true_inside_simultaneous_95"] for r in rows)
    return {
        "label": "SYNTHETIC: 'real' trajectories come from a hidden perturbed model, not hardware",
        "model": f"Menagerie G1 left leg, fixed base, from {model}",
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "seed": seed, "data_seed": data_seed, "duration_s": duration, "n_train_trajectories": n_train,
        "noise": {"jointpos_rad": SIGMA_POS, "jointvel_rad_s": SIGMA_VEL},
        "parameters": rows, "diagnostics": diag, "fallback": fallback,
        "heldout": {"nominal": before, "identified": after, "improvement_vs_measured": ratio,
                    "improvement_vs_clean_truth": before["vs_clean_truth_rad"] / after["vs_clean_truth_rad"]},
        "acceptance": {"all_true_inside_95": inside == len(rows), "inside_95": f"{inside}/{len(rows)}",
                       "expected_inside_95_if_calibrated": round(0.95 * len(rows), 1),
                       "all_true_inside_simultaneous_95": inside_sim == len(rows),
                       "inside_simultaneous_95": f"{inside_sim}/{len(rows)}",
                       "heldout_error_down_5x": bool(ratio >= 5.0)},
        "versions": {"mujoco": mujoco.__version__, "numpy": np.__version__, "python": platform.python_version()},
    }


def format_table(result: dict) -> str:
    lines = [result["label"],
             f"{'parameter':40} {'nominal':>10} {'true':>10} {'identified':>11} {'95% interval':>25}  in"]
    for r in result["parameters"]:
        lines.append(f"{r['parameter']:40} {r['nominal']:10.5g} {r['true_hidden']:10.5g} {r['identified']:11.5g}"
                     f"  [{r['lo_95']:10.5g}, {r['hi_95']:10.5g}]  {'yes' if r['true_inside_95'] else 'NO'}")
    h = result["heldout"]
    lines.append(f"held-out RMSE vs measured: nominal {h['nominal']['vs_measured_rad']:.5f} rad, identified "
                 f"{h['identified']['vs_measured_rad']:.5f} rad ({h['improvement_vs_measured']:.1f}x)")
    lines.append(f"held-out RMSE vs clean truth: nominal {h['nominal']['vs_clean_truth_rad']:.5f} rad, identified "
                 f"{h['identified']['vs_clean_truth_rad']:.5f} rad ({h['improvement_vs_clean_truth']:.1f}x)")
    lines.append(f"acceptance: {result['acceptance']}")
    lines.append(f"diagnostics: {result['diagnostics']}")
    return "\n".join(lines)


def coverage(replicates: list[dict]) -> dict:
    """Empirical coverage of the intervals over independent data replicates."""
    keys = [r["parameter"] for r in replicates[0]["parameters"]]
    per = {k: sum(next(r for r in rep["parameters"] if r["parameter"] == k)["true_inside_95"]
                  for rep in replicates) for k in keys}
    hits = sum(per.values())
    total = len(keys) * len(replicates)
    sim = sum(r["true_inside_simultaneous_95"] for rep in replicates for r in rep["parameters"])
    return {"replicates": len(replicates), "intervals": total, "inside_95": hits,
            "coverage_95": hits / total, "inside_simultaneous_95": sim,
            "runs_with_all_inside_95": sum(rep["acceptance"]["all_true_inside_95"] for rep in replicates),
            "runs_with_all_inside_simultaneous_95": sum(rep["acceptance"]["all_true_inside_simultaneous_95"]
                                                        for rep in replicates),
            "heldout_improvement_min": min(rep["heldout"]["improvement_vs_measured"] for rep in replicates),
            "per_parameter_inside": per}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=G1_XML)
    parser.add_argument("--seed", type=int, default=0, help="hidden-model seed")
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--replicates", type=int, default=0,
                        help="extra runs with new excitation/noise (data seeds 1..N) to measure coverage")
    args = parser.parse_args(argv)
    model = args.model.expanduser()
    path = args.out / f"sysid_g1_leg_seed{args.seed}.json"
    if path.exists():
        parser.error(f"output already exists: {path}")
    result = run(seed=args.seed, duration=args.duration, model=model)
    print(format_table(result))
    if args.replicates:
        reps = [result] + [run(seed=args.seed, data_seed=k, duration=args.duration, model=model)
                           for k in range(1, args.replicates + 1)]
        result["coverage_over_data_seeds"] = coverage(reps)
        result["replicate_summaries"] = [{"data_seed": r["data_seed"], "acceptance": r["acceptance"],
                                          "heldout": r["heldout"], "fallback": bool(r["fallback"])} for r in reps]
        print(f"coverage over data seeds 0..{args.replicates}: {result['coverage_over_data_seeds']}")
    args.out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=1).encode()
    with path.open("xb") as output:
        output.write(payload)
    print(f"wrote {path} sha256={hashlib.sha256(payload).hexdigest()}")
    acc = result["acceptance"]
    return 0 if acc["all_true_inside_95"] and acc["heldout_error_down_5x"] else 1


if __name__ == "__main__":
    sys.exit(main())
