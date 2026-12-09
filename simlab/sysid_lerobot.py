"""Identify G1 left-arm servo parameters on REAL Unitree teleoperation data.

Data: the public LeRobot dataset ``unitreerobotics/G1_Dex3_PickGum_Dataset``
(Apache-2.0), pinned to a revision. It holds 30 Hz measured joint positions
(``observation.state``) and commanded joint positions (``action``) for both arms
and the Dex3 hands. It records no joint velocities, torques, currents or
feedforward commands.

Assumed controller: Unitree's ``xr_teleoperate`` G1_29 arm controller. It sends
the action as a PD position target at 250 Hz, with kp 80 and kd 3 on the shoulders
and elbow and kp 40 and kd 1.5 on the wrist, plus a feedforward torque from
``pin.rnea`` at the target with zero velocity and acceleration, which is gravity
compensation. The dataset does not say which controller version recorded it.

Model: the Menagerie G1 with Dex3 hands, with the pelvis welded and every joint
except the seven left-arm joints removed. The arm bodies are gravity-compensated
to stand in for the feedforward torque, and each action is held for one 1/30 s
frame. The synthetic demo's machinery in ``simlab.sysid_demo`` fits per-joint kp,
kd and friction loss, plus one command delay shared by all joints, on training
episodes. It then reports the held-out joint-position RMSE on other episodes for
several models: the Menagerie defaults and the xr_teleoperate gains, each with
and without a delay fitted for it; the fit itself; and two physics-free baselines,
a shared first-order lag (1 parameter) and that lag plus a constant offset per
joint (8 parameters).

CLI::

    python -m simlab.sysid_lerobot fetch            # small .npz slice into ~/.cache/g1-sim-bench
    python -m simlab.sysid_lerobot fit --out DIR    # needs MuJoCo 4.1 (mujoco.sysid)
    python -m simlab.sysid_lerobot fit --out DIR --train 4,5,6,7 --test 0,1,2,3   # swapped split
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

REPO = "unitreerobotics/G1_Dex3_PickGum_Dataset"
REVISION = "5c7e6ef9787f359f08aacd56a30c1fdc81882c77"  # dataset commit used for the 9 Dec 2026 result
CACHE = Path("~/.cache/g1-sim-bench/g1_dex3_pickgum").expanduser()
HANDS_XML = Path("~/.cache/g1-sim-bench/g1_menagerie-526cc49/g1_with_hands.xml").expanduser()
ARM = ("left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
       "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint")
STATE_COLUMNS = slice(0, 7)  # kLeftShoulderPitch .. kLeftWristYaw, same order as ARM
FPS = 30.0


def fetch(out_dir: Path = CACHE, episodes: int = 8, revision: str | None = REVISION) -> Path:
    """Save state, action, time and episode index of the first ``episodes`` episodes (no video) as .npz."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    sha = revision or HfApi().dataset_info(REPO).sha
    path = f"datasets/{REPO}@{sha}/data/chunk-000/file-000.parquet"
    with HfFileSystem().open(path) as stream:
        table = pq.read_table(stream, columns=["observation.state", "action", "timestamp", "episode_index"],
                              filters=pc.field("episode_index") < episodes)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"ep0-{episodes - 1}_{sha[:7]}.npz"
    np.savez_compressed(out, state=np.stack(table["observation.state"].to_numpy(zero_copy_only=False)),
                        action=np.stack(table["action"].to_numpy(zero_copy_only=False)),
                        timestamp=table["timestamp"].to_numpy(), episode=table["episode_index"].to_numpy(),
                        repo=REPO, revision=sha)
    return out


# --------------------------------------------------------------------------- model and data

KINDS = ("kp", "kd", "frictionloss")
XR_GAINS = {"kp": (80.0,) * 4 + (40.0,) * 3, "kd": (3.0,) * 4 + (1.5,) * 3}  # xr_teleoperate G1_29
TRAIN, HELD_OUT = (0, 1, 2, 3), (4, 5, 6, 7)
WINDOW = 0.3      # s; residuals start here so every delay in bounds has a prediction
MAX_DELAY = 0.25  # s
THREADS = 4


def arm_spec(xml: Path = HANDS_XML):
    """Welded G1 with only the left-arm joints free, gravity-compensated, kd frozen as explicit kv."""
    import mujoco

    spec = mujoco.MjSpec.from_file(str(xml))
    for sensor in list(spec.sensors):
        spec.delete(sensor)
    for actuator in list(spec.actuators):
        if actuator.target not in ARM:
            spec.delete(actuator)
    for joint in list(spec.joints):
        if joint.name not in ARM:
            spec.delete(joint)
    for key in list(spec.keys):  # keyframes are sized for the full robot
        spec.delete(key)
    # No contact is modelled. Menagerie gives explicit inertials, so dropping geoms and meshes
    # leaves masses unchanged and shrinks each compiled copy from ~120 MB to ~30 kB.
    for item in [*spec.geoms, *spec.meshes]:
        spec.delete(item)
    model = spec.compile()
    # Menagerie sets kd through dampratio, which would rescale with kp; store the compiled kv instead.
    for joint in ARM:
        spec.actuator(joint).biasprm[2] = model.actuator(joint).biasprm[2]
    stack = [spec.body("left_shoulder_pitch_link")]
    while stack:
        body = stack.pop()
        body.gravcomp = 1.0
        stack.extend(body.bodies)
    for joint in ARM:
        spec.add_sensor(name=f"{joint}_pos", type=mujoco.mjtSensor.mjSENS_JOINTPOS,
                        objtype=mujoco.mjtObj.mjOBJ_JOINT, objname=joint)
    return spec


def load_episodes(npz: Path, model, which):
    """{episode: (initial_state, control TimeSeries at sim rate, measured TimeSeries at 30 Hz, q, action)}."""
    from mujoco import sysid

    data = np.load(npz)
    out = {}
    for ep in which:
        rows = data["episode"] == ep
        if rows.sum() < 2:
            raise ValueError(f"episode {ep} is not in {npz}")
        q = data["state"][rows, STATE_COLUMNS].astype(float)
        cmd = data["action"][rows, STATE_COLUMNS].astype(float)
        t = data["timestamp"][rows].astype(float)
        t -= t[0]
        t_sim = np.arange(int(round(t[-1] / model.opt.timestep)) + 1) * model.opt.timestep
        held = np.minimum(np.floor(t_sim * FPS + 1e-6).astype(int), len(cmd) - 1)  # zero-order hold
        initial = sysid.create_initial_state(model, q[0], (q[1] - q[0]) * FPS, np.zeros(model.na))
        out[ep] = (initial, sysid.TimeSeries(t_sim, cmd[held]), sysid.TimeSeries.from_names(t, q, model), q, cmd)
    return out


def delayed_residual(params, predicted, measured, model, return_pred_all, state=None, **_):
    """Measured minus predicted at measured times t >= WINDOW, with the prediction lagged by ``delay``.

    After ``mj_step`` the sensors hold the state from before that step's integration, but the rollout
    labels them with the time after it, so a prediction for time t sits at label t + timestep.
    """
    del return_pred_all, state
    keep = measured.times >= WINDOW
    lagged = predicted.resample(measured.times[keep] - params["delay"].value[0] + model.opt.timestep)
    return measured.data[keep] - lagged.data, lagged, measured


# --------------------------------------------------------------------------- identification


def parameters(keys, start):
    from mujoco import sysid
    from simlab.sysid_demo import set_value

    bounds = {"kp": (5.0, 1000.0), "kd": (0.05, 50.0), "frictionloss": (0.0, 3.0), "delay": (0.0, MAX_DELAY)}
    params = sysid.ParameterDict()
    for key in keys:
        joint, _, kind = key.rpartition(".")
        modifier = None if key == "delay" else (lambda spec, p, j=joint, k=kind: set_value(spec, k, j, p.value[0]))
        params.add(sysid.Parameter(key, nominal=start[key], min_value=bounds[kind][0],
                                   max_value=bounds[kind][1], modifier=modifier))
        params[key].value[:] = start[key]
    return params


def residual_fn(spec, episodes):
    from mujoco import sysid

    seqs = [sysid.ModelSequences("arm", spec, [f"ep{e}" for e in episodes], [v[0] for v in episodes.values()],
                                 [v[1] for v in episodes.values()], [v[2] for v in episodes.values()])]
    return sysid.build_residual_fn(models_sequences=seqs, modify_residual=delayed_residual, n_threads=THREADS)


def rmse(fn, params, values) -> dict:
    """Joint-position RMSE (rad) over every sample ``fn`` scores, overall and per joint."""
    x = np.array([values[k] for k in params.keys()])
    res, _, _ = fn(x, params.copy())
    err = np.concatenate([np.reshape(r, (-1, len(ARM))) for r in res])
    return {"all_rad": float(np.sqrt(np.mean(err ** 2))),
            "per_joint_rad": dict(zip(ARM, np.sqrt(np.mean(err ** 2, 0)).round(5).tolist()))}


def fit_delay(fn, params, values) -> float:
    """The delay that minimises ``fn``'s RMSE with every other parameter held at ``values``."""
    from scipy.optimize import minimize_scalar

    cost = lambda delay: rmse(fn, params, values | {"delay": delay})["all_rad"]
    return float(minimize_scalar(cost, bounds=(0.0, MAX_DELAY), method="bounded", options={"xatol": 1e-4}).x)


def lag_baselines(train, held) -> dict:
    """Physics-free baselines, fitted on ``train`` and scored on ``held`` in the same window.

    The first is one first-order lag shared by all joints, tau * dq/dt = command - q, with the command
    held per frame (1 parameter). The second is the same lag plus a constant offset per joint, set to
    the joint's mean training error (8 parameters).
    """
    from scipy.optimize import minimize_scalar

    def errors(episodes, tau):
        decay, out = np.exp(-1 / (FPS * tau)), []
        for _, _, measured, q, cmd in episodes.values():
            pred = np.empty_like(q)
            pred[0] = q[0]
            for k in range(len(q) - 1):  # exact step of the lag over one held frame
                pred[k + 1] = cmd[k] + (pred[k] - cmd[k]) * decay
            out.append((q - pred)[measured.times >= WINDOW])
        return np.concatenate(out)

    rms = lambda e: float(np.sqrt(np.mean(e ** 2)))
    tau = float(minimize_scalar(lambda x: rms(errors(train, x)), bounds=(0.005, 0.5), method="bounded").x)
    offset = errors(train, tau).mean(0)
    return {"first_order_lag": {"all_rad": rms(errors(held, tau)), "tau_s": tau},
            "first_order_lag_plus_offsets": {"all_rad": rms(errors(held, tau) - offset), "tau_s": tau,
                                             "offsets_rad": dict(zip(ARM, offset.round(5).tolist()))}}


def run(npz: Path, xml: Path = HANDS_XML, max_iters: int = 40, train_eps=TRAIN, held_eps=HELD_OUT) -> dict:
    import io
    import time

    from mujoco import sysid
    from scipy import stats as sstats
    from simlab.sysid_demo import central_jacobian, get_value

    train_eps, held_eps = tuple(train_eps), tuple(held_eps)
    if not train_eps or not held_eps or set(train_eps) & set(held_eps):
        raise ValueError(f"train {train_eps} and held-out {held_eps} episodes must be non-empty and disjoint")
    spec = arm_spec(xml)
    model = spec.compile()
    assert tuple(model.joint(i).name for i in range(model.njnt)) == ARM == tuple(model.actuator(i).name for i in range(model.nu))
    train, held = load_episodes(npz, model, train_eps), load_episodes(npz, model, held_eps)
    keys = [f"{j}.{k}" for k in KINDS for j in ARM] + ["delay"]
    menagerie = {f"{j}.{k}": get_value(spec, k, j) for k in KINDS for j in ARM} | {"delay": 0.0}
    xr = menagerie | {f"{j}.{k}": XR_GAINS[k][i] for k in ("kp", "kd") for i, j in enumerate(ARM)}

    fit_fn = residual_fn(spec, train)
    scale = np.array([{"kp": 50.0, "kd": 2.0, "frictionloss": 0.2, "delay": 0.05}[k.rpartition(".")[2]] for k in keys])
    # Levenberg-Marquardt stalls in local minima from a distant start, so fit from both documented
    # parameter sets and keep the lower training cost.
    starts = {}
    for name, start in (("menagerie", menagerie), ("xr_teleoperate", xr)):
        params = parameters(keys, start)
        params.move_off_bounds()  # the delay starts at its lower bound, 0
        log, t0 = io.StringIO(), time.time()
        opt, _ = sysid.optimize(params, fit_fn, optimizer="mujoco", verbose=False, max_iters=max_iters,
                                x_scale=scale, output=log)
        res = np.concatenate(fit_fn(opt.as_vector(), opt.copy())[0])
        termination = [line for line in log.getvalue().splitlines() if line.startswith("Terminated")]
        starts[name] = {"opt": opt, "train_rmse_rad": float(np.sqrt(res @ res / res.size)),
                        "termination": termination[-1] if termination else "", "seconds": round(time.time() - t0, 1)}
    chosen = min(starts, key=lambda name: starts[name]["train_rmse_rad"])
    opt = starts[chosen]["opt"]
    x_hat = opt.as_vector()
    identified = dict(zip(keys, x_hat.tolist()))

    def residual_vec(x):
        res, _, _ = fit_fn(x, opt.copy())
        return np.concatenate(res)

    r = residual_vec(x_hat)
    jac = central_jacobian(residual_vec, x_hat, 1e-4 * scale)
    _, half = sysid.calculate_intervals([r], jac)
    dof = r.size - x_hat.size

    held_fn = residual_fn(spec, held)
    variants = {"menagerie_defaults": menagerie, "xr_teleoperate_gains": xr, "identified": identified}
    for name, values in (("menagerie", menagerie), ("xr_teleoperate", xr)):  # each with its own delay
        variants[f"{name}_with_fitted_delay"] = values | {"delay": fit_delay(fit_fn, opt, values)}
    heldout = {name: rmse(held_fn, opt, values) | {"delay_s": values["delay"]} for name, values in variants.items()}
    naive = np.concatenate([(v[4] - v[3])[v[2].times >= WINDOW] for v in held.values()])
    heldout["command_as_prediction"] = {"all_rad": float(np.sqrt(np.mean(naive ** 2)))}
    heldout |= lag_baselines(train, held)
    data = np.load(npz)
    return {
        "label": "REAL hardware data: Unitree G1 teleoperation (LeRobot); left arm, position commands only",
        "dataset": {"repo": str(data["repo"]), "revision": str(data["revision"]), "slice": npz.name,
                    "slice_sha256": hashlib.sha256(npz.read_bytes()).hexdigest(),
                    "train_episodes": list(train_eps), "heldout_episodes": list(held_eps), "fps": FPS,
                    "train_frames": int(sum(len(v[3]) for v in train.values())),
                    "heldout_frames": int(sum(len(v[3]) for v in held.values())),
                    "heldout_scored_samples": int(len(naive)), "scored_from_s": WINDOW},
        "model": f"Menagerie G1 with Dex3 hands, welded, left arm only, gravcomp on arm, from {xml}",
        "model_sha256": hashlib.sha256(xml.read_bytes()).hexdigest(),
        "assumptions": ["commands are PD targets with gravity feedforward (xr_teleoperate G1_29), held per 30 Hz frame",
                        "a single pure delay, shared by all joints, covers transport and sampling latency",
                        "no contact is modelled (table, object or self-collision); the gum payload is ignored",
                        "the controller's 30 rad/s limit on target velocity is not modelled"],
        "parameters": [{"parameter": k, "menagerie": menagerie[k], "xr_teleoperate": xr[k], "identified": identified[k],
                        "half_width_95": float(half[i])} for i, k in enumerate(keys)],
        "heldout_rmse": heldout,
        "improvement_vs_menagerie": heldout["menagerie_defaults"]["all_rad"] / heldout["identified"]["all_rad"],
        "improvement_vs_first_order_lag": heldout["first_order_lag"]["all_rad"] / heldout["identified"]["all_rad"],
        "diagnostics": {"chosen_start": chosen,
                        "starts": {name: {k: v for k, v in row.items() if k != "opt"} for name, row in starts.items()},
                        "n_residuals": int(r.size), "n_params": int(x_hat.size), "train_rmse_rad": float(np.sqrt(r @ r / r.size)),
                        "cond_JtJ": float(np.linalg.cond(jac.T @ jac)), "t_quantile_95": float(sstats.t.ppf(0.975, dof)),
                        "interval_caveat": "residuals are autocorrelated model error, not white noise; intervals are optimistic"},
        "versions": {"mujoco": __import__("mujoco").__version__, "numpy": np.__version__, "python": platform.python_version()},
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    get = sub.add_parser("fetch", help="download the 30 Hz arm slice (no video)")
    get.add_argument("--episodes", type=int, default=8)
    get.add_argument("--revision", default=REVISION)
    fit = sub.add_parser("fit")
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--data", type=Path, default=None, help="slice from `fetch` (default: first ep0-*.npz in the cache by name)")
    fit.add_argument("--model", type=Path, default=HANDS_XML)
    fit.add_argument("--max-iters", type=int, default=40)
    episodes = lambda text: tuple(int(e) for e in text.split(","))
    fit.add_argument("--train", type=episodes, default=TRAIN, help="training episodes, e.g. 0,1,2,3")
    fit.add_argument("--test", type=episodes, default=HELD_OUT, help="held-out episodes, disjoint from --train")
    args = parser.parse_args(argv)
    if args.cmd == "fetch":
        out = fetch(episodes=args.episodes, revision=args.revision)
        print(f"wrote {out} sha256={hashlib.sha256(out.read_bytes()).hexdigest()}")
        return 0
    npz = args.data or next(iter(sorted(CACHE.glob("ep0-*.npz"))), None)
    if npz is None:
        parser.error("no slice found; run `fetch` first")
    if set(args.train) & set(args.test):
        parser.error("--train and --test episodes must be disjoint")
    path = args.out / "sysid_g1_left_arm_lerobot.json"
    if path.exists():
        parser.error(f"output already exists: {path}")
    result = run(npz, args.model.expanduser(), args.max_iters, args.train, args.test)
    args.out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=1).encode()
    with path.open("xb") as output:
        output.write(payload)
    for name, row in result["heldout_rmse"].items():
        print(f"held-out RMSE {name:34} {row['all_rad']:.5f} rad")
    print(f"wrote {path} sha256={hashlib.sha256(payload).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
