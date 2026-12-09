"""Tests for simlab.sysid_lerobot. They need the cached Menagerie G1 with hands and skip without it.

No dataset download is needed: the data tests use a synthetic slice in the fetched layout.
"""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from simlab import sysid_demo as sd
from simlab import sysid_lerobot as sl

pytestmark = pytest.mark.skipif(not sl.HANDS_XML.is_file(), reason="G1 Menagerie hands asset not cached")


def test_arm_submodel_holds_a_pose_under_gravity():
    spec = sl.arm_spec()
    model = spec.compile()
    assert model.nq == model.nv == model.nu == model.nsensordata == 7 and model.ngeom == 0
    assert [model.joint(j).id for j in sl.ARM] == list(range(7))
    # The feedforward stand-in: a commanded pose is held without gravity sag.
    data = mujoco.MjData(model)
    data.qpos[:] = data.ctrl[:] = [0.3, 0.2, 0.0, 0.8, 0.0, 0.3, 0.0]
    mujoco.mj_step(model, data, nstep=500)
    assert np.abs(data.qpos - data.ctrl).max() < 1e-3


def test_kd_is_frozen_and_settable():
    spec = sl.arm_spec()
    joint = sl.ARM[3]
    kd = sd.get_value(spec, "kd", joint)
    assert kd > 0
    sd.set_value(spec, "kp", joint, 80.0)
    assert sd.get_value(spec, "kd", joint) == kd  # Menagerie's dampratio no longer rescales it
    sd.set_value(spec, "kd", joint, 3.0)
    model = spec.compile()
    assert model.actuator(joint).biasprm[2] == pytest.approx(-3.0)
    assert model.actuator(joint).gainprm[0] == pytest.approx(80.0)


def test_episodes_use_zero_order_hold(tmp_path):
    model = sl.arm_spec().compile()
    n = 10
    state = np.zeros((2 * n, 28), np.float32)
    state[:, :7] = np.linspace(0, 0.1, 2 * n)[:, None]
    action = state + 0.01
    path = tmp_path / "slice.npz"
    np.savez(path, state=state, action=action, timestamp=np.tile(np.arange(n) / sl.FPS, 2),
             episode=np.repeat([0, 1], n), repo="r", revision="x")
    episodes = sl.load_episodes(path, model, (1,))
    initial, control, measured, q, cmd = episodes[1]
    assert q.shape == (n, 7) and np.allclose(q[0], state[n, :7])
    assert np.allclose(initial[1:8], q[0])  # state layout: time, qpos, qvel, ...
    assert np.allclose(initial[8:15], (q[1] - q[0]) * sl.FPS) and initial[8] > 0
    frame = 3
    t = (frame + 0.5) / sl.FPS
    i = int(np.argmin(np.abs(control.times - t)))
    assert np.allclose(control.data[i], cmd[frame])
    assert measured.data.shape == (n, 7)


def test_delayed_residual_aligns_a_known_delay():
    from mujoco import sysid

    model = sl.arm_spec().compile()
    t_sim = np.arange(0, 2, model.opt.timestep)
    t_meas = np.arange(0, 2, 1 / sl.FPS)
    wave = lambda t: np.sin(2 * np.pi * 1.5 * t)[:, None] * np.ones(7)
    # Rollout convention: the sample labelled t holds the state at t - timestep.
    predicted = sysid.TimeSeries.from_names(t_sim, wave(t_sim - model.opt.timestep), model)
    measured = sysid.TimeSeries.from_names(t_meas, wave(t_meas - 0.05), model)
    for delay, small in ((0.05, True), (0.0, False)):
        params = sl.parameters(["delay"], {"delay": delay})
        res, _, _ = sl.delayed_residual(params, predicted, measured, model, False)
        assert res.shape == ((t_meas >= sl.WINDOW).sum(), 7)
        assert (np.abs(res).max() < 1e-3) == small


def test_rmse_is_root_mean_square_per_joint():
    residual = np.zeros((2, 7))
    residual[:, 0] = [3.0, 4.0]  # joint 0: RMS 3.536, mean absolute 3.5
    fake_fn = lambda x, params: ([residual.ravel()], None, None)
    params = sl.parameters(["delay"], {"delay": 0.0})
    out = sl.rmse(fake_fn, params, {"delay": 0.0})
    assert out["all_rad"] == pytest.approx(np.sqrt(25 / 14))
    assert out["per_joint_rad"][sl.ARM[0]] == pytest.approx(np.sqrt(12.5), abs=1e-5)
    assert out["per_joint_rad"][sl.ARM[1]] == 0


def test_run_refuses_overlapping_or_empty_splits(tmp_path):
    for train, held in (((0, 1), (1, 2)), ((), (0,))):
        with pytest.raises(ValueError, match="disjoint"):
            sl.run(tmp_path / "unused.npz", train_eps=train, held_eps=held)


def _episodes(commands, tau, offset):
    """Episodes in ``load_episodes`` layout whose measurement is an exact first-order lag plus an offset."""
    out = {}
    for ep, cmd in enumerate(commands):
        q = np.empty_like(cmd)
        q[0] = cmd[0]
        for k in range(len(cmd) - 1):
            q[k + 1] = cmd[k] + (q[k] - cmd[k]) * np.exp(-1 / (sl.FPS * tau))
        out[ep] = (None, None, SimpleNamespace(times=np.arange(len(cmd)) / sl.FPS), q + offset, cmd)
    return out


def test_lag_baselines_recover_a_known_lag_and_offsets():
    commands = [np.cumsum(np.random.default_rng(seed).normal(0, 0.02, (90, 7)), 0) for seed in (0, 1)]
    out = sl.lag_baselines(_episodes(commands[:1], 0.12, 0.0), _episodes(commands[1:], 0.12, 0.0))
    assert out["first_order_lag"]["tau_s"] == pytest.approx(0.12, rel=1e-3)
    assert out["first_order_lag"]["all_rad"] < 1e-5
    offset = np.linspace(-0.01, 0.01, 7)
    out = sl.lag_baselines(_episodes(commands[:1], 0.12, offset), _episodes(commands[1:], 0.12, offset))
    assert out["first_order_lag_plus_offsets"]["all_rad"] < 0.2 * out["first_order_lag"]["all_rad"]
    assert list(out["first_order_lag_plus_offsets"]["offsets_rad"].values()) == pytest.approx(offset, abs=1e-3)


NOISE = 1e-3


def _synthetic_slice(path, values, episodes=3, seconds=2.5):
    """Episodes simulated by the arm model with ``values`` and no delay, plus noise, in the fetched layout."""
    spec = sl.arm_spec()
    for key, value in values.items():
        joint, kind = key.rsplit(".", 1)
        sd.set_value(spec, kind, joint, value)
    model = spec.compile()
    rng = np.random.default_rng(0)
    home = np.array([0.3, 0.2, 0.0, 0.8, 0.0, 0.3, 0.0])
    n = int(seconds * sl.FPS)
    t = np.arange(n) / sl.FPS
    states, actions = [], []
    for _ in range(episodes):
        freq, phase = rng.uniform(0.5, 1.5, 7), rng.uniform(0, 2 * np.pi, 7)
        cmd = home + 0.3 * np.minimum(1, t / 0.5)[:, None] * np.sin(2 * np.pi * freq * t[:, None] + phase)
        t_sim = np.arange(int(round(t[-1] / model.opt.timestep)) + 1) * model.opt.timestep
        held = np.minimum(np.floor(t_sim * sl.FPS + 1e-6).astype(int), n - 1)
        data = mujoco.MjData(model)
        data.qpos[:] = cmd[0]
        qs = np.empty((len(t_sim), 7))
        for i in range(len(t_sim)):
            qs[i] = data.qpos
            data.ctrl[:] = cmd[held[i]]
            mujoco.mj_step(model, data)
        q = np.stack([np.interp(t, t_sim, qs[:, j]) for j in range(7)], 1) + rng.normal(0, NOISE, (n, 7))
        states.append(np.pad(q, ((0, 0), (0, 21))))
        actions.append(np.pad(cmd, ((0, 0), (0, 21))))
    np.savez(path, state=np.concatenate(states).astype(np.float32), action=np.concatenate(actions).astype(np.float32),
             timestamp=np.tile(t, episodes).astype(np.float32), episode=np.repeat(np.arange(episodes), n),
             repo="synthetic", revision="xr-gains")
    return path


def test_run_fits_an_unseen_model_to_the_noise_floor(tmp_path):
    # The truth matches neither start: kp 1.5x the xr_teleoperate values, with its kd.
    truth = {f"{j}.kp": 1.5 * sl.XR_GAINS["kp"][i] for i, j in enumerate(sl.ARM)}
    truth |= {f"{j}.kd": sl.XR_GAINS["kd"][i] for i, j in enumerate(sl.ARM)}
    path = _synthetic_slice(tmp_path / "syn.npz", truth)
    result = sl.run(path, max_iters=30, train_eps=(0, 1), held_eps=(2,))
    rmse = {name: row["all_rad"] for name, row in result["heldout_rmse"].items()}
    assert rmse["identified"] < 1.3 * NOISE
    assert min(rmse["xr_teleoperate_gains"], rmse["menagerie_defaults"]) > 2 * NOISE
    fitted = {row["parameter"]: row["identified"] for row in result["parameters"]}
    assert fitted["delay"] < 0.005
    # The naive baseline is scored on the held-out episode only, over the same window.
    data = np.load(path)
    rows = data["episode"] == 2
    keep = data["timestamp"][rows] >= sl.WINDOW
    naive = (data["action"][rows, :7] - data["state"][rows, :7])[keep]
    assert result["dataset"]["heldout_scored_samples"] == keep.sum()
    assert rmse["command_as_prediction"] == pytest.approx(np.sqrt(np.mean(naive.astype(float) ** 2)), rel=1e-4)


def test_xr_teleoperate_reference_is_unitree_g1_29_arm_gains():
    # unitreerobotics/xr_teleoperate teleop/robot_control/robot_arm.py, G1_29_ArmController:
    # kp_low 80 / kd_low 3 on shoulders and elbow, kp_wrist 40 / kd_wrist 1.5 on the wrist.
    assert sl.XR_GAINS == {"kp": (80.0,) * 4 + (40.0,) * 3, "kd": (3.0,) * 4 + (1.5,) * 3}
