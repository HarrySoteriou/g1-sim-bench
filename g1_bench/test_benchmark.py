from dataclasses import dataclass, replace
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import g1_bench.__main__ as main_module
from g1_bench.__main__ import score, sweep_evaluate, visit_counts
from g1_bench.gates import GateConfig, Trajectory, evaluate_episodes, gate_controls, gate_solver
from g1_bench.mjlab_rollout import Condition, configure, record


def stand():
    # 100 control steps and two worlds. The second world sinks below 80%.
    pos = np.zeros((101, 2, 3))
    pos[:, :, 2] = 0.8
    pos[-1, 1, 2] = 0.6
    quat = np.zeros((101, 2, 4))
    quat[:, :, 0] = 1
    return Trajectory(0.02, pos, quat, np.ones((101, 2), dtype=bool),
                      np.zeros((100, 2, 12)), np.zeros((100, 2, 12)),
                      np.ones(12), np.zeros((100, 2)), np.zeros(2))


def test_standing_and_physics_are_verified_from_state():
    v1, v2 = GateConfig.for_protocol("v1"), GateConfig.for_protocol("v2")
    tr = stand()
    assert evaluate_episodes(tr, v2)["success"].tolist() == [True, False]
    # A one-sample 2 cm spike fails v1 only; v2 reports it as the peak.
    tr.penetration[10, 0] = 0.02
    assert not evaluate_episodes(tr, v1)["success"].any()
    result = evaluate_episodes(tr, v2)
    assert result["success"].tolist() == [True, False]
    assert result["metrics"]["physics"]["max_penetration"][0] == 0.02
    # Held for 0.2 s it fails both.
    tr.penetration[10:20, 0] = 0.02
    assert not evaluate_episodes(tr, v2)["success"].any()


def walk(dip):
    """10 s of alternating 0.6 s strides at 50 Hz; optionally one force dip in mid-stance."""
    phase = (np.arange(501) * 0.02 / 0.6) % 1.0
    loaded = np.stack([phase < 0.6, (phase + 0.5) % 1.0 < 0.6], -1)[:, None]
    force = 300.0 * loaded
    if dip:
        force[69, 0, 0] = 0.0  # left foot mid-stance at 1.38 s; its geoms still touch
    foot = np.zeros((501, 1, 2, 3))
    foot[..., 2] = np.where(loaded, 0.0, 0.06)
    return Trajectory(0.02, np.zeros((501, 1, 3)), np.zeros((501, 1, 4)), np.ones((501, 1), bool),
                      np.zeros((500, 1, 12)), np.zeros((500, 1, 12)), np.ones(12), np.zeros((500, 1)),
                      np.zeros(1), foot, force, extras={"foot_contact": loaded.copy()})


@pytest.mark.parametrize("protocol,counts_dip", [("v1", True), ("v2", False)])
def test_single_sample_force_dip_is_a_step_only_in_v1(protocol, counts_dip):
    cfg = replace(GateConfig.for_protocol(protocol), task="walk")
    gait = [evaluate_episodes(walk(dip), cfg)["metrics"]["gait"] for dip in (False, True)]
    assert (gait[1]["steps_per_s"][0] > gait[0]["steps_per_s"][0]) == counts_dip
    assert (gait[1]["alternation"][0] < gait[0]["alternation"][0]) == counts_dip


def test_route_rejects_out_of_order_visits_and_false_claims():
    tr = stand()
    tr.pelvis_pos[1:3, 0, 0] = [2, 1]
    tr.pelvis_pos[1:3, 1, 0] = [1, 2]
    route = [[1, 0], [2, 0]]
    np.testing.assert_array_equal(visit_counts(tr.pelvis_pos, route), [1, 2])
    condition = Condition("stand", 2, 2, 0, "cpu")
    assert score(tr, condition, route, claim=2)["route"]["verified_claim"] == [False, True]


def test_solver_and_negative_controls_have_separate_gates():
    cfg = GateConfig()
    assert gate_solver(0.90, 0.87, 0.86, cfg)[0]
    assert not gate_solver(0.91, 0.85, 0.90, cfg)[0]
    # A large improvement at half dt also fails in v2; v1 checked drops only.
    assert not gate_solver(0.81, 0.97, 0.82, cfg)[0]
    assert gate_solver(0.81, 0.97, 0.82, GateConfig.for_protocol("v1"))[0]
    assert gate_controls({"zero": 0.0, "random": 0.0}, cfg)[0]
    assert not gate_controls({"zero": 0.0, "random": 0.20}, cfg)[0]


@dataclass(frozen=True)
class Actuator:
    delay_min_lag: int = 0
    delay_max_lag: int = 0


def test_configuration_preserves_control_period_and_fixes_command():
    cmd = SimpleNamespace(ranges=SimpleNamespace())
    robot = SimpleNamespace(articulation=SimpleNamespace(actuators=(Actuator(), Actuator())))
    cfg = SimpleNamespace(scene=SimpleNamespace(sensors=("feet",), entities={"robot": robot}), commands={"twist": cmd},
                          terminations={"reset_on_fall": True}, rewards={"velocity": True},
                          sim=SimpleNamespace(mujoco=SimpleNamespace(timestep=0.004)), decimation=5)
    configure(cfg, Condition("walk", 4, 10, 7, "cpu", solver="half-dt", lag=3), "penetration")
    assert robot.articulation.actuators == (Actuator(3, 3), Actuator(3, 3))
    for bad in ({"lag": -1}, {"push": (0.6, 0.3)}, {"push": (0.0, float("inf"))}):
        with pytest.raises(ValueError):
            configure(cfg, Condition("stand", 4, 10, 7, "cpu", **bad), "penetration")
    assert cfg.scene.num_envs == 4 and cfg.seed == 7
    assert cfg.sim.mujoco.timestep * cfg.decimation == 0.02
    assert cfg.scene.sensors == ("feet", "penetration")
    assert not cfg.auto_reset and not cfg.terminations
    assert cmd.ranges.lin_vel_x == (0.5, 0.5)


def test_protocol_digest_detects_checkpoint_change_without_loading_it(tmp_path):
    checkpoint = tmp_path / "policy.pt"
    checkpoint.write_bytes(b"fixture")
    out = tmp_path / "result.json"
    command = [sys.executable, "-B", "-m", "g1_bench", str(checkpoint),
               "--out", str(out), "--seed", "42", "--protocol-only"]
    first = subprocess.check_output(command, text=True).strip()
    assert len(first) == 64 and not out.exists()
    checkpoint.write_bytes(b"different fixture")
    result = subprocess.run([*command, "--expect-protocol-sha256", first], capture_output=True, text=True)
    assert result.returncode != 0 and "protocol digest mismatch" in result.stderr


def test_record_uses_fresh_actor_command_and_native_foot_order():
    import torch

    command = torch.zeros((1, 3))
    cached = torch.zeros((1, 3))
    zeros = torch.zeros
    data = SimpleNamespace(
        root_link_pos_w=torch.tensor([[0.0, 0.0, 0.8]]),
        root_link_quat_w=torch.tensor([[1.0, 0, 0, 0]]),
        site_pos_w=zeros((1, 2, 3)), heading_w=zeros(1), actuator_force=zeros((1, 1)),
        root_link_lin_vel_w=zeros((1, 3)), root_link_ang_vel_w=zeros((1, 3)),
    )
    pushes = []
    robot = SimpleNamespace(data=data, indexing=SimpleNamespace(ctrl_ids=torch.tensor([0])),
                            write_root_link_velocity_to_sim=pushes.append,
                            find_sites=lambda *_args, **_kwargs: ([0, 1], ["left_foot", "right_foot"]))
    ground = SimpleNamespace(primary_names=["robot/right_ankle_roll_link", "robot/left_ankle_roll_link"],
                             data=SimpleNamespace(force=torch.tensor([[[0., 0, 1], [0., 0, 2]]]),
                                                  found=torch.tensor([[1, 0]])))
    env = SimpleNamespace(
        device="cpu", step_dt=0.1, scene={"robot": robot, "feet_ground_contact": ground,
            "benchmark_penetration": SimpleNamespace(data=SimpleNamespace(dist_history=zeros((1, 1, 1))))},
        sim=SimpleNamespace(mj_model=SimpleNamespace(actuator_forcerange=np.array([[-1., 1.]])),
                            data=SimpleNamespace(qpos=zeros((1, 7)), qvel=zeros((1, 6))),
                            forward=lambda: None, sense=lambda: None),
        command_manager=SimpleNamespace(get_command=lambda _name: command),
        observation_manager=SimpleNamespace(compute_group=lambda _name: command.clone()),
    )
    wrapper = SimpleNamespace(clip_actions=1, seed=lambda _seed: None,
                              reset=lambda: ({"actor": cached}, {}),
                              step=lambda _act: ({"actor": cached}, None, None, {}))

    def policy(obs):
        torch.testing.assert_close(obs["actor"], command)
        return torch.tensor([[2.]])

    tr, _ = record(env, wrapper, policy, Condition("walk", 1, 0.2, 42, "cpu"), [[1., 0.]])
    assert cached.sum() == 0
    np.testing.assert_array_equal(tr.foot_force[1, 0], [2, 1])
    np.testing.assert_array_equal(tr.extras["foot_contact"][1, 0], [False, True])
    np.testing.assert_array_equal(tr.actions[:, 0, 0], [1, 1])
    np.testing.assert_array_equal(tr.command[:, 0, 0], [0.5, 0.5])

    # Stand pushes draw their planar speed from the condition's range.
    command.zero_()
    record(env, wrapper, policy, Condition("stand", 1, 1.0, 42, "cpu", push=(1.2, 1.2)), None)
    assert [round(float(v[0, :2].norm()), 5) for v in pushes] == [1.2, 1.2, 1.2]


@pytest.mark.parametrize("corrupt", ["pose", "actions"])
def test_nonfinite_world_fails_and_report_stays_json(corrupt):
    tr = stand()
    tr.pelvis_pos[-1, 1, 2] = 0.8  # both worlds would pass
    if corrupt == "pose":  # a diverged world: NaN state, terminated
        tr.pelvis_pos[50:, 0] = np.nan
        tr.valid[50:, 0] = False
    else:  # NaN that no gate threshold catches on its own
        tr.actions[:, 0] = np.nan
    report = score(tr, Condition("stand", 2, 2, 0, "cpu"))
    json.dumps(report, allow_nan=False)
    assert report["nonfinite_worlds"] == 1
    assert report["episodes"] == [False, True] and report["success"] == 0.5
    assert all(None not in q for q in report["quantiles"].values())


def steps(tr, protocol):
    cfg = replace(GateConfig.for_protocol(protocol), task="walk")
    return evaluate_episodes(tr, cfg)["metrics"]["gait"]["steps_per_s"][0]


def lift(start, samples, geometric=True):
    """Both feet planted for 10 s; the left foot unloads for `samples` control steps at `start`."""
    tr = walk(False)
    tr.foot_force[:] = 300.0
    tr.extras["foot_contact"][:] = True
    tr.foot_force[start:start + samples, 0, 0] = 0.0
    tr.extras["foot_contact"][start:start + samples, 0, 0] = not geometric
    return tr


def test_v2_touchdown_needs_three_geometric_airborne_samples_after_one_second():
    assert steps(lift(100, 2), "v2") == 0 and steps(lift(100, 3), "v2") > 0
    assert steps(lift(100, 9), "v2") > 0
    assert steps(lift(100, 3, geometric=False), "v2") == 0  # force gone, geoms still touching
    assert steps(lift(40, 5), "v2") == 0 and steps(lift(60, 5), "v2") > 0  # scored from 1 s
    assert steps(lift(40, 1, geometric=False), "v1") > 0  # v1: any unload, from state 1


def test_v2_penetration_must_hold_five_control_steps():
    v2 = GateConfig.for_protocol("v2")
    for held, ok in ((4, True), (5, False)):
        tr = stand()
        tr.penetration[10:10 + held, 0] = 0.02
        assert evaluate_episodes(tr, v2)["gates"]["physics"][0] == ok


@pytest.mark.parametrize("case,passes", [
    ({}, True),                                  # clean walk, 3.3 steps/s
    ({"lag": 0.0}, False),                       # hop: both feet land together
    ({"apex": 0.015}, False),                    # shuffle under 2 cm
    ({"period": 1 / 3}, False),                  # patter at 6 steps/s, 133 ms air phases
    ({"scuff": True}, False),                    # left foot scuffs the ground mid-swing
])
def test_r8_crafted_gaits(case, passes):
    cfg = replace(GateConfig.for_protocol("v2"), task="walk")
    assert evaluate_episodes(gait_case(**case), cfg)["gates"]["gait"][0] == passes


def gait_case(period=0.6, duty=0.6, lag=0.5, apex=0.06, scuff=False):
    t = np.arange(501) * 0.02
    phase = np.stack([t / period % 1.0, (t / period + lag) % 1.0], -1)
    loaded = phase < duty
    if scuff:
        loaded[:, 0] |= np.abs(phase[:, 0] - (1 + duty) / 2) < 0.02
    tr = walk(False)
    tr.foot_force[:] = 300.0 * loaded[:, None]
    tr.extras["foot_contact"] = loaded[:, None].copy()
    tr.foot_pos[..., 2] = np.where(loaded, 0.0, apex)[:, None]
    return tr


def test_score_and_sweep_apply_the_requested_protocol(monkeypatch):
    tr = stand()
    tr.pelvis_pos[-1, 1, 2] = 0.8
    tr.penetration[10, 0] = 0.02  # one-sample spike: fails v1 only
    condition = Condition("stand", 2, 2, 0, "cpu")
    assert [score(tr, condition, protocol=p)["success"] for p in ("v1", "v2")] == [0.5, 1.0]
    monkeypatch.setattr(main_module, "collect", lambda cfg, checkpoint: (tr, 1.0))
    rows = {p: sweep_evaluate({"checkpoint": "unused", "protocol": p}, [0]) for p in ("v1", "v2")}
    assert [r["success"] for r in rows["v1"]] == [False, True]
    assert [r["success"] for r in rows["v2"]] == [True, True]


def digest(monkeypatch, capsys, tmp_path, *extra):
    checkpoint = tmp_path / "policy.pt"
    checkpoint.write_bytes(b"fixture")
    monkeypatch.setattr(sys, "argv", ["g1_bench", str(checkpoint), "--out", str(tmp_path / "r.json"),
                                      "--seed", "42", "--protocol-only", *extra])
    main_module.main()
    return capsys.readouterr().out.strip()


def test_digest_binds_protocol_gate_config_and_code(monkeypatch, capsys, tmp_path):
    base = digest(monkeypatch, capsys, tmp_path)
    assert digest(monkeypatch, capsys, tmp_path, "--protocol", "v2") == base
    assert digest(monkeypatch, capsys, tmp_path, "--protocol", "v1") != base
    for_protocol = GateConfig.for_protocol.__func__
    with monkeypatch.context() as m:  # same protocol name, different thresholds
        m.setattr(GateConfig, "for_protocol",
                  classmethod(lambda cls, *a: replace(for_protocol(cls, *a), max_penetration=0.02)))
        assert digest(m, capsys, tmp_path) != base
        # Same thresholds under both names: the protocol name alone must still change the digest.
        m.setattr(GateConfig, "for_protocol", classmethod(lambda cls, *a: for_protocol(cls, "v2")))
        assert digest(m, capsys, tmp_path, "--protocol", "v1") != digest(m, capsys, tmp_path)
    hashed = main_module.sha256
    for name in ("gates.py", "mjlab_rollout.py"):
        with monkeypatch.context() as m:
            m.setattr(main_module, "sha256", lambda p, name=name: "0" * 64 if p.name == name else hashed(p))
            assert digest(m, capsys, tmp_path) != base


@pytest.mark.parametrize("protocol,solver_pass", [("v1", True), ("v2", False)])
def test_suite_solver_gate_uses_the_requested_protocol(monkeypatch, tmp_path, protocol, solver_pass):
    def collect(cfg, checkpoint, control=None, waypoints=None):
        tr = stand()  # nominal: 1 of 2 worlds passes
        if cfg.solver == "half-dt":
            tr.pelvis_pos[-1, 1, 2] = 0.8  # half dt: both pass, a large gain
        return tr, 1.0
    monkeypatch.setattr(main_module, "collect", collect)
    (tmp_path / "policy.pt").write_bytes(b"fixture")
    out = tmp_path / "r.json"
    monkeypatch.setattr(sys, "argv", ["g1_bench", str(tmp_path / "policy.pt"), "--out", str(out), "--seed", "1",
                                      "--task", "stand", "--suite", "--protocol", protocol])
    main_module.main()
    assert json.loads(out.read_text())["solver_gate"]["pass"] == solver_pass


def test_filming_renders_once_per_step_and_delegates():
    from g1_bench.video import Filming

    frames, stepped = [], []
    env = SimpleNamespace(render=lambda: len(stepped))  # a frame shows how many steps have run

    def step(action):
        stepped.append(action)
        return "obs", action

    filming = Filming(SimpleNamespace(unwrapped=env, clip_actions=1.0, step=step), frames.append)
    assert filming.clip_actions == 1.0
    assert filming.step(7) == ("obs", 7) and filming.step(8) == ("obs", 8)
    assert frames == [1, 2]  # rendered after each step, not before
