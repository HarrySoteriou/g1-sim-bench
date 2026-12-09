"""Adapt mjlab's G1 policy and raw simulator state to the benchmark."""
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
import math
import time

from .gates import Trajectory

MJLAB = "1.6.1"
TASK = "Mjlab-Velocity-Flat-Unitree-G1"
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


@dataclass(frozen=True)
class Condition:
    task: str
    worlds: int
    seconds: float
    seed: int
    device: str
    solver: str = "nominal"
    push: tuple = (0.2, 0.6)  # stand push speed range, m/s
    lag: int = 0              # actuator command delay, physics steps


def configure(cfg, condition, penetration_sensor):
    """Keep the upstream model, observations, actuators and reset distribution."""
    if condition.lag < 0 or not 0 <= condition.push[0] <= condition.push[1] < math.inf:
        raise ValueError("lag must be nonnegative and push a finite range 0 <= LO <= HI")
    cfg.scene.num_envs = condition.worlds
    cfg.seed = condition.seed
    cfg.auto_reset = False
    # All worlds must keep stepping for a fixed horizon. The evaluator scores
    # falls from raw pose rather than allowing a reset to hide a failed world.
    cfg.terminations.clear()
    cfg.rewards.clear()
    cfg.scene.sensors = (*cfg.scene.sensors, penetration_sensor)
    if condition.solver == "half-dt":
        cfg.sim.mujoco.timestep /= 2
        cfg.decimation *= 2
    elif condition.solver == "iterations":
        cfg.sim.mujoco.iterations *= 4
    if condition.lag:
        robot = cfg.scene.entities["robot"].articulation
        robot.actuators = tuple(replace(a, delay_min_lag=condition.lag, delay_max_lag=condition.lag)
                                for a in robot.actuators)
    cmd = cfg.commands["twist"]
    cmd.heading_command = False
    cmd.ranges.heading = None
    cmd.rel_standing_envs = cmd.rel_heading_envs = cmd.rel_forward_envs = cmd.rel_world_envs = 0.0
    cmd.init_velocity_prob = 0.0
    forward = 0.5 if condition.task == "walk" else 0.0
    cmd.ranges.lin_vel_x = (forward, forward)
    cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0.0, 0.0)
    cmd.resampling_time_range = (condition.seconds + 1, condition.seconds + 1)


def collect(condition, checkpoint=None, control=None, waypoints=None):
    if version("mjlab") != MJLAB:
        raise RuntimeError(f"use the allocated mjlab {MJLAB} environment")
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.sensor import ContactMatch, ContactSensorCfg
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    cfg = load_env_cfg(TASK, play=True)
    configure(cfg, condition, ContactSensorCfg(
        name="benchmark_penetration", primary=ContactMatch("subtree", "^pelvis$", entity="robot"),
        fields=("found", "dist"), reduce="mindist", history_length=cfg.decimation
        * (2 if condition.solver == "half-dt" else 1),
    ))
    agent = load_rl_cfg(TASK)
    env = ManagerBasedRlEnv(cfg=cfg, device=condition.device)
    try:
        wrapper = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        if control is None:
            runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(wrapper, asdict(agent), device=condition.device)
            runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=condition.device)
            policy = runner.get_inference_policy(device=condition.device)
        else:
            shape = (condition.worlds, wrapper.num_actions)
            rng = torch.Generator(device=condition.device).manual_seed(condition.seed)

            def policy(_obs):
                if control == "zero":
                    return torch.zeros(shape, device=condition.device)
                return 2 * torch.rand(shape, device=condition.device, generator=rng) - 1

        with torch.inference_mode():
            return record(env, wrapper, policy, condition, waypoints)
    finally:
        env.close()


def record(env, wrapper, policy, condition, waypoints):
    import torch

    robot = env.scene["robot"]
    sensor = env.scene["feet_ground_contact"]
    foot_order = [next(i for i, name in enumerate(sensor.primary_names) if name.split("/")[-1] == foot)
                  for foot in FEET]
    sites, _ = robot.find_sites(("left_foot", "right_foot"), preserve_order=True)
    limits = env.sim.mj_model.actuator_forcerange[robot.indexing.ctrl_ids.cpu().numpy()]
    # G1 has symmetric actuator force limits. Unsupported layouts fail closed.
    if not ((limits[:, 1] > 0) & (limits[:, 0] == -limits[:, 1])).all():
        raise ValueError("the benchmark requires finite, symmetric positive actuator force limits")
    if not math.isfinite(float(limits.max())):
        raise ValueError("nonfinite actuator limit")
    dt = env.step_dt
    steps = round(condition.seconds / dt)
    if steps < 1 or not math.isclose(steps * dt, condition.seconds, abs_tol=1e-7):
        raise ValueError("episode duration must be a whole number of control periods")
    # Runner construction can consume random numbers. Re-seed so controls and
    # checkpoint runs use the same initial states.
    wrapper.seed(condition.seed)
    obs, _ = wrapper.reset()
    samples, commands, actions, torque, penetration = [], [], [], [], []
    rng = torch.Generator(device=env.device).manual_seed(condition.seed)
    kicks = torch.rand((3, condition.worlds, 2), generator=rng, device=env.device)
    push_steps = {int(steps * phase): index for index, phase in enumerate((0.2, 0.5, 0.8))}
    command = env.command_manager.get_command("twist")
    target = torch.as_tensor(waypoints, dtype=torch.float32, device=env.device) if waypoints is not None else None
    reached = torch.zeros(condition.worlds, dtype=torch.long, device=env.device)

    def sample():
        data = robot.data
        return (data.root_link_pos_w.clone(), data.root_link_quat_w.clone(),
                data.site_pos_w[:, sites].clone(), sensor.data.force[:, foot_order].norm(dim=-1),
                torch.isfinite(env.sim.data.qpos).all(-1) & torch.isfinite(env.sim.data.qvel).all(-1),
                sensor.data.found[:, foot_order] > 0)

    if torch.device(env.device).type == "cuda":
        torch.cuda.synchronize(env.device)
    start = time.perf_counter()
    samples.append(sample())
    for step in range(steps):
        push = condition.task == "stand" and step in push_steps
        if target is not None:
            delta = target[reached.clamp_max(len(target) - 1)] - (
                robot.data.root_link_pos_w[:, :2] - samples[0][0][:, :2])
            reached += ((delta.norm(dim=-1) <= 0.25) & (reached < len(target))).long()
            delta = target[reached.clamp_max(len(target) - 1)] - (
                robot.data.root_link_pos_w[:, :2] - samples[0][0][:, :2])
            yaw = robot.data.heading_w
            c, s = yaw.cos(), yaw.sin()
            local = torch.stack((c * delta[:, 0] + s * delta[:, 1], -s * delta[:, 0] + c * delta[:, 1]), -1)
            command[:, :2] = local * (0.5 / local.norm(dim=-1).clamp_min(0.5))[:, None]
            command[reached == len(target)] = 0
        elif push:
            kick = kicks[push_steps[step]]
            lo, hi = condition.push
            angle, magnitude = 2 * math.pi * kick[:, 0], lo + (hi - lo) * kick[:, 1]
            data = robot.data
            velocity = torch.cat((data.root_link_lin_vel_w, data.root_link_ang_vel_w), dim=-1)
            velocity[:, :2] += magnitude[:, None] * torch.stack((angle.cos(), angle.sin()), -1)
            robot.write_root_link_velocity_to_sim(velocity)
            env.sim.forward()
            env.sim.sense()
        if target is not None or push:
            # The wrapper returns cached observations. Refresh only the actor
            # group after changing its command or physical inputs.
            obs["actor"] = env.observation_manager.compute_group("actor")
        action = policy(obs)
        if wrapper.clip_actions is not None:
            action = action.clamp(-wrapper.clip_actions, wrapper.clip_actions)
        actions.append(action.clone())
        commands.append(command.clone())
        obs, _, _, _ = wrapper.step(action)
        pos, quat, foot, forces, valid, found = sample()
        samples.append((pos, quat, foot, forces, valid & torch.isfinite(action).all(-1), found))
        torque.append(robot.data.actuator_force.clone())
        contact = env.scene["benchmark_penetration"].data
        penetration.append((-contact.dist_history).clamp_min(0).flatten(1).amax(1))

    def array(items):
        return torch.stack(items).cpu().numpy()

    pos, quat, foot, forces, valid, found = map(array, zip(*samples))
    tr = Trajectory(dt, pos, quat, valid, array(actions), array(torque), limits[:, 1],
                    array(penetration), (~valid).sum(0), foot, forces, array(commands),
                    extras={"foot_contact": found})
    return tr, time.perf_counter() - start
