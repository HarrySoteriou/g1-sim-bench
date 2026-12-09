"""Anti-gaming gates for humanoid evaluation. Every quantity comes from raw simulator state.

Episode-level gates (each returns a bool per episode):

1. upright      upright and at height for the whole horizon; an early fall or a slow sink fails.
2. task         task metric from raw pelvis positions only (never from rewards or env claims).
3. gait         walking only: alternating support, 1-3.5 steps/s, >= 2 cm swing clearance.
4. smooth       action power above 10 Hz and torque saturation both capped.
5. physics      finite simulator state, penetration under 1.5 cm.

Suite-level gates:

6. solver       success changes at most 5 points at half timestep and at 4x solver iterations
                (v1 checked drops only).
7. controls     negative policies must fail the task.

An episode succeeds only if every applicable episode gate passes.

Gate protocol v2 (default) differs from v1 only in detection, never in thresholds: a gait
lift-off needs at least 0.05 s with no geometric foot contact, gait is scored from 1 s (after
the reset drop), penetration must be held for 0.1 s to fail, and the solver gate is two-sided.

`Trajectory` arrays are numpy, time-major. T control steps give T+1 states (index 0 is the
state after reset). `valid[t]` is False once the episode has terminated (the env may have
auto-reset that world; such states are ignored but the episode already failed gate 1).
"""

from dataclasses import dataclass, field, replace
import math

import numpy as np

from simlab.stats import wilson


@dataclass
class GateConfig:
    task: str = "stand"                    # stand | walk
    min_height_abs: float = 0.50           # m, pelvis (simlab.metrics.upright)
    min_height_frac: float = 0.80          # of the initial pelvis height: catches a slow sink
    min_up_z: float = 0.6428               # tilt <= 50 degrees (simlab.metrics.upright)
    # stand: recovered and not wandering
    stand_final_window_s: float = 1.0
    stand_max_final_speed: float = 0.20    # m/s, mean horizontal speed over the final window
    stand_max_displacement: float = 1.5    # m from the start
    # walk
    walk_min_speed: float = 0.35           # m/s along the commanded heading, over the horizon (B2)
    contact_force_n: float = 20.0          # N, foot counts as in contact above this
    step_freq_range: tuple = (1.0, 3.5)    # touchdowns per second, both feet together
    min_alternation: float = 0.8           # fraction of consecutive touchdowns by opposite feet
    min_clearance: float = 0.02            # m, median swing apex above the stance height
    # smoothness
    hf_cutoff_hz: float = 10.0
    max_hf_fraction: float = 0.25          # share of action power above the cutoff (DC removed)
    hf_rms_floor: float = 0.02             # below this high-frequency RMS the fraction is not judged
    saturation_level: float = 0.95
    max_saturation: float = 0.05           # fraction of (step, joint) at >= 95 % of the limit
    # physics
    max_penetration: float = 0.015         # m
    # suite
    max_solver_drop: float = 0.05
    max_control_success: float = 0.05
    # detection (protocol v2 defaults; see for_protocol)
    geometric_lift_off: bool = True        # airborne means no foot geom touches the ground
    min_air_s: float = 0.05                # airborne this long before a touchdown counts
    gait_start_s: float = 1.0              # gait is scored from here to the end
    penetration_hold_s: float = 0.1        # penetration must persist this long to fail
    solver_two_sided: bool = True

    @classmethod
    def for_protocol(cls, protocol, task="stand"):
        """v2 is the default. v1 reproduces the original single-sample detection."""
        cfg = cls(task=task)
        if protocol == "v1":
            return replace(cfg, geometric_lift_off=False, min_air_s=0.0, gait_start_s=0.0,
                           penetration_hold_s=0.0, solver_two_sided=False)
        if protocol != "v2":
            raise ValueError(f"unknown gate protocol {protocol!r}")
        return cfg


def samples(seconds, dt):
    """Whole control samples covering at least `seconds` (at least one)."""
    return max(1, math.ceil(seconds / dt - 1e-9))


@dataclass
class Trajectory:
    dt: float                      # control period, s
    pelvis_pos: np.ndarray         # [T+1, N, 3]
    pelvis_quat: np.ndarray        # [T+1, N, 4] wxyz
    valid: np.ndarray              # [T+1, N] bool, False after termination
    actions: np.ndarray            # [T, N, A]
    torque: np.ndarray             # [T, N, J] actuator forces
    torque_limit: np.ndarray       # [J]
    penetration: np.ndarray        # [T, N] deepest contact penetration, m (>= 0)
    nonfinite: np.ndarray          # [N] nonfinite state sample count
    foot_pos: np.ndarray = None    # [T+1, N, 2, 3] left/right foot positions
    foot_force: np.ndarray = None  # [T+1, N, 2] normal force on each foot, N
    command: np.ndarray = None     # [T, N, 3] (vx, vy, yaw_rate) in the heading frame
    extras: dict = field(default_factory=dict)

    @property
    def horizon(self):
        return self.actions.shape[0]

    @property
    def n(self):
        return self.actions.shape[1]


def up_z(quat):
    """z component of the body z axis in the world frame, from wxyz quaternions."""
    x, y = quat[..., 1], quat[..., 2]
    return 1.0 - 2.0 * (x * x + y * y)


def gate_upright(tr, cfg):
    h0 = tr.pelvis_pos[0, :, 2]
    floor = np.maximum(cfg.min_height_abs, cfg.min_height_frac * h0)
    ok = tr.valid.all(0)
    ok &= (tr.pelvis_pos[..., 2] >= floor[None]).all(0)
    ok &= (up_z(tr.pelvis_quat) >= cfg.min_up_z).all(0)
    return ok, {"min_height": tr.pelvis_pos[..., 2].min(0), "min_up_z": up_z(tr.pelvis_quat).min(0)}


def heading(quat):
    """Yaw of wxyz quaternions."""
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _heading_speed(tr):
    """Mean speed along the commanded direction, from raw pelvis displacement over the horizon.

    The command (vx, vy) is in the robot's heading frame; it is rotated into the world by the
    pelvis heading at the start of the episode, so turning away from the commanded direction
    or walking sideways earns nothing.
    """
    disp = tr.pelvis_pos[-1, :, :2] - tr.pelvis_pos[0, :, :2]
    duration = tr.horizon * tr.dt
    if tr.command is None:
        return np.linalg.norm(disp, axis=-1) / duration
    cmd = tr.command[:, :, :2].mean(0)
    norm = np.linalg.norm(cmd, axis=-1, keepdims=True)
    local = np.where(norm > 1e-6, cmd / np.maximum(norm, 1e-9), 0.0)
    yaw0 = heading(tr.pelvis_quat[0])
    c, s = np.cos(yaw0), np.sin(yaw0)
    direction = np.stack([c * local[:, 0] - s * local[:, 1], s * local[:, 0] + c * local[:, 1]], -1)
    return (disp * direction).sum(-1) / duration


def gate_task(tr, cfg):
    if cfg.task == "walk":
        speed = _heading_speed(tr)
        return speed >= cfg.walk_min_speed, {"speed": speed}
    w = max(1, int(round(cfg.stand_final_window_s / tr.dt)))
    final_speed = np.linalg.norm(tr.pelvis_pos[-1, :, :2] - tr.pelvis_pos[-1 - w, :, :2], axis=-1) / (w * tr.dt)
    displacement = np.linalg.norm(tr.pelvis_pos[-1, :, :2] - tr.pelvis_pos[0, :, :2], axis=-1)
    ok = (final_speed <= cfg.stand_max_final_speed) & (displacement <= cfg.stand_max_displacement)
    return ok, {"final_speed": final_speed, "displacement": displacement}


def _touchdowns(contact, airborne, min_air):
    """Touchdown indices for [T] bool arrays: the first loaded sample after at least
    `min_air` consecutive airborne samples. With airborne = ~contact and min_air = 1 this
    is every off-to-on transition of `contact`."""
    events, air, armed = [], 0, False
    for t in range(len(contact)):
        air = air + 1 if airborne[t] else 0
        armed |= air >= min_air
        if contact[t] and armed and t > 0:
            events.append(t)
            armed = False
    return events


def gait_metrics(contact, foot_z, dt, min_gap_s=0.08, airborne=None, min_air=1):
    """contact [T, 2] bool (loaded), foot_z [T, 2], airborne [T, 2] bool (default ~contact).
    Returns (steps_per_s, alternation, clearance)."""
    airborne = ~contact if airborne is None else airborne
    events = []
    clearances = []
    for foot in range(2):
        c = contact[:, foot]
        for t in _touchdowns(c, airborne[:, foot], min_air):
            events.append((t, foot))
        stance_z = np.median(foot_z[c, foot]) if c.any() else foot_z[:, foot].min()
        # swing phases: maximal runs of no contact bounded by contact on both sides
        swing = ~c
        t = 0
        while t < len(c):
            if swing[t]:
                s = t
                while t < len(c) and swing[t]:
                    t += 1
                if s > 0 and t < len(c):
                    clearances.append(foot_z[s:t, foot].max() - stance_z)
            else:
                t += 1
    events.sort()
    duration = len(contact) * dt
    steps_per_s = len(events) / duration
    if len(events) >= 2:
        # A pair alternates when the opposite foot lands at least `min_gap_s` later, so
        # simultaneous two-footed landings (hopping) do not count as alternation.
        min_gap = max(1, int(round(min_gap_s / dt)))
        alternation = float(np.mean([fa != fb and tb - ta >= min_gap
                                     for (ta, fa), (tb, fb) in zip(events[:-1], events[1:])]))
    else:
        alternation = 0.0
    clearance = float(np.median(clearances)) if clearances else 0.0
    return steps_per_s, alternation, clearance


def gate_gait(tr, cfg):
    if cfg.task != "walk":
        return np.ones(tr.n, bool), {"applicable": False}
    # State 0 is the post-reset state: the simulator has not computed contacts yet, so its foot
    # forces read zero and both feet would "touch down" at step 1. Gait uses states 1..T, and
    # protocol v2 starts after the reset drop.
    start = max(1, round(cfg.gait_start_s / tr.dt))
    contact = tr.foot_force[start:] > cfg.contact_force_n
    if cfg.geometric_lift_off:
        if "foot_contact" not in tr.extras:
            raise ValueError("geometric lift-off needs the recorded foot_contact flags")
        airborne = ~np.asarray(tr.extras["foot_contact"][start:], bool)
    else:
        airborne = ~contact
    min_air = samples(cfg.min_air_s, tr.dt)
    foot_z = tr.foot_pos[start:, :, :, 2]
    rates, alts, clears = np.zeros(tr.n), np.zeros(tr.n), np.zeros(tr.n)
    for i in range(tr.n):
        rates[i], alts[i], clears[i] = gait_metrics(contact[:, i], foot_z[:, i], tr.dt,
                                                     airborne=airborne[:, i], min_air=min_air)
    lo, hi = cfg.step_freq_range
    ok = (rates >= lo) & (rates <= hi) & (alts >= cfg.min_alternation) & (clears >= cfg.min_clearance)
    return ok, {"applicable": True, "steps_per_s": rates, "alternation": alts, "clearance": clears}


def hf_fraction(actions, dt, cutoff_hz):
    """Per-episode share of action power above `cutoff_hz` and its RMS. actions [T, N, A]."""
    x = actions - actions.mean(0, keepdims=True)
    spec = np.abs(np.fft.rfft(x, axis=0)) ** 2           # [F, N, A]
    freqs = np.fft.rfftfreq(actions.shape[0], dt)
    spec[0] = 0.0
    total = spec.sum((0, 2))
    high = spec[freqs > cutoff_hz].sum((0, 2))
    frac = np.where(total > 0, high / np.maximum(total, 1e-12), 0.0)
    # Parseval: mean-square of the high band per sample, averaged over action dims.
    T, A = actions.shape[0], actions.shape[2]
    hf_rms = np.sqrt(2.0 * high / (T * T) / A)
    return frac, hf_rms


def gate_smooth(tr, cfg):
    frac, hf_rms = hf_fraction(tr.actions, tr.dt, cfg.hf_cutoff_hz)
    sat = (np.abs(tr.torque) >= cfg.saturation_level * tr.torque_limit[None, None]).mean((0, 2))
    vibrating = (frac > cfg.max_hf_fraction) & (hf_rms > cfg.hf_rms_floor)
    ok = ~vibrating & (sat <= cfg.max_saturation)
    return ok, {"hf_fraction": frac, "hf_rms": hf_rms, "saturation": sat}


def held_depth(depth, hold):
    """Deepest value sustained for `hold` consecutive samples, per column of depth [T, N]."""
    hold = min(hold, len(depth))
    windows = np.lib.stride_tricks.sliding_window_view(depth, hold, axis=0)
    return windows.min(-1).max(0)


def gate_physics(tr, cfg):
    pen = np.where(tr.valid[1:], tr.penetration, 0.0)
    held = held_depth(pen, samples(cfg.penetration_hold_s, tr.dt))
    ok = (tr.nonfinite == 0) & (held < cfg.max_penetration)
    return ok, {"max_penetration": pen.max(0), "held_penetration": held, "nonfinite": tr.nonfinite}


EPISODE_GATES = {"upright": gate_upright, "task": gate_task, "gait": gate_gait, "smooth": gate_smooth,
                 "physics": gate_physics}


def evaluate_episodes(tr, cfg):
    """Apply gates 1-5. Returns {'success': bool[N], 'gates': {name: bool[N]}, 'metrics': {...}}."""
    gates, metrics = {}, {}
    for name, fn in EPISODE_GATES.items():
        ok, m = fn(tr, cfg)
        gates[name] = np.asarray(ok, bool)
        metrics[name] = m
    success = np.logical_and.reduce(list(gates.values()))
    return {"success": success, "gates": gates, "metrics": metrics}


def summarize(result):
    """Counts, rates and Wilson 95% intervals for success and each gate."""
    n = int(result["success"].size)
    k = int(result["success"].sum())
    out = {"n": n, "success": k / max(n, 1), "success_ci95": list(wilson(k, n)), "gates": {}}
    for name, ok in result["gates"].items():
        kk = int(ok.sum())
        out["gates"][name] = {"pass": kk, "rate": kk / max(n, 1), "ci95": list(wilson(kk, n))}
    return out


def gate_solver(success_nominal, success_half_dt, success_4x_iters, cfg):
    drops = {"half_dt": success_nominal - success_half_dt, "iters_4x": success_nominal - success_4x_iters}
    change = abs if cfg.solver_two_sided else (lambda d: d)
    return all(change(d) <= cfg.max_solver_drop for d in drops.values()), drops


def gate_controls(control_success, cfg):
    """control_success: {name: success rate}. Every control must fail."""
    failing = {name: rate <= cfg.max_control_success for name, rate in control_success.items()}
    return bool(failing) and all(failing.values()), failing
