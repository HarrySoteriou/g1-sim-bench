"""Render one benchmark rollout to MP4 with mjlab's offscreen renderer.

The rollout is the scored one: `configure` and `record` from `mjlab_rollout` run
unchanged, so the frozen protocol digests still hold. Frames come from
`ManagerBasedRlEnv.render()` after every control step. The rendered worlds are
scored with the same gates, and the result is printed as JSON.

    MUJOCO_GL=egl python -m g1_bench.video CKPT --task stand --seed 30 --out stand.mp4
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .__main__ import score, sha256
from .mjlab_rollout import MJLAB, Condition, TASK, configure, record


class Filming:
    """The RSL-RL wrapper `record` steps, plus one rendered frame per step."""

    def __init__(self, wrapper, write):
        self._wrapper, self._write = wrapper, write

    def __getattr__(self, name):
        return getattr(self._wrapper, name)

    def step(self, action):
        out = self._wrapper.step(action)
        self._write(self._wrapper.unwrapped.render())
        return out


def render(condition, checkpoint, out, width=640, height=480):
    from importlib.metadata import version

    if version("mjlab") != MJLAB:
        raise RuntimeError(f"use the allocated mjlab {MJLAB} environment")
    import imageio.v2 as imageio
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.sensor import ContactMatch, ContactSensorCfg
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    cfg = load_env_cfg(TASK, play=True)
    # Same penetration sensor as `collect` for the nominal solver; `record` reads it.
    configure(cfg, condition, ContactSensorCfg(
        name="benchmark_penetration", primary=ContactMatch("subtree", "^pelvis$", entity="robot"),
        fields=("found", "dist"), reduce="mindist", history_length=cfg.decimation))
    cfg.viewer.width, cfg.viewer.height = width, height
    agent = load_rl_cfg(TASK)
    env = ManagerBasedRlEnv(cfg=cfg, device=condition.device, render_mode="rgb_array")
    try:
        wrapper = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(wrapper, asdict(agent), device=condition.device)
        runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=condition.device)
        policy = runner.get_inference_policy(device=condition.device)
        with imageio.get_writer(out, fps=round(1 / env.step_dt), codec="libx264", quality=8) as video, \
                torch.inference_mode():
            tr, _ = record(env, Filming(wrapper, video.append_data), policy, condition, None)
    finally:
        env.close()
    return tr


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="trusted local mjlab v1.6.1 G1 checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="new .mp4 path")
    parser.add_argument("--task", choices=("stand", "walk"), default="walk")
    parser.add_argument("--worlds", type=int, default=3, help="the camera tracks world 0; 2 neighbours show")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--push", type=float, nargs=2, default=(0.2, 0.6), metavar=("LO", "HI"))
    parser.add_argument("--protocol", choices=("v1", "v2"), default="v2")
    args = parser.parse_args()
    if not args.checkpoint.is_file() or args.out.exists() or args.out.suffix != ".mp4":
        parser.error("checkpoint must exist and --out must be a new .mp4 path")
    condition = Condition(args.task, args.worlds, args.seconds, args.seed, args.device, push=tuple(args.push))
    tr = render(condition, args.checkpoint, args.out)
    report = score(tr, condition, protocol=args.protocol)
    print(json.dumps({"video": args.out.name, "video_sha256": sha256(args.out), "checkpoint": str(args.checkpoint),
                      "checkpoint_sha256": sha256(args.checkpoint), "condition": asdict(condition), "protocol": args.protocol,
                      "frames": tr.horizon, "episodes": report["episodes"], "gates": report["gates"],
                      "quantiles": report["quantiles"]}))


if __name__ == "__main__":
    main()
