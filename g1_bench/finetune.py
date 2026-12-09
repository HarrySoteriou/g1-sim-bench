"""Fine-tune a stock mjlab G1 velocity checkpoint with a stride reward.

The stock G1 recipe leaves mjlab's `air_time` reward at weight 0, and the policy walks at
3.7-4.1 steps/s, above g1_bench's 3.5 steps/s gait cap. This resumes a checkpoint with that
reward switched on: each foot is rewarded while its current air time lies in
[air_min, air_max] seconds, so longer swings pay and a fast patter does not. Everything
else is the stock recipe. The gate thresholds are not touched.

    python -m g1_bench.finetune CHECKPOINT --log-root DIR --iterations 1000 \
        --air-weight 0.5 --air-min 0.2 --seed 42
"""

import argparse
import dataclasses
import shutil
from pathlib import Path

TASK = "Mjlab-Velocity-Flat-Unitree-G1"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--log-root", type=Path, required=True)
    p.add_argument("--iterations", type=int, default=1000, help="additional PPO iterations")
    p.add_argument("--air-weight", type=float, default=0.5)
    p.add_argument("--air-min", type=float, default=0.2, help="s; air time below this earns nothing")
    p.add_argument("--air-max", type=float, default=0.5, help="s; air time above this earns nothing")
    p.add_argument("--command-threshold", type=float, default=0.1,
                   help="m/s; mjlab's default 0.5 would exclude the 0.5 m/s walk command")
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-name", default="gait")
    a = p.parse_args()

    import mjlab.tasks  # noqa: F401  (registers the tasks)
    from mjlab.scripts.train import TrainConfig, launch_training

    cfg = TrainConfig.from_task(TASK)
    term = cfg.env.rewards["air_time"]
    term.weight = a.air_weight
    term.params.update(threshold_min=a.air_min, threshold_max=a.air_max,
                       command_threshold=a.command_threshold)
    cfg.env.scene.num_envs = a.num_envs
    cfg.env.seed = cfg.agent.seed = a.seed
    cfg.agent.logger = "tensorboard"
    cfg.agent.run_name = a.run_name
    cfg.agent.max_iterations = a.iterations
    cfg = dataclasses.replace(cfg, log_root=str(a.log_root))  # TrainConfig is frozen

    # mjlab resumes from <log_root>/<experiment>/<load_run>/<load_checkpoint>.
    base = a.log_root / cfg.agent.experiment_name / "base"
    base.mkdir(parents=True, exist_ok=True)
    shutil.copy2(a.checkpoint, base / a.checkpoint.name)
    cfg.agent.resume = True
    cfg.agent.load_run = "^base$"
    cfg.agent.load_checkpoint = a.checkpoint.name
    print(f"air_time: weight {term.weight}, params {term.params}")
    launch_training(task_id=TASK, args=cfg)


if __name__ == "__main__":
    main()
