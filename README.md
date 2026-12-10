# g1-sim-bench

An independent evaluator for Unitree G1 locomotion policies trained with
[mjlab](https://github.com/mujocolab/mjlab) 1.6.1, plus small CPU tools for
model checks, seeded sweeps and system identification. Results and their
evidence files are in `results/`.

## Contents

- **`g1_bench/`** scores policies from mjlab's official flat G1 velocity task
  (RSL-RL trainer, MuJoCo Warp). It reads raw simulator state (pelvis pose,
  contacts, actions, torque, penetration) and applies fixed gates: upright,
  task, gait, smooth and physics. The stand suite requires its zero and random
  negative controls to fail. A protocol digest binds the gate settings and the
  SHA-256 of `gates.py` and `mjlab_rollout.py`. See
  [g1_bench/README.md](g1_bench/README.md).
- **`simlab/`** holds CPU tools: a model conformance checker with optional
  CoACD convex decomposition, a seeded sweep and regression comparison, and
  system identification on synthetic and real G1 arm data with MuJoCo's
  system-ID optimizer. See [simlab/README.md](simlab/README.md).

## Results

See the [receipt index](results/README.md) for the source of each reported
result. The package READMEs describe the scoring conditions.

- **Training.** The development training logs record two policies (seeds 42
  and 43), 4096 environments and 12,000 iterations each with mjlab defaults.
  One RTX PRO 6000 run used about 1.5 GPU-hours at 223k environment steps/s.
- **Walking: the evaluator caught a gait defect, and a one-reward fix passes.**
  The stock policies walk upright and pass the speed gate (median 0.44 and
  0.46 m/s at a 0.5 m/s command) but step at 3.77 and 3.88
  steps/s (median), above the 3.5 steps/s gait cap, so walk success is 0/256
  under both gate protocols. mjlab's G1 recipe ships its stride (`air_time`)
  reward at weight 0. `python -m g1_bench.finetune` resumes a stock policy
  with that reward on, and nothing else changed, including the gates. Both
  seeds were fine-tuned for 1,000 iterations (98M env steps, about 1 hour each
  on an RTX 3060). Seed 42 walks 252/256 = 0.984 [0.961, 0.994] on the
  development seed at a median 2.99 steps/s, and 251/256 = 0.980
  [0.955, 0.992] on a private seed run once. Seed 43, run afterwards with
  nothing changed, walks 256/256 on both (95% interval [0.985, 1.000]) at a
  median 2.55 steps/s. Alternation is 1.0 and the stand suite stays at 0.99
  for both. This is two training seeds and the only reward setting tried. See
  [the fine-tune results](g1_bench/README.md#gait-fine-tune-9-10-dec-2026) and
  the [seed-42 video](results/videos/mjlab_gait_a1_walk_seed29.mp4).
- **Standing under pushes passes.** Stand-suite success under v2 is 1.000 for
  both seeds (v1: 0.816 and 0.863, failing only on impact peaks). The
  seed-42 push sweep under v2 keeps 0.988 success at 0.9 m/s and drops to
  0.648 at 1.5 m/s. The fine-tuned walker keeps that push robustness, and at
  40 ms of lag it scores 0.578 against 0.348 for the policy it started from
  ([table](results/g1_bench/gait_a1/sweep_v2_stock_vs_gait.md)).
- **Two-seed push/lag comparison.** At 1.2 m/s, both training seeds score
  0.922 under v2. At eight steps of actuator lag (40 ms) and a 0.6 m/s push,
  seed 42 scores 0.348 and seed 43 scores 0.191. See the
  [256-world results per condition](results/g1_bench/sweep_v2_s42_vs_s43.md).
- **Real-data system ID.** On 30 Hz Unitree G1 arm teleoperation logs, a
  22-parameter physics fit reaches 16.93 mrad held-out RMSE against 27.8 for
  Menagerie's defaults, but a single shared lag of about 0.13 s already gives
  17.25. What the data identifies is the total lag, not the gains.
- **Convex decomposition.** On the converted G1 URDF, 20 collision meshes are
  non-convex. CoACD raises the median mesh-to-hull volume ratio from 0.62 to
  0.87 but needs 727 parts, too many for fast contact.

`results/` holds the gate reports (`g1_bench/`), sweep summaries, protocol
digests, system-ID receipts (`sysid/`), the CoACD report (`robotcheck/`) and
two rendered rollouts (`videos/`). `results/SHA256SUMS` lists every file.
Commit hashes and cluster job numbers inside these files refer to the
development repository this code was extracted from.

## Running

The two packages use separate Python 3.12 environments.

- `g1_bench`: an environment built from mjlab 1.6.1's own lockfile
  (mjlab 1.6.1, mujoco-warp 3.11.0, rsl-rl-lib 5.4.2). Training and
  evaluation ran on CUDA GPUs.
- `simlab`: mujoco-core 4.1.0 with NumPy and SciPy. The system-ID tests also
  need mujoco-core's `sysid` extra (for example `colorama`). CoACD is
  optional.

```bash
# Evaluate a checkpoint from mjlab's flat G1 task (MJLAB_PY = the mjlab env's python).
uv run --offline --no-project --python "$MJLAB_PY" python -B -m g1_bench \
  /path/to/checkpoint.pt --task stand --seed 30 --worlds 16 --suite --out /tmp/g1-stand.json

# CPU tests that run in the mjlab environment.
"$MJLAB_PY" -B -m pytest -q g1_bench simlab/tests \
  --ignore simlab/tests/test_sysid.py --ignore simlab/tests/test_sysid_lerobot.py
```

The package READMEs give the full commands, including training, sweeps,
video rendering, system ID and the optional Slurm scripts in `g1_bench/hpc/`.

## Limits

- Except for the fine-tuned walkers' private-seed runs (whose reports name the
  seed and are kept out of this repository), these are development results on
  public seeds, not a held-out evaluation.
- In a separate development replay, a v1 stand run differed from the saved
  trace in 2 of 256 episodes.
- The protocol digest does not cover `g1_bench/__main__.py` (report code,
  route visit radius, suite contents).
- Protocol v2 counts a touchdown only after 3 airborne control samples. A
  crafted 6 steps/s patter with air phases just under that reads about
  2 steps/s and can pass the gait gate (found in review, not in the trained
  policies); see `g1_bench/README.md`, Limits.
- The system-ID model welds the pelvis, assumes perfect gravity compensation
  and leaves out contact, so it cannot express the steady joint offsets in the
  data. It does not certify hardware calibration.

## Licence

MIT, see [LICENSE](LICENSE). Third-party credits, including the BSD-3-Clause
licence of the Unitree G1 model from MuJoCo Menagerie, are in [NOTICE](NOTICE).
