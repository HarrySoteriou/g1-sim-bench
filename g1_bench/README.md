# Unitree G1 benchmark

Use the official mjlab `v1.6.1` flat G1 task and RSL-RL trainer. MuJoCo Warp owns
simulation, and the published G1 task owns its model, observations and actions.
This repository adds the adapter and independent raw-state evaluation.
[Upstream task](https://github.com/mujocolab/mjlab/tree/v1.6.1) ·
[RSL-RL integration](https://mujocolab.github.io/mjlab/main/source/training/rsl_rl.html)

Use an existing allocated environment with mjlab 1.6.1 and its matching
dependencies. `MJLAB_PY` is the path to its Python executable. The checkpoint
must come from that release's flat G1 task. Load only a trusted checkpoint.

```bash
# Training is a separate, explicitly scheduled workload. Start with one GPU.
uv run --offline --no-project --python "$MJLAB_PY" python -m mjlab.scripts.train \
  Mjlab-Velocity-Flat-Unitree-G1 --env.scene.num-envs 4096 --agent.logger tensorboard

# Public development replay before any committed suite.
uv run --offline --no-project --python "$MJLAB_PY" python -B -m g1_bench \
  /path/to/checkpoint.pt --task walk --seed 29 --worlds 16 --out /tmp/g1-walk.json

# Independent stand-under-pushes gates, two solver variants and negative controls.
uv run --offline --no-project --python "$MJLAB_PY" python -B -m g1_bench \
  /path/to/checkpoint.pt --task stand --seed 30 --worlds 16 --suite --out /tmp/g1-stand.json
```

Walk uses a forward command. Stand applies three reproducible planar velocity
disturbances. Both score the fixed horizon from recorded pelvis pose, contacts,
actions, torque, penetration and finite simulator state. Alternate solver
settings preserve the control period. The stand suite requires both zero and
random actions to fail its negative-control gate. A report contains per-world success, Wilson
intervals, gate rates, checkpoint digest and collection throughput including
host transfer. Seed and world count are part of the protocol.

For waypoint evaluation, pass `--route` with a JSON array such as
`[[0.75, 0.0], [1.50, 0.0]]`. The built-in outer controller requests
body-relative velocity from the upstream policy. The evaluator counts visits
in order from measured world positions, relative to each starting position.
`--claim` optionally supplies the claimed visit count to check against that
record. This is a scripted controller and claim verifier.

Before a private evaluation, obtain the protocol commitment by appending
`--protocol-only` to the intended command. On the actual run supply
`--expect-protocol-sha256` with that pre-recorded digest. Keep the report and
protocol inputs outside Git. Each output file is created exclusively. The
external evaluator manages access to private seeds and one-run accounting.

This baseline uses mjlab's robot, actuator layout, and reset distribution.
Compare it on identical hardware, seeds, conditions, and gates before choosing
defaults. The recorded finite-state check is specific to this baseline. It does
not report native CPU MuJoCo warning counts.

Stand runs take `--push LO HI` (push speed range, m/s) and `--lag N` (actuator
command delay in physics steps). `push_sweep.json` runs both through
`python -m simlab.sweep run --spec g1_bench/push_sweep.json --out DIR --param checkpoint=PATH`.
The spec names its gate protocol (`"protocol": "v2"`), so the protocol is part of its hash.

`--protocol` selects the gate protocol. v2, the default, keeps every threshold and changes
detection only:
- a gait lift-off needs at least 0.05 s with no geometric foot contact (mjlab's `found`);
- gait is scored from 1 s to the end, so the reset drop is excluded;
- penetration must stay above 1.5 cm for 0.1 s to fail, and the peak is still reported;
- the solver gate is two-sided.

v1 is the original single-sample detection. The protocol digest binds the gate protocol, its
thresholds and the SHA-256 of `gates.py` and `mjlab_rollout.py`. `--trajectory PATH` saves the
nominal run's raw arrays for offline analysis.

`python -m g1_bench.video CKPT --task walk|stand --seed N --out FILE.mp4` renders one rollout,
scored under the same conditions, with mjlab's offscreen renderer at 640×480 and 50 fps. It
reuses `configure` and `record` unchanged, so the protocol digests still hold. The camera
tracks world 0, and two neighbouring worlds show. The script prints JSON with the SHA-256 of the
checkpoint and the video, and the gate result for the
rendered worlds. On WSL2, `MUJOCO_GL=egl` works through Mesa's D3D12 driver, so OSMesa is not
needed. The 9 Dec renders of the seed-42 policy at iteration 11,999 show:
- walking at 0.5 m/s, seed 29: upright 3/3, gait 0/3 at 3.77 steps/s, as in the table below;
- standing under three 0.9 m/s pushes, seed 30: 3/3 pass.

## Development results, 8 Dec 2026

The development training logs record two policies using mjlab defaults, with seeds 42 and 43, 4096 environments and 12,000 iterations each. One RTX PRO 6000 run used about 1.5 GPU-hours at 223k environment steps/s. The benchmark receipts cover evaluation only.

Each cell below scores 256 worlds, with walk on seed 29 and the stand suite on seed 30. All cells come from commit `9591178` on an RTX 3060. The walk rows and the stand success row score one saved trace under both protocols. The half-dt and 4× iteration rows use separate rollouts for each protocol. In a separate development replay, a v1 stand run differed from the saved trace in 2 of 256 episodes.

| Gate | s42 v1 | s42 v2 | s43 v1 | s43 v2 |
|---|---|---|---|---|
| walk success | 0.000 | 0.000 | 0.000 | 0.000 |
| walk steps/s, median | 4.7 | 3.77 | 4.9 | 3.88 |
| walk alternation, median | 0.59 | 1.00 | 0.61 | 1.00 |
| walk physics | 0.914 | 1.000 | 0.871 | 1.000 |
| stand success | 0.816 | 1.000 | 0.863 | 1.000 |
| stand success at half dt | 0.973 | 0.996 | 0.980 | 1.000 |
| stand success at 4× iterations | 0.812 | 1.000 | 0.859 | 1.000 |

Upright and smooth are 1.0 in every cell. Task is also 1.0 everywhere except s42 at half dt, where it is 255 of 256 under both protocols. That single task failure accounts for the 0.996 success rate for s42 v2. The zero and random controls failed in all four stand-suite runs.

Under v2, every walking episode fails the gait gate and passes the other four gates. Median cadence is 3.77 and 3.88 steps/s for seeds 42 and 43, respectively, above the 3.5 steps/s cap.

Standing at nominal settings under v1 fails on impact peaks, with saved-trace peaks of 2.2–2.5 cm across the two seeds. No episode in the v2 stand runs holds penetration above 1.5 cm for 0.1 s.

In a separate development comparison, v1 per-gate counts differed by at most 3 of 256 episodes from the RTX PRO 6000 run.

In the s42 stand sweep from `push_sweep.json` (seed 31), v1 and v2 differ in how they score penetration. In each cell below, v1 comes from the RTX Pro 6000 and v2 from the RTX 3060. The v1 column is cluster job 498964. It ran the earlier spec, which did not name a protocol, so the default at the time scored it under v1. The v2 column passed `--param protocol=v2`.

| Condition | Success, v1 / v2 | Upright, v1 / v2 | Physics, v1 / v2 |
|---|---|---|---|
| Push 0.3 m/s | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Push 0.6 m/s | 0.516 / 1.000 | 1.000 / 1.000 | 0.516 / 1.000 |
| Push 0.9 m/s | 0.082 / 0.988 | 1.000 / 1.000 | 0.082 / 0.996 |
| Push 1.2 m/s | 0.004 / 0.922 | 0.996 / 0.996 | 0.004 / 1.000 |
| Push 1.5 m/s | 0.000 / 0.648 | 0.941 / 0.941 | 0.004 / 0.977 |
| Push 0.6 m/s, lag 2 | 0.453 / 1.000 | 1.000 / 1.000 | 0.453 / 1.000 |
| Push 0.6 m/s, lag 4 | 0.273 / 0.996 | 1.000 / 1.000 | 0.273 / 1.000 |
| Push 0.6 m/s, lag 8 | 0.004 / 0.348 | 0.867 / 0.844 | 0.004 / 0.922 |

The nominal mjlab physics step is 5 ms. Lag of 2, 4 and 8 steps corresponds to 10, 20 and 40 ms, respectively.

Under v2, task tracking drops to 0.67 at 1.5 m/s, and falls occur at 40 ms of lag. Contact scoring can also reject an episode independently. In the 0.9 m/s development episode log, one world fails only the physics gate.

The lag-8 upright cell differs by 6 of 256 episodes. That gap mixes the hardware change with the protocol change.

### Two-seed v2 push and lag sweep

The two training seeds were evaluated under v2 on the same laptop RTX 3060, using sweep seed 31 and
256 episodes per condition. Seed 42 ran at `9591178`. Seed 43 ran at `6ffeb13` with the same scoring,
rollout and sweep files.

| Condition | Success s42 | Success s43 | Upright s42 / s43 |
|---|---:|---:|---:|
| Push 0.3 m/s | 1.000 | 1.000 | 1.000 / 1.000 |
| Push 0.6 m/s | 1.000 | 0.996 | 1.000 / 1.000 |
| Push 0.9 m/s | 0.988 | 0.996 | 1.000 / 1.000 |
| Push 1.2 m/s | 0.922 | 0.922 | 0.996 / 1.000 |
| Push 1.5 m/s | 0.648 | 0.688 | 0.941 / 0.977 |
| Push 0.6 m/s, lag 2 | 1.000 | 1.000 | 1.000 / 1.000 |
| Push 0.6 m/s, lag 4 | 0.996 | 1.000 | 1.000 / 1.000 |
| Push 0.6 m/s, lag 8 | 0.348 | 0.191 | 0.844 / 0.504 |

The push sweep is similar across the two training seeds. At eight lag steps, the two runs differ
substantially in success and upright survival. With two training seeds, report that latency
sensitivity as seed-dependent and avoid a population-wide robustness claim.

## Gait fine-tune, 9-10 Dec 2026

The stock policies of all three training seeds (42, 43, 44) walk upright and pass the speed
gate (median 0.44, 0.46 and 0.45 m/s at a 0.5 m/s command) but fail the gait gate on
cadence (3.7-4.2 steps/s against the 3.5 cap), so walk success is 0/256 for each. mjlab's
G1 recipe sets its `air_time` reward to weight 0. `python -m g1_bench.finetune` resumes a
checkpoint with that reward switched on: weight 0.5, paying each foot while its air time is
between 0.2 and 0.5 s, with the command threshold lowered to 0.1 so the 0.5 m/s walk command
counts. Nothing else in the recipe or the gates changes.

Each stock policy at iteration 11,999 was fine-tuned for 1,000 iterations (98M env steps,
1-1.2 h on an RTX 3060) with the same settings. This was the only reward setting tried;
seeds 43 and 44 were run after seed 42 passed, with nothing changed. Scoring code is
`9591178`, protocol v2, 256 worlds per cell; development seeds 29 (walk) and 30 (stand).
Each private seed was run once per policy.

| Training seed | Walk, development | Walk, private | Cadence, development, p10 / median / p90 / max (steps/s) | Stand suite, development / private (nominal, half dt, 4x iterations) |
|---|---|---|---|---|
| 42 | 252/256 = 0.984 [0.961, 0.994] | 251/256 = 0.980 [0.955, 0.992] | 2.88 / 2.99 / 3.22 / 3.33 (private max 3.44) | 0.992, 0.992, 0.992 / 0.988, 0.996, 0.988 |
| 43 | 256/256 = 1.000 [0.985, 1.000] | 256/256 = 1.000 [0.985, 1.000] | 2.44 / 2.55 / 2.55 / 2.77 (private max 2.66) | 0.992, 0.996, 0.988 / 0.988, 0.992, 0.988 |
| 44 | 256/256 = 1.000 [0.985, 1.000] | 256/256 = 1.000 [0.985, 1.000] | 2.55 / 2.55 / 2.66 / 2.77 (private max 2.77) | 0.984, 0.992, 0.984 / 1.000, 1.000, 1.000 |

The solver and control gates pass for every policy on both seeds. The seed-42 walk failures
are task-speed failures; gait, upright, smooth and physics pass in every development episode
of all three policies. Seed 42 settles at about 3.0 steps/s, seeds 43 and 44 at about 2.5,
all under the cap. This is three training seeds and one reward setting.

The same stand push/lag sweep (v2, sweep seed 31, 256 worlds per cell) on the fine-tuned
seed-42 policy, next to the stock seed-42 policy it started from:

| Condition | Stock s42 | Fine-tuned |
|---|---:|---:|
| Push 0.3 / 0.6 / 0.9 m/s | 1.000 / 1.000 / 0.988 | 1.000 / 0.980 / 0.992 |
| Push 1.2 / 1.5 m/s | 0.922 / 0.648 | 0.887 / 0.648 |
| Push 0.6 m/s, lag 2 / 4 steps (10 / 20 ms) | 1.000 / 0.996 | 0.996 / 0.984 |
| Push 0.6 m/s, lag 8 steps (40 ms) | 0.348 (upright 0.844) | 0.578 (upright 0.930) |

Push robustness is unchanged within the intervals. At 40 ms of lag the fine-tuned policy
does better than the policy it started from; with one swept fine-tuned seed, and the two stock
seeds already differing there (0.348 and 0.191), this is not a general latency claim.

## Limits

- **Short air phases.** v2 counts a touchdown only after 3 airborne control samples (0.05 s at the 20 ms control period). A fast patter whose air phases last just under that is mostly seen as 2 samples and is not counted as steps, so a 6 steps/s patter can read about 2 steps/s and pass v2 gait if its apex clears 2 cm; v1 fails it. This was found with crafted gaits in review, not in the trained policies. mjlab's per-substep `last_air_time` would remove this sampling band in a later protocol.
- **Digest coverage.** The digest hashes `gates.py` and `mjlab_rollout.py`, but not `__main__.py`. That leaves out the report code, the route visit radius and the contents of the suite.
- **Clearance.** Clearance still measures swings defined by force, so under v2 a micro-lift that is not a step still counts as a low swing. This errs on the strict side.
- **`--lag` with `--suite`.** Lag is counted in physics steps, so the half-dt run has half the latency of the nominal run.

## Slurm cluster

The development runs used a Slurm cluster with RTX PRO 6000 GPUs.
`hpc/hpc.sh` runs committed code there. Set `HPC_SSH` (the login node's ssh
host), `HPC_ROOT` (a writable cluster directory) and, for `fetch`, `HPC_OUTBOX`
(a local directory). `HPC_ACCOUNT` and `HPC_PARTITION` are optional and pass
`-A` and `-p` to `sbatch`. `env` builds mjlab `v1.6.1` from its own lockfile
with the `cu128` extra at `$HPC_ROOT/env/mjlab-1.6.1`. `sync` copies one
commit's tracked files. `submit` runs one command under `hpc/job.sbatch`, which
records the source sha, mjlab lock hash, `nvidia-smi`, package versions, GPU
utilisation and `sacct`. `fetch` copies a run and its final checkpoints to
`HPC_OUTBOX` with `SHA256SUMS`. `usage` totals GPU-hours. In this environment run
`pytest g1_bench simlab/tests --ignore simlab/tests/test_sysid.py --ignore simlab/tests/test_sysid_lerobot.py`,
because the system-ID tests need MuJoCo 4.1 with its optional `colorama` dependency.

```bash
sha=$(g1_bench/hpc/hpc.sh sync)
job=$(g1_bench/hpc/hpc.sh submit "$sha" --time=02:00:00 -- python -m mjlab.scripts.train \
  Mjlab-Velocity-Flat-Unitree-G1 --env.scene.num-envs 4096 --agent.logger tensorboard --log-root @RUN_DIR@)
g1_bench/hpc/hpc.sh fetch "$job"
```

Run scorer and protocol checks on CPU from the repository root with the
existing test environment.

```bash
uv run --offline --no-project --python "$TEST_PY" python -B -m pytest -q g1_bench
```
