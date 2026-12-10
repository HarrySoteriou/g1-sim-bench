# Result receipts

[SHA256SUMS](SHA256SUMS) lists the receipts and rendered rollouts in this directory.

| Result | Files and provenance |
|---|---|
| Walk and nominal stand suites | The eight [benchmark JSON files](g1_bench/) record seeds, world counts, gate rates, cadence and alternation statistics, penetration, solver variants and stand-suite controls. |
| Seed-42 v1 and v2 sweep | The [paired sweep table](g1_bench/sweep_v1_vs_v2.md) records the comparison across the two GPUs. The physics-only rejection at 0.9 m/s comes from the development episode log. The shipped aggregate records 253 successes, 256 upright passes and 255 physics passes in that condition. |
| Two-seed v2 sweep | The [comparison table](g1_bench/sweep_v2_s42_vs_s43.md) and its four JSON summary directories give the counts, gate rates and intervals. Lag is specified in physics steps by [the sweep spec](../g1_bench/push_sweep.json). The nominal [mjlab v1.6.1 physics timestep](https://github.com/mujocolab/mjlab/blob/v1.6.1/src/mjlab/tasks/velocity/velocity_env_cfg.py) is 5 ms, giving 10, 20 and 40 ms for 2, 4 and 8 steps. |
| Gait fine-tune | The development walk and stand reports for [seed 42](g1_bench/gait_a1/), [seed 43](g1_bench/gait_b43/) and [seed 44](g1_bench/gait_b44/), the stock seed-44 reports (`g1_bench/s44_*_v2.json`), and the seed-42 [stock vs fine-tuned sweep table](g1_bench/gait_a1/sweep_v2_stock_vs_gait.md) with its two JSON summary directories. The private-seed numbers in the READMEs come from a one-time run recorded in the development repository's sealed ledger; those reports name the private seed and are not included. The seed-43 and seed-44 policies were not swept. |
| Training and repeatability | Environment counts, training iterations and throughput come from the development training runs. The separate v1 replay and cross-hardware v1 comparison also come from the development runs. The files here cover evaluation, including the checkpoints' digests. |
| Rendered rollouts | Each [video](videos/) has a JSON report for its policy, rollout seed and gate results. Video dimensions, frame rate and duration are in the MP4 streams. The command speed and push phases follow [the renderer](../g1_bench/video.py). |
| Real-data system identification | The [primary](sysid/primary/) and [swapped](sysid/swapped/) split directories contain the fit receipts and logs that support the sample counts, errors, baselines, fitted values and timing parameters. The 1 mrad synthetic case is specified by [the synthetic-fit test](../simlab/tests/test_sysid_lerobot.py). |
| Convex decomposition | The [CoACD JSON report](robotcheck/g1_converted_coacd.json) records the flagged meshes, volume ratios and decomposition part counts. |
