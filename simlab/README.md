# Standalone simulation tools

These are independent CPU tools for model checks, seeded sweeps and system identification. The active G1 trainer and evaluator live in [the mjlab benchmark](../g1_bench/README.md).

Use the allocated Python environment with MuJoCo-core 4.1.0, NumPy, and SciPy.
Point `SIMLAB_PY` at that interpreter. Run from the repository root.

```bash
run=(uv run --offline --no-project --python "$SIMLAB_PY" python -B)
out=$(mktemp -d)
"${run[@]}" -m simlab.assets fetch g1_menagerie g1_urdf
"${run[@]}" -m simlab.robotcheck check simlab/testdata/tiny_biped.xml --json "$out/model.json"
"${run[@]}" -m simlab.sweep run --spec simlab/testdata/toy_biped_sweep.json --out "$out/sweep"
"${run[@]}" -m simlab.sweep compare "$out/sweep" --baseline simlab/baselines/toy_biped.json
"${run[@]}" -m simlab.sysid_demo --out "$out/sysid" --model /path/to/menagerie/unitree_g1/g1_mjx.xml
"${run[@]}" -m simlab.sysid_lerobot fetch   # 0.7 MB slice of a public Unitree dataset
"${run[@]}" -m simlab.sysid_lerobot fit --out "$out/sysid-real"
"${run[@]}" -m pytest -q simlab/tests
```

- **Model conformance.** Compile an MJCF or URDF using MuJoCo and check free-base, actuator, mass, joint-limit, contact and settle behavior. Supply `--reference` for a structural comparison. A compile fallback can inspect an invalid URDF in memory and still returns its error. The checker leaves model files untouched.
- **Sweep and regression comparison.** Score an evaluator on fixed seeds and compare condition-level metrics with the committed toy baseline. An exit code of 1 reports a supported regression or missing condition, and 2 means the baseline was absent. Specs reference Python evaluators. Load trusted specs only. The comparison treats baseline and candidate samples as independent.
- **Synthetic system identification.** Fit a fixed-base G1 leg with the official MuJoCo system-ID optimizer. Preserve the seed, model digest, confidence intervals and held-out fit error. This validates the fitting procedure on synthetic data from a known perturbed model. It does not certify hardware calibration. The default model path is the existing Menagerie cache for revision [526cc49](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/unitree_g1).
- **System identification on real G1 data.** `sysid_lerobot` uses the same optimizer on real teleoperation logs from [`unitreerobotics/G1_Dex3_PickGum_Dataset`](https://huggingface.co/datasets/unitreerobotics/G1_Dex3_PickGum_Dataset) (Apache-2.0). It downloads only episodes 0 to 7 at revision `5c7e6ef`, from the dataset's 30 Hz commanded and measured arm joint positions, with no video. It fits kp, kd and friction loss for each left-arm joint, plus one command delay, on episodes 0 to 3 (`--train`), from both the Menagerie and the `xr_teleoperate` gains, and keeps the start with the lower training cost. It scores episodes 4 to 7 (`--test`) against fixed references and physics-free lag baselines. The model is Menagerie's G1 with Dex3 hands, with the pelvis welded and only the left arm free. Gravity compensation stands in for the feedforward torque that Unitree's `xr_teleoperate` controller sends.
- **Convex decomposition.** `robotcheck check FILE --coacd` decomposes each non-convex collision mesh with [CoACD](https://github.com/SarahWeiii/CoACD). It reports the part count and the ratio of mesh volume to summed part-hull volume, alongside the original ratio of mesh volume to hull volume. CoACD is optional; add it with `uv run --with coacd`.

The system-ID CLI writes a receipt even when the marginal-interval or held-out
improvement gate fails. Read both interval results in the receipt. Run the
longer synthetic fit test with `SIMLAB_SLOW=1`.

### Real-data result, 9 Dec 2026

Each figure is held-out joint-position RMSE, scored from 0.3 s into each episode. Every fitted value comes from the training episodes only. The swapped split is `fit --train 4,5,6,7 --test 0,1,2,3`.

| Model | Fitted parameters | Test on episodes 4-7 (1,736 samples) | Test on episodes 0-3 (1,975 samples) |
|---|---|---|---|
| Command used as the prediction | 0 | 34.0 | 31.5 |
| Menagerie defaults (kp 500, kd from dampratio 1, friction loss 0.3) | 0 | 27.8 | 26.1 |
| `xr_teleoperate` gains (kp 80/40, kd 3/1.5) | 0 | 23.2 | 21.9 |
| Menagerie defaults with their own fitted delay (110 / 106 ms) | 1 | 18.0 | 17.5 |
| `xr_teleoperate` gains with their own fitted delay (72 / 73 ms) | 1 | 17.6 | 17.3 |
| One first-order lag shared by all joints (128 / 125 ms) | 1 | 17.25 | 16.93 |
| **Identified: kp, kd, friction loss per joint, plus delay** | 22 | **16.93** | **16.53** |
| Shared first-order lag plus a constant offset per joint | 8 | 15.73 | 14.89 |

What the data shows is a lag of about 0.13 s, plus steady offsets of up to 18 mrad (wrist pitch and elbow) that repeat across splits. The identified model is 1.64× better than Menagerie's defaults (1.58× on the swapped split), but those defaults have no lag. Against a one-parameter lag, the 22-parameter physics fit adds only about 2% (1.019× and 1.024×), and an 8-parameter lag-plus-offset model with no physics beats it. The fit assumes perfect gravity compensation, so it cannot express those offsets.

- **What identifies is the total lag, not the gains.** The fit puts most of the lag into damping:
  - kd/kp lands at 0.08 to 0.12 s and the delay at 3.5 to 5.3 ms;
  - elbow kp is 32 on one split and 401 on the other;
  - some kd values reach their bound of 50 (Unitree's code sends 3).

  Unitree's own gains with a 72 ms delay score within 4 to 5% of the fit.
- **The limit is model mismatch, not the data rate.** `test_run_fits_an_unseen_model_to_the_noise_floor` simulates synthetic episodes from an arm model the fit does not start from, and the fit recovers it to the 1 mrad noise floor. Here both the Menagerie and the `xr_teleoperate` start end at the same training error, 16.3 mrad on one split and 16.6 on the other. That error is structured, not noise: it is the offsets and whatever else the welded, gravity-compensated arm leaves out. Neither result shows that a better model would identify the real gains.
- **Other unmodelled effects.** The receipt's intervals are optimistic. The dataset does not record which controller produced it. The model leaves out the controller's 30 rad/s target-velocity limit, and contact with the table or object.
- **Sensor alignment.** MuJoCo's rollout labels each sensor reading one 2 ms step late, so the residual shifts predictions back by one timestep.

### Convex decomposition on the G1 URDF

On the converted Unitree G1 URDF, robotcheck flags 20 collision meshes as non-convex. The CoACD result records these volume ratios.

| Mesh volume / hull volume | Hull (as MuJoCo collides) | After CoACD |
|---|---|---|
| Median of the 20 meshes | 0.62 | 0.87 |
| Worst mesh | 0.025 (`logo_link`) | 0.41 |
| Wrist links | about 0.09 | 0.56 to 0.74 |

The decomposition uses 727 parts, from 11 to 92 per mesh. That is too many for fast contact, so for this robot the practical fix is primitives on the contact-relevant links, as Menagerie's `g1_mjx.xml` does. The check's value is diagnostic: it shows that MuJoCo's hull of a wrist link holds about ten times the link's volume.
