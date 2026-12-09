"""Tests for simlab.sysid_demo. They need the cached Menagerie G1 and skip without it.

The full 24-parameter demo takes about a minute and a half; it runs only with SIMLAB_SLOW=1.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from simlab import sysid_demo as sd

pytestmark = pytest.mark.skipif(not sd.G1_XML.is_file(), reason="G1 Menagerie asset not cached")


def test_leg_submodel_shape():
    model = sd.leg_spec().compile()
    assert model.nq == model.nv == 6 and model.nu == 6
    assert model.nsensordata == 12
    assert [model.joint(j).id for j in sd.LEG] == list(range(6))


def test_excitation_stays_inside_control_range():
    model = sd.leg_spec().compile()
    ctrl = sd.excitation(model, 2.0, seed=0)
    lo, hi = model.actuator_ctrlrange.T
    assert np.all(ctrl >= lo) and np.all(ctrl <= hi)
    assert ctrl.std(axis=0).min() > 0.02


def test_hidden_values_differ_from_nominal():
    spec = sd.leg_spec()
    nominal = sd.nominal_values(spec)
    hidden = sd.hidden_values(nominal, seed=0)
    for key, value in nominal.items():
        lo, hi = sd.bounds_for(key, value)
        assert hidden[key] != value and lo <= hidden[key] <= hi


def test_identifies_armature_and_kp_with_calibrated_noise():
    """Small problem: only armature and kp are perturbed and identified."""
    spec = sd.leg_spec()
    nominal = sd.nominal_values(spec)
    hidden = sd.hidden_values(nominal, seed=1)
    keys = [f"{j}.{k}" for k in ("armature", "kp") for j in sd.LEG]
    true = dict(nominal) | {k: hidden[k] for k in keys}
    true_model = sd.with_values(spec, true).compile()
    sigma = sd.noise_sigma(true_model)
    train = [sd.make_trajectory(true_model, 3.0, seed=7, noise_seed=8)[:3]]
    estimate, half, diag = sd.identify(spec, keys, nominal, train, sigma, max_iters=40)
    assert 0.8 < diag["s2"] < 1.2                     # whitening works: unit residual variance
    misses = [k for k in keys if abs(estimate[k] - true[k]) > half[k] * 1.5]
    assert not misses, {k: (estimate[k], true[k], half[k]) for k in misses}
    for k in keys:
        assert abs(estimate[k] - true[k]) < 0.05 * abs(true[k])


@pytest.mark.skipif(os.environ.get("SIMLAB_SLOW") != "1", reason="set SIMLAB_SLOW=1 for the full demo")
def test_full_demo(tmp_path):
    result = sd.run(seed=0)
    assert result["heldout"]["improvement_vs_measured"] >= 5.0
    assert result["acceptance"]["all_true_inside_simultaneous_95"]
    assert result["label"].startswith("SYNTHETIC")
