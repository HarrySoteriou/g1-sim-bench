import sys

import pytest

pytest.importorskip("mjlab")
import mjlab.scripts.train as train  # noqa: E402

from g1_bench import finetune  # noqa: E402


def test_finetune_changes_only_the_stride_reward_and_resume(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(train, "launch_training", lambda task_id, args: captured.update(task=task_id, cfg=args))
    ckpt = tmp_path / "model_11999.pt"
    ckpt.write_bytes(b"weights")
    monkeypatch.setattr(sys, "argv", ["finetune", str(ckpt), "--log-root", str(tmp_path / "logs"),
                                      "--iterations", "7", "--air-weight", "0.5", "--air-min", "0.2"])
    finetune.main()

    cfg, stock = captured["cfg"], train.TrainConfig.from_task(finetune.TASK)
    air = cfg.env.rewards["air_time"]
    assert stock.env.rewards["air_time"].weight == 0.0
    assert air.weight == 0.5
    assert (air.params["threshold_min"], air.params["threshold_max"], air.params["command_threshold"]) == (0.2, 0.5, 0.1)
    for name, term in stock.env.rewards.items():
        if name != "air_time":
            assert cfg.env.rewards[name].weight == term.weight, name
    assert (cfg.agent.resume, cfg.agent.load_run, cfg.agent.load_checkpoint) == (True, "^base$", ckpt.name)
    assert cfg.agent.max_iterations == 7
    assert (tmp_path / "logs" / cfg.agent.experiment_name / "base" / ckpt.name).read_bytes() == b"weights"
