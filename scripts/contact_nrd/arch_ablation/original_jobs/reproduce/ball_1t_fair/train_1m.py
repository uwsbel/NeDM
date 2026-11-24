#!/usr/bin/env python3
"""1M: one MLP network, the 3T core with an MLP trunk, stepping every state alone.

As train_core.py (the 3T's co-training stage after the 3T's fits; core, contact and
rollout terms all train the core), with the core's transformer trunk replaced by an MLP.
Runs go to runs/ContactNRD-Ball/train-model-1m/.
"""

from dataclasses import replace

from train_common import cli, run  # sets sys.path for train_core

from train_core import CoreOnlyObjective


def only_cotrain(cfg) -> None:  # noqa: ANN001
    cotrain = cfg.trainer.stages[-1]
    assert [term.name for term in cotrain.losses] == ["core", "contact", "rollout"], cotrain.losses
    cfg.trainer.stages = [replace(cotrain, fits=["setup"], train=["model"])]


if __name__ == "__main__":
    run(
        cli("ball_1m_s61"),
        verb="train-model-1m",
        which=("core",),
        edit_cfg=only_cotrain,
        objective_class=CoreOnlyObjective,
        note="core with an MLP trunk, alone; step with ball_1t_fair/core_t.CoreOnlyNet; "
        "load with mlp.load_mlp_bundle(path, ('core',))",
    )
