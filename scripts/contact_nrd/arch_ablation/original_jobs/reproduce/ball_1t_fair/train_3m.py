#!/usr/bin/env python3
"""3M: the ball 3T with all three trunks (core, collision, contact) as MLPs.

The 3T's full schedule, unchanged (core fit, collision, co-training; the study's train.json):
only the trunks differ. Runs go to runs/ContactNRD-Ball/train-model-3m/.
"""

from train_common import cli, run

if __name__ == "__main__":
    run(
        cli("ball_3m_s61"),
        verb="train-model-3m",
        which=("core", "collision", "contact"),
        edit_cfg=lambda cfg: None,
        objective_class=None,
        note="the 3T with MLP trunks; load with mlp.load_mlp_bundle(path, ('core','collision','contact'))",
    )
