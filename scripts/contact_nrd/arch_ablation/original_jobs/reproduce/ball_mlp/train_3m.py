#!/usr/bin/env python3
"""3M: the ball 3T with all three trunks (core, collision, contact) as MLPs.

The 3T's full schedule, unchanged (core fit, collision, co-training; the study's train.json):
only the trunks differ. Runs go to runs/ContactNRD-Ball/train-model-3m/.

``--trunk tokenmlp|residual`` (see mlp.py) in place of ``mlp.MLPEncoder``; the verb and name get
``-<trunk>`` / ``_<trunk>``.
"""

from mlp import TRUNKS
from train_common import parser, run

if __name__ == "__main__":
    p = parser(None)
    p.add_argument("--trunk", choices=TRUNKS, default="encoder")
    args = p.parse_args()
    tag = "" if args.trunk == "encoder" else f"-{args.trunk}"
    if args.name is None:
        args.name = "ball_3m" + tag.replace("-", "_") + "_s61"
    run(
        args,
        verb="train-model-3m" + tag,
        trunk=args.trunk,
        which=("core", "collision", "contact"),
        edit_cfg=lambda cfg: None,
        objective_class=None,
        note="the 3T with MLP trunks; load with mlp.load_mlp_bundle(path, ('core','collision','contact'))",
    )
