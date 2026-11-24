#!/usr/bin/env python3
"""1M: one MLP network, the 3T core with an MLP trunk, stepping every state alone.

As ../ball_1t_fair/train_core.py (the 3T's co-training stage after the 3T's fits; core, contact and
rollout terms all train the core), with the core's transformer trunk replaced by an MLP.
Runs go to runs/ContactNRD-Ball/train-model-1m/.

``--loss unified``: option C (../ball_1t_fair/unified.py): one one-step loss over all steps in one
per-channel unit, contact steps oversampled, no balancing; the core's out_std is refit to that unit.
Runs go to runs/ContactNRD-Ball/train-model-1m-unified/.

``--trunk tokenmlp``: the core model's ``TokenMLP`` (as Pool's ablation) in place of
``mlp.MLPEncoder``; the verb and name get ``-tokenmlp`` / ``_tokenmlp``.
"""

from dataclasses import replace

from mlp import TRUNKS
from train_common import parser, run  # sets sys.path for ../ball_1t_fair

from train_core import CoreOnlyObjective  # ../ball_1t_fair
from unified import UnifiedLossMixin, unified_cfg  # ../ball_1t_fair


class UnifiedCoreOnly(UnifiedLossMixin, CoreOnlyObjective):
    refit_core_out_std = True


def only_cotrain(cfg) -> None:  # noqa: ANN001
    cotrain = cfg.trainer.stages[-1]
    assert [term.name for term in cotrain.losses] == ["core", "contact", "rollout"], cotrain.losses
    cfg.trainer.stages = [replace(cotrain, fits=["setup"], train=["model"])]


if __name__ == "__main__":
    p = parser(None)
    p.add_argument("--loss", choices=("3t", "unified"), default="3t")
    p.add_argument("--contact-frac", type=float, default=0.5)
    p.add_argument("--rollout-weight", type=float, default=1.0)
    p.add_argument("--onestep-batch", type=int, default=8192)
    p.add_argument("--trunk", choices=TRUNKS, default="encoder")
    args = p.parse_args()
    unified = args.loss == "unified"
    tag = "" if args.trunk == "encoder" else f"-{args.trunk}"
    if args.name is None:
        args.name = ("ball_1m_unified" if unified else "ball_1m") + tag.replace("-", "_") + "_s61"

    def edit_cfg(cfg) -> None:  # noqa: ANN001
        only_cotrain(cfg)
        if unified:
            unified_cfg(cfg, args.rollout_weight, args.onestep_batch)

    objective_class = CoreOnlyObjective
    if unified:
        objective_class = type("UnifiedCoreOnly", (UnifiedCoreOnly,), {"contact_frac": args.contact_frac})
    run(
        args,
        verb=("train-model-1m-unified" if unified else "train-model-1m") + tag,
        which=("core",),
        edit_cfg=edit_cfg,
        objective_class=objective_class,
        note="core with an MLP trunk, alone; step with ball_1t_fair/core_t.CoreOnlyNet; "
        "load with mlp.load_mlp_bundle(path, ('core',))",
        trunk=args.trunk,
        extra={"loss": args.loss}
        | ({"contact_frac": args.contact_frac, "rollout_weight": args.rollout_weight,
            "onestep_batch": args.onestep_batch} if unified else {}),
    )
