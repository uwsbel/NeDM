#!/usr/bin/env python3
"""Train one model of the SO101 push-T ablation: 1T, 1M or 3M, one seed, on the NRD corpus.

The 3T is the released push-T NRD ``so101/rot_sc8_s61`` and is not trained here. The three
others use the SO101 contact NRD's objective code and settings (``ContactNRDObjective``, the
study's ``train.json``, history 4) on dataset ``nrd_data`` (``so101_push_rl/nrd_data/train``):

* **3M**: the 3T's own stages (core fit, collision 30 000, co-training 120 000), with the three
  ``TokenEncoder`` trunks swapped for residual MLPs of the same size
  (``reproduce/g1_ablation/nets.py``). Selected on the official score.
* **1T / 1M**: one network for both moving bodies (the arm and the T are one token per step) and
  the co-training stage only, lengthened to 150 000 updates so that every model gets the same
  150 000 gradient updates (``reproduce/g1_1t_fair``: the 3T's fits run once on an untrained 3T
  for the windows and scales). Selected on the motion score: the official score without its
  contact-event term, since one network predicts no contacts.

``--loss unified`` (1T / 1M only): the ball's option C (``reproduce/ball_1t_fair/unified.py``)
in place of the three balanced terms: one one-step loss over all steps in one per-channel unit,
contact steps oversampled, the rollout term in the same unit, no balancing; still 150 000
updates. The run's name gets ``_unified``.

``--solve-ffn`` (1T only): the width moves in steps of 8, which leaves the 1T 2.8 % above the
3T (2 487 496); with this the blocks' FFN width is solved too (706 in place of 4 x 184 = 736,
2 421 256 parameters), and the name gets ``_ffn``.

``--mlp shrink`` / ``--mlp encoder`` (3M only, see ``reproduce/g1_ablation/nets.py``): the 3M
with its tokens shrunk before flattening (the same parameter count), or with the ball 3M's
``MLPEncoder`` as each trunk (its parameter count is not matched). The run's name gets
``_shrink`` / ``_encoder``. ``--mlp encoder_matched``: that ``MLPEncoder`` with each trunk's FFN
width solved for the parameters of the ``TokenEncoder`` it replaces, everything else unchanged
(core FFN 658, collision and contact 499, in place of 512; 2 420 030 parameters). The name gets
``_encoder_matched``.

``--linear`` (1T / 1M only): the 3T's linear path on the one network
(``reproduce/g1_1t_fair/train.py``, ``OneTransformer``): a ridge fit of the one-step change on the
newest standardised state and command is added to the head's output, the output scale is what
that fit leaves, and the head's last layer starts at zero, so training starts from the linear fit
as the 3T's networks do. The run's name gets ``_lin``.

``--no-bias`` (1M only): the 1M's MLP without its position embedding and without the biases of its
LayerNorms (``nets.MLPBackbone``; its Linears have no bias already), at the 1M's own sizes. The
run's name gets ``_nobias``.

Every model is sized to the 3T's 2 420 190 parameters (the ``MLPEncoder`` 3M excepted). Runs go to
``runs/ContactNRD-SO101PushT/train-model-ablation/<time>_so101_<arch>[_ffn][_shrink|_encoder|_encoder_matched][_unified][_lin][_nobias]_s<seed>``. A run stopped by
the time limit continues from its last check when the same command is run again; a finished run
is not trained again.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import logging
from pathlib import Path
import sys
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "g1_ablation"))
import nets  # noqa: E402  (puts src/ on the path and loads reproduce/g1_1t_fair/train.py)

from nrdlab.data.resolve import open_dataset, resolve_dataset  # noqa: E402
from nrdlab.models.contact import ContactNRDModel  # noqa: E402
from nrdlab.models.contact_train import ContactNRDObjective  # noqa: E402
from nrdlab.models.trainer import Trainer  # noqa: E402
from nrdlab.tasks.contact_nrd.cfg import contact_model_cfg  # noqa: E402
from nrdlab.tasks.contact_nrd.systems import SO101_PUSH_T_SPEC  # noqa: E402
from nrdlab.utils.provenance import build_manifest  # noqa: E402
from nrdlab.utils.runs import RunDir, find_runs  # noqa: E402

fair = nets.fair
log = logging.getLogger("so101_ablation")

CASE = "so101_push_t"
TASK = "ContactNRD-SO101PushT"
VERB = "train-model-ablation"
ARCHS = ("1t", "1m", "3m")
REFERENCE_3T_PARAMETERS = 808054 + 803768 + 808368
"""The released 3T's core, collision and contact parameters (its ``run_config.json``)."""
TOTAL_UPDATES = 150_000
"""The 3T's collision (30 000) and co-training (120 000) updates: every model's budget."""


def find_run(name: str) -> RunDir | None:
    """The newest run of this name: a finished one, else one with a saved state, else None."""
    runs = [r for r in find_runs(TASK, VERB) if r.root.name.endswith("_" + name)]
    done = [r for r in runs if r.is_done]
    if done:
        return done[-1]
    resumable = [r for r in runs if (r.checkpoints / "state.pt").exists()]
    return resumable[-1] if resumable else None


def cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arch", choices=ARCHS, required=True)
    parser.add_argument("--seed", type=int, default=61)
    parser.add_argument("--dataset", default="nrd_data")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mlp", choices=nets.MLPS, default="flat",
                        help="3M: flat tokens into the input layer, shrunk first, or the ball's MLPEncoder (nets.py)")
    parser.add_argument("--linear", action="store_true",
                        help="1T / 1M: add the 3T's ridge-fitted linear path (zero head on a linear start)")
    parser.add_argument("--no-bias", action="store_true",
                        help="1M: no position embedding and no LayerNorm bias in the MLP")
    parser.add_argument("--solve-ffn", action="store_true",
                        help="1T: also solve the blocks' FFN width (4 x width otherwise) for the "
                             "3T's count; the name gets _ffn")
    fair.add_loss_arguments(parser)
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    device = torch.device(args.device)
    spec = SO101_PUSH_T_SPEC
    one = args.arch.startswith("1")
    if args.loss == "unified" and not one:
        raise SystemExit("the unified loss is for 1T / 1M (the 3M keeps the 3T's terms)")
    if args.mlp != "flat" and args.arch != "3m":
        raise SystemExit("--mlp is for the 3M")
    if args.linear and not one:
        raise SystemExit("--linear is for 1T / 1M (the 3M has the linear path already)")
    if args.no_bias and args.arch != "1m":
        raise SystemExit("--no-bias is for the 1M")
    if args.solve_ffn and args.arch != "1t":
        raise SystemExit("--solve-ffn is for the 1T")
    name = (f"so101_{args.arch}{'_ffn' if args.solve_ffn else ''}"
            f"{'' if args.mlp == 'flat' else '_' + args.mlp}"
            f"{'_unified' if args.loss == 'unified' else ''}{'_lin' if args.linear else ''}"
            f"{'_nobias' if args.no_bias else ''}_s{args.seed}")

    run = find_run(name)
    if run is not None and run.is_done:
        log.info("already done: %s", run.root)
        return
    resumed = run is not None

    cfg = contact_model_cfg(CASE)
    cfg.dataset, cfg.name, cfg.device = args.dataset, name, args.device
    cfg.trainer.seed = args.seed
    if one:  # co-training only, with the 3T's total number of updates
        cotrain = cfg.trainer.stages[-1]
        assert [t.name for t in cotrain.losses] == ["core", "contact", "rollout"], cotrain.losses
        assert sum(s.updates for s in cfg.trainer.stages) == TOTAL_UPDATES
        cfg.trainer.stages = [
            replace(cotrain, fits=["setup"], train=["model"], updates=TOTAL_UPDATES)
        ]
    history = int(cfg.model.history)
    loss_settings = {"loss": args.loss}
    if args.loss == "unified":
        loss_settings |= fair.unified_stage(cfg, args)

    dataset = open_dataset(args.dataset, spec.name)
    objective = ContactNRDModel.training_objective(
        spec=spec, cfg=cfg, dataset=dataset, device=device
    )
    assert type(objective) is ContactNRDObjective
    net3 = objective.net
    torch.manual_seed(args.seed)

    if one:
        fair.one_network_objective(objective, args)
        state_dim = net3.n_bodies * net3.smax  # the arm and the T, one token per step
        sizes = nets.one_config(
            "transformer" if args.arch == "1t" else "mlp",
            history,
            state_dim,
            net3.amax,
            target=REFERENCE_3T_PARAMETERS,
            solve_ffn=args.solve_ffn,
        )
        if args.linear:
            sizes["linear"] = True
        if args.no_bias:
            sizes["no_bias"] = True
        model = nets.build_one(sizes, history, state_dim, net3.amax).to(device)
        model.set_statistics(
            *fair.training_statistics(objective, 200_000, args.seed), net3.smask.flatten().float()
        )
        if args.linear:
            fair.fit_linear_path(model, objective, 200_000, args.seed)
        objective.attach(model)
        trained = counted = model
    else:
        state_dim = net3.smax
        sizes = {"trunk": "mlp", "mlp": args.mlp,
                 "networks": nets.three_mlp_config(net3, args.mlp)}
        nets.use_mlp_trunks(net3, sizes["networks"])
        objective._groups = {
            group: [(n, p) for n, p in getattr(net3, group).named_parameters() if p.requires_grad]
            for group in nets.NETWORKS
        }
        trained = objective.model  # the ContactNRDModel holding the three networks
        counted = net3

    parameters = nets.count(counted)
    log.info("%s: %d parameters (3T: %d), history %d, sizes %s", name, parameters,
             REFERENCE_3T_PARAMETERS, history, sizes)
    config = {
        "arch": args.arch,
        "seed": args.seed,
        "history": history,
        "state_dim": state_dim,
        "action_dim": net3.amax,
        "sizes": sizes,
        "parameters": parameters,
        "reference_3t_parameters": REFERENCE_3T_PARAMETERS,
        **loss_settings,
    }

    run = run or RunDir.create(TASK, VERB, name)
    run.write_cfg(cfg)
    run.write_manifest(build_manifest(
        task=TASK, verb=VERB, inputs={"dataset": resolve_dataset(args.dataset, spec.name)},
        extra=config,
    ))

    def on_epoch(row: dict[str, Any]) -> None:
        run.log(row["epoch"], {k: v for k, v in row.items() if k != "epoch"})
        if row.get("kind") in ("check", "stage"):
            torch.save(trainer.state_dict(), run.checkpoints / "state.pt")

    run.checkpoints.mkdir(exist_ok=True)
    trainer = Trainer.for_objective(objective, cfg.trainer, on_epoch=on_epoch)
    if resumed:
        state = torch.load(run.checkpoints / "state.pt", map_location=device, weights_only=True)
        trainer.load_state_dict(state)
        log.info("resuming %s at update %d", run.root, trainer._update)

    result = trainer.fit()
    torch.save({"config": config, "state_dict": trained.state_dict(), "selection": None},
               run.checkpoints / "last.pt")
    trained.load_state_dict(result.best_state)
    torch.save({"config": config, "state_dict": trained.state_dict(),
                "selection": result.selection()}, run.checkpoints / "best.pt")
    (run.checkpoints / "state.pt").unlink(missing_ok=True)
    run.mark_done(result.summary())
    log.info("done: %s", run.checkpoints / "best.pt")


if __name__ == "__main__":
    main(cli())
