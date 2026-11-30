#!/usr/bin/env python3
"""Train one model of the G1 ablation: 1T, 1M, 3T or 3M (see nets.py), one seed.

All four use the G1 3T's objective code and settings (``ContactNRDObjective``, the study's
``train_g1_locomotion.json``, history 4):

* **3T / 3M**: the 3T's own stages (core fit, collision 30 000, co-training 120 000); 3M only
  swaps the three trunks for residual MLPs of the same size.
* **1T / 1M**: the co-training stage only, as ``reproduce/g1_1t_fair`` (one network has no
  collision network; the 3T's fits run once on an untrained 3T for the windows and scales). The
  earlier commands are supplied as there.

Every model's checks select on the **motion score** (the evaluation score without its two
contact-event terms), so the selection is the same for all four.

Budgets (``--budget``): ``matched`` (default) puts every model at the 3T's 2 530 941 parameters;
``original`` gives a 1T at the Go2 1T's width 256 and a 1M of the same size (1T / 1M only).

``--loss unified`` (1T / 1M only): the ball's option C (``reproduce/ball_1t_fair/unified.py``)
in place of the three balanced terms: one one-step loss over all steps in one per-channel unit,
contact steps oversampled, the rollout term in the same unit, no balancing. The run's name gets
``_unified``.

``--mlp shrink`` (3M only): the 3M with its tokens shrunk before flattening (nets.py), so the
input layer no longer takes half of each trunk; the same parameter count. The run's name gets
``_shrink``. ``--mlp encoder`` (3M only): the ball 3M's ``MLPEncoder`` as each trunk; its
parameter count is not matched to the 3T's. The run's name gets ``_encoder``.

``--linear`` (1T / 1M only): the 3T's linear path on the one network
(``reproduce/g1_1t_fair/train.py``, ``OneTransformer``): a ridge fit of the one-step change on the
newest standardised state and command is added to the head's output, the output scale is what
that fit leaves, and the head's last layer starts at zero, so training starts from the linear fit
as the 3T's networks do. The run's name gets ``_lin``.

``--no-bias`` (1M only): the 1M's MLP without its position embedding and without the biases of its
LayerNorms (``nets.MLPBackbone``; its Linears have no bias already), at the 1M's own sizes. The
run's name gets ``_nobias``.

Runs go to ``runs/ContactNRD-G1Locomotion/train-model-ablation/<time>_g1_<arch>[_shrink|_encoder][_orig][_unified][_lin][_nobias]_s<seed>``.
A run stopped by the time limit continues from its last check when the same command is run again;
a finished run is not trained again.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import logging
from pathlib import Path
import sys
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nets  # noqa: E402  (puts src/ on the path and loads reproduce/g1_1t_fair/train.py)

from nrdlab.data.resolve import open_dataset, resolve_dataset  # noqa: E402
from nrdlab.models import contact_train  # noqa: E402
from nrdlab.models.contact import ContactNRDModel  # noqa: E402
from nrdlab.models.contact_train import ContactNRDObjective  # noqa: E402
from nrdlab.models.trainer import Trainer  # noqa: E402
from nrdlab.tasks.contact_nrd.cfg import contact_model_cfg  # noqa: E402
from nrdlab.tasks.contact_nrd.systems import G1_LOCOMOTION_SPEC  # noqa: E402
from nrdlab.utils.provenance import build_manifest  # noqa: E402
from nrdlab.utils.runs import RunDir, find_runs  # noqa: E402

fair = nets.fair
log = logging.getLogger("g1_ablation")

CASE = "g1_locomotion"
TASK = "ContactNRD-G1Locomotion"
VERB = "train-model-ablation"
ARCHS = ("1t", "1m", "3t", "3m")


class MotionObjective(ContactNRDObjective):
    """The 3T objective, its checks scored by the motion score."""

    def _motion(self, method: Any) -> Any:
        evaluate = contact_train.evaluate
        contact_train.evaluate = fair.with_motion_score(evaluate)
        try:
            return method()
        finally:
            contact_train.evaluate = evaluate

    def check(self) -> Any:
        return self._motion(super().check)

    def final_report(self) -> dict[str, Any]:
        return self._motion(super().final_report)


def run_name(arch: str, budget: str, seed: int, loss: str = "3t", mlp: str = "flat",
             linear: bool = False, no_bias: bool = False, updates: int | None = None,
             ffn: bool = False, select: str = "motion") -> str:
    return (f"g1_{arch}{'_ffn' if ffn else ''}{'' if mlp == 'flat' else '_' + mlp}"
            f"{'_official' if select == 'official' else ''}"
            f"{'_orig' if budget == 'original' else ''}"
            f"{'_unified' if loss == 'unified' else ''}{'_lin' if linear else ''}"
            f"{'_nobias' if no_bias else ''}{f'_{updates // 1000}k' if updates else ''}_s{seed}")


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
    parser.add_argument("--budget", choices=("matched", "original"), default="matched")
    parser.add_argument("--dataset", default="contact_nrd")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mlp", choices=nets.MLPS, default="flat",
                        help="3M: flat tokens into the input layer, shrunk first, or the ball's MLPEncoder (nets.py)")
    parser.add_argument("--linear", action="store_true",
                        help="1T / 1M: add the 3T's ridge-fitted linear path (zero head on a linear start)")
    parser.add_argument("--no-bias", action="store_true",
                        help="1M: no position embedding and no LayerNorm bias in the MLP")
    parser.add_argument("--select", choices=("motion", "official"), default="motion",
                        help="3T / 3M: the score the checks select the best state by. official: "
                             "the released 3T's (with the contact-event terms); the name gets "
                             "_official")
    parser.add_argument("--solve-ffn", action="store_true",
                        help="1T, matched budget: also solve the blocks' FFN width (4 x width "
                             "otherwise) for the 3T's count; the name gets _ffn")
    parser.add_argument("--updates", type=int, default=None,
                        help="1T / 1M: co-training updates (default: the stage's own 120 000); "
                             "the name gets _<updates/1000>k")
    fair.add_loss_arguments(parser)
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    if args.budget == "original" and args.arch.startswith("3"):
        raise SystemExit("the original budget is for 1T / 1M (the 3T is its own original)")
    device = torch.device(args.device)
    spec = G1_LOCOMOTION_SPEC
    one = args.arch.startswith("1")
    if args.loss == "unified" and not one:
        raise SystemExit("the unified loss is for 1T / 1M (the 3T and 3M keep the 3T's terms)")
    if args.mlp != "flat" and args.arch != "3m":
        raise SystemExit("--mlp is for the 3M")
    if args.linear and not one:
        raise SystemExit("--linear is for 1T / 1M (the 3T and 3M have the linear path already)")
    if args.no_bias and args.arch != "1m":
        raise SystemExit("--no-bias is for the 1M")
    if args.select == "official" and one:
        raise SystemExit("--select official is for 3T / 3M (one network predicts no contacts)")
    if args.solve_ffn and (args.arch != "1t" or args.budget != "matched"):
        raise SystemExit("--solve-ffn is for the 1T at the matched budget")
    if args.updates is not None and not one:
        raise SystemExit("--updates is for 1T / 1M (the 3T and 3M keep the 3T's stages)")
    name = run_name(args.arch, args.budget, args.seed, args.loss, args.mlp, args.linear,
                    args.no_bias, args.updates, args.solve_ffn, args.select)

    run = find_run(name)
    if run is not None and run.is_done:
        log.info("already done: %s", run.root)
        return
    resumed = run is not None

    cfg = contact_model_cfg(CASE)
    cfg.dataset, cfg.name, cfg.device = args.dataset, name, args.device
    cfg.trainer.seed = args.seed
    if one:  # co-training only, as reproduce/g1_1t_fair
        cotrain = cfg.trainer.stages[-1]
        assert [t.name for t in cotrain.losses] == ["core", "contact", "rollout"], cotrain.losses
        cfg.trainer.stages = [replace(cotrain, fits=["setup"], train=["model"],
                                      updates=args.updates or cotrain.updates)]
    history = int(cfg.model.history)
    loss_settings = {"loss": args.loss}
    if args.loss == "unified":
        loss_settings |= fair.unified_stage(cfg, args)

    dataset = open_dataset(args.dataset, spec.name)
    objective = ContactNRDModel.training_objective(spec=spec, cfg=cfg, dataset=dataset,
                                                   device=device)
    assert type(objective) is ContactNRDObjective
    net3 = objective.net
    torch.manual_seed(args.seed)

    if one:
        fair.one_network_objective(objective, args)
        target = nets.REFERENCE_3T_PARAMETERS
        width = None
        if args.budget == "original":
            width = 256
            target = nets.count(nets.build_one(
                nets.one_config("transformer", history, net3.smax, net3.amax, width=256),
                history, net3.smax, net3.amax))
        sizes = nets.one_config("transformer" if args.arch == "1t" else "mlp", history,
                                net3.smax, net3.amax, target=target, width=width,
                                solve_ffn=args.solve_ffn)
        if args.linear:
            sizes["linear"] = True
        if args.no_bias:
            sizes["no_bias"] = True
        model = nets.build_one(sizes, history, net3.smax, net3.amax).to(device)
        model.set_statistics(*fair.training_statistics(objective, 200_000, args.seed),
                             net3.smask[0].float())
        if args.linear:
            fair.fit_linear_path(model, objective, 200_000, args.seed)
        objective.attach(model)
        trained = model
    else:
        if args.select == "motion":
            objective.__class__ = MotionObjective
        sizes = {"trunk": "transformer"}
        if args.arch == "3m":
            sizes = {"trunk": "mlp", "mlp": args.mlp,
                     "networks": nets.three_mlp_config(net3, args.mlp)}
            nets.use_mlp_trunks(net3, sizes["networks"])
            objective._groups = {
                group: [(n, p) for n, p in getattr(net3, group).named_parameters()
                        if p.requires_grad]
                for group in nets.NETWORKS
            }
        trained = objective.model  # the ContactNRDModel holding the three networks

    parameters = nets.count(model if one else net3)
    log.info("%s: %d parameters (3T: %d), history %d, sizes %s", name, parameters,
             nets.REFERENCE_3T_PARAMETERS, history, sizes)
    config = {
        "arch": args.arch,
        "budget": args.budget,
        "select": "motion" if one else args.select,
        "updates": [s.updates for s in cfg.trainer.stages],
        "seed": args.seed,
        "history": history,
        "state_dim": net3.smax,
        "action_dim": net3.amax,
        "sizes": sizes,
        "parameters": parameters,
        "reference_3t_parameters": nets.REFERENCE_3T_PARAMETERS,
        **loss_settings,
    }

    if not resumed:
        run = RunDir.create(TASK, VERB, name)
    assert run is not None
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
