#!/usr/bin/env python3
"""Train one size-matched model of the bouncing ball or pool ablation: 3M, 1T or 1M, one seed.

The design of the SO101 and G1 ablations (``../so101_ablation``, ``../g1_ablation``) on the two
cases that had other variants. The 3T is the released model and is not trained here. Every other
model is solved to the 3T's parameter count (``../g1_ablation/nets.py``):

* **3M**: the 3T's own stages (core fit, collision 30 000, co-training 120 000), with the three
  ``TokenEncoder`` trunks swapped for residual MLPs (width 256, 2 blocks), the hidden width of
  each solved for the parameters of the trunk it replaces. Selected on the official score.
* **1T**: one causal transformer, 6 layers, 8 heads, the width (a multiple of 8) closest to the
  3T's count. Every moving body is in one token per step (pool: both balls).
* **1M**: the 1T with its attention blocks replaced by a residual MLP over the flattened step
  tokens (width 512, 2 blocks), the hidden width solved for the 3T's count.

The 1T and 1M run the co-training stage only (``../g1_1t_fair``: the 3T's fits run once on an
untrained 3T for the windows and scales) and are selected on the motion score: the official score
without its contact-event term, since one network predicts no contacts. ``--updates`` changes
their number of updates (the stage's own 120 000 by default; SO101 used 150 000).

``--solve-ffn`` (1T): the width moves in steps of 8, which leaves the ball's and the pool's 1T
3.3-3.5 % above the 3T; with this the blocks' FFN width (4 x width otherwise) is solved too, and
the name gets ``_ffn``.

``--loss unified`` (1T / 1M): the ball's option C (``../ball_1t_fair/unified.py``) in place of the
three balanced terms. ``--linear`` (1T / 1M): the 3T's ridge-fitted linear path on the one network
(``../g1_1t_fair/train.py``). The names get ``_unified`` and ``_lin``.

Runs go to ``runs/<task>/train-model-matched/<time>_<ball|pool>_<arch>[_ffn][_unified][_lin][_150k]_s<seed>``
(tasks ``ContactNRD-Ball``, ``ContactNRD-Pool``). A run stopped by the time limit continues from
its last check when the same command is run again; a finished run is not trained again.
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
from nrdlab.tasks.contact_nrd.systems import BALL_SPEC, POOL_SPEC  # noqa: E402
from nrdlab.utils.provenance import build_manifest  # noqa: E402
from nrdlab.utils.runs import RunDir, find_runs  # noqa: E402

fair = nets.fair
log = logging.getLogger("matched_ablation")

VERB = "train-model-matched"
ARCHS = ("3m", "1t", "1m")
CASES: dict[str, dict[str, Any]] = {
    "bouncing_ball": {"task": "ContactNRD-Ball", "tag": "ball", "spec": BALL_SPEC,
                      "reference_3t_parameters": 2_397_853},
    "pool": {"task": "ContactNRD-Pool", "tag": "pool", "spec": POOL_SPEC,
             "reference_3t_parameters": 2_404_916},
}
"""The cases: task, run-name tag, spec and the released 3T's parameters (core, collision and
contact), which the untrained 3T built here must have."""


def run_name(case: str, arch: str, seed: int, loss: str = "3t", linear: bool = False,
             ffn: bool = False, updates: int | None = None) -> str:
    return (f"{CASES[case]['tag']}_{arch}{'_ffn' if ffn else ''}"
            f"{'_unified' if loss == 'unified' else ''}{'_lin' if linear else ''}"
            f"{f'_{updates // 1000}k' if updates else ''}_s{seed}")


def find_run(task: str, name: str) -> RunDir | None:
    """The newest run of this name: a finished one, else one with a saved state, else None."""
    runs = [r for r in find_runs(task, VERB) if r.root.name.endswith("_" + name)]
    done = [r for r in runs if r.is_done]
    if done:
        return done[-1]
    resumable = [r for r in runs if (r.checkpoints / "state.pt").exists()]
    return resumable[-1] if resumable else None


def cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", choices=tuple(CASES), required=True)
    parser.add_argument("--arch", choices=ARCHS, required=True)
    parser.add_argument("--seed", type=int, default=61)
    parser.add_argument("--dataset", default="contact_nrd")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--updates", type=int, default=None,
                        help="1T / 1M: co-training updates (default: the stage's own 120 000); "
                             "the name gets _<updates/1000>k")
    parser.add_argument("--linear", action="store_true",
                        help="1T / 1M: add the 3T's ridge-fitted linear path (zero head on a linear start)")
    parser.add_argument("--solve-ffn", action="store_true",
                        help="1T: also solve the blocks' FFN width (4 x width otherwise) for the "
                             "3T's count; the name gets _ffn")
    fair.add_loss_arguments(parser)
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    device = torch.device(args.device)
    case = CASES[args.case]
    task, spec = case["task"], case["spec"]
    one = args.arch.startswith("1")
    if not one and (args.loss == "unified" or args.linear or args.updates is not None):
        raise SystemExit("--loss unified, --linear and --updates are for 1T / 1M "
                         "(the 3M keeps the 3T's terms, linear path and stages)")
    if args.solve_ffn and args.arch != "1t":
        raise SystemExit("--solve-ffn is for the 1T")
    name = run_name(args.case, args.arch, args.seed, args.loss, args.linear, args.solve_ffn,
                    args.updates)

    run = find_run(task, name)
    if run is not None and run.is_done:
        log.info("already done: %s", run.root)
        return
    resumed = run is not None

    cfg = contact_model_cfg(args.case)
    cfg.dataset, cfg.name, cfg.device = args.dataset, name, args.device
    cfg.trainer.seed = args.seed
    if one:  # co-training only, as reproduce/g1_1t_fair
        cotrain = cfg.trainer.stages[-1]
        assert [t.name for t in cotrain.losses] == ["core", "contact", "rollout"], cotrain.losses
        cfg.trainer.stages = [
            replace(cotrain, fits=["setup"], train=["model"],
                    updates=args.updates or cotrain.updates)
        ]
    history = int(cfg.model.history)
    loss_settings: dict[str, Any] = {"loss": args.loss}
    if args.loss == "unified":
        loss_settings |= fair.unified_stage(cfg, args)

    dataset = open_dataset(args.dataset, spec.name)
    objective = ContactNRDModel.training_objective(
        spec=spec, cfg=cfg, dataset=dataset, device=device
    )
    assert type(objective) is ContactNRDObjective
    net3 = objective.net
    reference = nets.count(net3)  # the 3T of this case, as built from the study's settings
    if reference != case["reference_3t_parameters"]:
        raise SystemExit(f"the 3T built here has {reference} parameters, not the released "
                         f"{case['reference_3t_parameters']}")
    torch.manual_seed(args.seed)

    if one:
        fair.one_network_objective(objective, args)
        state_dim = net3.n_bodies * net3.smax  # every moving body, one token per step
        sizes = nets.one_config(
            "transformer" if args.arch == "1t" else "mlp",
            history,
            state_dim,
            net3.amax,
            target=reference,
            solve_ffn=args.solve_ffn,
        )
        if args.linear:
            sizes["linear"] = True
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
        sizes = {"trunk": "mlp", "mlp": "flat",
                 "networks": nets.three_mlp_config(net3, "flat")}
        nets.use_mlp_trunks(net3, sizes["networks"])
        objective._groups = {
            group: [(n, p) for n, p in getattr(net3, group).named_parameters() if p.requires_grad]
            for group in nets.NETWORKS
        }
        trained = objective.model  # the ContactNRDModel holding the three networks
        counted = net3

    parameters = nets.count(counted)
    log.info("%s: %d parameters (3T: %d, %+.2f %%), history %d, sizes %s", name, parameters,
             reference, 100.0 * (parameters - reference) / reference, history, sizes)
    config = {
        "case": args.case,
        "arch": args.arch,
        "seed": args.seed,
        "history": history,
        "state_dim": state_dim,
        "action_dim": net3.amax,
        "sizes": sizes,
        "parameters": parameters,
        "reference_3t_parameters": reference,
        "updates": [s.updates for s in cfg.trainer.stages],
        **loss_settings,
    }

    run = run or RunDir.create(task, VERB, name)
    run.write_cfg(cfg)
    run.write_manifest(build_manifest(
        task=task, verb=VERB, inputs={"dataset": resolve_dataset(args.dataset, spec.name)},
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
