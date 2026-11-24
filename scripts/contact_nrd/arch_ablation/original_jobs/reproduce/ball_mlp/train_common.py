"""Shared training loop of train_1m.py and train_3m.py: the ball 3T's own objective and trainer
(``contact_model_cfg("bouncing_ball")``), with MLP trunks swapped in before the optimiser is built."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
from typing import Any, Callable

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "reproduce" / "ball_1t_fair"))

from mlp import mlpify  # noqa: E402

from nrdlab.data.resolve import open_dataset, resolve_dataset  # noqa: E402
from nrdlab.models.bundle import save_bundle  # noqa: E402
from nrdlab.models.contact import ContactNRDModel  # noqa: E402
from nrdlab.models.contact_train import ContactNRDObjective  # noqa: E402
from nrdlab.models.trainer import Trainer  # noqa: E402
from nrdlab.tasks.contact_nrd.cfg import contact_model_cfg  # noqa: E402
from nrdlab.tasks.contact_nrd.systems import BALL_SPEC  # noqa: E402
from nrdlab.utils.provenance import build_manifest  # noqa: E402
from nrdlab.utils.runs import RunDir, latest_run  # noqa: E402

CASE = "bouncing_ball"
TASK = "ContactNRD-Ball"


def parser(default_name: str | None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="contact_nrd")
    p.add_argument("--seed", type=int, default=61)
    p.add_argument("--device", default="cuda")
    p.add_argument("--name", default=default_name)
    return p


def cli(default_name: str) -> argparse.Namespace:
    return parser(default_name).parse_args()


def run(
    args: argparse.Namespace,
    *,
    verb: str,
    which: tuple[str, ...],
    edit_cfg: Callable[[Any], None],
    objective_class: type | None,
    note: str,
    extra: dict[str, Any] | None = None,
    trunk: str = "encoder",
) -> None:
    log = logging.getLogger(verb)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    device = torch.device(args.device)

    cfg = contact_model_cfg(CASE)
    cfg.dataset, cfg.name, cfg.device = args.dataset, args.name, args.device
    cfg.trainer.seed = args.seed
    edit_cfg(cfg)

    dataset = open_dataset(args.dataset, BALL_SPEC.name)
    torch.manual_seed(args.seed)
    objective = ContactNRDModel.training_objective(
        spec=BALL_SPEC, cfg=cfg, dataset=dataset, device=device
    )
    assert type(objective) is ContactNRDObjective
    net = objective.net
    mlpify(net, which, trunk)
    # The parameter groups were taken at construction; take them again from the MLP trunks.
    objective._groups = {
        name: [(n, p) for n, p in getattr(net, name).named_parameters() if p.requires_grad]
        for name in ("core", "collision", "contact")
    }
    if objective_class is not None:
        objective.__class__ = objective_class
        objective.attach()
    model = objective.model

    trained = {
        name: sum(p.numel() for p in getattr(net, name).parameters()) for name in which
    }
    log.info("MLP trunks %s (%s): parameters %s, %d in all", which, trunk, trained, sum(trained.values()))

    latest = latest_run(TASK, verb, done=False)
    resumed = latest is not None and (latest.checkpoints / "state.pt").exists()
    rd = latest if resumed else RunDir.create(TASK, verb, args.name)
    assert rd is not None
    rd.write_cfg(cfg)
    dataset_root = resolve_dataset(args.dataset, BALL_SPEC.name)
    rd.write_manifest(
        build_manifest(
            task=TASK,
            verb=verb,
            inputs={"dataset": dataset_root},
            extra={"mlp_trunks": list(which), "mlp_trunk": trunk, "parameters": trained, "note": note, **(extra or {})},
        )
    )

    def on_epoch(row: dict[str, Any]) -> None:
        rd.log(row["epoch"], {k: v for k, v in row.items() if k != "epoch"})
        if row.get("kind") in ("check", "stage"):
            torch.save(trainer.state_dict(), rd.checkpoints / "state.pt")

    rd.checkpoints.mkdir(exist_ok=True)
    trainer = Trainer.for_objective(objective, cfg.trainer, on_epoch=on_epoch)
    if resumed:
        state = torch.load(rd.checkpoints / "state.pt", map_location=device, weights_only=True)
        trainer.load_state_dict(state)
        log.info("resuming %s at update %d", rd.root, trainer._update)

    result = trainer.fit()
    provenance = {"task": TASK, "dataset": str(dataset_root), "verb": verb, "mlp_trunks": list(which),
                  "mlp_trunk": trunk}
    save_bundle(rd.checkpoints / "last.pt", model, selection={"passed": None}, provenance=provenance)
    model.load_state_dict(result.best_state)
    save_bundle(rd.checkpoints / "best.pt", model, selection=result.selection(), provenance=provenance)
    (rd.checkpoints / "state.pt").unlink(missing_ok=True)
    rd.mark_done(result.summary())
    log.info("done: %s (load with mlp.load_mlp_bundle(path, %s))", rd.checkpoints / "best.pt", which)
