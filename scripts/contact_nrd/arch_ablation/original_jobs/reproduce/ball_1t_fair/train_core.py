#!/usr/bin/env python3
"""Train the second 1T on the bouncing ball: one network with the 3T core's structure.

The ball 3T's co-training, as ``train.py`` uses it (``contact_model_cfg("bouncing_ball")``: the
same data, three loss terms, history noise and dropout, pushes, rollouts, optimizer, 120 000
updates and selection). The network is the 3T's own core ``TokenNet`` (``core_t.py``), alone:
no collision and no contact network. Unlike ``train.py``'s 1T it starts as the 3T's core does,
from its ridge-fitted linear path with zero heads, its core loss is the 3T's (in ``core.out_std``)
and its history noise starts from that fitted core's error, exactly as in the 3T.

What differs from the 3T run: one network instead of three, no collision stage, and the core is
trained by all three terms (in the 3T the contact term trains the contact network).

The checkpoint is an ordinary ``contact_nrd`` bundle whose collision and contact networks are
untrained; ``evaluate.py --core-t`` steps it by its core alone.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import logging
from pathlib import Path
import sys
from typing import Any

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core_t import CoreOnlyNet  # noqa: E402

from nrdlab.data.resolve import open_dataset, resolve_dataset  # noqa: E402
from nrdlab.models.bundle import save_bundle  # noqa: E402
from nrdlab.models.contact import ContactNRDModel  # noqa: E402
from nrdlab.models.contact_train import ContactNRDObjective  # noqa: E402
from nrdlab.models.trainer import Trainer  # noqa: E402
from nrdlab.tasks.contact_nrd.cfg import contact_model_cfg  # noqa: E402
from nrdlab.tasks.contact_nrd.systems import BALL_SPEC  # noqa: E402
from nrdlab.utils.provenance import build_manifest  # noqa: E402
from nrdlab.utils.runs import RunDir, latest_run  # noqa: E402

log = logging.getLogger("ball_1t_core")

CASE = "bouncing_ball"
TASK = "ContactNRD-Ball"
VERB = "train-model-1t-core"


class CoreOnlyObjective(ContactNRDObjective):
    """The 3T objective with the core as the only network."""

    def attach(self) -> None:
        self.three = self.net
        self.one = CoreOnlyNet(self.three)

    def parameter_groups(self) -> dict[str, list[tuple[str, nn.Parameter]]]:
        return {
            "model": [(n, p) for n, p in self.three.core.named_parameters() if p.requires_grad]
        }

    def run_step(self, name: str) -> dict[str, Any]:
        if name != "setup":
            return super().run_step(name)
        # The 3T's fits, on the 3T network: the core's linear path, output scale and history
        # noise (as the 3T starts), and the windows and contact scale of the objective.
        self.net = self.three
        try:
            rows = {}
            for step in ("core", "collision_inputs", "contact"):
                rows.update(super().run_step(step))
        finally:
            self.net = self.one
        return rows

    def state_dict(self) -> dict[str, Any]:
        return {**super().state_dict(), "three": self.three.state_dict()}

    def load_state_dict(self, state: Any) -> None:
        super().load_state_dict(state)
        self.three.load_state_dict(state["three"])


def cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="contact_nrd")
    parser.add_argument("--seed", type=int, default=61)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--name", default="ball_1t_core_s61")
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    device = torch.device(args.device)

    cfg = contact_model_cfg(CASE)
    cfg.dataset, cfg.name, cfg.device = args.dataset, args.name, args.device
    cfg.trainer.seed = args.seed
    cotrain = cfg.trainer.stages[-1]
    assert [term.name for term in cotrain.losses] == ["core", "contact", "rollout"], cotrain.losses
    cfg.trainer.stages = [replace(cotrain, fits=["setup"], train=["model"])]

    dataset = open_dataset(args.dataset, BALL_SPEC.name)
    torch.manual_seed(args.seed)
    objective = ContactNRDModel.training_objective(
        spec=BALL_SPEC, cfg=cfg, dataset=dataset, device=device
    )
    assert type(objective) is ContactNRDObjective
    objective.__class__ = CoreOnlyObjective
    objective.attach()
    model = objective.model  # the ContactNRDModel holding the 3T network

    parameters = sum(p.numel() for _, p in objective.parameter_groups()["model"])
    log.info("one transformer (3T core structure): %d trained parameters", parameters)

    run = latest_run(TASK, VERB, done=False)
    resumed = run is not None and (run.checkpoints / "state.pt").exists()
    if not resumed:
        run = RunDir.create(TASK, VERB, args.name)
    assert run is not None
    run.write_cfg(cfg)
    dataset_root = resolve_dataset(args.dataset, BALL_SPEC.name)
    run.write_manifest(
        build_manifest(
            task=TASK,
            verb=VERB,
            inputs={"dataset": dataset_root},
            extra={
                "one_transformer": "the 3T's core TokenNet (cfg.model), alone",
                "parameters": parameters,
                "note": "the bundle's collision and contact networks are untrained; step it by its core",
            },
        )
    )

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
    provenance = {"task": TASK, "dataset": str(dataset_root), "verb": VERB, "core_only": True}
    save_bundle(run.checkpoints / "last.pt", model, selection={"passed": None}, provenance=provenance)
    model.load_state_dict(result.best_state)
    save_bundle(
        run.checkpoints / "best.pt", model, selection=result.selection(), provenance=provenance
    )
    (run.checkpoints / "state.pt").unlink(missing_ok=True)
    run.mark_done(result.summary())
    log.info("done: %s", run.checkpoints / "best.pt")


if __name__ == "__main__":
    main(cli())
