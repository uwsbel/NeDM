#!/usr/bin/env python3
"""Train Go2's one transformer on the bouncing ball with the ball's 3T co-training.

The ball counterpart of ``reproduce/go2_1t_h8_fair/train.py``. Sampling, the three loss terms
(core, contact, rollout), history noise and dropout, pushes, rollouts, the optimizer, the update
budget and the selection score are the 3T's (``contact_model_cfg("bouncing_ball")``, the study's
``train.json``). The network is Go2's fair 1T, unchanged (6 layers, 8 heads, width 256, no bias),
with its context set to the 3T's history of 4. What differs from the 3T run:

* one network replaces the three, so there is no collision stage and no contact switches;
* the core term is scaled by the network's own target standard deviation, and the history noise
  starts from the network's own error.

The 3T network is built and its linear fits run once, because the objective's windows and the
contact scale are made by them; it is never trained or saved in a bundle.

Runs live under ``train-model-1t-fair`` so that ``--resume`` of a 3T run cannot pick one up.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import logging
from pathlib import Path
import sys
from typing import Any

import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from unified import UnifiedLossMixin, unified_cfg  # noqa: E402
from one_t import ARCHITECTURE, HISTORY, OneTransformerNet, build_surrogate, normalization_from_data  # noqa: E402

from nrdlab.data.resolve import open_dataset, resolve_dataset  # noqa: E402
from nrdlab.models.bundle import save_bundle  # noqa: E402
from nrdlab.models.contact import ContactNRDModel  # noqa: E402
from nrdlab.models.contact_train import ContactNRDObjective  # noqa: E402
from nrdlab.models.trainer import Trainer  # noqa: E402
from nrdlab.tasks.contact_nrd.cfg import contact_model_cfg  # noqa: E402
from nrdlab.tasks.contact_nrd.systems import BALL_SPEC  # noqa: E402
from nrdlab.tasks.go2.model import Go2SurrogateModel  # noqa: E402
from nrdlab.utils.provenance import build_manifest  # noqa: E402
from nrdlab.utils.runs import RunDir, latest_run  # noqa: E402

log = logging.getLogger("ball_1t_fair")

CASE = "bouncing_ball"
TASK = "ContactNRD-Ball"
VERB = "train-model-1t-fair"


class OneTransformerObjective(ContactNRDObjective):
    """The 3T objective's sampling, losses and check, with one network in place of three."""

    def attach(self, surrogate: Go2SurrogateModel) -> None:
        self.three = self.net
        self.one = OneTransformerNet(surrogate, self.three)
        self.net = self.one
        self.model = surrogate
        # The core term's scale: the 1T's own target std on the update channels; the other
        # (integrated) channels are masked out of the core loss by ``core_masks``.
        scale = torch.ones(self.smax, dtype=torch.float64, device=self.device)
        scale[self.one.update_idx] = surrogate.target_std.to(scale)
        self.one_scale = scale

    def parameter_groups(self) -> dict[str, list[tuple[str, nn.Parameter]]]:
        return {"model": list(self.model.named_parameters())}

    def run_step(self, name: str) -> dict[str, Any]:
        if name != "setup":
            return super().run_step(name)
        self.net = self.three
        try:
            rows = {}
            for step in ("core", "collision_inputs", "contact"):
                rows.update(super().run_step(step))
        finally:
            self.net = self.one
        # The history noise starts from this network's own error.
        self.sigma = self._core_sigma(*self._core_val())
        rows["sigma"] = self.sigma.tolist()
        return rows

    def _core_pred(
        self, h: Tensor, ok: Tensor, a: Tensor, body: Tensor, nz: Tensor | None = None
    ) -> Tensor:
        if self.net is self.three:  # the fit of the 3T core's linear path
            return super()._core_pred(h, ok, a, body, nz)
        noise = None if nz is None else nz[body][:, None, None]
        return self.one.change(h, ok, noise)[:, 0] * self.masks[body]

    def _core_loss(self, batch: int) -> Tensor:
        hb, okb, ab, bb, tb = self._core_batch(batch)
        okb = self._drop_history(okb)
        return (
            ((self._core_pred(hb, okb, ab, bb, self.sigma) - tb) / self.one_scale).square()
            * self.core_masks[bb]
        ).sum() / self.core_masks[bb].sum()

    def state_dict(self) -> dict[str, Any]:
        return {**super().state_dict(), "three": self.three.state_dict()}

    def load_state_dict(self, state: Any) -> None:
        super().load_state_dict(state)
        self.three.load_state_dict(state["three"])


class UnifiedOneT(UnifiedLossMixin, OneTransformerObjective):
    """Option C (unified.py): one unit, one one-step loss over all steps, no balancing."""


def cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="contact_nrd")
    parser.add_argument("--seed", type=int, default=61)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--name", default=None)
    parser.add_argument("--loss", choices=("3t", "unified"), default="3t",
                        help="3t: the 3T's balanced terms; unified: option C (unified.py)")
    parser.add_argument("--contact-frac", type=float, default=0.5)
    parser.add_argument("--rollout-weight", type=float, default=1.0)
    parser.add_argument("--onestep-batch", type=int, default=8192)
    args = parser.parse_args()
    if args.name is None:
        args.name = "ball_1t_fair_s61" if args.loss == "3t" else "ball_1t_unified_s61"
    return args


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    device = torch.device(args.device)

    # The 3T's settings, keeping only the co-training stage.
    cfg = contact_model_cfg(CASE)
    cfg.dataset, cfg.name, cfg.device = args.dataset, args.name, args.device
    cfg.trainer.seed = args.seed
    assert cfg.model.history == HISTORY, cfg.model.history
    cotrain = cfg.trainer.stages[-1]
    assert [term.name for term in cotrain.losses] == ["core", "contact", "rollout"], cotrain.losses
    cfg.trainer.stages = [replace(cotrain, fits=["setup"], train=["model"])]
    unified = args.loss == "unified"
    verb = "train-model-1t-unified" if unified else VERB
    if unified:
        unified_cfg(cfg, args.rollout_weight, args.onestep_batch)

    dataset = open_dataset(args.dataset, BALL_SPEC.name)

    # Builds the 3T objective with its data, samplers and fitted-value slots.
    objective = ContactNRDModel.training_objective(
        spec=BALL_SPEC, cfg=cfg, dataset=dataset, device=device
    )
    assert type(objective) is ContactNRDObjective
    objective.__class__ = UnifiedOneT if unified else OneTransformerObjective
    if unified:
        objective.contact_frac = args.contact_frac

    torch.manual_seed(args.seed)
    normalization = normalization_from_data(objective.data, BALL_SPEC)
    surrogate = build_surrogate(BALL_SPEC, normalization).to(device)
    if not surrogate._input_is_prefix:
        raise ValueError("the 1T's input must be the leading channels of the ball's state")
    objective.attach(surrogate)

    parameters = sum(p.numel() for p in surrogate.parameters())
    three = {
        name: sum(p.numel() for p in getattr(objective.three, name).parameters())
        for name in ("core", "collision", "contact")
    }
    log.info("one transformer: %d parameters (3T: %s, %d in all)", parameters, three, sum(three.values()))

    run = latest_run(TASK, verb, done=False)
    resumed = run is not None and (run.checkpoints / "state.pt").exists()
    if not resumed:
        run = RunDir.create(TASK, verb, args.name)
    assert run is not None
    run.write_cfg(cfg)
    dataset_root = resolve_dataset(args.dataset, BALL_SPEC.name)
    run.write_manifest(
        build_manifest(
            task=TASK,
            verb=verb,
            inputs={"dataset": dataset_root},
            extra={
                "one_transformer": asdict(ARCHITECTURE),
                "parameters": parameters,
                "three_transformer_parameters": three,
                "note": "cfg.model is the 3T network used for the setup fits; it is not trained",
                "loss": args.loss,
                **(
                    {"contact_frac": args.contact_frac, "rollout_weight": args.rollout_weight,
                     "onestep_batch": args.onestep_batch}
                    if unified else {}
                ),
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
    provenance = {"task": TASK, "dataset": str(dataset_root), "verb": verb}
    save_bundle(
        run.checkpoints / "last.pt", surrogate, selection={"passed": None}, provenance=provenance
    )
    surrogate.load_state_dict(result.best_state)
    save_bundle(
        run.checkpoints / "best.pt", surrogate, selection=result.selection(), provenance=provenance
    )
    (run.checkpoints / "state.pt").unlink(missing_ok=True)
    run.mark_done(result.summary())
    log.info("done: %s", run.checkpoints / "best.pt")


if __name__ == "__main__":
    main(cli())
