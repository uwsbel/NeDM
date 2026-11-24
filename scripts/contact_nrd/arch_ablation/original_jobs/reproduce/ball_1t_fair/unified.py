"""Option C for the ball's single networks (1T, 1M): one supervised loss, no balancing.

The 3T objective trains with three terms (core, contact, rollout), each divided by its running
mean. For one shared network that makes the precise free-flight term take over the gradient and
the bounce is never learned (``loss_balancing_explained.md``). Here the co-training stage is
replaced by:

* ``onestep``: one-step error over **all** steps, contact and free alike, in one per-channel unit
  ``unit`` = RMS of the one-step change over the training windows. A batch draws ``contact_frac``
  of its windows from contact steps (oversampled) and the rest from all training windows.
  History noise, history dropout and pushes are the 3T's (through ``_contact_example``).
* ``rollout``: the 3T's rollout term (Huber, horizon ramp), with its unit set to ``unit``.

``balance="none"``: the terms are added with fixed weights. Learning rate, schedule, update budget,
clipping, checks and model selection stay the 3T's.

This is no longer "the 3T's objective with another network": runs live under their own verbs.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
from torch import Tensor

from nrdlab.models.trainer import TermCfg

UNIT_WINDOWS = 200_000


def unified_cfg(cfg: Any, rollout_weight: float, batch: int) -> None:
    """Rewrite the (only) co-training stage of ``cfg`` in place for the unified loss."""
    stage = cfg.trainer.stages[-1]
    rollout = [t for t in stage.losses if t.name == "rollout"]
    assert len(rollout) == 1, stage.losses
    losses = [TermCfg("onestep", batch=batch)]
    if rollout_weight > 0:
        losses.append(replace(rollout[0], weight=rollout[0].weight * rollout_weight))
    cfg.trainer.stages[-1] = replace(stage, losses=losses, balance="none")


class UnifiedLossMixin:
    """Put in front of OneTransformerObjective / CoreOnlyObjective (``class X(UnifiedLossMixin, Obj)``)."""

    contact_frac: float = 0.5
    refit_core_out_std: bool = False  # 1M: the core's free-flight out_std cannot reach a bounce
    unit: Tensor | None = None

    # ---- setup -------------------------------------------------------------------------------
    def run_step(self, name: str) -> dict[str, Any]:
        rows = super().run_step(name)  # type: ignore[misc]
        if name == "setup":
            self.unit = self._unit()
            rows["unit"] = self.unit.tolist()
            if self.refit_core_out_std:
                rows["core_out_std"] = self._refit_core_out_std()
        return rows

    def _unit(self) -> Tensor:
        """Per-channel RMS of the one-step change over training windows [D, S] (1 off-mask)."""
        stride = self.data["stride"]
        sums = None
        n = 0
        windows = self._sample(self.any_train, UNIT_WINDOWS)
        for w in windows.split(16384):
            h, _ = self._hist_of(w)
            y = self.data["states"][w[:, 0], w[:, 1] + stride]
            d2 = (y - h[:, -1]).square().sum(0)
            sums = d2 if sums is None else sums + d2
            n += len(w)
        rms = (sums / n).sqrt()
        return torch.where(self.masks > 0, rms.clamp_min(1e-12), torch.ones_like(rms))

    def _refit_core_out_std(self) -> list[float]:
        """Set the core's output scale to ``unit`` on the trained channels, rescaling the fitted
        linear path so its predictions are unchanged (the heads are still zero)."""
        net = self.three
        core, smax = net.core, self.smax
        with torch.no_grad():
            for b in range(self.n_mov):
                k = int(net.body_kind[b])
                cols = slice(k * smax, (k + 1) * smax)
                old = core.out_std[k, cols].clone()
                new = torch.where(self.core_masks[b] > 0, self.unit[b], old)
                core.lin[k, :, cols] *= old / new
                core.out_std[k, cols] = new
        return core.out_std.flatten().tolist()

    # ---- losses ------------------------------------------------------------------------------
    def loss(self, term: Any, update: int, updates: int) -> Tensor:
        if term.name == "onestep":
            n_hit = round(self.contact_frac * term.batch)
            windows = torch.cat(
                (
                    self._sample(self.hit_windows, n_hit),
                    self._sample(self.any_train, term.batch - n_hit),
                )
            )
            push = self.cfg.push_prob if update > int(self.cfg.push_start * updates) else 0.0
            pred, y, _, _ = self._contact_example(windows, True, push)
            m = self.core_masks
            return (((pred - y) * m / self.unit).square().sum((-1, -2)) / m.sum()).mean()
        if term.name == "rollout":
            saved = self.scale
            self.scale = self.unit / self.cfg.rollout_scale_factor  # rollout's unit = unit
            try:
                return super().loss(term, update, updates)  # type: ignore[misc]
            finally:
                self.scale = saved
        return super().loss(term, update, updates)  # type: ignore[misc]

    # ---- resume ------------------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        return {**super().state_dict(), "unit": self.unit}  # type: ignore[misc]

    def load_state_dict(self, state: Any) -> None:
        super().load_state_dict(state)  # type: ignore[misc]
        unit = state.get("unit")
        self.unit = None if unit is None else unit.to(self.device)
