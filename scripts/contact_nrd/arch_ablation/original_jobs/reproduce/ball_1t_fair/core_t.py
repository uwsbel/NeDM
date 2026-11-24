"""The second 1T: one network with the structure of the 3T's core transformer.

The network is the 3T's own ``core`` :class:`~nrdlab.models.contact.TokenNet`: the same class,
width, heads, layers, feed-forward size and tokens (current state, history differences, action,
query), the same ridge-fitted linear path and zero-initialised heads. It alone predicts every step,
contact or not: the collision and contact networks are never run, so ``next = assemble(cur,
core(...), 0)``, the position following the new velocity as in the 3T.

It lives inside a 3T network (``ContactNRD``) whose collision and contact networks stay untrained,
so a 1T-core checkpoint is an ordinary ``contact_nrd`` bundle; :class:`CoreOnlyNet` is what steps it.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn


class CoreOnlyNet(nn.Module):
    """A 3T network stepped by its core alone. Everything else is read from the 3T network."""

    def __init__(self, three: nn.Module) -> None:
        super().__init__()
        object.__setattr__(self, "_three", three)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(object.__getattribute__(self, "_three"), name)

    def step(self, hist: Tensor, ok: Tensor, act: Tensor, noise: Tensor | None = None) -> Tensor:
        three = self._three
        cur, diff, lag_ok = three.code(hist, ok, noise)
        core = three.run_core(cur, diff, act, lag_ok)
        return three.assemble(cur, core, torch.zeros_like(cur))

    def forward(self, hist: Tensor, ok: Tensor, act: Tensor) -> Tensor:
        return self.step(hist, ok, act)

    def step_with_gates(
        self,
        hist: Tensor,
        ok: Tensor,
        act: Tensor,
        gates: Tensor,
        noise: Tensor | None = None,
        core_grad: bool = False,
    ) -> Tensor:
        """The contact term's prediction: the core alone, always with its gradient (it is the
        only network); the switches select windows and are not an input."""
        return self.step(hist, ok, act, noise)

    def rollout_from(
        self, hist: Tensor, ok: Tensor, actions: Tensor, return_gates: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        hist = hist.to(torch.float64)
        trajectory = [hist[:, -1]]
        for t in range(actions.shape[1]):
            state = self(hist, ok, actions[:, t].to(torch.float64))
            hist, ok = self.advance(hist, ok, state)
            trajectory.append(state)
        out = torch.stack(trajectory, 1)
        if not return_gates:
            return out
        # No switches: the 1T's contact events are not scored.
        pairs = self._three.pair_pos.shape[0]
        return out, torch.zeros(len(out), actions.shape[1], pairs, device=out.device)

    def rollout(
        self, initial: Tensor, actions: Tensor, return_gates: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        return self.rollout_from(*self.start(initial.to(torch.float64)), actions, return_gates)
