"""Go2's one transformer behind the ball's 3T interface, shared by ``train.py`` and ``evaluate.py``.

The network is :class:`~nrdlab.tasks.go2.model.Go2SurrogateModel`, the study's one transformer that
Go2's fair 1T (``reproduce/go2_1t_h8_fair``) trains, with the same architecture. Only its context
follows the ball's 3T history (4 states).

Differences from Go2's ``OneTransformerNet``:

* the ball's shots have no commands, so there is no ``past`` and the tokens' action part is empty;
* the ball's position is integrated (sphere is an ``integrate_kinds`` kind): the 1T predicts the
  velocity and angular-velocity changes (the spec's update channels) and the step goes through the
  3T's own ``assemble``, so the position follows the new velocity exactly as in the 3T.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from nrdlab.data.window import Window
from nrdlab.models.normalization import Normalization
from nrdlab.models.transformer import CausalTransformerCfg
from nrdlab.spec import SystemSpec
from nrdlab.tasks.go2.model import Go2SurrogateModel

HISTORY = 4
"""The ball's 3T history (``configs/train.json``)."""

ARCHITECTURE = CausalTransformerCfg(
    context=HISTORY, n_layer=6, n_head=8, n_embd=256, dropout=0.0, bias=False
)
"""Go2's fair 1T network (``reproduce/go2_1t_h8_fair/train.py``), its context set to the ball's history."""


def normalization_from_data(data: dict[str, Any], spec: SystemSpec, floor: float = 1e-6) -> Normalization:
    """Input and target statistics from the training episodes of ``contact_data`` at its model step.

    Inputs are the states, targets the one-model-step changes of the spec's update channels: the
    statistics :meth:`Normalization.from_table` takes, at the 3T's stride.
    """
    states, lengths, splits = data["states"], data["lengths"], data["splits"]
    stride = int(data["stride"])
    inputs = torch.as_tensor(spec.input_indices, device=states.device)
    updates = torch.as_tensor(spec.update_indices, device=states.device)
    n = s1 = s2 = t1 = t2 = 0
    for e in torch.nonzero(splits == 0).flatten().tolist():
        length = int(lengths[e])
        if length <= stride:
            continue
        s = states[e, :length, 0].to(torch.float64)
        x = s[: length - stride, inputs]
        y = s[stride:length, updates] - s[: length - stride, updates]
        n += len(x)
        s1, s2 = s1 + x.sum(0), s2 + x.square().sum(0)
        t1, t2 = t1 + y.sum(0), t2 + y.square().sum(0)

    def moments(m1: Tensor, m2: Tensor) -> tuple[Tensor, Tensor]:
        mean = m1 / n
        std = (m2 / n - mean.square()).clamp_min(0).sqrt()
        std = torch.where(std < floor, torch.ones_like(std), std)
        return mean.float().cpu(), std.float().cpu()

    state_mean, state_std = moments(s1, s2)
    target_mean, target_std = moments(t1, t2)
    return Normalization(
        state_mean,
        state_std,
        torch.zeros(spec.action_dim),
        torch.ones(spec.action_dim),
        target_mean,
        target_std,
    )


def build_surrogate(spec: SystemSpec, normalization: Normalization) -> Go2SurrogateModel:
    return Go2SurrogateModel(spec, ARCHITECTURE, normalization)


class OneTransformerNet(nn.Module):
    """The 1T behind the interface the 3T objective and metrics call.

    Anything not defined here (``dt``, ``k``, ``moving``, ``code``, ``advance``, ``start``,
    ``assemble``, ...) is read from a 3T network, which is kept out of this module's parameters
    and never trained.
    """

    def __init__(self, surrogate: Go2SurrogateModel, three: nn.Module) -> None:
        super().__init__()
        self.surrogate = surrogate
        object.__setattr__(self, "_three", three)
        spec = surrogate.spec
        if three.n_bodies != 1 or three.smax != spec.state_dim:
            raise ValueError("the ball's 3T must have one moving body holding the whole state")
        self.register_buffer(
            "update_idx", torch.tensor(spec.update_indices, dtype=torch.long), persistent=False
        )

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(object.__getattribute__(self, "_three"), name)

    def change(self, hist: Tensor, ok: Tensor, noise: Tensor | None = None) -> Tensor:
        """The predicted change [B, 1, S] of the update channels (zero on integrated ones).

        The noise goes on the differences between history entries and leaves the newest state
        exact, as in the 3T networks.
        """
        cur, diff, _ = self._three.code(hist, ok, noise)
        older = (cur[:, None] - diff.cumsum(1)).flip(1)
        states = torch.cat((older, cur[:, None]), 1) * ok[..., None, None]  # [B, K, 1, S]
        actions = states.new_zeros(len(states), states.shape[1], self.surrogate.spec.action_dim)
        window = Window(states[:, :, 0].float(), actions.float(), valid=ok)
        update = self.surrogate.predict(window).to(hist.dtype)  # [B, U]
        out = hist.new_zeros(len(hist), 1, hist.shape[-1])
        out[:, 0, self.update_idx] = update
        return out

    def step(self, hist: Tensor, ok: Tensor, noise: Tensor | None = None) -> Tensor:
        """Next state [B, 1, S]: the 3T's ``assemble`` integrates the position from the new velocity."""
        cur = hist[:, -1]
        return self._three.assemble(cur, self.change(hist, ok, noise), torch.zeros_like(cur))

    def forward(self, hist: Tensor, ok: Tensor, act: Tensor) -> Tensor:
        return self.step(hist, ok)

    def step_with_gates(
        self,
        hist: Tensor,
        ok: Tensor,
        act: Tensor,
        gates: Tensor,
        noise: Tensor | None = None,
        core_grad: bool = False,
    ) -> Tensor:
        """The contact term's prediction: the switches select windows and are not an input."""
        return self.step(hist, ok, noise)

    def rollout_from(
        self, hist: Tensor, ok: Tensor, actions: Tensor, return_gates: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        hist = hist.to(torch.float64)
        trajectory = [hist[:, -1]]
        for t in range(actions.shape[1]):
            state = self(hist, ok, actions[:, t])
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
