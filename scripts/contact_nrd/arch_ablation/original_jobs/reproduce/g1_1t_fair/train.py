#!/usr/bin/env python3
"""Train a one-transformer NRD of the G1 with the G1 3T's own co-training (ContactNRD-G1Locomotion).

The G1 counterpart of ``reproduce/go2_1t_h8_fair/train.py``. The 3T is the contact NRD of
``nrdlab train-model ContactNRD-G1Locomotion``: the study's ``train_g1_locomotion.json``, history 4,
seed 61, three TokenNets (core, collision, contact). Sampling, the three loss terms (core, contact,
rollout), history noise and dropout, pushes, the optimizer, the checks and their selection score
(the evaluation block's task score) are that objective's code and settings. What differs:

* one causal transformer replaces the three networks, so there is no collision stage and the
  recorded contact switches are not an input (they still choose the contact windows);
* it reads the K = 4 states *and the 4 commands* of the history (the 3T reads only the newest
  command), one token per step;
* its output is the change of every channel. As in the 3T, positions, the quaternion and the joint
  angles are not taken from it: ``assemble`` integrates them from the new rates;
* the core term is scaled by this network's own target standard deviation (the 3T: its core's
  ``out_std``), and the history noise starts from this network's own error.
* it predicts no contacts (the original 1T's design), so its checks score it by the **motion
  score**: the evaluation score without the two contact-event terms. The 3T is selected on the
  full score; ``test.py`` scores every model by the motion score.

The 3T network is built and its setup fits run once, because the objective's windows, the
contact scale and the noise scale come from them; it is never trained or saved.

Runs live under ``train-model-1t-fair``; a job stopped by the time limit continues from the last
check when started again (``state.pt``).

``--loss unified``: the ball's option C (``reproduce/ball_1t_fair/unified.py``) in place of the
three balanced terms: one one-step loss over all steps in one per-channel unit, contact steps
oversampled, the rollout term in the same unit, no balancing. Everything else stays as above.
Runs live under ``train-model-1t-unified``.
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

from nrdlab.data.resolve import open_dataset, resolve_dataset  # noqa: E402
from nrdlab.models import contact_train  # noqa: E402
from nrdlab.models.contact import ContactNRDModel  # noqa: E402
from nrdlab.models.contact_train import ContactNRDObjective  # noqa: E402
from nrdlab.models.trainer import Trainer  # noqa: E402
from nrdlab.models.transformer import CausalTransformerCfg, _Backbone  # noqa: E402
from nrdlab.tasks.contact_nrd.cfg import contact_model_cfg  # noqa: E402
from nrdlab.tasks.contact_nrd.systems import G1_LOCOMOTION_SPEC  # noqa: E402
from nrdlab.utils.provenance import build_manifest  # noqa: E402
from nrdlab.utils.runs import RunDir, latest_run  # noqa: E402

log = logging.getLogger("g1_1t_fair")


def _load_unified() -> Any:
    """reproduce/ball_1t_fair/unified.py under its own module name. Loaded by path: putting that
    folder on sys.path would shadow the ``train`` modules of the folders that load this file."""
    import importlib.util

    name = "ball_1t_fair_unified"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "reproduce/ball_1t_fair/unified.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


unified = _load_unified()

CASE = "g1_locomotion"
TASK = "ContactNRD-G1Locomotion"
VERB = "train-model-1t-fair"
REFERENCE_3T_PARAMETERS = 2530941
"""The G1 3T's parameters (core, collision, contact), from the contact NRD recipe's log."""


def architecture(history: int) -> CausalTransformerCfg:
    """The Go2 1T's network (6 layers, 8 heads, width 256, no bias) at the 3T's history."""
    return CausalTransformerCfg(context=history, n_layer=6, n_head=8, n_embd=256, bias=False)


class OneTransformer(nn.Module):
    """A causal transformer over [state_t, command_t] tokens of one moving body; one head on the
    newest token's features gives the change of every padded channel (zero outside the body's
    mask). Like the original 1T, it predicts no contacts.

    Inputs and the output change are normalised by statistics of training windows, held as
    buffers.

    ``linear``: the 3T's linear path. A linear map ``lin`` of the newest standardised state and
    command (and a constant) is added to the head's output; :meth:`fit_linear` fits it by ridge
    regression, sets the output scale to what it leaves and zeroes the head's last layer, so the
    network starts as that linear fit (as a 3T ``TokenNet`` does). ``lin`` is trained with the rest.
    """

    def __init__(self, cfg: CausalTransformerCfg, state_dim: int, action_dim: int,
                 linear: bool = False) -> None:
        super().__init__()
        self.cfg, self.state_dim, self.action_dim = cfg, state_dim, action_dim
        self.linear = linear
        if linear:
            self.lin = nn.Parameter(torch.zeros(state_dim + action_dim + 1, state_dim))
        self.backbone = _Backbone(state_dim + action_dim, cfg)
        d = cfg.n_embd
        self.head = nn.Sequential(
            nn.Linear(d, d, bias=False), nn.GELU(), nn.Linear(d, state_dim, bias=False)
        )
        for module in self.head:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        for name, size in (
            ("state_mean", state_dim),
            ("state_std", state_dim),
            ("action_mean", action_dim),
            ("action_std", action_dim),
            ("target_mean", state_dim),
            ("target_std", state_dim),
            ("smask", state_dim),
        ):
            fill = 0.0 if name.endswith("mean") else 1.0
            self.register_buffer(name, torch.full((size,), fill, dtype=torch.float32))

    def set_statistics(self, states: Tensor, actions: Tensor, targets: Tensor, smask: Tensor) -> None:
        """Statistics from training windows: states, actions, one-step changes [N, .]."""

        def std(x: Tensor) -> Tensor:
            return x.std(0).clamp_min(1e-6)

        on = smask > 0
        self.state_mean.copy_(torch.where(on, states.mean(0), 0.0))
        self.state_std.copy_(torch.where(on, std(states), 1.0))
        self.action_mean.copy_(actions.mean(0))
        self.action_std.copy_(std(actions))
        self.target_mean.copy_(torch.where(on, targets.mean(0), 0.0))
        self.target_std.copy_(torch.where(on, std(targets), 1.0))
        self.smask.copy_(smask)

    def features(self, states: Tensor, actions: Tensor, valid: Tensor) -> Tensor:
        """The newest token's features [B, E] from states [B, K, S] and actions [B, K, A]."""
        tokens = torch.cat(
            (
                (states.float() - self.state_mean) / self.state_std * self.smask,
                (actions.float() - self.action_mean) / self.action_std,
            ),
            -1,
        )
        return self.backbone(tokens, valid)[:, -1]

    def design(self, state: Tensor, action: Tensor) -> Tensor:
        """The linear path's inputs [B, S + A + 1]: one step's standardised state and command, 1."""
        z = torch.cat(
            (
                (state.float() - self.state_mean) / self.state_std * self.smask,
                (action.float() - self.action_mean) / self.action_std,
            ),
            -1,
        )
        return torch.cat((z, torch.ones_like(z[:, :1])), -1)

    def fit_linear(self, states: Tensor, actions: Tensor, targets: Tensor, ridge: float) -> list:
        """The linear start, after :meth:`set_statistics`: states, commands and one-step changes
        [N, .] of training windows. Returns each channel's residual std over its RMS change."""
        assert self.linear
        with torch.no_grad():
            mean, std, lin, left = linear_start(
                self.design(states, actions), targets * self.smask, ridge
            )
            on = self.smask > 0
            self.target_mean.copy_(torch.where(on, mean, 0.0))
            self.target_std.copy_(torch.where(on, std, 1.0))
            self.lin.copy_(lin * on)
            nn.init.zeros_(self.head[-1].weight)
        return left

    def change(self, states: Tensor, actions: Tensor, valid: Tensor) -> Tensor:
        """The change [B, S] after the newest state, from states [B, K, S] and actions [B, K, A]."""
        out = self.head(self.features(states, actions, valid))
        if self.linear:
            out = out + self.design(states[:, -1], actions[:, -1]) @ self.lin
        return (out * self.target_std + self.target_mean) * self.smask


def linear_start(design: Tensor, target: Tensor, ridge: float) -> tuple[Tensor, Tensor, Tensor, list]:
    """A ridge fit of ``target`` [N, S] on ``design`` [N, F] (its last column the constant), as
    the 3T's core fit (``ContactNRDObjective``): the target's mean, the output scale (the
    residual's std, at least 1e-3 of the target's RMS; 1 for a channel that never changes), the
    coefficients [F, S] in that scale, and each channel's residual std over its RMS. Solved in
    float64, returned in the design's dtype."""
    x, y = design.double(), target.double()
    mean = y.mean(0)
    beta = contact_train.ridge_fit(x, y - mean, ridge)
    resid = y - mean - x @ beta
    rms = y.square().mean(0).sqrt()
    std = torch.maximum(resid.std(0), 1e-3 * rms)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    to = design.dtype
    return mean.to(to), std.to(to), (beta / std).to(to), (resid.std(0) / rms.clamp_min(1e-30)).tolist()


class OneTransformerNet(nn.Module):
    """The one transformer behind the interface the 3T objective, its checks and the test call.

    Those callers pass only the current command, so the commands before it are held in ``past``
    [B, K-1, A]: they are set for each batch and moved along in a rollout. Anything not defined
    here (``dt``, ``k``, ``moving``, ``code``, ``advance``, ``start``, ``assemble``, ...) is read
    from the 3T network, which is kept out of this module's parameters.
    """

    def __init__(self, one: OneTransformer, three: nn.Module) -> None:
        super().__init__()
        self.one = one
        self.past: Tensor | None = None
        object.__setattr__(self, "_three", three)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(object.__getattribute__(self, "_three"), name)

    def _change(self, cur: Tensor, diff: Tensor, ok: Tensor, act: Tensor) -> Tensor:
        """The network's change of the window coded as the 3T codes it: cur [B, D, S], diff
        [B, K-1, D, S] (lag order; noise already on it), ok [B, K] (oldest first), the commands
        [B, D, A] (body 0's is read). The D moving bodies of a step are one token."""
        assert self.past is not None
        older = (cur[:, None] - diff.cumsum(1)).flip(1)
        states = torch.cat((older, cur[:, None]), 1) * ok[..., None, None]
        actions = torch.cat((self.past, act[:, :1, :].to(self.past.dtype)), 1)
        return self.one.change(states.flatten(2), actions, ok)

    def change(self, hist: Tensor, ok: Tensor, act: Tensor, noise: Tensor | None = None) -> Tensor:
        """The network's change [B, D, S] from hist [B, K, D, S] and the commands [B, D, A]; the
        noise goes on the history differences and leaves the newest state exact, as in the 3T."""
        cur, diff, _ = self._three.code(hist, ok, noise)
        change = self._change(cur, diff, ok, act).to(hist.dtype)
        return change.view(cur.shape)

    def next_state(self, hist: Tensor, ok: Tensor, act: Tensor, noise: Tensor | None = None) -> Tensor:
        """The 3T's step with this network's change as its whole change: the integrated poses
        follow the new rates (``assemble``)."""
        d = self.change(hist, ok, act, noise)
        return self._three.assemble(hist[:, -1], d, torch.zeros_like(d))

    def logits(self, *args: Any, **kwargs: Any) -> Tensor:
        raise RuntimeError("the one transformer predicts no contacts")

    def _shift(self, act: Tensor) -> None:
        assert self.past is not None
        self.past = torch.cat((self.past[:, 1:], act[:, :1, :].to(self.past.dtype)), 1)

    def forward(self, hist: Tensor, ok: Tensor, act: Tensor) -> Tensor:
        state = self.next_state(hist, ok, act)
        self._shift(act)
        return state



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
        return self.next_state(hist, ok, act, noise)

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
        # No contact predictions: the switches are all off. The motion score does not read them.
        pairs = self._three.pair_pos.shape[0]
        return out, torch.zeros(len(out), actions.shape[1], pairs, device=out.device)

    def rollout(
        self, initial: Tensor, actions: Tensor, return_gates: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        """From a first state: no earlier entry is valid, so the earlier commands are not read."""
        self.past = actions.new_zeros(len(initial), self.k - 1, actions.shape[-1]).to(
            torch.float64
        )
        return self.rollout_from(*self.start(initial.to(torch.float64)), actions, return_gates)


def commands_before(data: dict[str, Any], k: int, episode: Tensor, time: Tensor) -> Tensor:
    """The recorded commands of the k-1 model steps before ``time`` (record rows), [B, k-1, A];
    invalid history entries are masked by the network, so rows before the start are clamped."""
    stride = data["stride"]
    rows = time[:, None] + torch.arange(1 - k, 0, device=time.device) * stride
    return data["actions"][episode[:, None], rows.clamp_min(0), 0]


class RecordedActions:
    """``data["actions"]`` for ``evaluate``: its (episode, time) lookup of a rollout from a recorded
    history also hands the network the commands before the start."""

    def __init__(self, net: OneTransformerNet, data: dict[str, Any]) -> None:
        # The recorded tensor itself: the dict handed to evaluate holds this wrapper as "actions".
        self.net, self.actions = net, data["actions"]
        self.recorded = {"actions": self.actions, "stride": data["stride"]}

    def __getitem__(self, index: Any) -> Tensor:
        if isinstance(index, tuple) and len(index) == 2:  # (episode, time grid) of a rollout
            episode, grid = index
            self.net.past = commands_before(self.recorded, self.net.k, episode[:, 0], grid[:, 0])
        return self.actions[index]

    def __getattr__(self, name: str) -> Any:
        return getattr(self.actions, name)


def is_contact_term(term: dict[str, Any]) -> bool:
    """A score term computed from the predicted contact switches."""
    return "/contacts" in term["stat"]


def motion_system(system: dict[str, Any]) -> dict[str, Any]:
    """The system with its evaluation score cut to the terms that do not read contact switches
    (G1: target position, orientation and joint error at 1 s, fall disagreement, non-finite)."""
    spec = system["evaluation"]
    score = [t for t in spec["score"] if not is_contact_term(t)]
    return {**system, "evaluation": {**spec, "score": score}}


FREE_EVENT_WEIGHT = 0.05
"""The weight of ``1 - event_ok_fraction`` in ``free_metrics``' score (the released cases' score,
for systems without an evaluation block, such as SO101 push-T)."""


def motion_score(report: dict[str, Any]) -> float:
    """A ``free_metrics`` report's score without its contact-event term."""
    return report["selection_score"] - FREE_EVENT_WEIGHT * (1 - report["event_ok_fraction"])


def with_motion_score(evaluate: Any, net: OneTransformerNet | None = None) -> Any:
    """``evaluate`` scored by the motion terms only and, with ``net``, the earlier commands
    supplied to it."""

    def wrapped(model: Any, data: Any, indices: Tensor, **kwargs: Any) -> Any:
        task = "evaluation" in data["system"]
        if task:
            data = {**data, "system": motion_system(data["system"])}
        if net is not None:
            data = {**data, "actions": RecordedActions(net, data)}
        report = evaluate(model, data, indices, **kwargs)
        if not task:
            report["selection_score"] = motion_score(report)
        return report

    return wrapped


class OneTransformerObjective(ContactNRDObjective):
    """The 3T objective's sampling, losses and checks, with one network in place of three."""

    def attach(self, one: OneTransformer) -> None:
        self.three = self.net
        if bool(self.three.has_action[1:].any()):
            raise ValueError("the one network reads the commands of moving body 0 only")
        self.one = OneTransformerNet(one, self.three)
        self.net = self.one
        self.model = one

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

    def commands_before(self, episode: Tensor, time: Tensor) -> Tensor:
        return commands_before(self.data, self.k, episode, time)

    def _hist_of(self, windows: Tensor) -> tuple[Tensor, Tensor]:
        if self.net is self.one:
            self.one.past = self.commands_before(windows[:, 0], windows[:, 1])
        return super()._hist_of(windows)

    def _act_of(self, windows: Tensor) -> Tensor:
        if self.net is self.one:
            self.one.past = self.commands_before(windows[:, 0], windows[:, 1])
        return super()._act_of(windows)

    def _core_batch(self, n: int) -> tuple[Tensor, ...]:
        """The 3T's core batch (the same draws), with every moving body's history and commands:
        the one network reads them all and its row of the sampled body is scored."""
        if self.net is self.three:
            return super()._core_batch(n)
        tr = torch.cat(
            [
                self._sample(g, max(1, round(n * w)))
                for g, w in zip(self.core_groups, self.core_weights, strict=True)
            ]
        )
        return self._body_window(tr)

    def _body_window(self, rows: Tensor) -> tuple[Tensor, ...]:
        """(episode, time, body) rows -> every body's history, ok, every body's commands, the
        body, and its masked one-step change."""
        states, stride = self.data["states"], self.data["stride"]
        h, ok = self._hist_of(rows[:, :2])
        e, t, body = rows.unbind(1)
        target = (states[e, t + stride, body] - states[e, t, body]) * self.masks[body]
        return h, ok, self.data["actions"][e, t], body, target

    def _core_pred(
        self, h: Tensor, ok: Tensor, a: Tensor, body: Tensor, nz: Tensor | None = None
    ) -> Tensor:
        if self.net is self.three:  # the setup fits of the 3T
            return super()._core_pred(h, ok, a, body, nz)
        change = self.one.change(h, ok, a, nz)
        return change[torch.arange(len(h), device=self.device), body] * self.masks[body]

    def _core_val(self) -> tuple[Tensor, Tensor]:
        if self.net is self.three:
            return super()._core_val()
        assert self.pv is not None
        errors = []
        with torch.no_grad():
            for c in self.pv.split(16384):  # each batch with its own earlier commands
                h, ok, a, body, target = self._body_window(c)
                errors.append(self._core_pred(h, ok, a, body) - target)
        return torch.cat(errors), self.pv[:, 2]

    def _core_loss(self, batch: int) -> Tensor:
        hb, okb, ab, bb, tb = self._core_batch(batch)
        okb = self._drop_history(okb)
        scale = self.model.target_std.to(torch.float64).view(self.n_mov, -1)[bb]
        return (
            ((self._core_pred(hb, okb, ab, bb, self.sigma) - tb) / scale).square()
            * self.core_masks[bb]
        ).sum() / self.core_masks[bb].sum()

    def _own_history(self, windows: Tensor, m: Tensor) -> tuple[Tensor, Tensor]:
        """The 3T objective's pushes, with the recorded commands before each of the model's steps."""
        stride = self.data["stride"]
        t0 = windows[:, 1] - m * stride
        okm = t0 >= 0
        m = torch.where(okm, m, torch.zeros_like(m))
        t0 = torch.where(okm, t0, windows[:, 1])
        h, ok = self._hist_of(torch.stack((windows[:, 0], t0), -1))
        with torch.no_grad():
            for step in range(int(m.max()) if len(m) else 0):
                act = step < m
                if not act.any():
                    break
                idx = torch.nonzero(act).flatten()
                tt = t0[idx] + step * stride
                g = self.labels[windows[idx, 0], tt].to(torch.float64)
                self.one.past = self.commands_before(windows[idx, 0], tt)
                nxt = self.one.step_with_gates(
                    h[idx], ok[idx], self.data["actions"][windows[idx, 0], tt], g
                )
                h2, ok2 = self.one.advance(h[idx], ok[idx], nxt)
                h, ok = h.clone(), ok.clone()
                h[idx], ok[idx] = h2, ok2
        # The caller's windows come next; their own earlier commands are set by _act_of.
        return h, ok

    def _with_earlier_commands(self, method: Any) -> Any:
        evaluate = contact_train.evaluate
        contact_train.evaluate = with_motion_score(evaluate, self.one)
        try:
            return method()
        finally:
            contact_train.evaluate = evaluate

    def check(self) -> Any:
        return self._with_earlier_commands(super().check)

    def final_report(self) -> dict[str, Any]:
        return self._with_earlier_commands(super().final_report)

    def state_dict(self) -> dict[str, Any]:
        return {**super().state_dict(), "three": self.three.state_dict()}

    def load_state_dict(self, state: Any) -> None:
        super().load_state_dict(state)
        self.three.load_state_dict(state["three"])


def refit_output_scale(objective: Any) -> list[float]:
    """The unified loss on a one-network model with the linear path (``model.lin``): the linear
    fit left the output scale at its residual, far below a contact step's change. Set it to the
    loss's ``unit`` (RMS one-step change) on the trained channels and rescale ``lin`` so the
    predictions are unchanged (the head is still zero): the ball 1M's ``_refit_core_out_std``."""
    model = objective.model
    with torch.no_grad():
        old = model.target_std.clone()
        trained = objective.core_masks.flatten() > 0
        new = torch.where(trained, objective.unit.flatten().to(old.dtype), old)
        model.lin.mul_(old / new)
        model.target_std.copy_(new)
    return new.tolist()


class UnifiedObjective(unified.UnifiedLossMixin, OneTransformerObjective):
    """Option C (reproduce/ball_1t_fair/unified.py): one unit, one one-step loss over all steps,
    no balancing. Without the linear path the network's output scale is already its target
    standard deviation over all training steps, so nothing is refitted; with it
    (``refit_core_out_std``, set by ``one_network_objective``) the scale is set to the unit."""

    def _refit_core_out_std(self) -> list[float]:
        return refit_output_scale(self)


def add_loss_arguments(parser: argparse.ArgumentParser) -> None:
    """``--loss`` and the unified loss's settings (the ball's defaults)."""
    parser.add_argument("--loss", choices=("3t", "unified"), default="3t",
                        help="3t: the 3T's balanced terms; unified: option C (ball_1t_fair/unified.py)")
    parser.add_argument("--contact-frac", type=float, default=0.5,
                        help="unified: the share of a one-step batch drawn from contact steps")
    parser.add_argument("--rollout-weight", type=float, default=1.0,
                        help="unified: multiplies the rollout term's weight (0 drops the term)")
    parser.add_argument("--onestep-batch", type=int, default=8192)


def unified_stage(cfg: Any, args: argparse.Namespace) -> dict[str, Any]:
    """Rewrite ``cfg``'s (only) co-training stage for the unified loss, before the objective is
    built; returns the settings for the manifest."""
    unified.unified_cfg(cfg, args.rollout_weight, args.onestep_batch)
    return {"contact_frac": args.contact_frac, "rollout_weight": args.rollout_weight,
            "onestep_batch": args.onestep_batch}


def one_network_objective(objective: ContactNRDObjective, args: argparse.Namespace) -> None:
    """Make the freshly built 3T objective a one-network one, with the loss ``args.loss`` names."""
    assert type(objective) is ContactNRDObjective
    if args.loss == "unified":
        objective.__class__ = UnifiedObjective
        objective.contact_frac = args.contact_frac
        objective.refit_core_out_std = bool(getattr(args, "linear", False))
    else:
        objective.__class__ = OneTransformerObjective


def training_statistics(
    objective: ContactNRDObjective, n: int, seed: int, skip_first: bool = False
) -> tuple[Tensor, ...]:
    """States (every moving body, flattened), body 0's commands and one-step changes of up to n
    training windows. ``skip_first`` leaves out an episode's first step, which follows another
    rule (as the 3T's linear fits do)."""
    states, actions = objective.data["states"], objective.data["actions"]
    stride = objective.data["stride"]
    pool = objective.any_train
    if skip_first:
        pool = pool[pool[:, 1] >= stride]
    g = torch.Generator(device=pool.device).manual_seed(seed)
    pick = pool[torch.randperm(len(pool), device=pool.device, generator=g)[:n]]
    e, t = pick[:, 0], pick[:, 1]
    s = states[e, t].flatten(1)
    return s.float(), actions[e, t, 0].float(), (states[e, t + stride].flatten(1) - s).float()


def fit_linear_path(one: OneTransformer, objective: ContactNRDObjective, n: int, seed: int) -> list:
    """``one.fit_linear`` on up to n training windows, with the 3T core fit's ridge."""
    left = one.fit_linear(*training_statistics(objective, n, seed, skip_first=True),
                          objective.cfg.ridge)
    log.info("linear start: residual std over RMS change, per channel: %s",
             [round(v, 4) for v in left])
    return left


def cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="contact_nrd")
    parser.add_argument("--seed", type=int, default=61, help="the G1 3T's (and released) seed")
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="default: the 3T co-training stage's")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--name", default=None)
    add_loss_arguments(parser)
    args = parser.parse_args()
    if args.name is None:
        args.name = f"g1_1t_{'unified' if args.loss == 'unified' else 'fair'}_s{args.seed}"
    return args


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    device = torch.device(args.device)
    spec = G1_LOCOMOTION_SPEC

    # The G1 3T's settings (the study's train_g1_locomotion.json), keeping only co-training.
    cfg = contact_model_cfg(CASE)
    cfg.dataset, cfg.name, cfg.device = args.dataset, args.name, args.device
    cfg.trainer.seed = args.seed
    cotrain = cfg.trainer.stages[-1]
    assert [term.name for term in cotrain.losses] == ["core", "contact", "rollout"], cotrain.losses
    cfg.trainer.stages = [
        replace(
            cotrain,
            fits=["setup"],
            train=["model"],
            learning_rate=args.learning_rate or cotrain.learning_rate,
        )
    ]
    history = int(cfg.model.history)
    loss_settings = {"loss": args.loss}
    if args.loss == "unified":
        loss_settings |= unified_stage(cfg, args)

    dataset = open_dataset(args.dataset, spec.name)
    objective = ContactNRDModel.training_objective(
        spec=spec, cfg=cfg, dataset=dataset, device=device
    )
    one_network_objective(objective, args)

    torch.manual_seed(args.seed)
    net3 = objective.net
    one = OneTransformer(architecture(history), net3.smax, net3.amax).to(device)
    one.set_statistics(*training_statistics(objective, 200_000, args.seed), net3.smask[0].float())
    objective.attach(one)

    parameters = sum(p.numel() for p in one.parameters())
    log.info("one transformer: %d parameters (3T: %d), history %d", parameters,
             REFERENCE_3T_PARAMETERS, history)

    verb = "train-model-1t-unified" if args.loss == "unified" else VERB
    run = latest_run(TASK, verb, done=False)
    resumed = run is not None and (run.checkpoints / "state.pt").exists()
    if not resumed:
        run = RunDir.create(TASK, verb, args.name)
    assert run is not None
    run.write_cfg(cfg)
    dataset_root = resolve_dataset(args.dataset, spec.name)
    config = {
        "architecture": asdict(architecture(history)),
        "state_dim": net3.smax,
        "action_dim": net3.amax,
        "parameters": parameters,
        "reference_3t_parameters": REFERENCE_3T_PARAMETERS,
        **loss_settings,
    }
    run.write_manifest(
        build_manifest(
            task=TASK,
            verb=verb,
            inputs={"dataset": dataset_root},
            extra={**config, "note": "cfg.model is the 3T network used for the setup fits; "
                                     "it is not trained"},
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
    torch.save({"config": config, "state_dict": one.state_dict(), "selection": None},
               run.checkpoints / "last.pt")
    one.load_state_dict(result.best_state)
    torch.save({"config": config, "state_dict": one.state_dict(),
                "selection": result.selection()}, run.checkpoints / "best.pt")
    (run.checkpoints / "state.pt").unlink(missing_ok=True)
    run.mark_done(result.summary())
    log.info("done: %s", run.checkpoints / "best.pt")


if __name__ == "__main__":
    main(cli())
