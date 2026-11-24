"""The ball's MLP variants: the 3T's TokenNets with the transformer trunk replaced by an MLP.

Every ``TokenNet`` (``src/nrdlab/models/contact.py``) keeps its tokens, embeddings, zero-initialised
heads, ridge-fitted linear path and output scale. Only ``trunk`` changes: instead of a 4-layer
attention encoder, the (masked) token sequence is flattened, projected to the width (128) and passed
through as many pre-LN residual MLP blocks (width -> FFN 512 -> width, GELU) as the transformer had
layers. Its output stands in for the query token's.

- 3M: core, collision and contact all MLPs, trained with the 3T's full schedule (``train_3m.py``).
- 1M: the core MLP alone steps every state, as ``../ball_1t_fair/core_t.py`` (``train_1m.py``).

``trunk="tokenmlp"`` uses the core model's ``TokenMLP`` instead (the trunk of the
``trunk="mlp"`` tasks, e.g. Pool's ablation): per-token LayerNorm, flatten, ``Linear(T*d -> ffn)``
and ``layers - 1`` plain ``ffn -> ffn`` GELU layers, ``Linear(ffn -> d)``, LayerNorm.
``trunk="residual"`` uses the G1 ablation's ``ResidualMLP`` with the transformer trunk's parameter
count (``../pool_ablation/matched.py``), as the G1, SO101, Go2 and matched Pool ablations.
"""

from __future__ import annotations

import math
from typing import Any

import sys
from pathlib import Path

from torch import Tensor, nn
import torch.nn.functional as F

from nrdlab.models.bundle import _read
from nrdlab.models.contact import ContactNRDModel, TokenMLP, TokenNet
from nrdlab.spec import SystemSpec


class MLPEncoder(nn.Module):
    """[M, T, d] tokens + [M, T] mask -> [M, 1, d] (stands in for the query token's output)."""

    def __init__(self, tokens: int, d: int, ffn: int, layers: int) -> None:
        super().__init__()
        self.inp = nn.Linear(tokens * d, d)
        self.blocks = nn.ModuleList(
            nn.ModuleDict(dict(ln=nn.LayerNorm(d), fc1=nn.Linear(d, ffn), fc2=nn.Linear(ffn, d)))
            for _ in range(layers)
        )
        self.ln = nn.LayerNorm(d)
        nn.init.normal_(self.inp.weight, std=0.02)
        nn.init.zeros_(self.inp.bias)
        for blk in self.blocks:
            nn.init.normal_(blk["fc1"].weight, std=0.02)  # type: ignore[index]
            nn.init.normal_(blk["fc2"].weight, std=0.02 / math.sqrt(2 * layers))  # type: ignore[index]
            nn.init.zeros_(blk["fc1"].bias)  # type: ignore[index]
            nn.init.zeros_(blk["fc2"].bias)  # type: ignore[index]

    def forward(self, x: Tensor, ok: Tensor) -> Tensor:
        x = self.inp((x * ok[..., None].to(x.dtype)).flatten(1))
        for blk in self.blocks:
            x = x + blk["fc2"](F.gelu(blk["fc1"](blk["ln"](x))))  # type: ignore[index]
        return self.ln(x)[:, None]


TRUNKS = ("encoder", "tokenmlp", "residual")


def mlp_trunk(net: TokenNet, trunk: str = "encoder") -> nn.Module:
    """An MLP trunk with ``net``'s transformer's width, FFN and depth: :class:`MLPEncoder`, or the
    core model's ``TokenMLP`` (``trunk="tokenmlp"``)."""
    old = net.trunk
    d = old.ln.normalized_shape[0]
    ffn = old.blocks[0]["fc1"].out_features
    layers = len(old.blocks)
    history = net.e_lag.num_embeddings
    tokens = 2 + (history + 1) * net.P  # query, fixed, K lags x P bodies, P actions
    ref = old.ln.weight
    if trunk not in TRUNKS:
        raise ValueError(f"trunk must be one of {TRUNKS}, not {trunk!r}")
    if trunk == "encoder":
        module = MLPEncoder(tokens, d, ffn, layers)
    elif trunk == "tokenmlp":
        module = TokenMLP(d, ffn, layers, tokens)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pool_ablation"))
        from matched import matched_trunk

        module = matched_trunk(d, ffn, layers, tokens)
    return module.to(device=ref.device, dtype=ref.dtype)


def mlpify(
    three: nn.Module,
    which: tuple[str, ...] = ("core", "collision", "contact"),
    trunk: str = "encoder",
) -> None:
    """Replace the transformer trunks of the named TokenNets of a ContactNRD network, in place."""
    for name in which:
        net = getattr(three, name)
        net.trunk = mlp_trunk(net, trunk)


def load_mlp_bundle(
    path: str, which: tuple[str, ...], device: Any = "cpu", trunk: str | None = None
) -> ContactNRDModel:
    """Load a bundle written by train_1m.py / train_3m.py (the trunks are MLPs). ``trunk``
    defaults to the one the bundle's provenance records (``encoder`` for the earlier runs)."""
    bundle = _read(path)
    spec = SystemSpec.from_dict(bundle["spec"])
    model = ContactNRDModel.from_bundle_config(spec, bundle["model"]["config"], None)
    if trunk is None:
        trunk = bundle.get("provenance", {}).get("mlp_trunk", "encoder")
    mlpify(model.net, which, trunk)
    model.load_state_dict(bundle["state_dict"])
    return model.to(device).eval()
