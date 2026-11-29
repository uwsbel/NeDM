"""Networks of the G1 ablation: one network or three (1 vs 3) x transformer or MLP (T vs M).

Only the trunk (the part that mixes the tokens) changes between T and M. Everything around it,
the token embeddings, the heads, the normalisation, the contact gates and ``assemble``, is the
T model's own:

* **1T**: the study's Go2 1T network (``StudyBackbone``: ``inp`` projection, position embedding,
  causal pre-LN blocks with ``MultiheadAttention``, ``ln_f``; no linear bias; normal(0.02) init),
  with the Go2 1T head. The default width gives the 3T's parameter count.
* **1M**: the 1T with its attention blocks replaced by a residual MLP over the flattened tokens.
  The same ``inp`` projection and position embedding, then
  ``Linear(K*d -> w)``, L x ``[x + Linear(GELU(Linear(LN(x))))]``, ``Linear(w -> d)``, ``LN``;
  the 1T's conventions (no bias, normal(0.02)).
* **1M, no bias** (``no_bias``): the 1M without what is left of a constant term in its MLP: no
  position embedding (after flattening it is a constant added to the input layer) and no bias in
  the LayerNorms (their gains stay). The Linears have none already. Sizes are the 1M's.
* **3T**: the study's contact NRD, unchanged (three ``TokenNet``s, ``TokenEncoder`` trunks).
* **3M**: each ``TokenNet``'s ``TokenEncoder`` replaced by the same residual MLP over its
  flattened tokens (padded tokens zeroed); the ``TokenEncoder``'s conventions (bias, normal(0.02),
  output layers of a block scaled by 1/sqrt(2L)). Each MLP's hidden width is solved so that it has
  as many parameters as the trunk it replaces.
* **3M, shrunk tokens** (``three_mlp_config(net, shrink=True)``): the 3M with one shared
  ``Linear(d -> r)`` applied to every token before flattening, so the input layer is
  ``Linear(K*r -> w)`` and no longer takes most of the budget (83% on Go2, 50% on G1). ``r`` is
  the largest that keeps the two input layers within ``INPUT_SHARE`` of the trunk; the hidden
  width is solved as before, so the parameter count is unchanged and the blocks get the rest.
* **3M, MLPEncoder** (``three_mlp_config(net, mlp="encoder")``): each trunk is the ball 3M's
  ``MLPEncoder`` (``../ball_mlp/mlp.py``): ``Linear(K*d -> d)``, then the transformer's own
  number of blocks at its own FFN width, ``LayerNorm``. Nothing is solved, so the parameter count
  is **not** the transformer's (it follows the number of tokens).
* **3M, MLPEncoder, matched** (``mlp="encoder_matched"``): the same ``MLPEncoder`` (input layer,
  width and number of blocks unchanged) with each trunk's FFN width solved for the parameters of
  the ``TokenEncoder`` it replaces.
* **1T, FFN solved** (``one_config(..., solve_ffn=True)``): the 1T at its width (the closest
  multiple of 8) with the blocks' FFN width, 4 x width otherwise, solved for the target. For the
  cases where a step of 8 in the width leaves the count more than 3 % off.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nrdlab.models.transformer import CausalTransformerCfg  # noqa: E402
from nrdlab.tasks.go2.model import StudyBackbone  # noqa: E402

def _load_fair() -> object:
    """reproduce/g1_1t_fair/train.py, under its own module name (this folder has a train.py)."""
    import importlib.util

    name = "g1_1t_fair_train"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "reproduce/g1_1t_fair/train.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fair = _load_fair()
OneTransformer = fair.OneTransformer

REFERENCE_3T_PARAMETERS = 2530941
"""The G1 3T's parameters (core, collision, contact): the budget of every model."""

MLP_BLOCKS = 2
ONE_MLP_WIDTH = 512
THREE_MLP_WIDTH = 256
INPUT_SHARE = 0.27
"""Shrunk tokens: the most of a trunk's parameters its input layers may take (the ball 3M's)."""


MLPS = ("flat", "shrink", "encoder", "encoder_matched")
"""The 3M's trunks: the residual MLP over flat or shrunk tokens, or the ball's MLPEncoder (as it
is, or with its FFN width solved for the TokenEncoder's parameters)."""


def _ball() -> object:
    """reproduce/ball_mlp/mlp.py (the ball's MLPEncoder), under its own module name."""
    import importlib.util

    name = "ball_mlp_mlp"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "reproduce/ball_mlp/mlp.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


# ---- the residual MLP ----------------------------------------------------------------------------
class ResidualMLP(nn.Module):
    """Flattened tokens [N, T, d] -> features [N, 1, d].

    ``Linear(T*d -> w)``, ``blocks`` x ``x + Linear(h -> w)(GELU(Linear(w -> h)(LN(x))))``,
    ``Linear(w -> d)``, ``LayerNorm(d)``. Tokens marked invalid are zeroed before flattening.

    ``shrink=r`` (> 0) first maps every token through one shared ``Linear(d -> r)``, so the
    input layer is ``Linear(T*r -> w)``: a factored input layer, with nothing between the two.

    ``norm_bias=False``: the LayerNorms have a gain only.
    """

    def __init__(
        self, tokens: int, d: int, width: int, hidden: int, blocks: int, bias: bool,
        scaled_init: bool, shrink: int = 0, norm_bias: bool = True,
    ) -> None:
        super().__init__()
        self.tokens, self.d = tokens, d
        self.tok = nn.Linear(d, shrink, bias=bias) if shrink else None
        self.inp = nn.Linear(tokens * (shrink or d), width, bias=bias)
        self.blocks = nn.ModuleList(
            nn.ModuleDict(
                dict(
                    ln=nn.LayerNorm(width, bias=norm_bias),
                    fc1=nn.Linear(width, hidden, bias=bias),
                    fc2=nn.Linear(hidden, width, bias=bias),
                )
            )
            for _ in range(blocks)
        )
        self.out = nn.Linear(width, d, bias=bias)
        self.ln = nn.LayerNorm(d, bias=norm_bias)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                std = 0.02
                if scaled_init and name.endswith("fc2"):
                    std /= math.sqrt(2 * blocks)
                if name == "tok":  # keeps a token's scale, so ``inp`` sees what it saw before
                    std = 1.0 / math.sqrt(d)
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: Tensor, ok: Tensor | None = None) -> Tensor:
        if ok is not None:
            x = x * ok[..., None].to(x.dtype)
        if self.tok is not None:
            x = self.tok(x)
            if ok is not None and self.tok.bias is not None:  # invalid tokens stay zero
                x = x * ok[..., None].to(x.dtype)
        x = self.inp(x.flatten(1))
        for blk in self.blocks:
            x = x + blk["fc2"](nn.functional.gelu(blk["fc1"](blk["ln"](x))))
        return self.ln(self.out(x))[:, None]


def solve_hidden(target: int, tokens: int, d: int, width: int, blocks: int, bias: bool,
                 shrink: int = 0) -> int:
    """The hidden width giving a ResidualMLP closest to ``target`` parameters."""

    def size(h: int) -> int:
        return count(ResidualMLP(tokens, d, width, h, blocks, bias, False, shrink))

    base = size(1)
    per = size(2) - base
    return max(1, round((target - base) / per) + 1)


# ---- one network -------------------------------------------------------------------------------
def transformer_cfg(history: int, width: int) -> CausalTransformerCfg:
    """The Go2 1T's network (6 layers, 8 heads) at the G1 history and the given width."""
    return CausalTransformerCfg(context=history, n_layer=6, n_head=8, n_embd=width, bias=False)


def _study_init(module: nn.Module) -> None:
    """The study's ``_init``: normal(0, 0.02) for every Linear and Embedding."""
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if getattr(module, "bias", None) is not None:
            nn.init.zeros_(module.bias)


class MLPBackbone(nn.Module):
    """The 1T's token projection and position embedding, then a residual MLP in place of the
    attention blocks. Same call as ``StudyBackbone``; returns [N, 1, d] (the newest step's).

    ``no_bias``: no position embedding and no LayerNorm bias, so nothing in it is a constant
    term (``inp`` and the MLP's Linears have no bias already)."""

    def __init__(self, input_dim: int, cfg: CausalTransformerCfg, width: int, hidden: int,
                 blocks: int, no_bias: bool = False) -> None:
        super().__init__()
        d = cfg.n_embd
        self.block_size = cfg.context
        self.inp = nn.Linear(input_dim, d, bias=False)
        self.pos = None if no_bias else nn.Embedding(cfg.context, d)
        self.mlp = ResidualMLP(cfg.context, d, width, hidden, blocks, bias=False,
                               scaled_init=False, norm_bias=not no_bias)
        self.apply(_study_init)

    def forward(self, tokens: Tensor, valid: Tensor | None = None) -> Tensor:
        length = tokens.shape[1]
        if length != self.block_size:
            raise ValueError(f"the MLP reads exactly {self.block_size} steps, got {length}")
        if self.pos is None:
            return self.mlp(self.inp(tokens), valid)
        if valid is None:
            positions = torch.arange(length, device=tokens.device)[None]
        else:  # as StudyBackbone: positions count from each row's first valid step
            positions = (torch.cumsum(valid.long(), dim=1) - 1).clamp_(min=0)
        return self.mlp(self.inp(tokens) + self.pos(positions), valid)


class OneNet(OneTransformer):
    """The G1 1T of ``reproduce/g1_1t_fair`` (same head, statistics, ``features``,
    ``change``) with the study's backbone (``trunk="transformer"``) or the residual MLP
    (``trunk="mlp"``). ``linear``: with the 3T's ridge-fitted linear path (``OneTransformer``).
    ``no_bias`` (MLP only): ``MLPBackbone`` without its position embedding and LayerNorm biases.
    ``ffn`` (transformer only): the blocks' FFN width in place of the study's 4 x width."""

    def __init__(self, trunk: str, cfg: CausalTransformerCfg, state_dim: int, action_dim: int,
                 mlp_hidden: int | None = None, linear: bool = False,
                 no_bias: bool = False, ffn: int | None = None) -> None:
        super().__init__(cfg, state_dim, action_dim, linear)
        self.trunk = trunk
        if trunk == "transformer":
            self.backbone = StudyBackbone(state_dim + action_dim, cfg)
            if ffn is not None:  # the block's Linear(d, 4d), GELU, Linear(4d, d), Dropout
                d = cfg.n_embd
                for block in self.backbone.blocks:
                    block.mlp[0] = nn.Linear(d, ffn, bias=False)
                    block.mlp[2] = nn.Linear(ffn, d, bias=False)
            self.backbone.apply(_study_init)
        elif trunk == "mlp":
            assert mlp_hidden is not None
            self.backbone = MLPBackbone(state_dim + action_dim, cfg, ONE_MLP_WIDTH, mlp_hidden,
                                        MLP_BLOCKS, no_bias)
        else:
            raise ValueError(trunk)


def one_config(trunk: str, history: int, state_dim: int, action_dim: int,
               target: int = REFERENCE_3T_PARAMETERS, width: int | None = None,
               solve_ffn: bool = False) -> dict:
    """Sizes of a 1T / 1M with about ``target`` parameters.

    1T: the width (a multiple of 8 heads x 8) closest to the target, or ``width`` if given.
    ``solve_ffn``: then the blocks' FFN width (4 x width otherwise) closest to the target, as
    ``ffn``.
    1M: the 1T's token embedding (the 1T's width at the same target, or ``width``) and the
    residual MLP's hidden width solved for the rest.
    """
    if trunk == "transformer":
        if width is None:
            width = min(range(64, 513, 8),
                        key=lambda w: abs(count(OneNet("transformer", transformer_cfg(history, w),
                                                       state_dim, action_dim)) - target))
        out = {"trunk": trunk, "width": width, "mlp_hidden": None}
        if solve_ffn:
            cfg = transformer_cfg(history, width)
            base = count(OneNet("transformer", cfg, state_dim, action_dim))  # FFN 4 x width
            per = 2 * width * cfg.n_layer  # parameters per unit of FFN width (no bias)
            out["ffn"] = max(1, 4 * width + round((target - base) / per))
        return out
    width = width or one_config("transformer", history, state_dim, action_dim, target)["width"]
    cfg = transformer_cfg(history, width)
    fixed = count(OneNet("mlp", cfg, state_dim, action_dim, mlp_hidden=1)) - count(
        ResidualMLP(history, width, ONE_MLP_WIDTH, 1, MLP_BLOCKS, False, False))
    hidden = solve_hidden(target - fixed, history, width, ONE_MLP_WIDTH, MLP_BLOCKS, False)
    return {"trunk": trunk, "width": width, "mlp_hidden": hidden}


def build_one(config: dict, history: int, state_dim: int, action_dim: int) -> OneNet:
    return OneNet(config["trunk"], transformer_cfg(history, config["width"]), state_dim,
                  action_dim, config["mlp_hidden"], config.get("linear", False),
                  config.get("no_bias", False), config.get("ffn"))


# ---- three networks ------------------------------------------------------------------------------
NETWORKS = ("core", "collision", "contact")


def shrunk_token(target: int, tokens: int, d: int, width: int) -> int:
    """The widest shrunk token (below ``d``) whose two input layers, ``Linear(d -> r)`` and
    ``Linear(tokens*r -> width)``, stay within ``INPUT_SHARE`` of ``target`` parameters."""
    per = d + 1 + tokens * width  # parameters per unit of r (with biases; ``width`` is constant)
    return max(1, min(d - 1, int((INPUT_SHARE * target - width) // per)))


def three_mlp_config(net: nn.Module, mlp: str = "flat") -> dict:
    """The hidden width of each network's MLP, matched to its TokenEncoder's parameters.

    ``mlp="shrink"``: with the tokens shrunk before flattening (``shrunk_token``); each entry
    then holds its ``shrink`` and the share of the MLP its input layers take.
    ``mlp="encoder"``: the ball's ``MLPEncoder`` with the TokenEncoder's FFN width and depth;
    each entry holds those (``ffn``, ``layers``) and its parameters, which are not matched.
    ``mlp="encoder_matched"``: that ``MLPEncoder`` with its FFN width solved for the
    TokenEncoder's parameters."""
    if mlp not in MLPS:
        raise ValueError(f"mlp must be one of {MLPS}, not {mlp!r}")
    shrink = mlp == "shrink"
    out = {}
    for name in NETWORKS:
        tn = getattr(net, name)
        d = tn.e_action.numel()
        tokens = 2 + net.k * tn.P + tn.P  # query, fixed, K x P state tokens, P action tokens
        target = count(tn.trunk)
        if mlp in ("encoder", "encoder_matched"):
            ffn, layers = tn.trunk.blocks[0]["fc1"].out_features, len(tn.trunk.blocks)
            encoder = _ball().MLPEncoder(tokens, d, ffn, layers)
            if mlp == "encoder_matched":
                per = layers * (2 * d + 1)  # parameters per unit of FFN width
                ffn = max(1, ffn + round((target - count(encoder)) / per))
                encoder = _ball().MLPEncoder(tokens, d, ffn, layers)
            out[name] = {"tokens": tokens, "d": d, "ffn": ffn, "layers": layers,
                         "replaces": target, "parameters": count(encoder),
                         "input_share": count(encoder.inp) / count(encoder)}
            continue
        r = shrunk_token(target, tokens, d, THREE_MLP_WIDTH) if shrink else 0
        hidden = solve_hidden(target, tokens, d, THREE_MLP_WIDTH, MLP_BLOCKS, True, r)
        out[name] = {"tokens": tokens, "d": d, "hidden": hidden, "replaces": target}
        if shrink:
            mlp = ResidualMLP(tokens, d, THREE_MLP_WIDTH, hidden, MLP_BLOCKS, True, False, r)
            out[name] |= {"shrink": r, "parameters": count(mlp),
                          "input_share": (count(mlp.tok) + count(mlp.inp)) / count(mlp)}
    return out


def use_mlp_trunks(net: nn.Module, config: dict) -> None:
    """Replace the three TokenEncoders of a ContactNRD by the MLPs of ``three_mlp_config``
    (in place)."""
    device = next(net.parameters()).device
    for name in NETWORKS:
        c = config[name]
        if "ffn" in c:  # the ball's MLPEncoder
            getattr(net, name).trunk = _ball().MLPEncoder(
                c["tokens"], c["d"], c["ffn"], c["layers"]).to(device)
            continue
        getattr(net, name).trunk = ResidualMLP(
            c["tokens"], c["d"], THREE_MLP_WIDTH, c["hidden"], MLP_BLOCKS, bias=True,
            scaled_init=True, shrink=c.get("shrink", 0),
        ).to(device)
