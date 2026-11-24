"""The four G1 models side by side (input, tokens, trunk, heads, output, training), README.

A drawn diagram, no data: the facts are those of ``nets.py``, ``src/nrdlab/models/contact.py``
(``TokenNet``), ``reproduce/g1_1t_fair/train.py`` and the runs' ``cfg.yaml`` / ``manifest.json``.
Writes ``models.png``.

Usage: python reproduce/g1_ablation/plot_models.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
BLUE, GREEN, RED, PURPLE = "#1f5fb4", "#12936b", "#d1352b", "#8a3fb0"
INK, MUTED, LINE, PAPER = "#0b0b0b", "#52514e", "#c9c7c1", "#f6f5f2"

COLS = [  # (key, colour, title, subtitle)
    ("3T", BLUE, "3T", "3 networks, transformer"),
    ("3M", RED, "3M", "3 networks, residual MLP"),
    ("1T", GREEN, "1T", "1 network, transformer"),
    ("1M", PURPLE, "1M", "1 network, residual MLP"),
]

THREE_IN = ("robot state, last 4 model steps\n(67 channels: base position, quaternion,\n"
            "joint angles, velocities)\n+ the current command (27)")
ONE_IN = ("robot state, last 4 model steps (67)\n+ the command at each of them (27)\n"
          "(reads all 4 commands)")
THREE_TOK = ("per network, 128 wide:\nquery, fixed body (ground), state now\n+ 3 history differences, "
             "command\n(+ role, lag, kind embeddings)\ncore 7 tokens; collision, contact 12\n"
             "(5 of the 12 padded on G1)")
ONE_TOK = ("4 tokens, one per step:\nLinear([state, command] 94 -> 256)\n+ position embedding")
THREE_HEAD = ("core: change of the state (67)\n+ ridge-fitted linear path\n"
              "collision: 1 logit per foot pair -> gate\ncontact: change for the pair (67)")
ONE_HEAD = "newest token -> Linear, GELU, Linear\n-> change of the state (67)\nno contact gates"
THREE_OUT = "change = core + sum over pairs of gate x contact\n-> assemble: integrate position,\nquaternion, joint angles -> next state"
ONE_OUT = "change -> the same assemble\n-> next state"
THREE_TRAIN = ("core ridge fit -> collision 30 000\n(batch 2048) -> co-training 120 000\n"
               "(core + contact networks)")
ONE_TRAIN = ("co-training 120 000 only\n(the 3T's fits run on an untrained 3T,\nfor the windows "
             "and loss scales)")

TEXT = {
    "3T": {
        "input": THREE_IN, "tokens": THREE_TOK,
        "trunk": ("3 x TokenEncoder: transformer\n4 layers, 4 heads, width 128, FFN 512\n"
                  "(793 k each), attention over\nthe valid tokens; weights shared\nacross tokens"),
        "heads": THREE_HEAD, "output": THREE_OUT,
        "train": THREE_TRAIN + "\nselected on the official score\n(released, seeds 61 / 62)",
        "params": "2.53 M parameters",
    },
    "3M": {
        "input": THREE_IN, "tokens": THREE_TOK,
        "trunk": ("3 x residual MLP over the flattened\ntokens (padded ones zeroed):\n"
                  "Linear(tokens x 128 -> 256),\n2 blocks x + Linear(GELU(Linear(LN x))),\n"
                  "hidden 516 (core) / 356, -> 128"),
        "heads": THREE_HEAD, "output": THREE_OUT,
        "train": THREE_TRAIN + "\nselected on the motion score\n(seed 61)",
        "params": "2.53 M parameters",
    },
    "1T": {
        "input": ONE_IN, "tokens": ONE_TOK,
        "trunk": ("1 causal transformer\n6 layers, 8 heads, width 256,\nno bias"),
        "heads": ONE_HEAD, "output": ONE_OUT,
        "train": ONE_TRAIN + "\ncore term in the 1T's target_std\nselected on the motion score (seed 61)",
        "params": "4.83 M parameters",
    },
    "1M": {
        "input": ONE_IN, "tokens": ONE_TOK,
        "trunk": ("residual MLP over the flattened\n4 x 256 = 1024: Linear(1024 -> 512),\n"
                  "2 blocks (hidden 1986),\nLinear(512 -> 256), LayerNorm"),
        "heads": ONE_HEAD, "output": ONE_OUT,
        "train": ONE_TRAIN + "\ncore term in the 1M's target_std\nselected on the motion score (seed 61)",
        "params": "4.83 M parameters",
    },
}
ROWS = [  # (key, row label, height)
    ("input", "input", 1.25),
    ("tokens", "tokens", 1.55),
    ("trunk", "trunk\n(the only part\nT vs M changes)", 1.55),
    ("heads", "heads", 1.25),
    ("output", "output", 1.05),
    ("train", "training\nstages", 1.55),
]
SHARED = ("Shared by all four: the G1 contact_nrd training data; model step 0.02 s; history 4; "
          "the 3T's co-training objective code and settings: losses core (weight 1, batch 4096), "
          "contact (1, 4096) and rollout (8, batch 128, every 8 updates,\nramped in over the first "
          "25 %, horizon 0.1 -> 1 s); running-mean loss balance; lr 1e-3, cosine x warm-up "
          "(2 000), floor 1 %; weight decay 0; gradient clip 1; history noise and dropout; pushes "
          "(p 0.5 after 25 %, up to 3 steps); a check every 10 000 updates on 1 500 episodes; "
          "seed 61.")

W, GAP, LEFT, PAD = 4.3, 0.35, 1.9, 0.18
fig_w = LEFT + len(COLS) * (W + GAP) + 0.2
total_h = sum(h for *_, h in ROWS) + PAD * (len(ROWS) - 1)
fig_h = total_h + 3.55
fig = plt.figure(figsize=(fig_w, fig_h), dpi=150)
ax = fig.add_axes((0, 0, 1, 1))
ax.set_xlim(0, fig_w)
ax.set_ylim(0, fig_h)
ax.axis("off")
fig.patch.set_facecolor("white")

top = fig_h - 1.75
ax.text(0.25, fig_h - 0.45, "G1 ablation: the four models", color=INK, fontsize=15,
        fontweight="bold", va="center")
ax.text(0.25, fig_h - 0.82, "Only the trunk changes between T and M; only the number of networks "
        "changes between 3 and 1.", color=MUTED, fontsize=10.5, va="center")


def box(x, y, w, h, text, edge, fill="white", size=8.6, weight="normal", lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=lw, edgecolor=edge, facecolor=fill))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=INK, fontsize=size,
            fontweight=weight, linespacing=1.3)


# Column headers.
for c, (key, colour, title, sub) in enumerate(COLS):
    x = LEFT + c * (W + GAP)
    ax.add_patch(FancyBboxPatch((x, top - 0.02), W, 0.62, boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=0, facecolor=colour))
    ax.text(x + W / 2, top + 0.4, title, ha="center", va="center", color="white", fontsize=13,
            fontweight="bold")
    ax.text(x + W / 2, top + 0.13, f"{sub}  ·  {TEXT[key]['params']}", ha="center",
            va="center", color="white", fontsize=8.8)

# Rows.
y = top - 0.25
for r, (row, label, h) in enumerate(ROWS):
    y -= h
    ax.text(LEFT - 0.15, y + h / 2, label, ha="right", va="center", color=MUTED, fontsize=9.5,
            linespacing=1.25)
    for c, (key, colour, *_) in enumerate(COLS):
        x = LEFT + c * (W + GAP)
        trunk = row == "trunk"
        box(x, y, W, h, TEXT[key][row], colour if trunk else LINE,
            fill=colour + "1f" if trunk else "white", weight="bold" if trunk else "normal",
            lw=2.0 if trunk else 1.0)
        if r:
            ax.add_patch(FancyArrowPatch((x + W / 2, y + h + PAD - 0.01), (x + W / 2, y + h + 0.01),
                                         arrowstyle="-|>", mutation_scale=9, color=MUTED,
                                         linewidth=0.9))
    y -= PAD

box(0.25, 0.2, fig_w - 0.45, 1.05, SHARED, LINE, fill=PAPER, size=8.6)
out = HERE / "models.png"
fig.savefig(out, facecolor="white")
print("wrote", out)
