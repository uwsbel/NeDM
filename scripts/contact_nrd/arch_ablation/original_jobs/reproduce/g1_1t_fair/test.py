"""The study's test of the G1 1T and of the G1 3Ts on the test episodes, by test_report.

Every model goes through ``nrdlab.tasks.contact_nrd.scoring.test_report`` (the study's
``test.py``: the evaluation block's statistics, all episodes and by family), scored by the
**motion score**: the evaluation score without its contact-event terms (target position,
orientation and joint error at 1 s, fall disagreement, non-finite fraction). The 1T predicts no
contacts, so it has no official score; the 3Ts also get their official score, contact terms
included, for reference.

The 1T is put inside the released seed-61 3T's model object in place of its network, so it is
rolled out by the same code; its earlier commands are supplied as in training.

Models: the 1T run (``best.pt``), the released 3Ts of seeds 61 and 62 and, optionally, any
``train-model`` 3T run folders given with ``--three``.

Usage:
    python reproduce/g1_1t_fair/test.py <1T run folder> <out.json> [--three <run> ...]
"""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import OneTransformer, OneTransformerNet, is_contact_term, with_motion_score  # noqa: E402

from nrdlab.models.resolve import load_model  # noqa: E402
from nrdlab.models.transformer import CausalTransformerCfg  # noqa: E402
from nrdlab.tasks.contact_nrd import scoring  # noqa: E402

CASE = "g1_locomotion"

parser = argparse.ArgumentParser()
parser.add_argument("one_run", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--three", type=Path, nargs="*", default=[])
parser.add_argument("--device", default="cuda")
parser.add_argument("--checkpoint", default="best.pt")
args = parser.parse_args()
dev = torch.device(args.device)
EVALUATE = scoring.evaluate


def test(model, net=None, motion=True):
    """test_report of a model, with the motion score (or the official one)."""
    scoring.evaluate = with_motion_score(EVALUATE, net) if motion else EVALUATE
    try:
        return scoring.test_report(model, CASE, device=dev)
    finally:
        scoring.evaluate = EVALUATE


def terms(report):
    return {t["stat"]: t["term"] for t in report.get("score_terms", [])}


out = {}
threes = [(f"released_3t_seed{s}", f"contact_nrd/{CASE}/seed{s}") for s in (61, 62)]
threes += [(f"3t_{run.name}", run) for run in args.three]
for name, model in threes:
    official = test(model, motion=False)
    motion = test(model)
    contact = sum(v for k, v in terms(official).items() if is_contact_term({"stat": k}) and v)
    out[name] = {
        "motion_score": motion["selection_score"],
        "official_score": official["selection_score"],
        "official_contact_terms": contact,
        "motion_terms": terms(motion),
        "motion_report": motion,
        "official_report": official,
    }
    print(f"{name}: motion {motion['selection_score']:.4f}  official "
          f"{official['selection_score']:.4f} (contact terms {contact:.4f})", flush=True)

# The 1T inside the released 3T's model object (only its structure is used).
saved = torch.load(args.one_run / "checkpoints" / args.checkpoint, map_location=dev,
                   weights_only=False)
cfg = saved["config"]
one = OneTransformer(CausalTransformerCfg(**cfg["architecture"]), cfg["state_dim"],
                     cfg["action_dim"]).to(dev)
one.load_state_dict(saved["state_dict"])
one.eval()
holder = load_model(f"contact_nrd/{CASE}/seed61", system=CASE, device=dev, allow_failed=True)
three = holder.net
if three.k != one.cfg.context:
    raise SystemExit(f"history differs: 3T {three.k}, 1T {one.cfg.context}")
net = OneTransformerNet(one, three).to(dev)
holder.net = net
motion = test(holder, net)
name = f"1t_{args.one_run.name}"
out[name] = {"motion_score": motion["selection_score"], "official_score": None,
             "motion_terms": terms(motion), "motion_report": motion}
print(f"{name}: motion {motion['selection_score']:.4f}", flush=True)

args.out.write_text(json.dumps(out, indent=1, default=str))
print("wrote", args.out)
print(f"\n{'model':55s} {'motion':>8s} {'official':>9s}")
for name, row in out.items():
    official = row["official_score"]
    shown = "-" if official is None else f"{official:.4f}"
    print(f"{name:55s} {row['motion_score']:8.4f} {shown:>9s}")
for name, row in out.items():
    parts = [f"{k} {v:.3f}" for k, v in row["motion_terms"].items() if v is not None]
    print(f"\n{name}: " + ", ".join(parts))
