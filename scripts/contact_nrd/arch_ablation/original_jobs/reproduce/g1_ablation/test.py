#!/usr/bin/env python3
"""Test every finished G1 ablation run, and the released G1 3Ts, on the G1 test episodes.

Each model goes through the study's test (``nrdlab.tasks.contact_nrd.scoring.test_report``) with
the **motion score** (the evaluation score without its two contact-event terms); the 3T / 3M runs
and the released 3Ts also get the official score. Results per run and the mean / standard
deviation over seeds per model go to the output JSON and are printed.

Usage:
    python reproduce/g1_ablation/test.py <out.json> [--run g1_3m_s61] [--device cuda]
    [--checkpoint best.pt]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nets  # noqa: E402
from train import TASK, VERB  # noqa: E402

from nrdlab.models.resolve import load_model  # noqa: E402
from nrdlab.tasks.contact_nrd import scoring  # noqa: E402
from nrdlab.utils.runs import find_runs  # noqa: E402

fair = nets.fair
CASE = "g1_locomotion"
RELEASED = f"contact_nrd/{CASE}/seed61"

parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
parser.add_argument("--device", default="cuda")
parser.add_argument("--checkpoint", default="best.pt")
parser.add_argument("--run", default=None,
                    help="only the finished run of this name (e.g. g1_3m_s61); no released 3Ts")
args = parser.parse_args()
dev = torch.device(args.device)
EVALUATE = scoring.evaluate


def test(model, net=None, motion=True):
    scoring.evaluate = fair.with_motion_score(EVALUATE, net) if motion else EVALUATE
    try:
        return scoring.test_report(model, CASE, device=dev)
    finally:
        scoring.evaluate = EVALUATE


def terms(report):
    return {t["stat"]: t["term"] for t in report.get("score_terms", [])}


def holder():
    """A fresh released G1 3T model object (its structure; weights replaced as needed)."""
    return load_model(RELEASED, system=CASE, device=dev, allow_failed=True)


def three_scores(model):
    official, motion = test(model, motion=False), test(model)
    return {"motion_score": motion["selection_score"],
            "official_score": official["selection_score"],
            "motion_terms": terms(motion), "official_terms": terms(official)}


rows = {}
for seed in (() if args.run else (61, 62)):
    rows[f"released_3t_s{seed}"] = {"model": "released 3T", "seed": seed,
                                    **three_scores(f"contact_nrd/{CASE}/seed{seed}")}
    print(f"released_3t_s{seed}: motion {rows[f'released_3t_s{seed}']['motion_score']:.4f}",
          flush=True)

runs = [r for r in find_runs(TASK, VERB) if r.is_done]
if args.run:
    runs = [r for r in runs if r.root.name.endswith("_" + args.run)][-1:]
    if not runs:
        raise SystemExit(f"no finished run named {args.run}")
for run in runs:
    saved = torch.load(run.checkpoints / args.checkpoint, map_location=dev, weights_only=False)
    cfg = saved["config"]
    label = cfg["arch"].upper() + (" (original size)" if cfg["budget"] == "original" else "")
    label += ", unified loss" if cfg.get("loss") == "unified" else ""
    label += ", linear path" if cfg["sizes"].get("linear") else ""
    label += ", no bias" if cfg["sizes"].get("no_bias") else ""
    label += f", FFN {cfg['sizes']['ffn']}" if cfg["sizes"].get("ffn") else ""
    label += {"shrink": ", shrunk tokens", "encoder": ", MLPEncoder",
              "encoder_matched": ", MLPEncoder (FFN solved)"}.get(
        cfg["sizes"].get("mlp"), "")
    h = holder()
    if cfg["arch"].startswith("1"):
        one = nets.build_one(cfg["sizes"], cfg["history"], cfg["state_dim"],
                             cfg["action_dim"]).to(dev)
        one.load_state_dict(saved["state_dict"])
        one.eval()
        net = fair.OneTransformerNet(one, h.net).to(dev)
        h.net = net
        motion = test(h, net)
        row = {"motion_score": motion["selection_score"], "official_score": None,
               "motion_terms": terms(motion)}
    else:
        if cfg["arch"] == "3m":
            nets.use_mlp_trunks(h.net, cfg["sizes"]["networks"])
        h.load_state_dict(saved["state_dict"])
        h.eval()
        row = three_scores(h)
    rows[run.root.name] = {"model": label, "seed": cfg["seed"],
                           "parameters": cfg["parameters"], **row}
    print(f"{run.root.name}: motion {row['motion_score']:.4f}", flush=True)

summary = defaultdict(list)
for row in rows.values():
    summary[row["model"]].append(row)
table = {}
for model, group in summary.items():
    motion = [r["motion_score"] for r in group]
    official = [r["official_score"] for r in group if r["official_score"] is not None]
    table[model] = {
        "seeds": sorted(r["seed"] for r in group),
        "parameters": group[0].get("parameters"),
        "motion_mean": statistics.mean(motion),
        "motion_std": statistics.stdev(motion) if len(motion) > 1 else 0.0,
        "official_mean": statistics.mean(official) if official else None,
        "terms_mean": {k: statistics.mean(r["motion_terms"][k] for r in group)
                       for k in group[0]["motion_terms"]
                       if all(r["motion_terms"].get(k) is not None for r in group)},
    }

args.out.write_text(json.dumps({"summary": table, "runs": rows}, indent=1, default=str))
print("wrote", args.out)
print(f"\n{'model':24s} {'seeds':>12s} {'params':>10s} {'motion':>16s} {'official':>9s}")
for model, t in table.items():
    off = "-" if t["official_mean"] is None else f"{t['official_mean']:.4f}"
    params = "-" if t["parameters"] is None else f"{t['parameters']:,}"
    print(f"{model:24s} {str(t['seeds']):>12s} {params:>10s} "
          f"{t['motion_mean']:.4f} ± {t['motion_std']:.4f} {off:>9s}")
for model, t in table.items():
    print(f"\n{model}: " + ", ".join(f"{k.split('/', 1)[-1]} {v:.3f}"
                                    for k, v in t["terms_mean"].items()))
