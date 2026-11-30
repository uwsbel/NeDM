#!/usr/bin/env python3
"""Test the released SO101 3T and the finished ablation runs (1T, 1M, 3M) on the SO101 test shots.

Every model goes through the contact NRD study's test (``scoring.test_report``) on the 1 000
released SO101 test shots (dataset ``contact_nrd_test``: ``nrdlab hub pull contact-nrd --part
so101_push_t-test``): free rollouts from each shot's first state with its recorded commands. One
rollout per model gives both scores: the official one, and the motion score (without the
contact-event term). The 1T and 1M predict no contacts, so their events and official score are
not reported.

Usage:
    python reproduce/so101_ablation/test.py <out.json> [--run so101_3m_s61] [--device cuda]
    [--checkpoint best.pt]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import CASE, REFERENCE_3T_PARAMETERS, TASK, VERB  # noqa: E402  (puts src/ on the path)

import nets  # noqa: E402

from nrdlab.models.resolve import load_model  # noqa: E402
from nrdlab.tasks.contact_nrd import scoring  # noqa: E402
from nrdlab.utils.runs import find_runs  # noqa: E402

fair = nets.fair
RELEASED = "so101/rot_sc8_s61"

parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
parser.add_argument("--device", default="cuda")
parser.add_argument("--checkpoint", default="best.pt")
parser.add_argument("--run", default=None,
                    help="only the finished run of this name (e.g. so101_3m_s61); no released 3T")
args = parser.parse_args()
dev = torch.device(args.device)


RELEASED_MODEL = load_model(RELEASED, system=CASE, device=dev, allow_failed=True)


def holder():
    """A fresh copy of the released 3T (its structure and pose integration; weights replaced)."""
    return copy.deepcopy(RELEASED_MODEL)


def row(model, label, parameters, contacts=True):
    report = scoring.test_report(model, CASE, device=dev)
    out = {
        "model": label,
        "parameters": parameters,
        "motion_score": fair.motion_score(report),
        "official_score": report["selection_score"] if contacts else None,
        "events_ok": report["event_ok_fraction"] if contacts else None,
        "finite": report["finite_fraction"],
        "episodes": report["episodes"],
    }
    for key in ("target_pos_m", "path_rmse_m", "target_angle_rad"):
        out[key] = {q: report[key][q] for q in ("median", "p95")}
    return out


rows = {}
if not args.run:
    rows["released_3t_s61"] = row(RELEASED_MODEL, "3T (released)", REFERENCE_3T_PARAMETERS)

runs = [r for r in find_runs(TASK, VERB) if r.is_done]
if args.run:
    runs = [r for r in runs if r.root.name.endswith("_" + args.run)][-1:]
    if not runs:
        raise SystemExit(f"no finished run named {args.run}")
for run in runs:
    saved = torch.load(run.checkpoints / args.checkpoint, map_location=dev, weights_only=False)
    cfg = saved["config"]
    h = holder()
    one_net = cfg["arch"].startswith("1")
    if one_net:
        one = nets.build_one(cfg["sizes"], cfg["history"], cfg["state_dim"],
                             cfg["action_dim"]).to(dev)
        one.load_state_dict(saved["state_dict"])
        one.eval()
        h.net = fair.OneTransformerNet(one, h.net).to(dev)
    else:
        nets.use_mlp_trunks(h.net, cfg["sizes"]["networks"])
        h.load_state_dict(saved["state_dict"])
        h.eval()
    label = cfg["arch"].upper() + (" unified" if cfg.get("loss") == "unified" else "")
    label += ", linear path" if cfg["sizes"].get("linear") else ""
    label += ", no bias" if cfg["sizes"].get("no_bias") else ""
    label += f", FFN {cfg['sizes']['ffn']}" if cfg["sizes"].get("ffn") else ""
    label += {"shrink": ", shrunk tokens", "encoder": ", MLPEncoder",
              "encoder_matched": ", MLPEncoder (FFN solved)"}.get(
        cfg["sizes"].get("mlp"), "")
    r = rows[run.root.name] = row(h, label, cfg["parameters"], contacts=not one_net)
    print(f"{run.root.name}: motion {r['motion_score']:.4f}", flush=True)

args.out.write_text(json.dumps(rows, indent=1))
print("wrote", args.out)


def mm(x):
    return f"{1000 * x['median']:.2f} / {1000 * x['p95']:.2f}"


def opt(x, fmt):
    return "-" if x is None else format(x, fmt)


print(f"\n{'run':34s} {'model':14s} {'params':>10s} {'pos mm':>14s} {'path mm':>14s} "
      f"{'angle deg':>14s} {'events':>7s} {'motion':>7s} {'official':>8s}")
for name, r in rows.items():
    a = r["target_angle_rad"]
    angle = f"{math.degrees(a['median']):.2f} / {math.degrees(a['p95']):.2f}"
    print(f"{name:34s} {r['model']:14s} {r['parameters']:>10,} {mm(r['target_pos_m']):>14s} "
          f"{mm(r['path_rmse_m']):>14s} {angle:>14s} {opt(r['events_ok'], '.3f'):>7s} "
          f"{r['motion_score']:.4f} {opt(r['official_score'], '.4f'):>8s}")
