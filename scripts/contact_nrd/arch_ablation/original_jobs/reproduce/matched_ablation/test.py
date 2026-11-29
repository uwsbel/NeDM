#!/usr/bin/env python3
"""Test the released 3T and the finished size-matched runs (3M, 1T, 1M) of the ball or the pool.

Every model goes through the contact NRD study's test (``scoring.test_report``) on the case's
released test shots (dataset ``contact_nrd_test``, parts ``<case>-test`` and ``<case>-models`` of
the ``contact-nrd`` release, pulled here if absent): free rollouts from each shot's first state.
One rollout per model gives both scores: the official one, and the motion score (without the
contact-event term). The 1T and 1M predict no contacts, so their events and official score are
not reported.

Usage:
    python reproduce/matched_ablation/test.py <out.json> --case pool [--run pool_3m_s61]
    [--device cuda] [--checkpoint best.pt]
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import CASES, VERB  # noqa: E402  (puts src/ on the path)

import nets  # noqa: E402

from nrdlab import hub  # noqa: E402
from nrdlab.models.resolve import load_model  # noqa: E402
from nrdlab.tasks.contact_nrd import scoring  # noqa: E402
from nrdlab.utils.runs import find_runs  # noqa: E402

fair = nets.fair

parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
parser.add_argument("--case", choices=tuple(CASES), required=True)
parser.add_argument("--device", default="cuda")
parser.add_argument("--checkpoint", default="best.pt")
parser.add_argument("--run", default=None,
                    help="only the finished run of this name (e.g. pool_3m_s61); no released 3T")
args = parser.parse_args()
dev = torch.device(args.device)
CASE = args.case
TASK = CASES[CASE]["task"]

hub.pull(hub.find_release("contact-nrd"), parts=[f"{CASE}-test", f"{CASE}-models"])
RELEASED = {seed: load_model(f"contact_nrd/{CASE}/seed{seed}", system=CASE, device=dev,
                             allow_failed=True) for seed in ((61,) if args.run else (61, 62))}


def holder():
    """A fresh copy of the released 3T (its structure and pose integration; weights replaced)."""
    return copy.deepcopy(RELEASED[61])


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
        if key in report:
            out[key] = {q: report[key][q] for q in ("median", "p95")}
    return out


rows = {}
if not args.run:
    for seed, model in RELEASED.items():
        rows[f"released_3t_s{seed}"] = row(model, "3T (released)",
                                           CASES[CASE]["reference_3t_parameters"])

runs = [r for r in find_runs(TASK, VERB) if r.is_done]
if args.run:
    runs = [r for r in runs if r.root.name.endswith("_" + args.run)][-1:]
    if not runs:
        raise SystemExit(f"no finished run named {args.run}")
for run in runs:
    saved = torch.load(run.checkpoints / args.checkpoint, map_location=dev, weights_only=False)
    cfg = saved["config"]
    if cfg["case"] != CASE:
        raise SystemExit(f"{run.root} is a {cfg['case']} run, not {CASE}")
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
    label += f", FFN {cfg['sizes']['ffn']}" if cfg["sizes"].get("ffn") else ""
    r = rows[run.root.name] = row(h, label, cfg["parameters"], contacts=not one_net)
    print(f"{run.root.name}: motion {r['motion_score']:.4f}", flush=True)

args.out.write_text(json.dumps(rows, indent=1))
print("wrote", args.out)


def mm(x):
    return "-" if x is None else f"{1000 * x['median']:.2f} / {1000 * x['p95']:.2f}"


def opt(x, fmt):
    return "-" if x is None else format(x, fmt)


print(f"\n{'run':44s} {'model':24s} {'params':>10s} {'pos mm':>14s} {'path mm':>14s} "
      f"{'events':>7s} {'motion':>7s} {'official':>8s}")
for name, r in rows.items():
    print(f"{name:44s} {r['model']:24s} {r['parameters']:>10,} {mm(r.get('target_pos_m')):>14s} "
          f"{mm(r.get('path_rmse_m')):>14s} {opt(r['events_ok'], '.3f'):>7s} "
          f"{r['motion_score']:.4f} {opt(r['official_score'], '.4f'):>8s}")
