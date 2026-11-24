#!/usr/bin/env python3
"""Error against horizon of the ball 1T and the released ball 3Ts, on the 1,800 test shots.

The study's ball test (``free_metrics``): each shot is rolled out from its first state, and the
ball's position and orientation errors are taken at the target time, 1.7 s. This script keeps the
errors at every model step up to 1.7 s, so they can be drawn against the horizon
(``plot_horizon.py``). Two 1Ts: the one of 6 layers x 8 heads, width 256 (``train.py``), put inside
:class:`one_t.OneTransformerNet` around the released seed-61 3T network, as ``evaluate.py`` does
(none of that network's weights enter a 1T prediction), and the one of 4 layers x 4 heads, width
128 (``train_core.py``), a 3T bundle stepped by its core network alone (:class:`core_t.CoreOnlyNet`).

Writes, for each model and each step up to the target, the median, p95, mean, min and max over the shots
of the ball's position error (m), and the window of each contact pair's first touch;
the ball has no orientation channel. A rollout that is not finite counts
as an error of FAIL at every step from where it stops being finite.

Also the MLP variants (``mlp.py``): the 3M (three MLP networks) and the 1M (the core MLP alone).

The default 1T (6 layers x 8 heads) and 1M are the runs trained with the unified loss (option C,
``unified.py``: ``train-model-1t-unified``, ``train-model-1m-unified``).

Usage: python reproduce/ball_1t_fair/horizon_eval.py <out.json> [--one-t ...] [--core-t ...] [--m1 ...] [--m3 ...] [--only KEY ...]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core_t import CoreOnlyNet  # noqa: E402
from mlp import load_mlp_bundle  # noqa: E402
from one_t import OneTransformerNet  # noqa: E402

import nrdlab.tasks.contact_nrd  # noqa: E402,F401  (registers contact_nrd/<case>/seed<s>)
from nrdlab.data.resolve import open_dataset  # noqa: E402
from nrdlab.models.contact_metrics import FAIL, channel_index  # noqa: E402
from nrdlab.models.contact_train import contact_data  # noqa: E402
from nrdlab.models.resolve import load_model  # noqa: E402

CASE = "bouncing_ball"
RUNS = Path(os.environ["NRDLAB_DATA"]) / "runs" / "ContactNRD-Ball"
ONE_T = RUNS / "train-model-1t-unified" / "2026-11-17_22-34-26_ball_1t_unified_s61" / "checkpoints" / "best.pt"
M1 = RUNS / "train-model-1m-unified" / "2026-11-17_22-31-35_ball_1m_unified_s61" / "checkpoints" / "best.pt"
M3 = RUNS / "train-model-3m" / "2026-11-10_23-31-22_ball_3m_s61" / "checkpoints" / "best.pt"
CORE_T = RUNS / "train-model-1t-core" / "2026-11-09_22-24-33_ball_1t_core_s61" / "checkpoints" / "best.pt"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--one-t", type=Path, default=ONE_T,
                   help="the 1T of 6 layers x 8 heads, width 256 (train.py --loss unified's best.pt)")
    p.add_argument("--core-t", type=Path, default=CORE_T,
                   help="the 1T of 4 layers x 4 heads, width 128 (train_core.py's best.pt)")
    p.add_argument("--m1", type=Path, default=M1, help="the 1M (train_1m.py --loss unified's best.pt)")
    p.add_argument("--m3", type=Path, default=M3, help="the 3M (train_3m.py's best.pt)")
    p.add_argument("--only", nargs="*", default=None,
                   help="evaluate only these model keys and merge them into an existing <out.json>")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=256)
    args = p.parse_args()
    dev = torch.device(args.device)

    host = load_model(f"contact_nrd/{CASE}/seed61", system=CASE, device=dev, allow_failed=True)
    nets = {
        f"3t_seed{s}": load_model(f"contact_nrd/{CASE}/seed{s}", system=CASE, device=dev,
                                  allow_failed=True).net.eval()
        for s in (61, 62)
    }
    surrogate = load_model(args.one_t, system=CASE, device=dev, allow_failed=True)
    nets["1t_6L8H256_seed61"] = OneTransformerNet(surrogate, host.net).to(dev).eval()
    core = load_model(args.core_t, system=CASE, device=dev, allow_failed=True)
    nets["1t_4L4H128_seed61"] = CoreOnlyNet(core.net).to(dev).eval()
    nets["3m_seed61"] = load_mlp_bundle(str(args.m3), ("core", "collision", "contact"), dev).net.eval()
    nets["1m_seed61"] = CoreOnlyNet(load_mlp_bundle(str(args.m1), ("core",), dev).net).to(dev).eval()
    if args.only is not None:
        nets = {k: v for k, v in nets.items() if k in args.only}

    data_set = open_dataset("contact_nrd_test", CASE)
    data = contact_data(
        data_set,
        data_set.provenance["system"],
        model_step_s=host.net.dt,
        device=dev,
        padded_rows=(data_set.provenance.get("read_in_place") or {}).get("padded_rows"),
    )
    system = data["system"]
    stride, target, dt = data["stride"], data["target_step"], data["dt"]
    tb = system["target_body"]
    tname = system["bodies"][tb]["name"]
    pos_c = channel_index(system, tname, "position")
    ids = torch.arange(len(data["splits"]), device=dev)
    # The first recorded contact of each shot (any pair), in model steps.
    touched = data["contacts"].reshape(*data["contacts"].shape[:2], -1).any(-1)
    first = touched.float().argmax(1).cpu().numpy() / stride
    # The first recorded contact of each pair (ball-floor, then ball-wall), in seconds.
    rows_s = dt / stride
    pair_first = data["contacts"].reshape(*data["contacts"].shape[:2], -1).float().argmax(1).cpu().numpy()
    pair_names = [f"{system['bodies'][a]['name']}_{system['bodies'][b]['name']}" for a, b in system["pairs"]]

    out: dict = {
        "dt": dt,
        "target_step": target,
        "shots": int(len(ids)),
        "first_contact_s": {"min": float(first.min() * dt), "median": float(np.median(first) * dt),
                            "max": float(first.max() * dt)},
        "contacts_s": {
            n: {"min": float(pair_first[:, j].min() * rows_s), "median": float(np.median(pair_first[:, j]) * rows_s),
                "max": float(pair_first[:, j].max() * rows_s)}
            for j, n in enumerate(pair_names)
        },
        "models": json.loads(args.out.read_text())["models"] if args.only is not None else {},
    }
    for name, net in nets.items():
        tslot = net.moving.index(tb)
        perr = []
        with torch.no_grad():
            for b0 in range(0, len(ids), args.batch):
                chosen = ids[b0 : b0 + args.batch]
                truth = data["states"][chosen][:, ::stride][:, : target + 1]
                acts = data["actions"][chosen][:, ::stride][:, :target]
                pred = net.rollout(truth[:, 0], acts)
                good = (~torch.isfinite(pred).all(-1).all(-1)).cumsum(1) == 0  # [B, T+1]
                pe = (pred[:, :, tslot, pos_c] - truth[:, :, tslot, pos_c]).norm(dim=-1)
                fail = torch.full_like(pe, FAIL)
                perr.append(torch.where(good & torch.isfinite(pe), pe.clamp(max=FAIL), fail).cpu())
        pe = torch.cat(perr).numpy()  # [shots, T+1]
        row = {
            "pos_m": {
                "median": np.median(pe, 0)[1:].tolist(),
                "p95": np.quantile(pe, 0.95, 0)[1:].tolist(),
                "mean": pe.mean(0)[1:].tolist(),
                "min": pe.min(0)[1:].tolist(),
                "max": pe.max(0)[1:].tolist(),
            }
        }
        out["models"][name] = row
        print(
            f"{name}: position at 1.7 s median {1000 * row['pos_m']['median'][-1]:.2f} mm, "
            f"p95 {1000 * row['pos_m']['p95'][-1]:.2f} mm",
            flush=True,
        )
    args.out.write_text(json.dumps(out, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
