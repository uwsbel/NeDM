"""Error against horizon of the G1 1T and the released G1 3Ts (seeds 61 and 62), on the test episodes.

Every model goes through the study's test (``scoring.test_report``), as in ``test.py``, with the
evaluation block's window rollouts asked for at more horizons: 0.02 s (one model step) to 5 s.
The windows start as in the test's ``windows`` mode (from 0.1 s, every 0.5 s). Only the windows
that fit the longest horizon are kept, so every point of a curve is the same set of windows.
The test's ``free``, ``long_windows`` and ``event_windows`` modes are not run.

Writes, for each model and horizon, the median, p95 and mean over those windows of the robot's
position error (m), orientation error (rad) and joint RMS error (rad); a window not finite up to
a horizon counts there as an error of FAIL, as in the test.

Usage: python reproduce/g1_1t_fair/horizon_eval.py <1T run folder> <out.json>
"""
import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import OneTransformer, OneTransformerNet, with_motion_score  # noqa: E402

from nrdlab.data.resolve import open_dataset  # noqa: E402
from nrdlab.models import contact_metrics  # noqa: E402
from nrdlab.models.resolve import load_model  # noqa: E402
from nrdlab.models.transformer import CausalTransformerCfg  # noqa: E402
from nrdlab.tasks.contact_nrd import scoring  # noqa: E402

CASE = "g1_locomotion"
HORIZONS_S = [0.02, 0.04, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0]

parser = argparse.ArgumentParser()
parser.add_argument("one_run", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--device", default="cuda")
parser.add_argument("--checkpoint", default="best.pt")
args = parser.parse_args()
dev = torch.device(args.device)
EVALUATE = scoring.evaluate
WINDOW_RAW = contact_metrics._window_raw

# The test data with the windows mode at the horizons above, and only the score terms it can give.
data_set = open_dataset("contact_nrd_test", CASE)
spec = data_set.provenance["system"]["evaluation"]
dense = copy.deepcopy(spec)
for mode in ("free", "long_windows", "event_windows"):
    dense.pop(mode, None)
dense["windows"] = {**spec["windows"], "horizons_s": HORIZONS_S, "end_window": False}
dense["score"] = [t for t in spec["score"] if t["stat"].startswith("windows/")]
data_set.provenance["system"]["evaluation"] = dense
assert data_set.provenance["system"]["evaluation"] is dense, "provenance is not shared"

captured = []


def capture(*a, **kw):
    raw = WINDOW_RAW(*a, **kw)
    captured.append(raw)
    return raw


def errors_by_horizon(model, net=None):
    """The window errors of one test run, on the windows that fit every horizon."""
    captured.clear()
    contact_metrics._window_raw = capture
    scoring.evaluate = with_motion_score(EVALUATE, net)
    try:
        scoring.test_report(model, CASE, data_set, device=dev)
    finally:
        scoring.evaluate = EVALUATE
        contact_metrics._window_raw = WINDOW_RAW
    (raw,) = captured
    keys = [str(float(h)) for h in HORIZONS_S]
    keep = raw["fit"] >= max(raw["hsteps"].values())
    out = {"windows": int(keep.sum()), "episodes": int(len(np.unique(raw["row"][keep])))}
    for h in keys:
        good = raw["finite_at"][h]
        for metric, v in raw["err"][h][0].items():  # body 0: the robot
            e = contact_metrics._capped(v, good)[keep]
            row = out.setdefault(metric, {"median": [], "p95": [], "mean": []})
            row["median"].append(float(np.median(e)))
            row["p95"].append(float(np.quantile(e, 0.95)))
            row["mean"].append(float(e.mean()))
    return out


out = {"horizons_s": HORIZONS_S, "models": {}}
for s in (61, 62):
    out["models"][f"3t_seed{s}"] = errors_by_horizon(f"contact_nrd/{CASE}/seed{s}")
    print(f"3t_seed{s}: done", flush=True)

# The 1T inside the released seed-61 3T's model object, as in test.py.
saved = torch.load(args.one_run / "checkpoints" / args.checkpoint, map_location=dev,
                   weights_only=False)
cfg = saved["config"]
one = OneTransformer(CausalTransformerCfg(**cfg["architecture"]), cfg["state_dim"],
                     cfg["action_dim"]).to(dev)
one.load_state_dict(saved["state_dict"])
one.eval()
holder = load_model(f"contact_nrd/{CASE}/seed61", system=CASE, device=dev, allow_failed=True)
net = OneTransformerNet(one, holder.net).to(dev)
holder.net = net
out["models"]["1t_seed61"] = errors_by_horizon(holder, net)
print("1t_seed61: done", flush=True)

args.out.write_text(json.dumps(out, indent=1))
print("wrote", args.out)
for name, row in out["models"].items():
    print(f"{name}: {row['windows']} windows from {row['episodes']} episodes; position median "
          + ", ".join(f"{h:g}s {m:.3f}" for h, m in zip(HORIZONS_S, row["pos_m"]["median"])))
