"""Open-loop error against time of the G1 1T, 1M, 3T and 3M on the test episodes, by family.

Every model goes through the study's test (``scoring.test_report``) with the motion score, as in
``test.py``, and only the evaluation block's ``windows`` mode, changed to one window per episode:
one trace from the episode's first state (0 s; the history before it is padded, as in a free
rollout) open loop to its end, read every model step to 1.5 s and every 0.1 s after, to 10 s.

The four families have different lengths: nominal and difficult 10 s, probe_drop 1.2 s,
probe_landing 1.5 s. Each family is scored on its episodes that reach that design length (the
ones that end early are left out), up to that length, so every point of a family's curve is the
same set of episodes.

Models: the released 3Ts (seeds 61, 62), the 3M (``g1_3m_s61``) and the 3M with shrunk tokens
(``g1_3m_shrink_s61``, key ``3m_shrink_seed61``) and with the ball's MLPEncoder trunks
(``g1_3m_encoder_s61``, key ``3m_encoder_seed61``), the 1T of ``reproduce/g1_1t_fair`` (seed 61) and
the 1T retrained with the unified loss (``g1_1t_unified_s61``, key ``1t_unified_seed61``), the 1M (``g1_1m_orig_s61``) and the 1M retrained with the
unified loss (``g1_1m_orig_unified_s61``, key ``1m_unified_seed61``) and with the unified loss and
the 3T's linear path (``g1_1m_orig_unified_lin_s61``, key ``1m_unified_lin_seed61``), all ``best.pt``.

Writes, for each family, model and horizon, the median, p95 and mean over the episodes of the robot's
position error (m), orientation error (rad), joint RMS error (rad) and velocity error (m/s); a
window not finite up to a horizon counts there as an error of FAIL, as in the test. The .npz next
to the JSON has every episode's errors (NaN past its end), its family and whether it is full length.

``--only KEY ...`` evaluates only those models and merges them into an existing <out.json> / .npz.

Usage: python reproduce/g1_ablation/horizon_eval.py <out.json> [--device cuda] [--only KEY ...]
"""
import argparse
import copy
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nets  # noqa: E402

from nrdlab.data.resolve import open_dataset  # noqa: E402
from nrdlab.models import contact_metrics  # noqa: E402
from nrdlab.models.resolve import load_model  # noqa: E402
from nrdlab.models.transformer import CausalTransformerCfg  # noqa: E402
from nrdlab.tasks.contact_nrd import scoring  # noqa: E402

fair = nets.fair
CASE = "g1_locomotion"
RUNS = Path(os.environ["NRDLAB_DATA"]) / "runs" / "ContactNRD-G1Locomotion"
ONE_T = RUNS / "train-model-1t-fair" / "2026-11-09_14-59-16_g1_1t_fair_s61"
ONE_M = RUNS / "train-model-ablation" / "2026-11-09_23-03-09_g1_1m_orig_s61"
ONE_M_UNIFIED = RUNS / "train-model-ablation" / "2026-11-18_11-17-32_g1_1m_orig_unified_s61"
ONE_M_UNIFIED_LIN = RUNS / "train-model-ablation" / "2026-11-21_23-43-38_g1_1m_orig_unified_lin_s61"
THREE_M = RUNS / "train-model-ablation" / "2026-11-09_23-55-54_g1_3m_s61"
THREE_M_SHRINK = RUNS / "train-model-ablation" / "2026-11-19_00-37-30_g1_3m_shrink_s61"
THREE_M_ENCODER = RUNS / "train-model-ablation" / "2026-11-20_11-49-31_g1_3m_encoder_s61"
ONE_T_UNIFIED = RUNS / "train-model-1t-unified" / "2026-11-18_11-13-12_g1_1t_unified_s61"
HORIZONS_S = [round(0.02 * i, 2) for i in range(1, 76)] + [round(0.1 * i, 1) for i in range(16, 101)]

parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
parser.add_argument("--device", default="cuda")
parser.add_argument("--checkpoint", default="best.pt")
parser.add_argument("--only", nargs="*", default=None,
                    help="evaluate only these model keys and merge them into an existing <out.json>")
args = parser.parse_args()
dev = torch.device(args.device)
EVALUATE = scoring.evaluate
WINDOW_RAW = contact_metrics._window_raw

# The test data with only the windows mode, one window per episode, and its score terms.
data_set = open_dataset("contact_nrd_test", CASE)
spec = data_set.provenance["system"]["evaluation"]
dense = copy.deepcopy(spec)
for mode in ("free", "long_windows", "event_windows"):
    dense.pop(mode, None)
dense["windows"] = {**spec["windows"], "horizons_s": HORIZONS_S, "first_start_s": 0.0,
                    "start_every_s": 100.0, "end_window": False}
dense["score"] = [t for t in spec["score"] if t["stat"].startswith("windows/")]
data_set.provenance["system"]["evaluation"] = dense
assert data_set.provenance["system"]["evaluation"] is dense, "provenance is not shared"

captured = []


def capture(*a, **kw):
    raw = WINDOW_RAW(*a, **kw)
    captured.append(raw)
    return raw


def errors_by_horizon(model, net=None):
    """Every window's errors of one test run [windows, horizons], NaN past the window's end."""
    captured.clear()
    contact_metrics._window_raw = capture
    scoring.evaluate = fair.with_motion_score(EVALUATE, net)
    try:
        scoring.test_report(model, CASE, data_set, device=dev)
    finally:
        scoring.evaluate = EVALUATE
        contact_metrics._window_raw = WINDOW_RAW
    (raw,) = captured
    assert len(np.unique(raw["row"])) == len(raw["row"]), "more than one window per episode"
    per = {"row": raw["row"].astype(np.int64)}
    for h in [str(float(h)) for h in HORIZONS_S]:
        inside = raw["fit"] >= raw["hsteps"][h]
        good = raw["finite_at"][h]
        for metric, v in raw["err"][h][0].items():  # body 0: the robot
            e = np.where(inside, contact_metrics._capped(v, good), np.nan)
            per.setdefault(metric, []).append(e)
    return {k: v if k == "row" else np.stack(v, 1) for k, v in per.items()}


episodes = data_set.episodes
FAMILIES = [f["name"] for f in data_set.provenance["system"]["families"]]
FULL_STEPS = {f: max(e.steps for e in episodes if e.meta["family"] == f)
              for f in range(len(FAMILIES))}
FULL_S = {f: (n - 1) * data_set.row_dt for f, n in FULL_STEPS.items()}
PER_EPISODE = {}


def record(name, per):
    for metric, v in per.items():
        PER_EPISODE[f"{name}/{metric}"] = v
    fam = np.array([episodes[r].meta["family"] for r in per["row"]])
    full = np.array([episodes[r].steps == FULL_STEPS[episodes[r].meta["family"]]
                     for r in per["row"]])
    PER_EPISODE[f"{name}/family"], PER_EPISODE[f"{name}/full"] = fam, full
    model = out["models"][name] = {}
    for f, fname in enumerate(FAMILIES):
        sel = (fam == f) & full
        n_h = sum(h <= FULL_S[f] + 1e-9 for h in HORIZONS_S)
        row = model[fname] = {"episodes": int(sel.sum()), "length_s": FULL_S[f]}
        for metric, v in per.items():
            if metric == "row":
                continue
            e = v[sel][:, :n_h]
            assert np.isfinite(e).all(), f"{name} {fname} {metric}: a full episode ends early"
            row[metric] = {"median": np.median(e, 0).tolist(),
                           "p95": np.quantile(e, 0.95, 0).tolist(), "mean": e.mean(0).tolist()}
        print(f"{name} {fname}: {row['episodes']} episodes to {FULL_S[f]:g} s; position median "
              f"at the end {1000 * row['pos_m']['median'][-1]:.1f} mm", flush=True)


def holder():
    """A fresh released G1 3T model object (its structure; weights replaced as needed)."""
    return load_model(f"contact_nrd/{CASE}/seed61", system=CASE, device=dev, allow_failed=True)


def load(run):
    return torch.load(run / "checkpoints" / args.checkpoint, map_location=dev, weights_only=False)


out = {"horizons_s": HORIZONS_S, "start_s": 0.0, "families": FAMILIES, "models": {}}
if args.only is not None:  # keep the other models' results
    out = json.loads(args.out.read_text())
    assert out["horizons_s"] == HORIZONS_S
    with np.load(args.out.with_suffix(".npz")) as old:
        PER_EPISODE.update({k: old[k] for k in old.files
                            if k not in ("horizons_s", "families", "length_s")})


def wanted(key):
    return args.only is None or key in args.only


for s in (61, 62):
    if wanted(f"3t_seed{s}"):
        record(f"3t_seed{s}", errors_by_horizon(f"contact_nrd/{CASE}/seed{s}"))

# 3M: the 3T model object with its three trunks replaced by residual MLPs.
for key, run in (("3m_seed61", THREE_M), ("3m_shrink_seed61", THREE_M_SHRINK),
                 ("3m_encoder_seed61", THREE_M_ENCODER)):
    if not wanted(key):
        continue
    saved = load(run)
    h = holder()
    nets.use_mlp_trunks(h.net, saved["config"]["sizes"]["networks"])  # its shrink or MLPEncoder, if any
    h.load_state_dict(saved["state_dict"])
    h.eval()
    record(key, errors_by_horizon(h))

# 1T (g1_1t_fair) and 1M: one network inside the released 3T's model object, as in test.py.
for key, run in (("1t_seed61", ONE_T), ("1t_unified_seed61", ONE_T_UNIFIED)):
    if not wanted(key):
        continue
    saved = load(run)
    cfg = saved["config"]
    one = fair.OneTransformer(CausalTransformerCfg(**cfg["architecture"]), cfg["state_dim"],
                              cfg["action_dim"]).to(dev)
    one.load_state_dict(saved["state_dict"])
    one.eval()
    h = holder()
    net = fair.OneTransformerNet(one, h.net).to(dev)
    h.net = net
    record(key, errors_by_horizon(h, net))

for key, run in (("1m_seed61", ONE_M), ("1m_unified_seed61", ONE_M_UNIFIED),
                 ("1m_unified_lin_seed61", ONE_M_UNIFIED_LIN)):
    if not wanted(key):
        continue
    saved = load(run)
    cfg = saved["config"]
    one = nets.build_one(cfg["sizes"], cfg["history"], cfg["state_dim"], cfg["action_dim"]).to(dev)
    one.load_state_dict(saved["state_dict"])
    one.eval()
    h = holder()
    net = fair.OneTransformerNet(one, h.net).to(dev)
    h.net = net
    record(key, errors_by_horizon(h, net))

args.out.write_text(json.dumps(out, indent=1))
print("wrote", args.out)
npz = args.out.with_suffix(".npz")
np.savez_compressed(npz, horizons_s=np.array(HORIZONS_S), families=np.array(FAMILIES),
                    length_s=np.array([FULL_S[f] for f in range(len(FAMILIES))]), **PER_EPISODE)
print("wrote", npz)
