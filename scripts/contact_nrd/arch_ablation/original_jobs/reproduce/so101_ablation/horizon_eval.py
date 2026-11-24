#!/usr/bin/env python3
"""Error against horizon of the SO101 ablation (3T released, 3M, 1T, 1M) on the 1 000 test shots.

Also the one-network models retrained with the unified loss (``train.py --loss unified``), as
``1t_unified`` and ``1m_unified``, once their runs are finished; a one-network run with the 3T's
linear path (``train.py --linear``) gets ``_lin`` after its key (``1m_lin``, ``1m_unified_lin``).

As ``test.py`` (the study's ``free_metrics``): each shot is rolled out from its first state with its
recorded commands. This script keeps the T's position and angle errors at every model step up to
the target step, so they can be drawn against the horizon (``plot_horizon.py``). Shots shorter than
a step do not count at that step. Also writes the window (min / median / max over the shots) of
each contact pair's first touch.

The 3M drawn is one run: ``--mlp`` (train.py's: flat, shrink, encoder), by default the newest
finished 3M run.

Usage: python reproduce/so101_ablation/horizon_eval.py <out.json> [--device cpu] [--mlp encoder]
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import CASE, TASK, VERB  # noqa: E402  (puts src/ on the path)

import nets  # noqa: E402

from nrdlab.data.resolve import open_dataset  # noqa: E402
from nrdlab.models.contact_metrics import channel_index, quat_angle  # noqa: E402
from nrdlab.models.contact_train import contact_data  # noqa: E402
from nrdlab.models.resolve import load_model  # noqa: E402
from nrdlab.utils.runs import find_runs  # noqa: E402

fair = nets.fair
RELEASED = "so101/rot_sc8_s61"
ORDER = ("3t", "3m", "1t", "1m", "1t_unified", "1m_unified", "1m_lin", "1m_unified_lin")

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("out", type=Path)
p.add_argument("--device", default="cpu")
p.add_argument("--batch", type=int, default=125)
p.add_argument("--mlp", choices=nets.MLPS, default=None,
               help="the 3M's trunk (train.py --mlp); default: the newest finished 3M run")
args = p.parse_args()
dev = torch.device(args.device)

released = load_model(RELEASED, system=CASE, device=dev, allow_failed=True)
models = {"3t": released.net.eval()}
done = [(r, torch.load(r.checkpoints / "best.pt", map_location=dev, weights_only=False))
        for r in find_runs(TASK, VERB) if r.is_done]
# The 3M runs by trunk (a run from before --mlp is flat); find_runs is oldest first.
three_m = {s["config"]["sizes"].get("mlp", "flat"): r for r, s in done if s["config"]["arch"] == "3m"}
mlp = args.mlp or list(three_m)[-1]
assert mlp in three_m, f"no finished 3M run with --mlp {mlp} (finished: {', '.join(three_m)})"
for run, saved in done:
    cfg = saved["config"]
    if cfg["arch"] == "3m" and run is not three_m[mlp]:
        continue
    h = copy.deepcopy(released)
    if cfg["arch"].startswith("1"):
        one = nets.build_one(cfg["sizes"], cfg["history"], cfg["state_dim"], cfg["action_dim"]).to(dev)
        one.load_state_dict(saved["state_dict"])
        h.net = fair.OneTransformerNet(one.eval(), h.net).to(dev)
    else:
        nets.use_mlp_trunks(h.net, cfg["sizes"]["networks"])
        h.load_state_dict(saved["state_dict"])
    key = (cfg["arch"] + ("_unified" if cfg.get("loss") == "unified" else "")
           + ("_lin" if cfg["sizes"].get("linear") else ""))
    assert key not in models, f"two finished runs for {key}"
    models[key] = h.net.eval()
    print(run.root.name, "->", key, flush=True)

data_set = open_dataset("contact_nrd_test", CASE)
data = contact_data(data_set, data_set.provenance["system"], model_step_s=released.net.dt, device=dev,
                    padded_rows=(data_set.provenance.get("read_in_place") or {}).get("padded_rows"))
system = data["system"]
stride, target, dt = data["stride"], data["target_step"], data["dt"]
tb = system["target_body"]
tname = system["bodies"][tb]["name"]
pos_c = channel_index(system, tname, "position")
quat_c = channel_index(system, tname, "quaternion")
ids = torch.arange(len(data["splits"]), device=dev)
steps_alive = np.array([(int(n) - 1) // stride for n in data["lengths"].tolist()])
horizon = int(min(target, steps_alive.max()))

contacts = data["contacts"].reshape(*data["contacts"].shape[:2], -1)
pair_names = [f"{system['bodies'][a]['name']}_{system['bodies'][b]['name']}" for a, b in system["pairs"]]
rows_s = dt / stride
contact_windows = {}
for j, n in enumerate(pair_names):
    hit = contacts[:, :, j].any(1).cpu().numpy()
    if hit.any():
        first = contacts[:, :, j].float().argmax(1).cpu().numpy()[hit] * rows_s
        contact_windows[n] = {"shots": int(hit.sum()), "min": float(first.min()),
                              "median": float(np.median(first)), "max": float(first.max())}

out = {"three_m": {"mlp": mlp, "run": three_m[mlp].root.name},
       "dt": dt, "target_step": target, "horizon_steps": horizon, "shots": int(len(ids)),
       "contacts_s": contact_windows, "models": {}}
for key in [k for k in ORDER if k in models]:
    net = models[key]
    tslot = net.moving.index(tb)
    pe_all, ae_all = [], []
    with torch.no_grad():
        for b0 in range(0, len(ids), args.batch):
            chosen = ids[b0 : b0 + args.batch]
            truth = data["states"][chosen][:, ::stride][:, : horizon + 1]
            acts = data["actions"][chosen][:, ::stride][:, :horizon]
            pred = net.rollout(truth[:, 0], acts)
            pe = (pred[:, :, tslot, pos_c] - truth[:, :, tslot, pos_c]).norm(dim=-1)
            ae = quat_angle(pred[:, :, tslot, quat_c], truth[:, :, tslot, quat_c])
            pe_all.append(pe.cpu())
            ae_all.append(ae.cpu())
    pe = torch.cat(pe_all).double().numpy()[:, 1:]
    ae = torch.cat(ae_all).double().numpy()[:, 1:]
    dead = np.arange(1, horizon + 1)[None, :] > steps_alive[:, None]  # past the shot's end
    pe[dead] = np.nan
    ae[dead] = np.nan

    def stats(x):
        return {q: f(x, 0).tolist() for q, f in (("median", np.nanmedian), ("min", np.nanmin),
                                                   ("max", np.nanmax))} | {
            "p95": np.nanquantile(x, 0.95, 0).tolist()}

    out["models"][key] = {"pos_m": stats(pe), "angle_rad": stats(ae),
                          "shots_alive": (~dead).sum(0).tolist()}
    print(f"{key}: T position at step {horizon} median {1000 * np.nanmedian(pe[:, -1]):.2f} mm", flush=True)

args.out.write_text(json.dumps(out, indent=1))
print("wrote", args.out)
