#!/usr/bin/env python3
"""Error against open-loop horizon of a case's released 3T and its ablation runs.

Every model is rolled out freely from the first recorded state of every test episode with the
recorded commands (the rollout of the study's test, ``contact_metrics.free_metrics``), and the
error of the scored body is taken at every model step: its position (``pos_m``), orientation
(``angle_rad``), joint RMS (``joint_rms_rad``) and velocity (``vel_mps``), whichever channels the
body has. Each error is summarised over the episodes still running and finite at that step
(``median``, ``p95``, ``mean``, ``min``, ``max``); ``alive`` is their number.

The output has the layout of the earlier releases' ``horizon_errors.json``:

* ball, pool, push-T: ``dt``, ``target_step``, ``shots``, ``contacts_s`` (when each pair first
  touches, over the shots where it does) and ``models[key][error][statistic]``, a list over model
  steps 1 .. ``target_step`` (entry ``i`` is at ``dt * (i + 1)``).
* G1: ``horizons_s`` (every step to 1.5 s, then every 0.1 s), ``start_s`` 0, ``families`` and
  ``models[key][family]`` with ``episodes``, ``length_s`` and the errors over the horizons the
  family's episodes reach.

``runs`` in the output names the run behind every key.

Usage:
    python reproduce/matched_ablation/horizon.py <out.json> --case pool \\
        --model 3m=pool_3m_s61 --model 1t=pool_1t_ffn_unified_150k_s61 ... [--device cuda]

The released 3T(s) are always included (``3t`` when the case has one seed, else ``3t_seed61``,
``3t_seed62``). A ``--model`` key is free text; its run is the newest finished run of that name.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "g1_ablation"))
import nets  # noqa: E402  (puts src/ on the path and loads reproduce/g1_1t_fair/train.py)

from nrdlab import hub  # noqa: E402
from nrdlab.data.resolve import open_dataset  # noqa: E402
from nrdlab.models.contact_metrics import body_errors, step_average_rates  # noqa: E402
from nrdlab.models.contact_train import contact_data  # noqa: E402
from nrdlab.models.resolve import load_model  # noqa: E402
from nrdlab.utils.runs import find_runs  # noqa: E402

fair = nets.fair

CASES: dict[str, dict[str, Any]] = {
    "bouncing_ball": {"task": "ContactNRD-Ball", "verb": "train-model-matched",
                      "released": {61: "contact_nrd/bouncing_ball/seed61",
                                   62: "contact_nrd/bouncing_ball/seed62"}, "pull": True},
    "pool": {"task": "ContactNRD-Pool", "verb": "train-model-matched",
             "released": {61: "contact_nrd/pool/seed61", 62: "contact_nrd/pool/seed62"},
             "pull": True},
    "so101_push_t": {"task": "ContactNRD-SO101PushT", "verb": "train-model-ablation",
                     "released": {61: "so101/rot_sc8_s61"}, "pull": False},
    "g1_locomotion": {"task": "ContactNRD-G1Locomotion", "verb": "train-model-ablation",
                      "released": {61: "contact_nrd/g1_locomotion/seed61",
                                   62: "contact_nrd/g1_locomotion/seed62"}, "pull": False},
}
"""Per case: where its ablation runs are, and the released 3T of each seed (as the case's test)."""

ERRORS = {"pos_m": "position", "angle_rad": "quaternion", "joint_rms_rad": "angle",
          "vel_mps": "velocity"}
"""Error name -> channel type of the scored body (``contact_metrics.body_errors``)."""

DENSE_S, COARSE_S = 1.5, 0.1
"""G1's horizons: every model step up to DENSE_S, then every COARSE_S."""


def load_run(case: str, name: str, holder: Any, checkpoint: str,
             dev: torch.device) -> tuple[Any, dict[str, Any]]:
    """The network of the newest finished run of this name, in a copy of the released 3T."""
    info = CASES[case]
    runs = [r for r in find_runs(info["task"], info["verb"])
            if r.is_done and r.root.name.endswith("_" + name)]
    if not runs:
        raise SystemExit(f"no finished run named {name}")
    run = runs[-1]
    saved = torch.load(run.checkpoints / checkpoint, map_location=dev, weights_only=False)
    cfg = saved["config"]
    h = copy.deepcopy(holder)
    if cfg["arch"].startswith("1"):
        one = nets.build_one(cfg["sizes"], cfg["history"], cfg["state_dim"],
                             cfg["action_dim"]).to(dev)
        one.load_state_dict(saved["state_dict"])
        one.eval()
        h.net = fair.OneTransformerNet(one, h.net).to(dev)
    else:
        if cfg["arch"] == "3m":
            nets.use_mlp_trunks(h.net, cfg["sizes"]["networks"])
        h.load_state_dict(saved["state_dict"])
        h.eval()
    return h.net, {"run": run.root.name, "arch": cfg["arch"], "parameters": cfg["parameters"]}


@torch.no_grad()
def step_errors(net: Any, data: dict[str, Any], ids: torch.Tensor, slot: int,
                cols: dict[str, list[int]], batch: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Free rollouts of the episodes: {error: [E, T]} at every model step (T: the model steps of
    the padded record, first state included) and alive [E, T]: the step is inside the episode and
    the rollout and its errors are finite up to it."""
    stride = data["stride"]
    n_all = (data["lengths"][ids] - 1) // stride + 1
    total = (data["states"].shape[1] - 1) // stride + 1
    errors = {m: np.full((len(ids), total), np.nan) for m in cols}
    alive = np.zeros((len(ids), total), bool)
    for start in range(0, len(ids), batch):
        chosen = ids[start : start + batch]
        sl = slice(start, start + len(chosen))
        truth = data["states"][chosen][:, ::stride]
        acts = data["actions"][chosen][:, ::stride]
        steps = truth.shape[1] - 1
        pred = net.rollout(truth[:, 0], acts[:, :steps], return_gates=True)[0]
        finite = (~torch.isfinite(pred).all(-1).all(-1)).cumsum(1) == 0  # [B, T]
        inside = torch.arange(steps + 1, device=pred.device)[None] < n_all[sl, None]
        for m, v in body_errors(pred[:, :, slot], truth[:, :, slot], cols).items():
            errors[m][sl, : steps + 1] = v.cpu().numpy()
        alive[sl, : steps + 1] = (finite & inside).cpu().numpy()
    for m in errors:  # an overflowed error counts as not finite
        alive &= np.isfinite(errors[m])
    return errors, alive


def summary(values: np.ndarray, alive: np.ndarray,
            steps: list[int]) -> dict[str, list[float | None]]:
    """{statistic: one value per step} over the episodes alive at that step (None: none is)."""
    out: dict[str, list[float | None]] = {q: [] for q in ("median", "p95", "mean", "min", "max")}
    for t in steps:
        v = values[alive[:, t], t]
        if not len(v):
            for q in out:
                out[q].append(None)
            continue
        out["median"].append(float(np.median(v)))
        out["p95"].append(float(np.quantile(v, 0.95)))
        out["mean"].append(float(v.mean()))
        out["min"].append(float(v.min()))
        out["max"].append(float(v.max()))
    return out


def first_contacts(data: dict[str, Any], ids: torch.Tensor) -> dict[str, dict[str, float]]:
    """When each pair first touches (s), over the episodes where it does."""
    system = data["system"]
    contacts = data["contacts"][ids]  # [E, rows, pairs], record rows
    row_s = float(data["record_dt"])
    meta = system.get("pair_metadata") or [{} for _ in system["pairs"]]
    out = {}
    for p in range(contacts.shape[-1]):
        c = contacts[..., p] > 0
        touched = c.any(1)
        if not bool(touched.any()):
            continue
        first = c[touched].to(torch.int8).argmax(1).double().cpu().numpy() * row_s
        out[meta[p].get("name", f"pair{p}")] = {
            "shots": int(touched.sum()), "min": float(first.min()),
            "median": float(np.median(first)), "max": float(first.max()),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--case", choices=tuple(CASES), required=True)
    parser.add_argument("--model", action="append", default=[], metavar="KEY=RUN",
                        help="an ablation run under this key (repeat)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()
    dev = torch.device(args.device)
    case, info = args.case, CASES[args.case]

    if info["pull"]:
        hub.pull(hub.find_release("contact-nrd"), parts=[f"{case}-test", f"{case}-models"])
    released = {seed: load_model(ref, system=case, device=dev, allow_failed=True)
                for seed, ref in info["released"].items()}
    holder = released[61]
    models: dict[str, Any] = {}
    runs: dict[str, Any] = {}
    for seed, model in released.items():
        key = "3t" if len(released) == 1 else f"3t_seed{seed}"
        models[key] = model.net
        runs[key] = {"run": info["released"][seed], "arch": "3t",
                     "parameters": nets.count(model.net)}
    for item in args.model:
        key, _, name = item.partition("=")
        if not name or key in models:
            raise SystemExit(f"--model takes KEY=RUN with a new key, not {item!r}")
        models[key], runs[key] = load_run(case, name, holder, args.checkpoint, dev)

    # The test's data (scoring.test_report).
    net3 = holder.net
    data_set = open_dataset("contact_nrd_test", case)
    system = data_set.provenance.get("system")
    if system is None:
        raise SystemExit("the test dataset carries no contact NRD system description")
    data = contact_data(
        data_set, system, model_step_s=net3.dt, device=dev,
        padded_rows=(data_set.provenance.get("read_in_place") or {}).get("padded_rows"),
    )
    task = "evaluation" in data["system"]
    if task:  # G1: the test compares step-average rates
        step_average_rates(data, set(net3.config["integrate"]["kinds"]))
    system = data["system"]
    ids = torch.arange(len(data["splits"]), device=dev)
    moving = [b for b in system["bodies"] if b["moving"]]
    body = system.get("target_body")
    slot = net3.moving.index(body) if body is not None else 0
    scored = system["bodies"][body] if body is not None else moving[0]
    cols = {m: c for m, c in ((m, [k for k, t in enumerate(scored["channel_types"]) if t == typ])
                              for m, typ in ERRORS.items()) if c}
    dt, stride = float(data["dt"]), data["stride"]
    n_all = ((data["lengths"][ids] - 1) // stride + 1).cpu().numpy()  # model steps, first included
    print(f"{case}: {len(ids)} episodes, scored body {scored['name']}, errors {list(cols)}, "
          f"models {list(models)}", flush=True)

    out: dict[str, Any] = {"case": case, "dt": dt, "runs": runs}
    families = None
    if data.get("family") is not None:
        fam = data["family"][ids].cpu().numpy()
        families = {f["name"]: np.nonzero(fam == k)[0] for k, f in enumerate(system["families"])}
        families = {k: v for k, v in families.items() if len(v)}
        last = int(n_all.max()) - 1
        dense = int(round(DENSE_S / dt))
        every = max(1, int(round(COARSE_S / dt)))
        steps = list(range(1, min(dense, last) + 1))
        steps += list(range(dense + every, last + 1, every))
        out |= {"horizons_s": [round(t * dt, 6) for t in steps], "start_s": 0.0,
                "families": list(families)}
    else:
        target = int(data["target_step"])
        steps = list(range(1, min(target, int(n_all.max()) - 1) + 1))
        out |= {"target_step": target, "horizon_steps": len(steps), "shots": int(len(ids)),
                "contacts_s": first_contacts(data, ids)}

    out["models"] = {}
    for key, net in models.items():
        errors, alive = step_errors(net, data, ids, slot, cols, args.batch)
        if families is None:
            row: dict[str, Any] = {m: summary(v, alive, steps) for m, v in errors.items()}
            row["shots_alive"] = [int(alive[:, t].sum()) for t in steps]
            shown = row[next(iter(cols))]["median"][-1]
        else:
            row = {}
            for name, members in families.items():
                reach = int(n_all[members].max()) - 1  # the family's longest episode
                mine = [t for t in steps if t <= reach]
                row[name] = {"episodes": len(members), "length_s": round(reach * dt, 6)}
                for m, v in errors.items():
                    row[name][m] = summary(v[members], alive[members], mine)
                row[name]["alive"] = [int(alive[members, t].sum()) for t in mine]
            first = next(iter(families))
            shown = row[first][next(iter(cols))]["median"][-1]
        out["models"][key] = row
        print(f"{key} ({runs[key]['run']}): last median {next(iter(cols))} "
              f"{'none alive' if shown is None else format(shown, '.4g')}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, allow_nan=False))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
