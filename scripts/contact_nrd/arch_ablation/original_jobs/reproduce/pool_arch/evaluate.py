#!/usr/bin/env python3
"""The pool's architecture ablations against the released 3T, on the 4,800 test shots.

Five models: the study's 3Transformer as released (seeds 61 and 62) and the three ablations trained
here with the study's full schedule, seed 61 (``recipes/contact_nrd/hpcfund/pool_arch.sbatch``):
3Mlp (three networks, MLP trunks), 1Mlp and 1Transformer (one network over both balls).

For each model it writes the study's test numbers (``test_report``, as ``recipes/contact_nrd/run.py
--part arch``: ball B's position error at 2.0 s, path RMS error, contact events) into
``results.json``, and every shot's free rollout (both balls' positions at every model step, from the
shot's first state, as the test rolls it out) into ``rollouts.npz`` for ``figures.py`` and the video.

    PYTHONPATH=src .venv/bin/python reproduce/pool_arch/evaluate.py    # GPU, a few minutes
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import nrdlab.tasks.contact_nrd  # noqa: F401  (registers contact_nrd/pool/seed<s> and the tasks)
from nrdlab.data.resolve import open_dataset
from nrdlab.models.contact_metrics import channel_index
from nrdlab.models.contact_train import contact_data
from nrdlab.models.resolve import load_model
from nrdlab.tasks.contact_nrd.scoring import test_report
from nrdlab.utils import paths

HERE = Path(__file__).resolve().parent
CASE = "pool"
RUNS = paths.runs_root()
MODELS = {
    "3T s61": "contact_nrd/pool/seed61",
    "3T s62": "contact_nrd/pool/seed62",
    "3Mlp": RUNS / "ContactNRD-Pool-3Mlp/train-model/2026-11-11_12-53-51_arch_s61",
    "1Mlp": RUNS / "ContactNRD-Pool-1Mlp/train-model/2026-11-11_17-24-46_arch_s61",
    "1Transformer": RUNS / "ContactNRD-Pool-1Transformer/train-model/2026-11-11_19-50-22_arch_s61",
}
"""The released 3T by its registered name; the ablations by their train-model run folder."""


@torch.no_grad()
def positions(net, data: dict, batch: int = 256) -> np.ndarray:
    """Both balls' positions [N, T, 2, 3] in every shot's free rollout, at the model step."""
    system, stride = data["system"], data["stride"]
    slots = [net.moving.index(b) for b, body in enumerate(system["bodies"]) if body["moving"]]
    names = [body["name"] for body in system["bodies"] if body["moving"]]
    pos_c = channel_index(system, names[0], "position")
    out = []
    for start in range(0, len(data["lengths"]), batch):
        truth = data["states"][start : start + batch][:, ::stride]
        acts = data["actions"][start : start + batch][:, ::stride]
        pred = net.rollout(truth[:, 0], acts[:, : truth.shape[1] - 1])
        out.append(pred[:, :, slots][..., pos_c].float().cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = open_dataset("contact_nrd_test", CASE)
    results, rollouts = {}, {}
    data = None
    for name, ref in MODELS.items():
        model = load_model(ref, system=CASE, device=device, allow_failed=True)
        report = test_report(model, CASE, dataset, device=device)
        results[name] = {
            "parameters": sum(p.numel() for p in model.net.parameters()),
            "pos_median_mm": 1000 * report["target_pos_m"]["median"],
            "pos_p95_mm": 1000 * report["target_pos_m"]["p95"],
            "path_median_mm": 1000 * report["path_rmse_m"]["median"],
            "path_p95_mm": 1000 * report["path_rmse_m"]["p95"],
            "events_right": round(report["event_ok_fraction"] * report["episodes"]),
            "episodes": report["episodes"],
            "finite": report["finite_fraction"],
            "selection_score": report["selection_score"],
        }
        print(f"{name:>13}: {results[name]}")
        if data is None:
            system = dataset.provenance["system"]
            data = contact_data(dataset, system, model_step_s=model.net.dt, device=device,
                                padded_rows=(dataset.provenance.get("read_in_place") or {}).get("padded_rows"))
        rollouts[name] = positions(model.net, data)

    stride = data["stride"]
    names = [b["name"] for b in data["system"]["bodies"] if b["moving"]]
    pos_c = channel_index(data["system"], names[0], "position")
    moving = [b for b, body in enumerate(data["system"]["bodies"]) if body["moving"]]
    truth = data["states"][:, ::stride][:, :, moving][..., pos_c].float().cpu().numpy()
    (HERE / "results.json").write_text(json.dumps(results, indent=1))
    np.savez_compressed(
        HERE / "rollouts.npz",
        GT=truth,
        **{name: r for name, r in rollouts.items()},
        steps=((np.asarray(data["lengths"].cpu()) - 1) // stride + 1),
        dt=float(data["dt"]),
        target_step=int(data["target_step"]),
        system=json.dumps(data["system"]),
    )
    print(f"wrote {HERE / 'results.json'} and {HERE / 'rollouts.npz'}")


if __name__ == "__main__":
    main()
