#!/usr/bin/env python3
"""The study's ball test (free rollouts of every test shot) for the 1T and the 3T, side by side.

The 3T is scored by ``nrdlab.tasks.contact_nrd.scoring.test_report``. The 1T is not a contact NRD,
so it is wrapped in :class:`one_t.OneTransformerNet` around a 3T network (the released seed 61 by
default, used only for its history coding, integration and step; none of its weights enter a
1T prediction) and scored by the same ``free_metrics``. The 1T has no contact switches, so its
contact-event numbers are meaningless and printed as n/a.

    python reproduce/ball_1t_fair/evaluate.py --one-t <run>/checkpoints/best.pt \\
        --core-t <core run>/checkpoints/best.pt --three-t contact_nrd/bouncing_ball/seed61 [--three-t <3T run folder>] --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core_t import CoreOnlyNet  # noqa: E402
from one_t import OneTransformerNet  # noqa: E402

from nrdlab.data.resolve import open_dataset  # noqa: E402
from nrdlab.models.contact_metrics import free_metrics  # noqa: E402
from nrdlab.models.contact_train import contact_data  # noqa: E402
from nrdlab.models.resolve import load_model  # noqa: E402
from nrdlab.tasks.contact_nrd.scoring import test_report  # noqa: E402

CASE = "bouncing_ball"


def line(name: str, report: dict[str, Any], events: bool) -> str:
    pos, path = report["target_pos_m"], report["path_rmse_m"]
    ev = (
        f"{round(report['event_ok_fraction'] * report['episodes'])} of {report['episodes']}"
        if events
        else "n/a"
    )
    return (
        f"{name}: position at 1.7 s {1000 * pos['median']:.2f} / {1000 * pos['p95']:.2f} mm "
        f"(median / p95), path RMS {1000 * path['median']:.2f} / {1000 * path['p95']:.2f} mm, "
        f"events right {ev}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--one-t", default=None, help="the Go2-network 1T bundle (train.py's best.pt)")
    p.add_argument("--core-t", default=None, help="the 3T-core-network 1T bundle (train_core.py's best.pt)")
    p.add_argument("--three-t", action="append", default=None, help="3T model refs (repeatable)")
    p.add_argument("--host", default="contact_nrd/bouncing_ball/seed61", help="3T net hosting the 1T")
    p.add_argument("--dataset", default="contact_nrd_test")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--out", type=Path, default=None, help="write the reports as JSON")
    args = p.parse_args()
    device = torch.device(args.device)
    reports: dict[str, Any] = {}

    for ref in args.three_t or ["contact_nrd/bouncing_ball/seed61"]:
        report = test_report(
            ref, CASE, args.dataset, device=device, batch=args.batch, max_episodes=args.max_episodes
        )
        reports[f"3T {ref}"] = report
        print(line(f"3T {ref}", report, events=True))

    data_set = open_dataset(args.dataset, CASE)
    data: dict[str, Any] | None = None

    def score(name: str, net: Any) -> None:
        nonlocal data
        if data is None:
            data = contact_data(
                data_set,
                data_set.provenance["system"],
                model_step_s=net.dt,
                device=device,
                padded_rows=(data_set.provenance.get("read_in_place") or {}).get("padded_rows"),
            )
        ids = torch.arange(len(data["splits"]), device=device)
        if args.max_episodes is not None:
            ids = ids[: args.max_episodes]
        with torch.no_grad():
            report = free_metrics(net, data, ids, batch=args.batch)
        reports[name] = report
        print(line(name, report, events=False))

    if args.one_t:
        host = load_model(args.host, system=CASE, device=device, allow_failed=True)
        surrogate = load_model(args.one_t, system=CASE, device=device, allow_failed=True)
        score(f"1T (Go2 network) {args.one_t}", OneTransformerNet(surrogate, host.net).to(device).eval())
    if args.core_t:
        model = load_model(args.core_t, system=CASE, device=device, allow_failed=True)
        score(f"1T (3T core network) {args.core_t}", CoreOnlyNet(model.net).to(device).eval())

    if args.out:
        args.out.write_text(json.dumps(reports, indent=1, default=str))


if __name__ == "__main__":
    main()
