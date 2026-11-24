#!/usr/bin/env python3
"""What chrono_video.py draws of the G1 ablation: 3T, 3M (MLPEncoder), 1T (unified loss) and 1M (unified loss, linear path), one episode.

Every model is rolled out open loop from the first state of a test episode with its recorded
commands, to 10 s, as the test's windows of ``horizon_eval.py`` roll it out (one window per episode
from 0 s; the check below holds every model's 10 s error to that script's ``horizon_errors.npz``).
The episode is one of the family's full-length episodes (``--family``, nominal by default): the
one that is most typical for all four models at once. Among the episodes where the recorded robot
walks at least the median distance, the one whose mean base position error over the 10 s is
closest, in log ratio summed over the models, to each model's own median (the rule of
``../go2_ablation/scene.py``). One panel per model: the recorded MuJoCo run solid charcoal, the
model see-through in its figure colour (``plot_horizon.py``), both posed from their states by the
G1's NRDF (``g1_pose_adapter``), with their pelvis paths on the ground.

    .venv/bin/python reproduce/g1_ablation/scene.py --device cuda   # writes scene.npz here
    CUDA_VISIBLE_DEVICES=0 ~/micromamba/envs/nrdlab-chrono/bin/python reproduce/chrono_video.py \\
        reproduce/g1_ablation/scene.npz reproduce/videos/g1_ablation.mp4
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nets  # noqa: E402  (puts src/ on the path)

from nrdlab.data.resolve import open_dataset  # noqa: E402
from nrdlab.models.contact_train import contact_data  # noqa: E402
from nrdlab.models.resolve import load_model  # noqa: E402
from nrdlab.models.transformer import CausalTransformerCfg  # noqa: E402
from nrdlab.tasks.g1.poses import g1_pose_adapter  # noqa: E402
from nrdlab.tasks.g1.spec import G1_SPEC  # noqa: E402

fair = nets.fair
CASE = "g1_locomotion"
RUNS = Path(os.environ["NRDLAB_DATA"]) / "runs" / "ContactNRD-G1Locomotion"
THREE_M = RUNS / "train-model-ablation" / "2026-11-20_11-49-31_g1_3m_encoder_s61"  # MLPEncoder
ONE_T_UNIFIED = RUNS / "train-model-1t-unified" / "2026-11-18_11-13-12_g1_1t_unified_s61"
ONE_M_UNIFIED = RUNS / "train-model-ablation" / "2026-11-21_23-43-38_g1_1m_orig_unified_lin_s61"  # linear path
HORIZON_S = 10.0
BATCH = 256
FPS = 25
SOLID = (0.3, 0.3, 0.32)  # the recorded run
SEEN = (0.78, 0.78, 0.78)  # how the lights render it: the legend's swatch
MODELS = [  # key, horizon_errors.npz key, panel label, colour (plot_horizon.py's)
    ("3t", "3t_seed61", "3T: 3 networks, transformer", "#1f5fb4"),
    ("3m", "3m_encoder_seed61", "3M: 3 networks, MLPEncoder", "#d1352b"),
    ("1t", "1t_unified_seed61", "1T: 1 network, transformer, unified loss", "#12936b"),
    ("1m", "1m_unified_lin_seed61", "1M: 1 network, residual MLP, unified loss, linear path", "#8a3fb0"),
]


def load_nets(dev: torch.device) -> dict:
    """The four models' networks, built as horizon_eval.py builds them."""
    def holder():  # a fresh released 3T model object: its structure, weights replaced as needed
        return load_model(f"contact_nrd/{CASE}/seed61", system=CASE, device=dev, allow_failed=True)

    def best(run):
        return torch.load(run / "checkpoints" / "best.pt", map_location=dev, weights_only=False)

    out = {"3t": holder().net.eval()}
    saved, h = best(THREE_M), holder()
    nets.use_mlp_trunks(h.net, saved["config"]["sizes"]["networks"])
    h.load_state_dict(saved["state_dict"])
    out["3m"] = h.net.eval()
    saved = best(ONE_T_UNIFIED)
    cfg = saved["config"]
    one = fair.OneTransformer(CausalTransformerCfg(**cfg["architecture"]), cfg["state_dim"],
                              cfg["action_dim"]).to(dev)
    one.load_state_dict(saved["state_dict"])
    out["1t"] = fair.OneTransformerNet(one.eval(), holder().net).to(dev).eval()
    saved = best(ONE_M_UNIFIED)
    cfg = saved["config"]
    one = nets.build_one(cfg["sizes"], cfg["history"], cfg["state_dim"], cfg["action_dim"]).to(dev)
    one.load_state_dict(saved["state_dict"])
    out["1m"] = fair.OneTransformerNet(one.eval(), holder().net).to(dev).eval()
    for (key, *_), run in zip(MODELS[1:], (THREE_M, ONE_T_UNIFIED, ONE_M_UNIFIED)):
        print(key, "<-", run.name, flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--device", default="cuda")
    p.add_argument("--family", default="nominal")
    args = p.parse_args()
    dev = torch.device(args.device)
    models = load_nets(dev)

    ds = open_dataset("contact_nrd_test", CASE)
    data = contact_data(ds, ds.provenance["system"], model_step_s=models["3t"].dt, device=dev,
                        padded_rows=(ds.provenance.get("read_in_place") or {}).get("padded_rows"))
    body = data["system"]["bodies"][0]
    assert body["name"] == "robot" and body["state_dim"] == G1_SPEC.state_dim
    # The robot's channels are G1_SPEC's: position, quaternion (w, x, y, z), the 27 joints.
    assert body["channels"][:7] == ["x", "y", "z", "qw", "qx", "qy", "qz"]
    assert [n.removesuffix("_joint") for n in body["joint_names"]] == body["channels"][7:34]
    assert (G1_SPEC.slice("pos"), G1_SPEC.slice("quat"), G1_SPEC.slice("q")) == (
        slice(0, 3), slice(3, 7), slice(7, 34))
    stride, dt = int(data["stride"]), float(data["dt"])
    steps = round(HORIZON_S / dt)
    family = [f["name"] for f in ds.provenance["system"]["families"]].index(args.family)
    rows = torch.nonzero((data["family"] == family) & (data["lengths"] >= steps * stride + 1)).flatten()
    assert rows.numel() > 0, f"no {args.family} episode reaches {HORIZON_S:g} s"

    # Every model from the first state of every chosen episode, with the recorded commands.
    truth = data["states"][rows][:, ::stride][:, : steps + 1, 0].float().cpu()  # [E, T, 67]
    runs, err = {}, {}
    for key, *_ in MODELS:
        pred = []
        with torch.no_grad():
            for b0 in range(0, rows.numel(), BATCH):
                ids = rows[b0: b0 + BATCH]
                s = data["states"][ids][:, ::stride][:, : steps + 1]
                a = data["actions"][ids][:, ::stride][:, :steps]
                pred.append(models[key].rollout(s[:, 0], a)[:, :, 0].float().cpu())
        runs[key] = torch.cat(pred)
        drift = (runs[key][..., :3] - truth[..., :3]).norm(dim=-1)  # [E, T] m
        err[key] = drift[:, 1:].mean(-1).numpy()
        print(f"{key}: {args.family} {rows.numel()} episodes, position at {HORIZON_S:g} s median "
              f"{1000 * float(drift[:, -1].median()):.1f} mm, mean over the 10 s median "
              f"{1000 * np.median(err[key]):.1f} mm", flush=True)

    # The same rollouts as horizon_eval.py's: every 10 s error equal to its per-episode one.
    with np.load(HERE / "horizon_errors.npz") as z:
        at = int(np.argmin(np.abs(z["horizons_s"] - HORIZON_S)))
        for key, npz_key, *_ in MODELS:
            ref = dict(zip(z[f"{npz_key}/row"].tolist(), z[f"{npz_key}/pos_m"][:, at].tolist()))
            mine = (runs[key][:, -1, :3] - truth[:, -1, :3]).norm(dim=-1).numpy()
            gap = max(abs(mine[i] - ref[r]) for i, r in enumerate(rows.tolist()))
            assert gap < 1e-4, f"{key}: {gap:.2e} m from horizon_errors.npz"
            print(f"{key}: equal to horizon_errors.npz at {HORIZON_S:g} s within {1000 * gap:.4f} mm")

    # Only episodes where the recorded robot walks at least the median distance in the 10 s.
    travel = (truth[:, -1, :2] - truth[:, 0, :2]).norm(dim=-1).numpy()
    typical = sum(np.abs(np.log(err[k] / np.median(err[k]))) for k in err)
    typical[travel < np.median(travel)] = np.inf
    w = int(np.argmin(typical))
    row = int(rows[w])
    print(f"recorded travel: median {np.median(travel):.2f} m, this episode {travel[w]:.2f} m", flush=True)
    print("episode", row, {k: round(1000 * float(err[k][w]), 1) for k in err}, "mm", flush=True)

    a = g1_pose_adapter()
    frames = np.arange(0, steps + 1, round(1 / FPS / dt))
    bodies = a.scene.bodies
    statics = list(a.scene.statics)
    meshes = [*bodies, *(mesh for mesh, _ in statics)]
    out: dict = {f"v{j}": m.arrays()[0] for j, m in enumerate(meshes)}
    out |= {f"f{j}": m.arrays()[1] for j, m in enumerate(meshes)}
    out["color"] = np.array([m.color[:3] for m in meshes], np.float32)
    out["moving"] = len(bodies)
    out["static_pose"] = np.array([q for _, q in statics], np.float32).reshape(-1, 7)

    gt = truth[w]
    gt_xy = gt[:, :2].numpy()
    # The camera follows the recorded pelvis, smoothed over 1 s, from the NRDF's follow offset, farther.
    (follow,) = a.cameras
    k = round(1 / dt)
    padded = np.pad(gt_xy, ((k // 2, k // 2), (0, 0)), mode="edge")
    smooth = np.stack([np.convolve(padded[:, i], np.ones(k) / k, mode="valid")[: steps + 1]
                       for i in (0, 1)], 1)
    target = np.c_[smooth[frames] + follow.look_offset[:2], np.full(len(frames), follow.look_offset[2])]
    eye = target + 1.3 * np.array(follow.eye_offset)
    reach = max(float(np.abs(runs[key][w][:, :2].numpy() - gt_xy[0]).max()) for key, *_ in MODELS)

    poses, colors, captions, labels, paths = [], [], [], [], []
    for key, _, label, colour in MODELS:
        pred = runs[key][w]
        poses.append([a(gt[frames]).numpy(), a(pred[frames]).numpy()])
        tint = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        colors.append([SOLID, tint])
        paths.append([np.c_[s[:, :2].numpy(), np.full(steps + 1, z)] for s, z in ((gt, 0.004), (pred, 0.006))])
        drift = (pred[:, :3] - gt[:, :3]).norm(dim=-1).numpy()
        labels.append(f"{label}  (mean error {100 * err[key][w]:.1f} cm; median {100 * np.median(err[key]):.1f} cm)")
        captions.append([f"t = {f * dt:5.2f} s   base position error {100 * drift[f]:.1f} cm" for f in frames])
    out |= {
        "poses": np.array(poses, np.float32),  # [panel, copy (MuJoCo, model), frame, body, 7]
        "copy_color": np.array(colors, np.float32),
        "copy_opacity": np.array([[1.0, 0.45]] * len(MODELS), np.float32),
        "paths": np.array(paths, np.float32),
        "path_width": 0.03,
        "eye": np.repeat(eye[None], len(MODELS), 0),
        "target": np.repeat(target[None], len(MODELS), 0),
        "label": np.array(labels),
        "caption": np.array(captions),
        "legend_name": np.array(["MuJoCo (recorded)", *(m[2].split(":")[0] for m in MODELS)]),
        "legend_color": np.array([SEEN, *(c[1] for c in colors)], np.float32),
        "ground_z": 0.0,
        "ground_size": 2 * reach + 20.0,
        "fps": FPS, "speed": 1.0,
    }
    path = HERE / "scene.npz"
    np.savez_compressed(path, **out)
    (HERE / "scene_start.json").write_text(json.dumps(
        {"episode": row, "family": args.family, "searched": int(rows.numel()),
         "travel_m": float(travel[w]),
         "mean_position_error_m": {k: float(err[k][w]) for k in err},
         "median_mean_position_error_m": {k: float(np.median(err[k])) for k in err}}, indent=1))
    print(f"{len(frames)} frames, {len(bodies)} moving and {len(statics)} fixed meshes; wrote {path}")


if __name__ == "__main__":
    main()
