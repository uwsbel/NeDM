"""Render one random test shot per ball model (3T, 3M, 1T, 1M) as a 2x2 video.

Each panel is one model on its own randomly chosen test shot: the model's free rollout from the
shot's first state (the coloured ball) and the recorded Chrono trajectory (the grey ball), drawn
with the batch renderer (Newton's Warp ray tracer) in the ball scene: floor at z = 0, wall at
x = 5 m. Rollouts as in horizon_eval.py; the 1T and 1M are the unified-loss runs (option C).

Usage: python reproduce/ball_1t_fair/render_shots.py reproduce/videos/ball_4models_random_shots.mp4 [--seed 0] [--size 480] [--fps 25]
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core_t import CoreOnlyNet  # noqa: E402
from mlp import load_mlp_bundle  # noqa: E402
from one_t import OneTransformerNet  # noqa: E402

import nrdlab.tasks.contact_nrd  # noqa: E402,F401
from nrdlab.data.resolve import open_dataset  # noqa: E402
from nrdlab.models.contact_metrics import channel_index  # noqa: E402
from nrdlab.models.contact_train import contact_data  # noqa: E402
from nrdlab.models.resolve import load_model  # noqa: E402
from nrdlab.render import terrain  # noqa: E402
from nrdlab.render.batch import BatchRenderer  # noqa: E402
from nrdlab.render.cameras import LookAt  # noqa: E402
from nrdlab.render.nrdf_scene import box_mesh  # noqa: E402
from nrdlab.render.scene import MeshBody, Scene  # noqa: E402
from nrdlab.render.video import write_video  # noqa: E402

import trimesh  # noqa: E402

CASE = "bouncing_ball"
RUNS = Path(os.environ["NRDLAB_DATA"]) / "runs" / "ContactNRD-Ball"
ONE_T = RUNS / "train-model-1t-unified/2026-11-17_22-34-26_ball_1t_unified_s61/checkpoints/best.pt"
M1 = RUNS / "train-model-1m-unified/2026-11-17_22-31-35_ball_1m_unified_s61/checkpoints/best.pt"
M3 = RUNS / "train-model-3m/2026-11-10_23-31-22_ball_3m_s61/checkpoints/best.pt"

# key, panel title, colour (0-1)
MODELS = [
    ("3t", "3T: 3 networks, transformer", (0.165, 0.471, 0.839)),
    ("3m", "3M: 3 networks, MLP", (0.165, 0.471, 0.839)),
    ("1t", "1T: 1 network, transformer (unified loss)", (0.922, 0.408, 0.204)),
    ("1m", "1M: 1 network, MLP (unified loss)", (0.922, 0.408, 0.204)),
]
TRUTH_COLOUR = (0.62, 0.62, 0.60)
RADIUS = 0.1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--fps", type=float, default=25.0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    dev = torch.device(args.device)

    host = load_model(f"contact_nrd/{CASE}/seed61", system=CASE, device=dev, allow_failed=True)
    nets = {
        "3t": host.net.eval(),
        "3m": load_mlp_bundle(str(M3), ("core", "collision", "contact"), dev).net.eval(),
        "1t": OneTransformerNet(load_model(ONE_T, system=CASE, device=dev, allow_failed=True),
                                host.net).to(dev).eval(),
        "1m": CoreOnlyNet(load_mlp_bundle(str(M1), ("core",), dev).net).to(dev).eval(),
    }
    ds = open_dataset("contact_nrd_test", CASE)
    data = contact_data(ds, ds.provenance["system"], model_step_s=host.net.dt, device=dev,
                        padded_rows=(ds.provenance.get("read_in_place") or {}).get("padded_rows"))
    system = data["system"]
    stride, target, dt = data["stride"], data["target_step"], data["dt"]
    tb = system["target_body"]
    pos_c = channel_index(system, system["bodies"][tb]["name"], "position")
    n_shots = len(data["splits"])
    shots = np.random.default_rng(args.seed).choice(n_shots, size=len(MODELS), replace=False)

    paths = {}  # key -> (shot, pred [T+1, 3], truth [T+1, 3])
    with torch.no_grad():
        for (key, _, _), shot in zip(MODELS, shots):
            net = nets[key]
            tslot = net.moving.index(tb)
            ids = torch.tensor([int(shot)], device=dev)
            truth = data["states"][ids][:, ::stride][:, : target + 1]
            acts = data["actions"][ids][:, ::stride][:, :target]
            pred = net.rollout(truth[:, 0], acts)
            pp = pred[0, :, tslot, pos_c].double().cpu().numpy()
            tt = truth[0, :, tslot, pos_c].double().cpu().numpy()
            paths[key] = (int(shot), pp, tt)
            err = np.linalg.norm(pp - tt, axis=-1)
            print(f"{key}: shot {shot}, position channels {len(pos_c)}, error at 1.7 s "
                  f"{1000 * err[-1]:.2f} mm, max |pred| {np.abs(pp).max():.1f} m", flush=True)

    def xyz(v: np.ndarray) -> np.ndarray:
        """Position channels to world (x, y, z): the ball lives in the x-z plane."""
        if v.shape[-1] == 3:
            return v
        if v.shape[-1] == 2:
            return np.stack([v[..., 0], np.zeros_like(v[..., 0]), v[..., 1]], -1)
        raise ValueError(f"unexpected position width {v.shape[-1]}")

    # The scene: the two balls and their trails; a floor slab (not an infinite ground, so a
    # ball that falls through it stays in view) and the wall at x = 5 m.
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=RADIUS)
    v, f = np.asarray(sphere.vertices, np.float32), np.asarray(sphere.faces, np.int32)
    dot = trimesh.creation.icosphere(subdivisions=1, radius=0.035)
    dv, df = np.asarray(dot.vertices, np.float32), np.asarray(dot.faces, np.int32)
    fv, ff = box_mesh((2.5, 0.0, -0.05), (4.0, 1.2, 0.05))
    wv, wf = box_mesh((5.1, 0.0, 3.0), (0.1, 1.2, 3.0))
    cam = LookAt(eye=(2.4, -11.0, 4.2), target=(2.4, 0.0, 2.2))
    hidden = np.array([0.0, 0.0, -1.0e4], np.float32)
    frames_per_model = {}
    for key, title, colour in MODELS:
        shot, pp, tt = paths[key]
        P, Tr = xyz(pp).astype(np.float32), xyz(tt).astype(np.float32)
        P = np.clip(np.nan_to_num(P, nan=-1e4), -1e4, 1e4)
        n = len(P)
        bodies = [MeshBody("pred", vertices=v, faces=f, color=colour),
                  MeshBody("truth", vertices=v, faces=f, color=TRUTH_COLOUR)]
        bodies += [MeshBody(f"pt{k}", vertices=dv, faces=df, color=colour) for k in range(n)]
        bodies += [MeshBody(f"tt{k}", vertices=dv, faces=df, color=TRUTH_COLOUR) for k in range(n)]
        sc = Scene.from_meshes(bodies).with_ground(None)
        sc.add_static_mesh(MeshBody("floor", vertices=fv, faces=ff, color=(0.55, 0.52, 0.47)))
        sc.add_static_mesh(MeshBody("wall", vertices=wv, faces=wf, color=(0.80, 0.78, 0.74)))
        q = np.zeros((n, 2 + 2 * n, 7), np.float32)
        q[:, :, 3] = 1.0
        q[:, 0, :3], q[:, 1, :3] = P, Tr
        for t in range(n):  # the trail: every earlier step shown, later ones hidden
            q[t, 2:2 + n, :3] = np.where((np.arange(n) <= t)[:, None], P, hidden)
            q[t, 2 + n:, :3] = np.where((np.arange(n) <= t)[:, None], Tr, hidden)
        r = BatchRenderer(sc, n, backend="newton", width=args.size, height=args.size * 3 // 4,
                          cameras=(cam,), device="cuda:0", fov_deg=40.0)
        r.update(torch.from_numpy(q))
        rgb = r.render().rgb[:, 0].cpu().numpy().copy()  # (T, H, W, 3)
        r.close()
        err = np.linalg.norm(pp - tt, axis=-1)
        frames_per_model[key] = (rgb, title, shot, err, pp[:, -1])

    # Tile 2x2 with captions.
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
        small = ImageFont.truetype("DejaVuSans.ttf", 13)
    except OSError:
        font = small = ImageFont.load_default()
    T = len(next(iter(frames_per_model.values()))[0])
    out = []
    for t in range(T):
        tiles = []
        for key, title, colour in MODELS:
            rgb, title, shot, err, pz = frames_per_model[key]
            im = Image.fromarray(rgb[t])
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, im.width, 46], fill=(255, 255, 255))
            d.text((10, 4), title, fill=(11, 11, 11), font=font)
            e = err[t]
            et = f"{1000 * e:.2f} mm" if e < 1 else f"{e:.2f} m"
            d.text((10, 26), f"test shot {shot}   t = {t * dt:.2f} s   error {et}",
                   fill=(82, 81, 78), font=small)
            if pz[t] < 0:
                d.text((10, im.height - 24), f"model ball {-pz[t]:.2f} m below the floor",
                       fill=(163, 73, 42), font=font)
            d.ellipse([im.width - 190, 10, im.width - 178, 22],
                      fill=tuple(int(255 * c) for c in colour))
            d.text((im.width - 172, 8), "model", fill=(82, 81, 78), font=small)
            d.ellipse([im.width - 110, 10, im.width - 98, 22],
                      fill=tuple(int(255 * c) for c in TRUTH_COLOUR))
            d.text((im.width - 92, 8), "Chrono", fill=(82, 81, 78), font=small)
            tiles.append(np.asarray(im))
        top = np.concatenate(tiles[:2], 1)
        bottom = np.concatenate(tiles[2:], 1)
        gap = np.full((4, top.shape[1], 3), 255, np.uint8)
        out.append(np.concatenate([top, gap, bottom], 0))
    out += [out[-1]] * int(args.fps)  # hold the last frame for a second
    path = write_video(args.out, np.stack(out), fps=args.fps)
    print("wrote", path, f"({len(out)} frames at {args.fps:g} fps; model step {dt:g} s, "
          f"{dt * args.fps:.2f}x real time)")


if __name__ == "__main__":
    main()
