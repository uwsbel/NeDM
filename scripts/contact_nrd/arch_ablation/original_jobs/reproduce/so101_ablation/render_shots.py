"""One representative test shot per SO101 ablation model, as a 2x2 video: the 3-network models
(3T, 3M) on top, the 1-network ones (the 1T trained with the unified loss, the 1M with the unified
loss and the 3T's linear path) below.

Representative: the official test's error (free_metrics' target_pos_m: the T's position error at
min(target step, the shot's last step), free rollout from the first state with the recorded
commands). Among the shots within +-10% of the model's median of that error, the one whose
recorded T moves the most, so that the push is visible.

Each panel draws the model's rollout (arm and T) with the SO101 NRDF's scene, and the recorded
T as a slightly shrunken grey ghost: where the model is right the ghost hides inside its T.

The 3M has three trunks (train.py's --mlp: flat, shrink, encoder). --mlp chooses which run is
drawn; without it, the newest finished 3M run. --unfinished also takes a 3M run that is still
training: the best check's weights in its state.pt (the update is printed, not drawn).

Usage: python reproduce/so101_ablation/render_shots.py reproduce/videos/so101_ablation_representative.mp4 [--mlp encoder] [--unfinished] [--size 480] [--fps 25]
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "reproduce/so101_ablation"))
from train import CASE, TASK, VERB  # noqa: E402

import nets  # noqa: E402

import nrdlab.tasks.contact_nrd  # noqa: E402,F401
from nrdlab.data.resolve import open_dataset  # noqa: E402
from nrdlab.models.contact_metrics import channel_index, quat_angle  # noqa: E402
from nrdlab.models.contact_train import contact_data  # noqa: E402
from nrdlab.models.resolve import load_model  # noqa: E402
from nrdlab.render.batch import BatchRenderer  # noqa: E402
from nrdlab.render.cameras import LookAt  # noqa: E402
from nrdlab.render.scene import MeshBody, Scene  # noqa: E402
from nrdlab.render.video import write_video  # noqa: E402
from nrdlab.tasks.so101.poses import so101_pose_adapter  # noqa: E402
from nrdlab.utils.runs import find_runs  # noqa: E402

RELEASED = "so101/rot_sc8_s61"
MODELS = [  # key, title, T colour (0-1)
    ("3t", "3T: 3 networks, transformer", (0.165, 0.471, 0.839)),
    ("3m", "3M: 3 networks, MLP", (0.165, 0.471, 0.839)),
    ("1t_unified", "1T: 1 network, transformer", (0.922, 0.408, 0.204)),
    ("1m_unified_lin", "1M: 1 network, MLP, linear path", (0.922, 0.408, 0.204)),
]
LAYOUT = [["3t", "3m"], ["1t_unified", "1m_unified_lin"]]
THREE_M_TITLES = {
    "flat": "3M: 3 networks, MLP",
    "shrink": "3M: 3 networks, MLP, shrunk tokens",
    "encoder": "3M: 3 networks, MLPEncoder",
}
GHOST = (0.55, 0.55, 0.53)
SHRINK = 0.96


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--size", type=int, default=480)
    p.add_argument("--fps", type=float, default=25.0)
    p.add_argument("--mlp", choices=tuple(THREE_M_TITLES), default=None,
                   help="the 3M's trunk (train.py --mlp); default: the newest finished 3M run")
    p.add_argument("--unfinished", action="store_true",
                   help="also a 3M run still training: its state.pt's best check")
    args = p.parse_args()
    dev = torch.device("cuda:0")

    released = load_model(RELEASED, system=CASE, device=dev, allow_failed=True)
    models = {"3t": released.net.eval()}
    done = [(r, torch.load(r.checkpoints / "best.pt", map_location=dev, weights_only=False))
            for r in find_runs(TASK, VERB) if r.is_done]
    partial = {}  # run name -> the update of the best check drawn
    for r in find_runs(TASK, VERB) if args.unfinished else []:
        state_file = r.checkpoints / "state.pt"
        if r.is_done or not state_file.exists():
            continue
        cfg = json.loads((r.root / "manifest.json").read_text())
        if cfg.get("arch") != "3m":
            continue
        state = torch.load(state_file, map_location=dev, weights_only=True)
        if state.get("best") is None:
            continue
        check = next(h for h in state["history"] if h.get("kind") == "check"
                     and h["epoch"] == state["best"]["epoch"])
        partial[r.root.name] = int(check["update"])
        done.append((r, {"config": cfg, "state_dict": state["best"]["state"]}))
    # The 3M runs by trunk (a run from before --mlp is flat); find_runs is oldest first.
    three_m = {s["config"]["sizes"].get("mlp", "flat"): r
               for r, s in done if s["config"]["arch"] == "3m"}
    if not three_m:
        raise SystemExit("no finished 3M run")
    mlp = args.mlp or list(three_m)[-1]
    if mlp not in three_m:
        raise SystemExit(f"no finished 3M run with --mlp {mlp} (finished: {', '.join(three_m)})")
    print(f"3M: {three_m[mlp].root.name}", flush=True)
    titles = {"3m": THREE_M_TITLES[mlp]}
    if three_m[mlp].root.name in partial:
        print(f"3M still training: the check at update {partial[three_m[mlp].root.name]}", flush=True)
    for run, saved in done:
        cfg = saved["config"]
        if cfg["arch"] == "3m" and run is not three_m[mlp]:
            continue
        h = copy.deepcopy(released)
        if cfg["arch"].startswith("1"):
            one = nets.build_one(cfg["sizes"], cfg["history"], cfg["state_dim"],
                                 cfg["action_dim"]).to(dev)
            one.load_state_dict(saved["state_dict"])
            h.net = nets.fair.OneTransformerNet(one.eval(), h.net).to(dev)
        else:
            nets.use_mlp_trunks(h.net, cfg["sizes"]["networks"])
            h.load_state_dict(saved["state_dict"])
        key = (cfg["arch"] + ("_unified" if cfg.get("loss") == "unified" else "")
               + ("_lin" if cfg["sizes"].get("linear") else ""))
        assert key not in models, f"two finished runs for {key}"
        models[key] = h.net.eval()

    ds = open_dataset("contact_nrd_test", CASE)
    data = contact_data(ds, ds.provenance["system"], model_step_s=released.net.dt, device=dev,
                        padded_rows=(ds.provenance.get("read_in_place") or {}).get("padded_rows"))
    system = data["system"]
    stride, target, dt = data["stride"], data["target_step"], data["dt"]
    tb = system["target_body"]
    tname = system["bodies"][tb]["name"]
    pos_c = channel_index(system, tname, "position")
    moving = [b for b in system["bodies"] if b["moving"]]
    widths = [len(b["channel_names"]) if "channel_names" in b else int(b["state_dim"])
              for b in moving]
    n_shots = len(data["splits"])
    ends = np.array([min(target, (int(n) - 1) // stride) for n in data["lengths"].tolist()])

    # Every model's rollout of every shot; keep the target-time error and the flat states.
    chosen = {}
    for key, _, _ in MODELS:
        net = models[key]
        tslot = net.moving.index(tb)
        errs, disp = np.zeros(n_shots), np.zeros(n_shots)
        with torch.no_grad():
            for b0 in range(0, n_shots, 125):
                ids = torch.arange(b0, min(n_shots, b0 + 125), device=dev)
                truth = data["states"][ids][:, ::stride][:, : target + 1]
                acts = data["actions"][ids][:, ::stride][:, :target]
                pred = net.rollout(truth[:, 0], acts)
                pe = (pred[:, :, tslot, pos_c] - truth[:, :, tslot, pos_c]).norm(dim=-1).cpu()
                td = (truth[:, :, tslot, pos_c] - truth[:, :1, tslot, pos_c]).norm(dim=-1).cpu()
                for r, i in enumerate(ids.tolist()):
                    errs[i] = float(pe[r, ends[i]])
                    disp[i] = float(td[r, ends[i]])
        med = np.median(errs)
        near = np.nonzero(np.abs(errs - med) <= 0.1 * med)[0]
        shot = int(near[np.argmax(disp[near])])
        ids = torch.tensor([shot], device=dev)
        with torch.no_grad():
            truth = data["states"][ids][:, ::stride][:, : ends[shot] + 1]
            acts = data["actions"][ids][:, ::stride][:, : ends[shot]]
            pred = net.rollout(truth[:, 0], acts)

        def flat(x):  # [T, D, smax] -> [T, 23] in the spec's order (arm, then T)
            order = [net.moving.index(system["bodies"].index(b)) for b in moving]
            return torch.cat([x[:, s, :w] for s, w in zip(order, widths)], -1)

        perr = (pred[0, :, tslot, pos_c] - truth[0, :, tslot, pos_c]).norm(dim=-1).cpu().numpy()
        quat_c = channel_index(system, tname, "quaternion")
        aerr = quat_angle(pred[0, :, tslot, quat_c], truth[0, :, tslot, quat_c]).cpu().numpy()
        chosen[key] = dict(shot=shot, median=med, err=errs[shot], disp=disp[shot],
                           pred=flat(pred[0]).float().cpu(), truth=flat(truth[0]).float().cpu(),
                           perr=perr, aerr=aerr)
        print(f"{key}: median target error {1000 * med:.2f} mm; shot {shot}: "
              f"{1000 * errs[shot]:.2f} mm, T moved {100 * disp[shot]:.1f} cm, "
              f"{ends[shot]} steps", flush=True)

    # The scene: the adapter's bodies, then grey shrunken copies of the T's boxes for the record.
    adapter = so101_pose_adapter()
    base = adapter.scene
    t_names = [n for n in base.body_names if n.startswith("tshape")]
    t_idx = [base.body_names.index(n) for n in t_names]
    cam = adapter.cameras
    frames = {}
    for key, _, colour in MODELS:
        c = chosen[key]
        bodies = [copy.copy(b) for b in base.bodies]
        for i in t_idx:
            bodies[i] = MeshBody(bodies[i].name, vertices=bodies[i].vertices,
                                 faces=bodies[i].faces, color=colour)
        ghosts = [MeshBody(f"truth_{base.bodies[i].name}",
                           vertices=np.asarray(base.bodies[i].vertices) * SHRINK,
                           faces=base.bodies[i].faces, color=GHOST) for i in t_idx]
        sc = Scene.from_meshes(bodies + ghosts)
        sc.statics = list(base.statics)
        sc.ground = base.ground
        qp = adapter(c["pred"])  # (T, 8, 7)
        qt = adapter(c["truth"])
        q = torch.cat([qp, qt[:, t_idx]], 1)
        centre = c["truth"][:, 10:13].mean(0).tolist()  # the recorded T's mean position
        zoom = LookAt(eye=(centre[0], centre[1] - 0.06, centre[2] + 0.36),
                      target=(centre[0], centre[1], centre[2]))
        views = []
        for rig, hide_arm in ((tuple(cam), False), ((zoom,), True)):
            qq = q.clone()
            if hide_arm:  # the close-up shows only the Ts: the arm would block the view
                arm = [i for i, n in enumerate(base.body_names) if not n.startswith("tshape")]
                qq[:, arm, :3] = torch.tensor([0.0, 0.0, -100.0])
            r = BatchRenderer(sc, len(q), backend="newton", width=args.size,
                              height=args.size * 3 // 4, cameras=rig, device="cuda:0")
            r.update(qq)
            views.append(r.render().rgb[:, 0].cpu().numpy().copy())
            r.close()
        frames[key] = np.concatenate([views[0], np.full_like(views[0][:, :, :2], 255),
                                      views[1]], 2)

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
        small = ImageFont.truetype("DejaVuSans.ttf", 13)
    except OSError:
        font = small = ImageFont.load_default()
    T = max(len(f) for f in frames.values())
    out = []
    for t in range(T):
        tiles = []
        for key, title, colour in MODELS:
            c, f = chosen[key], frames[key]
            k = min(t, len(f) - 1)
            im = Image.fromarray(f[k])
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, im.width, 64], fill=(255, 255, 255))
            d.text((10, 4), titles.get(key, title), fill=(11, 11, 11), font=font)
            d.text((10, 25), f"test shot {c['shot']}  (median-error shot: {1000 * c['err']:.1f} mm"
                   f" at its end; model median {1000 * c['median']:.1f} mm)",
                   fill=(82, 81, 78), font=small)
            done = " (end)" if t >= len(f) - 1 else ""
            d.text((im.width // 2 + 10, 70), "close-up of the T from above (arm hidden)",
                   fill=(82, 81, 78), font=small)
            d.text((10, 44), f"t = {k * dt:.2f} s{done}   T error {1000 * c['perr'][k]:.1f} mm, "
                   f"{np.degrees(c['aerr'][k]):.1f} deg", fill=(82, 81, 78), font=small)
            x0 = im.width - 210
            d.rectangle([x0, im.height - 26, x0 + 12, im.height - 14],
                        fill=tuple(int(255 * v) for v in colour))
            d.text((x0 + 18, im.height - 28), "model T", fill=(82, 81, 78), font=small)
            d.rectangle([x0 + 95, im.height - 26, x0 + 107, im.height - 14],
                        fill=tuple(int(255 * v) for v in GHOST))
            d.text((x0 + 113, im.height - 28), "Chrono T", fill=(82, 81, 78), font=small)
            tiles.append(np.asarray(im))
        by_key = dict(zip([m[0] for m in MODELS], tiles))
        gap_v = np.full((tiles[0].shape[0], 4, 3), 255, np.uint8)
        rows = []
        for keys in LAYOUT:
            row = [by_key[k] if k else np.full_like(tiles[0], 255) for k in keys]
            parts = [row[0]]
            for tile in row[1:]:
                parts += [gap_v, tile]
            rows.append(np.concatenate(parts, 1))
        gap_h = np.full((4, rows[0].shape[1], 3), 255, np.uint8)
        out.append(np.concatenate([rows[0], gap_h, rows[1]], 0))
    out += [out[-1]] * int(args.fps)
    path = write_video(args.out, np.stack(out), fps=args.fps)
    print("wrote", path, f"({len(out)} frames at {args.fps:g} fps, {dt * args.fps:.2f}x real time)")


if __name__ == "__main__":
    main()
