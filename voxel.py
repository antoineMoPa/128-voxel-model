"""Single-image surface reconstruction. Run with --help for commands."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from urllib.request import urlopen
from urllib.error import HTTPError

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from numba import njit
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader


def conv(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.GroupNorm(16, cout), nn.SiLU()
    )


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            conv(width, width),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(16, width),
        )
        nn.init.constant_(self.layers[-1].weight, 0.1)

    def forward(self, x):
        return F.silu(x + self.layers(x))


class VoxelNet(nn.Module):
    """RGB in [0,1] to occupancy logits and conditional RGBA logits."""

    def __init__(self):
        super().__init__()
        widths = [48, 96, 192, 384, 512, 768]
        self.stem = conv(3, widths[0])
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for a, b, n in zip(widths, widths[1:], [1, 1, 2, 2, 2]):
            self.encoder.append(nn.Sequential(conv(a, b, 2), *[Residual(b) for _ in range(n)]))
            self.decoder.append(nn.Sequential(conv(a + b, a), Residual(a)))
        # Each depth bin has its own logit at every pixel.
        self.head = nn.Conv2d(widths[0], 128, 1)
        nn.init.constant_(self.head.bias, -2.5)

        self.material = nn.Conv2d(widths[0] + 3, 128 * 4, 1)
        nn.init.normal_(self.material.weight, std=0.01)
        with torch.no_grad():
            self.material.bias.view(128, 4)[:, :3].zero_()
            self.material.bias.view(128, 4)[:, 3].fill_(4.0)

    def forward(self, image, cells=None):
        x = self.stem(image * 2 - 1)
        skips = []
        for stage in self.encoder:
            skips.append(x)
            x = stage(x)
        for stage, skip in zip(reversed(self.decoder), reversed(skips)):
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = stage(torch.cat((x, skip), dim=1))
        # Train color only at sampled occupied cells. Each depth gets its own RGBA.
        rgb = image.permute(0, 2, 3, 1)
        material = self.material(torch.cat([x, image.to(x.dtype)], 1))
        material = material.permute(0, 2, 3, 1).reshape(len(x), 128, 128, 128, 4)
        if cells is not None:
            b = torch.arange(len(x), device=x.device)[:, None]
            y, u, z = cells // 16384, (cells // 128) % 128, cells % 128
            material = material[b, y, u, z]
            rgb = rgb[b, y, u]
        else:
            rgb = rgb.unsqueeze(-2)
        # Learn a correction to the observed color, including for hidden surfaces.
        base = torch.logit((rgb * 1.23).clamp(0.09, 0.91))
        rgba = torch.cat((material[..., :3].float() + base, material[..., 3:].float()), -1)
        return self.head(x), rgba


ROOT = Path("data-rgba")


def candidates(cache, catalog):
    with io.TextIOWrapper(urlopen(catalog, timeout=120), encoding="utf8") as f:
        hashes = {r["file_identifier"].split("/")[-1]: r["sha256"] for r in csv.DictReader(f)}
    rows = []
    for p in sorted((cache / "annotations").glob("*/*.json.gz")):
        with gzip.open(p) as f:
            for uid, info in json.load(f).items():
                size = info["archives"]["glb"]["size"]
                if uid not in hashes or not size or size > 2**21 or info["faceCount"] > 30000:
                    continue
                if info["license"] not in ("by", "cc0"):
                    continue
                url = f"https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/{p.name[:7]}/{uid}.glb"
                rows.append(dict(uid=uid, sha256=hashes[uid], url=url, **info))
    random.Random(128).shuffle(rows)
    rows.sort(key=lambda r: not (cache / (r["uid"] + ".glb")).exists())
    return list({r["sha256"]: r for r in reversed(rows)}.values())[::-1]


def fetch(row):
    for attempt in range(4):
        try:
            with urlopen(row["url"], timeout=35) as f:
                return f.read(2**21 + 1)
        except HTTPError as e:
            if e.code == 429:
                time.sleep(max(30, int(e.headers.get("Retry-After", "60"))))
            elif e.code < 500:
                raise
        except OSError:
            pass
        time.sleep(2**attempt)
    raise RuntimeError("download failed")


def material_data(scene):
    """Pack vertex factors, tiled UVs and a bounded texture bank for each GLB."""
    parts = [m for m in scene.dump() if hasattr(m, "faces") and len(m.faces)]
    triangles, colors, coords, indices = [], [], [], []
    textures = {}
    for m in parts:
        v = m.visual
        mat = getattr(v, "material", None)
        tex = getattr(mat, "baseColorTexture", None)
        uv = getattr(v, "uv", None)
        if tex is not None and uv is not None:
            textures.setdefault(id(tex), tex)
    side = max(8, min(256, int(320 / math.sqrt(max(1, len(textures))))))
    bank = [np.full((side, side, 4), 255, np.uint8)]
    slots = {}
    for key, tex in textures.items():
        slots[key] = len(bank)
        bank.append(np.asarray(tex.resize((side, side), Image.Resampling.BILINEAR).convert("RGBA")))
    if not textures:
        bank = [bank[0][:1, :1]]
    for m in parts:
        v = m.visual
        mat = getattr(v, "material", None)
        tex = getattr(mat, "baseColorTexture", None)
        uv = getattr(v, "uv", None)
        slot = slots.get(id(tex), 0) if uv is not None else 0
        mode = getattr(mat, "alphaMode", None)
        # Negative slot codes ignore texture alpha for opaque glTF materials.
        indices.append(
            np.full(len(m.faces), slot if mode in ("BLEND", "MASK") else -slot - 1, np.int32)
        )
        factor = getattr(mat, "baseColorFactor", None)
        base = np.ones((len(m.vertices), 4), np.float32)
        if factor is not None:
            base *= np.asarray(factor) / 255.0
        vc = (
            v.vertex_colors
            if v.kind == "vertex"
            else getattr(v, "vertex_attributes", {}).get("color")
        )
        if vc is not None:
            base[:, : vc.shape[1]] *= vc / 255.0
        if mode not in ("BLEND", "MASK"):
            base[:, 3] = 1
        base[:, :3] = np.clip(base[:, :3], 0, 1) ** (1 / 2.2)
        colors.append((base[m.faces] * 255).round().astype(np.uint8))
        coords.append(uv[m.faces] if slot else np.zeros((len(m.faces), 3, 2)))
        triangles.append(m.triangles)
    tri = np.concatenate(triangles).reshape(-1, 3)
    tri -= (tri.min(0) + tri.max(0)) / 2
    radius = np.linalg.norm(tri, axis=1).max()
    if not np.isfinite(radius) or radius == 0:
        raise ValueError("degenerate")
    return dict(
        tri=(tri * (31000 / radius)).round().astype("<i2"),
        colors=np.concatenate(colors),
        uv=np.nan_to_num(np.concatenate(coords)).clip(-1000, 1000).astype(np.float32),
        slots=np.concatenate(indices),
        bank=np.stack(bank),
    )


def prepare(row, cache):
    import trimesh

    uid = row["uid"]
    dest = ROOT / (uid + ".npz")
    if dest.exists():
        return True
    try:
        src = cache / (uid + ".glb")
        raw = src.read_bytes() if src.exists() else fetch(row)
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError("hash mismatch")
        scene = trimesh.load_scene(io.BytesIO(raw), file_type="glb", process=False, resolver=None)
        arrays = material_data(scene)
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as out:
            np.savez_compressed(out, **arrays)
        tmp.replace(dest)
        return True
    except Exception as e:
        print("material failure", uid, type(e).__name__, str(e)[:80], flush=True)
        return False


def build_data(args):
    ROOT.mkdir(exist_ok=True)
    source = [json.loads(l) for l in Path("data/objects.jsonl").read_text().splitlines()]
    assert len(source) == 20000
    lookup = {r["uid"]: r for r in candidates(args.cache, args.catalog)}
    manifest = ROOT / "objects.jsonl"
    seen = set(objects()) if manifest.exists() else set()
    pending = [r for r in source if r["uid"] not in seen]
    with ThreadPoolExecutor(args.workers) as pool, manifest.open("a") as out:
        for i in range(0, len(pending), 32):
            if shutil.disk_usage(ROOT).free < 4e9:
                raise RuntimeError("disk reserve reached")
            batch = pending[i : i + 32]
            jobs = [lookup[r["uid"]] for r in batch]
            for row, ok in zip(batch, pool.map(partial(prepare, cache=args.cache), jobs)):
                if not ok:
                    # Never move a training object into the fixed validation set.
                    if len(seen) < 128:
                        raise RuntimeError("validation material missing")
                    continue
                print(json.dumps(row), file=out, flush=True)
                seen.add(row["uid"])
            print(time.ctime(), len(seen), flush=True)


@njit(cache=True)
def render(points, grid, image, colors, uv, slots, bank):
    """Orthographic shading and triangle rasterization along all three axes."""
    depth = np.zeros((128, 128), np.float32)
    u = np.empty(3, np.float32)
    v = np.empty(3, np.float32)
    n = np.empty(3, np.float32)
    p = np.empty(3, np.int32)
    for f in range(0, len(points), 3):
        a, b, c = points[f], points[f + 1], points[f + 2]
        for j in range(3):
            u[j], v[j] = b[j] - a[j], c[j] - a[j]
        for j in range(3):
            x, y = (j + 1) % 3, (j + 2) % 3
            n[j] = u[x] * v[y] - u[y] * v[x]
        length = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2)
        if length < 1e-7:
            continue
        light = (-0.38 * n[0] - 0.48 * n[1] + 0.78 * n[2]) * (-1 if n[2] < 0 else 1) / length
        gray = int(65 + 175 * max(light, 0.0))
        face = f // 3
        code = slots[face]
        slot = code if code >= 0 else -code - 1
        size = bank.shape[1]
        for z in range(3):
            if abs(n[z]) < 1e-7:
                continue
            x, y = (z + 1) % 3, (z + 2) % 3
            x0, x1 = math.ceil(min(a[x], b[x], c[x]) - 0.5), int(max(a[x], b[x], c[x]) - 0.5)
            y0, y1 = math.ceil(min(a[y], b[y], c[y]) - 0.5), int(max(a[y], b[y], c[y]) - 0.5)
            inv = np.float32(1 / n[z])
            for j in range(max(y0, 0), min(y1, 127) + 1):
                dy = np.float32(j + 0.5 - a[y])
                for i in range(max(x0, 0), min(x1, 127) + 1):
                    dx = np.float32(i + 0.5 - a[x])
                    s, t = (dx * v[y] - dy * v[x]) * inv, (dy * u[x] - dx * u[y]) * inv
                    if s < 0 or t < 0 or s + t > 1:
                        continue
                    d = a[z] + s * u[z] + t * v[z]
                    if 0 <= d < 128:
                        p[x], p[y], p[z] = i, j, int(d)
                        w = 1 - s - t
                        tx = (
                            int(
                                ((uv[face, 0, 0] * w + uv[face, 1, 0] * s + uv[face, 2, 0] * t) % 1)
                                * size
                            )
                            % size
                        )
                        ty = (
                            size
                            - 1
                            - int(
                                ((uv[face, 0, 1] * w + uv[face, 1, 1] * s + uv[face, 2, 1] * t) % 1)
                                * size
                            )
                            % size
                        )
                        texel = bank[slot, ty, tx]
                        alpha = (
                            255
                            if code < 0
                            else int(
                                (
                                    colors[face, 0, 3] * w
                                    + colors[face, 1, 3] * s
                                    + colors[face, 2, 3] * t
                                )
                                * texel[3]
                                / 255
                                + 0.5
                            )
                        )
                        if alpha < 1:
                            continue
                        visible = z == 2 and d > depth[j, i]
                        if visible:
                            depth[j, i] = d
                        grid[p[1], p[0], p[2], 3] = alpha
                        for ch in range(3):
                            value = (
                                (
                                    colors[face, 0, ch] * w
                                    + colors[face, 1, ch] * s
                                    + colors[face, 2, ch] * t
                                )
                                * texel[ch]
                                / 255
                            )
                            grid[p[1], p[0], p[2], ch] = int(value + 0.5)
                            if visible:
                                image[j, i, ch] = max(
                                    1, int(value * (gray / 255) * alpha / 255 + 0.5)
                                )


def view_seed(fragment):
    # Preserve existing camera choices for hex IDs, and support short Sketchfab IDs.
    try:
        return int(fragment, 16)
    except ValueError:
        return int.from_bytes(fragment.encode(), "big") % 65536


def sample(uid, view):
    with np.load(ROOT / (uid + ".npz")) as data:
        tri, colors, uv, slots, bank = (
            data[key] for key in ("tri", "colors", "uv", "slots", "bank")
        )
    angle = math.tau * (view / 20 + view_seed(uid[:4]) / 65536)
    elev = math.radians(-18 + 68 * ((view * 7) % 20) / 19)
    c, s = math.cos(angle), math.sin(angle)
    h, k = math.cos(elev), math.sin(elev)
    # right, down, toward camera, glTF Y up
    basis = np.array([[c, 0, -s], [s * k, -h, c * k], [s * h, k, c * h]], np.float32)
    points = np.ascontiguousarray(tri @ (basis.T * (61 / 31000)) + 64, np.float32)
    image = np.zeros((128, 128, 3), np.uint8)
    vox = np.zeros((128, 128, 128, 4), np.uint8)
    render(points, vox, image, colors, uv, slots, bank)
    return image, vox


def objects():
    with open(ROOT / "objects.jsonl") as f:
        return [json.loads(line)["uid"] for line in f if line.endswith("\n")]


class Views(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        uid, view = self.pairs[index]
        image, vox = sample(uid, view)
        mask = vox[..., 3] > 0
        occupied = np.flatnonzero(mask)
        if len(occupied):
            cells = occupied[np.arange(4096) * len(occupied) // 4096]
        else:
            cells = np.zeros(4096, np.int64)
        return image, np.packbits(mask, axis=-1), cells, vox.reshape(-1, 4)[cells]


RUN = Path("run")
THRESHOLDS = (0.25, 0.4, 0.55, 0.7)


def unpack(batch):
    im, bits, cells, target = (t.cuda(non_blocking=True) for t in batch)
    shifts = torch.arange(7, -1, -1, device="cuda", dtype=torch.uint8)
    vox = ((bits.unsqueeze(-1) >> shifts) & 1).flatten(-2)
    return im.permute(0, 3, 1, 2).float() / 255, vox.float(), cells, target.float() / 255


def objective(logits, target):
    # Weighted BCE and per-object soft Dice, including empty background.
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=logits.new_tensor(16.0))
    prob = logits.sigmoid()
    axes = (1, 2, 3)
    dice = (2 * (prob * target).sum(axes) + 1) / (prob.sum(axes) + target.sum(axes) + 1)
    return bce + 0.4 * (1 - dice.mean())


@torch.no_grad()
def validate(model, batches):
    model.eval()
    scores, errors = [], []
    for batch in batches:
        x, y, cells, target = unpack(batch)
        with torch.autocast("cuda", torch.bfloat16):
            logits, rgba = model(x, cells)
            p = logits.permute(0, 2, 3, 1).float().sigmoid()
            errors.append((rgba.sigmoid() - target).abs().mean(1))
        y = y.bool()
        scores.append(
            torch.stack(
                [
                    ((p > t) & y).sum((1, 2, 3)) / ((p > t) | y).sum((1, 2, 3)).clamp_min(1)
                    for t in THRESHOLDS
                ],
                1,
            )
        )
    model.train()
    ious = torch.cat(scores).mean(0)
    error = torch.cat(errors).mean(0)
    return (
        ious.max().item(),
        THRESHOLDS[ious.argmax().item()],
        error[:3].mean().item(),
        error[3].item(),
    )


def save(state, name):
    temp = RUN / (name + ".tmp")
    torch.save(state, temp)
    temp.replace(RUN / name)


def train(args):
    torch.manual_seed(128)
    torch.set_num_threads(2)
    model = VoxelNet().to("cuda", memory_format=torch.channels_last)
    print("parameters", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00008, fused=True)
    step, elapsed, best = 0, 0.0, -1.0
    counts = {}
    history = []
    if args.resume:
        state = torch.load(RUN / "resume.pt", map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        step, elapsed, best, counts = (state[k] for k in ("step", "elapsed", "best", "counts"))
        history = state.get("history", [(elapsed, state["iou"])])
        print("resumed", step, elapsed, "best quality", best, flush=True)
        del state
    elif Path("geometry/run/best.pt").exists():
        saved = torch.load("geometry/run/best.pt", map_location="cpu", weights_only=True, mmap=True)
        weights = saved["model"]
        weights["stem.0.weight"] = (
            weights["stem.0.weight"] * torch.tensor([0.299, 0.587, 0.114])[None, :, None, None]
        )
        missing, unexpected = model.load_state_dict(weights, strict=False)
        assert set(missing) == {"material.weight", "material.bias"} and not unexpected
        print("initialized from geometry step", saved["step"], flush=True)
        del saved, weights
    if not args.benchmark:
        RUN.mkdir(exist_ok=args.resume or not (RUN / "resume.pt").exists())
    val = [(uid, i % 20) for i, uid in enumerate(objects()[:128])]
    assert len(val) == 128
    sample(*val[0])  # Compile before forking loader workers.
    validation = DataLoader(Views(val), batch_size=args.batch)
    start = last = time.monotonic()
    budget = args.hours * 3600
    previous_step = step
    next_eval = 100 if not step else step + 500
    while True:
        ids = objects()[128:]
        if len(ids) < args.batch:
            raise RuntimeError("not enough prepared objects")
        rng = random.Random(128 + step)
        rng.shuffle(ids)
        # Give newly arrived objects priority until their view counts catch up.
        ids.sort(key=lambda uid: counts.get(uid, 0))
        ids = ids[:4096]
        pairs = [(uid, (view_seed(uid[-4:]) + counts.get(uid, 0) * 9) % 20) for uid in ids]
        loader = DataLoader(
            Views(pairs), batch_size=args.batch, num_workers=2, pin_memory=True, drop_last=True
        )
        for i, batch in enumerate(loader):
            used = elapsed + time.monotonic() - start
            lr = (
                0.00008
                * min(1, (step + 1) / 500)
                * (0.55 + 0.45 * math.cos(math.pi * min(1, used / budget)))
            )
            opt.param_groups[0]["lr"] = lr
            x, y, cells, target = unpack(batch)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                occupancy, rgba = model(x, cells)
                logits = occupancy.permute(0, 2, 3, 1).float()
                diff = (rgba.sigmoid() - target).abs()
                valid = (target[..., 3] > 0).float()
                appearance = (
                    (diff[..., :3].mean(-1) + diff[..., 3] * 0.5) * valid
                ).sum() / valid.sum().clamp_min(1)
                loss = objective(logits, y) + 0.7 * appearance
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            for uid in ids[i * args.batch : (i + 1) * args.batch]:
                counts[uid] = counts.get(uid, 0) + 1
            step += 1
            if step % 100 == 0 or step in (1, 10, 30):
                value = loss.item()
                now = time.monotonic()
                print(
                    time.ctime(),
                    f"{used:.0f}s step={step} loss={value:.5f} images/s={(step-previous_step)*args.batch/(now-last):.1f} reserved={torch.cuda.max_memory_reserved()/1e9:.2f}GB objects={len(counts)}",
                    flush=True,
                )
                previous_step, last = step, now
            if args.benchmark:
                if step >= 30:
                    print(validate(model, validation))
                    return
                continue
            if step >= next_eval or used >= budget:
                score, threshold, rgb_mae, alpha_mae = validate(model, validation)
                print(
                    f"validation step={step} IoU={score:.5f} threshold={threshold} rgb_mae={rgb_mae:.5f} alpha_mae={alpha_mae:.5f} unique_views={sum(min(n,20) for n in counts.values())}",
                    flush=True,
                )
                if not math.isfinite(score + rgb_mae + alpha_mae):
                    print("nonfinite validation", flush=True)
                    raise SystemExit(42)
                quality = score - 0.25 * rgb_mae - 0.1 * alpha_mae
                history.append((used, quality))
                reason = quality_stop(history, len(counts) == 19872 and min(counts.values()) >= 20)
                export = dict(
                    model=model.state_dict(),
                    step=step,
                    iou=score,
                    threshold=threshold,
                    rgb_mae=rgb_mae,
                    alpha_mae=alpha_mae,
                    quality=quality,
                )
                if quality > best:
                    best = quality
                    save(export, "best.pt")
                save(
                    dict(
                        **export,
                        optimizer=opt.state_dict(),
                        counts=counts,
                        best=best,
                        history=history,
                        elapsed=elapsed + time.monotonic() - start,
                    ),
                    "resume.pt",
                )
                if reason:
                    print("Paused:", reason, flush=True)
                    raise SystemExit(42)
                next_eval = step + 2000
                if elapsed + time.monotonic() - start >= budget:
                    save(export, "final.pt")
                    return


@torch.inference_mode()
def predict(image, weights, output, threshold=None):
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    model = VoxelNet().eval()
    model.load_state_dict(state["model"])
    with Image.open(image) as source:
        rgba = ImageOps.exif_transpose(source).convert("RGBA")
        black = Image.new("RGBA", rgba.size, "black")
        rgb = Image.alpha_composite(black, rgba).convert("RGB")
        x = np.array(ImageOps.pad(rgb, (128, 128), Image.Resampling.LANCZOS))
    logits, material = model(torch.from_numpy(x).permute(2, 0, 1)[None].float() / 255)
    mask = logits[0].sigmoid() > (state["threshold"] if threshold is None else threshold)
    rgba = (material[0].permute(2, 0, 1, 3).sigmoid() * 255).round().byte()
    rgba[~mask] = 0
    np.save(output, rgba.numpy())
    print("occupied voxels", mask.sum().item())


class Tests(unittest.TestCase):
    def test_monitor(self):
        self.assertIsNone(quality_stop([(0, 0.1), (15000, 0.11)], True))
        self.assertIsNone(quality_stop([(0, 0.1), (15000, 0.1)], False))
        self.assertTrue(quality_stop([(0, 0.1), (15000, 0.1)], True))
        self.assertTrue(quality_stop([(0, 0.1), (1, 0.02), (2, 0.01), (3, 0.03)], False))

    def test_view_seed(self):
        self.assertEqual(view_seed("abba"), 0xABBA)
        self.assertTrue(0 <= view_seed("7ivQ") < 65536)

    def test_projected_depth(self):
        points = np.array([[10, 10, 20], [110, 10, 20], [10, 110, 20]], np.float32)
        points = np.vstack([points, points + [0, 0, 70]]).astype(np.float32)
        image = np.zeros((128, 128, 3), np.uint8)
        grid = np.zeros((128, 128, 128, 4), np.uint8)
        colors = np.full((2, 3, 4), [255, 32, 0, 128], np.uint8)
        render(
            points,
            grid,
            image,
            colors,
            np.zeros((2, 3, 2), np.float32),
            np.zeros(2, np.int32),
            np.full((1, 1, 1, 4), 255, np.uint8),
        )
        np.testing.assert_array_equal(grid[20, 20, 90], [255, 32, 0, 128])
        self.assertGreater(image[20, 20, 0], 0)
        self.assertEqual(image[100, 100, 0], 0)
        np.testing.assert_array_equal(np.flatnonzero(grid[20, 20, :, 3]), [20, 90])

    def test_sparse_consistency(self):
        torch.set_num_threads(2)
        net = VoxelNet().eval()
        with torch.no_grad():
            image = torch.rand(1, 3, 128, 128)
            idx = torch.tensor([[0, 12345, 128**3 - 1]])
            _, dense = net(image)
            _, sparse = net(image, idx)
            torch.testing.assert_close(dense.reshape(1, -1, 4)[:, idx[0]], sparse)

    def test_model(self):
        with torch.device("meta"):
            net = VoxelNet()
            occ, rgba = net(torch.empty(1, 3, 128, 128))
            self.assertEqual(occ.shape, (1, 128, 128, 128))
            self.assertEqual(rgba.shape, (1, 128, 128, 128, 4))
            self.assertTrue(240e6 < 4 * sum(p.numel() for p in net.parameters()) < 260e6)


def quality_stop(history, covered):
    """Stop on repeated collapse, or a long plateau after all views were sampled."""
    if not history:
        return
    elapsed, score = history[-1]
    best = max(v for _, v in history)
    if len(history) >= 4 and max(v for _, v in history[-3:]) < best - 0.055:
        return "three consecutive failed validation checks"
    if covered and elapsed > 4 * 3600:
        earlier = [v for t, v in history if t <= elapsed - 7200]
        if earlier and best - max(earlier) < 0.0005:
            return "less than 0.0005 quality gain over two hours after full coverage"


def supervise(args):
    """Watch child processes independently of CUDA and data loading."""
    children = {}
    retries = dict(train=0, prepare=0)
    manifest = ROOT / "objects.jsonl"

    def start(job):
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), job]
        if job == "train":
            cmd.extend(["--hours", str(args.hours), "--batch", str(args.batch)])
            if (RUN / "resume.pt").exists():
                cmd.append("--resume")
        else:
            cmd.append(str(args.cache))
        with open(job + ".log", "a") as out:
            proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT)
        print(time.ctime(), job, "started", proc.pid, flush=True)
        children[job] = (proc, time.time())

    def stop(proc):
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    try:
        while True:
            count = len(objects()) if manifest.exists() else 0
            if (RUN / "final.pt").exists():
                print(time.ctime(), "training complete", count, "objects", flush=True)
                return
            if count < 20000 and "prepare" not in children and retries["prepare"] <= 2:
                start("prepare")
            if count >= 128 + args.batch and "train" not in children:
                start("train")
            for job, (proc, started) in list(children.items()):
                signal = manifest if job == "prepare" else Path("train.log")
                modified = signal.stat().st_mtime if signal.exists() else 0
                age = time.time() - max(modified, started)
                code = proc.poll()
                if code is None and age < 300:
                    continue
                if job == "prepare" and count >= 20000:
                    continue
                if code == 0 and job == "train" and (RUN / "final.pt").exists():
                    return
                print(
                    time.ctime(),
                    job,
                    "exit",
                    code,
                    "seconds without progress",
                    int(age),
                    flush=True,
                )
                stop(proc)
                if job == "prepare" and count >= 128 + args.batch and retries[job] >= 2:
                    print("Partial material coverage, continuing training with", count, flush=True)
                    retries[job] += 1
                    del children[job]
                    continue
                if code == 42 or retries[job] >= 2:
                    raise RuntimeError(f"Paused after {job} failure. Inspect {job}.log")
                retries[job] += 1
                start(job)
            print(time.ctime(), count, "objects", "active", ",".join(children), flush=True)
            time.sleep(30)
    finally:
        for proc, _ in children.values():
            stop(proc)


def review_run(now):
    """Read local telemetry only. No model call for healthy training."""
    import re

    log = Path("train.log").read_text()
    scores = [float(x) for x in re.findall(r"validation step=\d+ IoU=([\d.]+)", log)]
    steps = re.findall(r"step=(\d+) loss=\S+ images/s=([\d.]+)", log)
    count = len(objects())
    issues = set()
    appearance = [
        (float(a), float(b)) for a, b in re.findall(r"rgb_mae=([\d.]+) alpha_mae=([\d.]+)", log)
    ]
    if (
        len(appearance) >= 4
        and min(a + b for a, b in appearance[-3:]) > min(a + b for a, b in appearance) + 0.05
    ):
        issues.add("RGBA error regression")
    for name, limit in [
        ("train.log", 330),
        ("monitor.log", 150),
        ("run/resume.pt", 1200),
        ("data-rgba/objects.jsonl", 600 if count < 20000 else None),
    ]:
        if limit and now - Path(name).stat().st_mtime > limit:
            issues.add("stale " + name)
    if len(scores) >= 3 and max(scores[-3:]) < max(scores) * 0.8:
        issues.add("validation regression")
    if len(steps) >= 10 and max(float(rate) for _, rate in steps[-10:]) < 25:
        issues.add("sustained slowdown")
    if shutil.disk_usage(".").free < 4e9:
        issues.add("low disk space")
    print(
        time.ctime(now),
        "step",
        steps[-1][0],
        "objects",
        count,
        "IoU",
        scores[-1],
        sorted(issues) or "healthy",
        flush=True,
    )
    return issues


def watch():
    """Bounded checks for this pass. Only request a review on new problems."""
    previous = set()
    for tick in range(36):
        if tick:
            time.sleep(1800)
        # Refresh offline examples with a local CPU forward pass, no assistant call.
        best, page = RUN / "best.pt", Path("output/index.html")
        if best.exists() and page.exists() and best.stat().st_mtime > page.stat().st_mtime:
            try:
                subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), "gallery"],
                    timeout=240, check=True,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                print("Gallery refresh failed", type(exc).__name__, flush=True)
        if (RUN / "final.pt").exists():
            print("Training complete", flush=True)
            return
        try:
            issues = review_run(time.time())
        except (OSError, ValueError, IndexError) as exc:
            issues = {"unreadable telemetry"}
            print(time.ctime(), exc, flush=True)
        if issues - previous:
            message = "Voxel training alert: " + ", ".join(sorted(issues))
            if shutil.which("notify-send"):
                subprocess.run(["notify-send", "Voxel training", message], check=False)
            thread = os.environ.get("VOXEL_REVIEW_THREAD")
            if thread:
                prompt = (
                    message + ". Review only this project's training logs and checkpoint "
                    "timestamps, confirm whether intervention is needed, and report briefly. "
                    "Respect intentional stops. Do not schedule anything or modify files."
                )
                try:
                    result = subprocess.run(
                        [
                            str(Path.home() / ".local/bin/codex"),
                            "exec",
                            "--sandbox",
                            "read-only",
                            "--skip-git-repo-check",
                            "resume",
                            thread,
                            prompt,
                        ],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        timeout=300,
                        text=True,
                    )
                    print("Review exit", result.returncode, result.stdout[-1500:], flush=True)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    print("Review unavailable", type(exc).__name__, flush=True)
        previous = issues


@torch.inference_mode()
def gallery():
    """Refresh the offline viewer atomically from the best saved checkpoint."""
    import base64

    torch.set_num_threads(2)
    page = Path("output/index.html")
    head, body = page.read_text().split("const data=", 1)
    _, tail = body.split(", $=id=>", 1)
    state = torch.load(RUN / "best.pt", map_location="cpu", mmap=True, weights_only=True)
    model = VoxelNet().eval()
    model.load_state_dict(state["model"])
    rows = [json.loads(line) for line in (ROOT / "objects.jsonl").read_text().splitlines()[:128]]

    def encode(blob):
        return base64.b64encode(blob).decode("ascii")

    def pack(mask, rgba):
        return encode(np.column_stack((np.argwhere(mask), rgba[mask])).astype(np.uint8).tobytes())

    items = []
    for i, title in [
        (34, "Monster truck"),
        (68, "Fire hydrant"),
        (77, "Camel"),
        (103, "Sports car"),
        (37, "Pine tree"),
        (27, "House"),
        (45, "Burger"),
        (9, "Helicopter"),
        (52, "Faucet"),
        (109, "Rabbit"),
        (46, "Goblet"),
        (123, "Throne"),
    ]:
        meta = rows[i]
        view = (i + 7) % 20
        im, truth = sample(meta["uid"], view)
        x = torch.from_numpy(im).permute(2, 0, 1)[None].float() / 255
        logits, rgba = model(x)
        pred = (logits[0].sigmoid() > state["threshold"]).permute(1, 2, 0).numpy()
        colors = (rgba[0].sigmoid() * 255).round().byte().numpy()
        gt = truth[..., 3] > 0
        buf = io.BytesIO()
        Image.fromarray(im).save(buf, format="PNG")
        items.append(
            dict(
                title=title,
                author=meta["user"]["displayName"],
                source=meta["name"],
                uid=meta["uid"],
                view=view,
                image="data:image/png;base64," + encode(buf.getvalue()),
                p=pack(pred, colors),
                g=pack(gt, truth),
                iou=(pred & gt).sum() / max(1, (pred | gt).sum()),
            )
        )
    data = json.dumps(dict(step=state["step"], threshold=state["threshold"], items=items)).replace(
        "<", "\\u003c"
    )
    tmp = page.with_suffix(".tmp")
    tmp.write_text(head + "const data=" + data + ", $=id=>" + tail)
    tmp.replace(page)
    print("Gallery updated", state["step"], flush=True)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("prepare")
    data.add_argument("cache", type=Path)
    data.add_argument(
        "--catalog",
        default="https://huggingface.co/datasets/JeffreyXiang/TRELLIS-500K/resolve/main/ObjaverseXL_sketchfab.csv",
    )
    data.add_argument("--workers", type=int, default=4)
    fit = commands.add_parser("train")
    fit.add_argument("--benchmark", action="store_true")
    fit.add_argument("--resume", action="store_true")
    run = commands.add_parser("monitor")
    run.add_argument("cache", type=Path)
    for cmd in (fit, run):
        cmd.add_argument("--batch", type=int, default=6)
        cmd.add_argument("--hours", type=float, default=15.75)
    infer = commands.add_parser("predict")
    infer.add_argument("image")
    infer.add_argument("output")
    infer.add_argument("--weights", default="run/best.pt")
    infer.add_argument("--threshold", type=float)
    commands.add_parser("test")
    commands.add_parser("watch")
    commands.add_parser("gallery")
    args = parser.parse_args()
    if args.command == "gallery":
        gallery()
    elif args.command == "watch":
        watch()
    elif args.command == "prepare":
        build_data(args)
    elif args.command == "train":
        train(args)
    elif args.command == "monitor":
        supervise(args)
    elif args.command == "predict":
        predict(args.image, args.weights, args.output, args.threshold)
    else:
        unittest.main(argv=[sys.argv[0]])


if __name__ == "__main__":
    cli()
