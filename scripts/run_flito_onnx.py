#!/usr/bin/env python3
"""Run the exported FLiTo ONNX parts natively (onnxruntime, CPU) and write a 3DGS .ply.

This is the reference implementation of what the web worker does (src/workers/flitoWorker.ts):
image preprocessing, running the parts in order, turning occupancy into voxels, and the windowed
Gaussian decoder. Use it to check an export without a browser:

  python scripts/run_flito_onnx.py --models public/models --image object.png --output object.ply

The image should have a transparent background (the demo's background removal is not part of the
exported model). Expect a few minutes on CPU.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import onnxruntime as ort
from PIL import Image

QUERY_CHUNK = 2048  # voxel queries per embed / cross-attention / head run
WINDOW_BUDGET = 1 << 23  # max windows * tokens^2 per self-attention run
WINDOW_LENGTHS = (32, 64, 128, 256, 512)  # padded window sizes (a window holds at most 8^3 voxels)
MAX_WINDOWS = 256


def log(*args):
    print(*args, flush=True)


# ---------------------------------------------------------------------------------------------------
# Image preprocessing (mirrors demos/flito/fastapi_flito_demo.py: preprocess_image_at + _resize_square)
# ---------------------------------------------------------------------------------------------------


def crop_and_pad(rgba: np.ndarray, fill_ratio: float = 0.8, alpha_threshold: float = 0.8) -> np.ndarray:
    """Square crop around the object, keeping the image center as the optical axis. (h, w, 4) uint8."""
    h, w = rgba.shape[:2]
    solid = rgba[..., 3] > alpha_threshold * 255
    if not solid.any():
        raise ValueError("the image has no opaque pixels; provide an object on a transparent background")
    rows, cols = np.where(solid.any(axis=1))[0], np.where(solid.any(axis=0))[0]
    y_min, y_max, x_min, x_max = rows[0], rows[-1], cols[0], cols[-1]
    cx, cy = w / 2, h / 2
    bbox = 2 * max(abs(x_max - cx), abs(x_min - cx), abs(y_max - cy), abs(y_min - cy))
    crop = int(bbox / fill_ratio)
    pad = (crop - bbox) * 0.5
    x1, y1 = int(cx - bbox / 2 - pad), int(cy - bbox / 2 - pad)
    out = np.zeros((crop, crop, 4), dtype=np.uint8)
    sx1, sy1, sx2, sy2 = max(0, x1), max(0, y1), min(w, x1 + crop), min(h, y1 + crop)
    out[sy1 - y1 : sy2 - y1, sx1 - x1 : sx2 - x1] = rgba[sy1:sy2, sx1:sx2]
    return out


def to_model_input(square: np.ndarray, size: int) -> np.ndarray:
    """(s, s, 4) uint8 straight RGBA -> (1, 4, size, size) float32 straight RGBA, resized premultiplied."""
    alpha = square[..., 3:4].astype(np.float32) / 255.0
    premultiplied = square[..., :3].astype(np.float32) / 255.0 * alpha

    def area(channel: np.ndarray) -> np.ndarray:
        return np.asarray(Image.fromarray(channel, mode="F").resize((size, size), Image.Resampling.BOX))

    premultiplied = np.stack([area(premultiplied[..., c]) for c in range(3)], axis=-1)
    alpha = np.clip(area(alpha[..., 0]), 0.0, 1.0)[..., None]
    straight = np.where(alpha >= 1.0 / 255.0, premultiplied / np.maximum(alpha, 1e-6), 0.0)
    rgba = np.concatenate([np.clip(straight, 0.0, 1.0), alpha], axis=-1).astype(np.float32)
    return rgba.transpose(2, 0, 1)[None]


# ---------------------------------------------------------------------------------------------------
# Running parts
# ---------------------------------------------------------------------------------------------------


class Runner:
    def __init__(self, models_dir: str, threads: int):
        self.dir = models_dir
        with open(os.path.join(models_dir, "flito_web.json")) as f:
            self.manifest = json.load(f)
        self.meta = self.manifest["meta"]
        self.options = ort.SessionOptions()
        if threads > 0:
            self.options.intra_op_num_threads = threads

    def session(self, part: dict) -> ort.InferenceSession:
        return ort.InferenceSession(os.path.join(self.dir, part["file"]), self.options, providers=["CPUExecutionProvider"])

    def run_chain(self, parts: list[dict], values: dict[str, np.ndarray], label: str) -> None:
        """Run parts in order; each reads its inputs from ``values`` and writes its outputs back."""
        for index, part in enumerate(parts):
            started = time.time()
            session = self.session(part)
            outputs = session.run(part["outputs"], {name: values[name] for name in part["inputs"]})
            values.update(dict(zip(part["outputs"], outputs)))
            del session
            log(f"  {label} {index + 1}/{len(parts)}  {time.time() - started:.1f}s")


def occupied_voxels(occ_logit: np.ndarray) -> np.ndarray:
    """(1, 1, z, y, x) logits -> (n, 3) integer voxel indices (ix, iy, iz), in Apple's order."""
    occ = occ_logit[0, 0] >= 0  # sigmoid(logit) >= 0.5
    return np.argwhere(occ.transpose(2, 1, 0)).astype(np.int32)  # (n, 3) as x, y, z; x slowest


def window_batches(ijk: np.ndarray, window: int, shift: int):
    """Group voxels into attention windows of ``window``^3 voxels (offset by ``shift``) and yield
    batches of (index matrix (c, l) into the voxel list, -1 for padding)."""
    cell = (ijk + shift) // window
    span = int(cell.max()) + 1
    key = cell[:, 0] + span * (cell[:, 1] + span * cell[:, 2])
    order = np.argsort(key, kind="stable")
    _, starts, counts = np.unique(key[order], return_index=True, return_counts=True)
    windows = [order[s : s + c] for s, c in zip(starts, counts)]
    windows.sort(key=len, reverse=True)
    position = 0
    while position < len(windows):
        length = next(l for l in WINDOW_LENGTHS if l >= len(windows[position]))
        capacity = min(MAX_WINDOWS, WINDOW_BUDGET // (length * length))
        end = position
        # take windows while they still need this padded length (the list is sorted by size)
        floor = 0 if length == WINDOW_LENGTHS[0] else WINDOW_LENGTHS[WINDOW_LENGTHS.index(length) - 1]
        while end < len(windows) and end - position < capacity and len(windows[end]) > floor:
            end += 1
        count = 1 << (end - position - 1).bit_length()  # pad the batch to a power of two (few distinct shapes)
        index = np.full((count, length), -1, dtype=np.int64)
        for row, members in enumerate(windows[position:end]):
            index[row, : len(members)] = members
        yield index
        position = end


def decode_gaussians(runner: Runner, latent: np.ndarray, ijk: np.ndarray) -> np.ndarray:
    meta, stage = runner.meta, runner.manifest["stages"]["gs"]
    n = ijk.shape[0]
    coord = ((ijk.astype(np.float32) + 0.5) * (2.0 / meta["grid_size"]) - 1.0).astype(np.float32)
    latent = latent.reshape(meta["num_latent"], meta["dim_latent"])
    dim = meta["dim_query"]

    def chunks():
        for start in range(0, n, QUERY_CHUNK):
            yield start, min(n, start + QUERY_CHUNK)

    def padded(array: np.ndarray, start: int, end: int) -> np.ndarray:
        out = np.zeros((QUERY_CHUNK, *array.shape[1:]), dtype=np.float32)
        out[: end - start] = array[start:end]
        return out

    query = np.zeros((n, dim), dtype=np.float32)
    session = runner.session(stage["embed"])
    for start, end in chunks():
        query[start:end] = session.run(None, {"coord": padded(coord, start, end)})[0][: end - start]

    for b, (cross, self_layers) in enumerate(zip(stage["cross"], stage["self"])):
        started = time.time()
        session = runner.session(cross)
        for start, end in chunks():
            out = session.run(None, {"query": padded(query, start, end), "latent": latent})[0]
            query[start:end] = out[: end - start]
        for j, part in enumerate(self_layers):
            session = runner.session(part)
            result = query.copy()
            for index in window_batches(ijk, meta["window_voxels"], (j % 2) * meta["window_shift_voxels"]):
                valid = index >= 0
                cells = np.where(valid[..., None], query[np.maximum(index, 0)], 0.0).astype(np.float32)
                out = session.run(None, {"cells": cells, "mask": valid.astype(np.float32)})[0]
                result[index[valid]] = out[valid]
            query = result
        log(f"  gaussian decoder block {b + 1}/{len(stage['cross'])}  {time.time() - started:.1f}s")

    session = runner.session(stage["head"])
    per_voxel = meta["gaussians_per_voxel"]
    gaussians = np.zeros((n * per_voxel, meta["gaussian_dims"]), dtype=np.float32)
    for start, end in chunks():
        out = session.run(None, {"query": padded(query, start, end), "coord": padded(coord, start, end)})[0]
        gaussians[start * per_voxel : end * per_voxel] = out[: (end - start) * per_voxel]
    return gaussians


def write_ply(path: str, gaussians: np.ndarray, sh_degree: int, opacity_threshold: float) -> int:
    """Gaussians are rows of (xyz, f_dc[3], f_rest[45 channel-major], opacity logit, log scale[3], rot[4])."""
    full_rest = (gaussians.shape[1] - 14) // 3  # f_rest coefficients per channel in the model's output
    keep_rest = (sh_degree + 1) ** 2 - 1
    opacity = 1.0 / (1.0 + np.exp(-gaussians[:, 6 + 3 * full_rest]))
    rows = gaussians[opacity >= opacity_threshold]
    rest = rows[:, 6 : 6 + 3 * full_rest].reshape(-1, 3, full_rest)[:, :, :keep_rest].reshape(len(rows), -1)
    body = np.concatenate([rows[:, :6], rest, rows[:, 6 + 3 * full_rest :]], axis=1).astype("<f4")
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{i}" for i in range(3 * keep_rest)]
    names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(body)}"]
    header += [f"property float {name}" for name in names] + ["end_header", ""]
    with open(path, "wb") as f:
        f.write("\n".join(header).encode())
        f.write(body.tobytes())
    return len(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="public/models", help="directory with flito_web.json and the .onnx parts")
    parser.add_argument("--image", required=True, help="object image, ideally RGBA with a transparent background")
    parser.add_argument("--output", default="flito.ply")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sh-degree", type=int, default=3, choices=[0, 1, 2, 3])
    parser.add_argument("--opacity-threshold", type=float, default=0.0)
    parser.add_argument("--no-crop", action="store_true", help="use the image as is (must be square)")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--noise", default=None, help=".npy with the initial noise (overrides --seed)")
    parser.add_argument("--dump", default=None, help="write intermediate tensors to this .npz")
    args = parser.parse_args()

    runner = Runner(args.models, args.threads)
    meta, stages = runner.meta, runner.manifest["stages"]

    image = np.asarray(Image.open(args.image).convert("RGBA"))
    square = image if args.no_crop else crop_and_pad(image)
    values = {"rgba": to_model_input(square, meta["image_size"])}
    if args.noise:
        values["noise"] = np.load(args.noise).astype(np.float32).reshape(1, meta["num_latent"], meta["dim_latent"])
    else:
        rng = np.random.default_rng(args.seed)
        values["noise"] = rng.standard_normal((1, meta["num_latent"], meta["dim_latent"]), dtype=np.float32)

    started = time.time()
    runner.run_chain(stages["dino"], values, "dino")
    runner.run_chain(stages["dit"], values, "dit")
    runner.run_chain(stages["voxel"], values, "voxel")
    ijk = occupied_voxels(values["occ_logit"])
    log(f"  {len(ijk)} occupied voxels")
    if len(ijk) == 0:
        raise SystemExit("the model predicted an empty shape for this image")
    gaussians = decode_gaussians(runner, values["latent"], ijk)
    count = write_ply(args.output, gaussians, args.sh_degree, args.opacity_threshold)
    log(f"wrote {args.output}: {count} gaussians in {time.time() - started:.0f}s")
    if args.dump:
        np.savez(args.dump, cond=values["cond"], latent=values["latent"], occ_logit=values["occ_logit"],
                 voxel_ijk=ijk, gaussians=gaussians, rgba=values["rgba"])  # fmt: skip


if __name__ == "__main__":
    main()
