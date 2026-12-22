# ml-flito-web

A browser-based image-to-3D generator built on top of [Apple FLiTo](https://github.com/apple-aiml-research/ml-flito). ✨

This project lets you:
- upload one image of an object
- generate a 3D Gaussian splat of the whole object in the browser (WebGPU)
- preview the result
- download a `.ply` file

It is the sibling of [ml-sharp-web](https://github.com/bring-shrubbery/ml-sharp-web): same UI, different model. SHARP turns a photo into a view of a scene; FLiTo generates a complete object you can orbit around.

<img width="1135" height="850" alt="Screenshot 2026-12-22 at 08 57 25" src="https://github.com/user-attachments/assets/892510c2-0d70-4a08-a9ae-a042d9080902" />


## Links

- Project repo: [bring-shrubbery/ml-flito-web](https://github.com/bring-shrubbery/ml-flito-web)
- Follow the author on X: [@bringshrubberyy](https://x.com/bringshrubberyy)
- Upstream FLiTo repo (Apple): [apple-aiml-research/ml-flito](https://github.com/apple-aiml-research/ml-flito)
- FLiTo project page: [apple-aiml-research.github.io/ml-flito](https://apple-aiml-research.github.io/ml-flito/)
- FLiTo weights: [huggingface.co/apple/FLiTo](https://huggingface.co/apple/FLiTo)

## Before you start (important license note)

Apple's FLiTo repository has separate licenses for code and model weights, the same pair SHARP uses.

- FLiTo code license: [LICENSE](https://github.com/apple-aiml-research/ml-flito/blob/main/LICENSE)
- FLiTo model license: [LICENSE_MODEL](https://github.com/apple-aiml-research/ml-flito/blob/main/LICENSE_MODEL)

The model license allows **research use only** (non-commercial scientific research and academic development; no product or commercial use). The ONNX files this project runs are a converted copy of Apple's FLiTo 1-step weights, so they stay under that license. If you host them, the license asks you to:

- ship a copy of `LICENSE_MODEL` with them,
- include the notice "Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement.",
- say what you changed (here: conversion to ONNX, float16 weight storage, the graph split into parts).

`flito_web.json`, written by the exporter, carries that notice. Two more models are part of the pipeline, both permissively licensed:

- [DINOv2](https://github.com/facebookresearch/dinov2) ViT-L/14 (Meta, Apache-2.0), the image encoder
- the [TRELLIS](https://github.com/microsoft/TRELLIS) sparse-structure decoder (Microsoft, MIT)

Images without a transparent background are cut out with [U²-Net](https://huggingface.co/BritishWerewolf/U-2-Net) (Apache-2.0), downloaded from the Hugging Face Hub on first use. Apple's own demo uses BRIA RMBG-2.0, which is gated and non-commercial, so this project does not.

## What you need

- [Bun](https://bun.sh/) installed
- A desktop browser with WebGPU (Chrome or Edge recommended)
- About 2.5 GB of disk for the exported model, plus the same again in the browser's cache
- A GPU with a few GB of free memory. One generation takes about two minutes on an M1 MacBook (16 GB) in Chrome.

## Quick start (run the app) 🚀

### 1. Install dependencies

```bash
bun install
```

This also copies ONNX Runtime Web WASM assets into `public/ort/` automatically.

### 2. Get the model files

Nothing to do: by default the app loads `flito_web.json` and 31 `.onnx` parts (2.5 GB) from the hosted copy at `https://ml-sharp.quassum.com/flito/`. They are not in the repo.

To use your own export instead (see [Exporting the model](#exporting-the-model)), put it in `public/models/` and create `.env.local` with:

```bash
VITE_FLITO_MODEL_BASE_URL=/models/
```

### 3. Start the app

```bash
bun dev
```

Open the URL shown by Vite (usually `http://localhost:5173`).

### 4. Use the app

1. Click `Load model` (downloads the parts once and caches them in the browser).
2. Upload an image of a single object. A PNG with a transparent background is used as is; otherwise the background is removed for you.
3. Preview the result and download the `.ply` file. Change the seed to get another take on the unseen sides.

## Exporting the model

FLiTo is a pipeline, not one network, and its tensors are too large to run as a single WebGPU graph. `scripts/export_flito_onnx.py` splits it into parts the browser runs one after another:

| Files | What | Size |
| --- | --- | --- |
| `dino_*.onnx` | image → conditioning tokens (DINOv2 ViT-L/14 + FLiTo's RGBA projection) | 0.6 GB |
| `dit_*.onnx` | noise + tokens → LiTo latent tokens (30-block DiT, one mean-flow step) | 1.5 GB |
| `voxel.onnx`, `occ.onnx` | latent → 64³ occupancy (LiTo voxel decoder + TRELLIS decoder) | 0.25 GB |
| `gs_*.onnx` | latent + occupied voxels → Gaussians (LiTo Gaussian decoder, in pieces) | 0.15 GB |

Weights are stored as float16 and cast to float32 when a part loads, so the download is half the size while the math stays float32. The rounding is the only real difference from Apple's float32 model: the ONNX parts match PyTorch run with the same rounded weights, and the occupied voxels of a test object differed in 15 out of ~9,900.

TRELLIS's decoder is built from 3D convolutions, which ONNX Runtime's WebGPU backend only has a naive kernel for (slow enough that the GPU device gets lost). The exporter rewrites each 3×3×3 `Conv3d` as one equivalent `Conv2d` over depth slices.

### 1. Clone Apple's FLiTo repo and TRELLIS (reference code)

```bash
git clone https://github.com/apple-aiml-research/ml-flito /tmp/ml-flito
git clone --depth 1 https://github.com/microsoft/TRELLIS /tmp/TRELLIS
```

### 2. Prepare a Python environment

The exporter stubs out FLiTo's heavy training dependencies, so a small environment is enough (Python 3.11):

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch torchvision timm einops omegaconf easydict \
  safetensors huggingface_hub onnx onnxruntime numpy pillow remotezip
```

### 3. Download the checkpoint

Either the full file (4 GB):

```bash
curl -LO https://huggingface.co/apple/FLiTo/resolve/v1.0/flito_1step.ckpt
```

or only the tensors the export needs (3.5 GB, written as a sparse file):

```bash
.venv/bin/python scripts/fetch_flito_weights.py --output flito_1step.sparse.ckpt
```

### 4. Export

```bash
.venv/bin/python scripts/export_flito_onnx.py \
  --flito-repo /tmp/ml-flito --trellis-repo /tmp/TRELLIS \
  --checkpoint flito_1step.ckpt \
  --output-dir public/models
```

DINOv2 and the TRELLIS decoder are downloaded on first run. Every part is checked against the PyTorch module it came from (`--skip-verify` turns that off). The export runs on a 16 GB machine; expect most of an hour on a laptop. On Apple silicon, `--device mps` (or `cuda` on NVIDIA) makes tracing the DiT much faster.

Optional flags:

- `--stages dino,dit,voxel,gs` to (re)export a subset
- `--example-image object.png` to trace and check with a real image instead of random input
- `--dit-parts 6` / `--dino-parts 3` to change how the big networks are split
- `--device mps|cuda` to run the PyTorch side on a GPU

### 5. (Optional) Check the export without a browser

```bash
.venv/bin/python scripts/run_flito_onnx.py --models public/models --image object.png --output object.ply
```

This runs the same pipeline with native ONNX Runtime on the CPU (under three minutes on an M1) and is the reference for what the web worker does.

## Hosting the model files

To host your own copy, upload the contents of `public/models/` (the `.onnx` parts, `flito_web.json`, and a copy of Apple's `LICENSE_MODEL`) to a bucket or CDN that sends CORS headers for your site's origin (and exposes `Content-Length`), and build with:

```bash
VITE_FLITO_MODEL_BASE_URL=https://your-bucket.example.com/flito/ bun run build
```

`.vercelignore` keeps the model files out of the site deploy.

## How it works (high level)

- React + TypeScript UI (`src/`)
- ONNX Runtime Web worker for inference (`src/workers/flitoWorker.ts`). It keeps one session alive at a time: create a part, run it, release it, move on.
- The DiT's attention runs one head at a time. The sequence is 9,662 tokens, so all 24 heads at once would need a 9 GB tensor.
- The Gaussian decoder attends inside 8³-voxel windows that depend on the predicted shape; the worker groups the voxels and feeds padded windows to the exported layers.
- Browser-side PLY writer: the decoder's output rows are already in 3DGS `.ply` column order.
- FLiTo works in a Z-up frame and sees the input photo from the +X axis. The Gaussians are written as is; the default camera (also baked into the `.ply` header) starts on +X with Z up, like Apple's demo.
- In-page preview with [`@mkkellogg/gaussian-splats-3d`](https://github.com/mkkellogg/GaussianSplats3D) or [Aholo](https://www.npmjs.com/package/@manycore/aholo-viewer)

## Troubleshooting 🛠️

### "Could not load …/flito_web.json"

The model files could not be fetched. With your own export, check that `public/models/` holds it and `VITE_FLITO_MODEL_BASE_URL=/models/` is set; with a bucket, check its CORS rules allow your origin.

### "expected magic word ... found 3c 21 64 6f" (WASM error)

This means a WASM file request returned HTML instead.

Try:
- run the app with `bun dev` (not `file://...`)
- restart the dev server after `bun install`
- verify these load in your browser:
  - `/ort/ort-wasm-simd-threaded.asyncify.mjs`
  - `/ort/ort-wasm-simd-threaded.asyncify.wasm`

### Generation is very slow or the tab crashes

FLiTo is a 740M-parameter generator plus a 300M-parameter image encoder; browser inference is heavy.

Try:
- Chrome or Edge (desktop) with WebGPU enabled. Without WebGPU the app falls back to WASM, which is not practical for this model.
- closing other GPU- and memory-heavy tabs/apps
- a lower `SH degree` or `Max gaussians` if the preview struggles (the model emits 64 Gaussians per occupied voxel, often over a million)

### The result looks wrong

- FLiTo was trained on single objects (Objaverse), with few people and animals. Scenes and portraits work poorly.
- The cut-out matters. If the automatic background removal misses, upload a PNG with your own transparent background.
- The model is generative: try another seed.

## Tech stack

- [Bun](https://bun.sh/)
- [React](https://react.dev/)
- [TypeScript](https://www.typescriptlang.org/)
- [Vite](https://vite.dev/)
- [ONNX Runtime Web](https://onnxruntime.ai/)
- [GaussianSplats3D viewer](https://github.com/mkkellogg/GaussianSplats3D)

## Project status

Working prototype / experimental. 🧪

The app runs end-to-end in the browser (tested in Chrome on an M1 MacBook with 16 GB), but performance and compatibility depend heavily on browser WebGPU support and your machine's available memory.
