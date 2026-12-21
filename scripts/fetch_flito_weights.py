#!/usr/bin/env python3
"""Download only the parts of a FLiTo checkpoint that the web export needs.

A FLiTo ``.ckpt`` is a 4 GB zip that also holds a second (non-EMA) copy of the generator and the
tokenizer's encoder and mesh decoders, none of which the browser pipeline uses. This script writes a
*sparse* file with the same byte layout as the checkpoint, filled in only where the needed entries
live (about 3.5 GB of real data), using a few large parallel HTTP range requests. The result opens
with ``flito_upstream.Checkpoint`` exactly like the full file.

Downloading the full checkpoint with a browser or ``curl -LO`` works just as well if disk is not tight.

Usage:
  python scripts/fetch_flito_weights.py --output flito_1step.sparse.ckpt
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import os
import subprocess
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flito_upstream as fu  # noqa: E402

CHECKPOINT_URL = "https://huggingface.co/apple/FLiTo/resolve/v1.0/flito_1step.ckpt"
CHUNK = 48 << 20


def curl_range(url: str, start: int, end: int) -> bytes:
    for _ in range(5):
        data = subprocess.run(["curl", "-sL", "--fail", "-r", f"{start}-{end - 1}", url], capture_output=True).stdout
        if len(data) == end - start:
            return data
    raise RuntimeError(f"range {start}-{end} of {url} failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=CHECKPOINT_URL)
    parser.add_argument("--output", default="flito_1step.sparse.ckpt")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()

    try:
        from remotezip import RemoteZip  # noqa: PLC0415
    except ImportError:
        sys.exit("this script needs `pip install remotezip`")

    with RemoteZip(args.url) as remote:
        infos = sorted(remote.infolist(), key=lambda info: info.header_offset)
        pkl = next(info for info in infos if info.filename.endswith("data.pkl"))
        root = pkl.filename[: -len("data.pkl")]
        layout = fu._StructuralUnpickler(io.BytesIO(remote.read(pkl.filename))).load()
    headers = subprocess.check_output(["curl", "-sIL", args.url]).decode().lower()
    total = int(headers.split("content-length:")[-1].split()[0])

    wanted = {
        f"{root}data/{ref.key}"
        for name, ref in layout["state_dict"].items()
        if isinstance(ref, fu.TensorRef) and name.startswith(fu.NEEDED_PREFIXES)
    }
    ranges = [[max(0, total - (8 << 20)), total]]  # the zip's central directory
    for index, info in enumerate(infos):
        end = infos[index + 1].header_offset if index + 1 < len(infos) else total
        if info.filename in wanted or info is pkl or info.file_size < 4096:
            ranges.append([info.header_offset, end])
    ranges.sort()
    merged: list[list[int]] = []
    for start, end in ranges:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    chunks = [(s, min(s + CHUNK, end)) for start, end in merged for s in range(start, end, CHUNK)]
    need = sum(end - start for start, end in merged)
    print(f"{len(wanted)} tensors: fetching {need / 1e9:.2f} GB of {total / 1e9:.2f} GB", flush=True)

    with open(args.output, "wb") as f:
        f.truncate(total)
    done = [0]

    def fetch(chunk):
        start, end = chunk
        data = curl_range(args.url, start, end)
        with open(args.output, "r+b") as f:
            f.seek(start)
            f.write(data)
        done[0] += end - start
        print(f"\r{done[0] / 1e9:.2f} / {need / 1e9:.2f} GB", end="", flush=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(fetch, chunks))
    with zipfile.ZipFile(args.output) as local:
        assert local.read(pkl.filename)
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
