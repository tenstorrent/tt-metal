# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Optional CPU preparation for fast cold starts. Store expert tiles in device face order."""

import argparse
import hashlib
import os
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import save_file

from ...reference.weights import Checkpoint
from .. import packing


def artifact(ckpt, index):
    root = os.getenv("INKLING_LOCAL")
    if not root:
        return None
    # Include source identity and geometry. An alternate snapshot cannot reuse these pages.
    digest = hashlib.sha256(b"inkling.tp4.bf16.expert_tiles.v1")
    sources = [
        ckpt.path / "config.json",
        ckpt.path / "model.safetensors.index.json",
        Path(packing.__file__),
        Path(__file__),
        Path(__file__).resolve().parents[2] / "reference/weights.py",
    ]
    for path in sources:
        digest.update(path.read_bytes())
    prefix = f"layers.{index}.mlp.experts."
    for f in sorted({p for k, p in ckpt.files.items() if k.startswith(prefix)}):
        st = f.stat()
        digest.update(str((f.resolve(), st.st_size, st.st_mtime_ns, st.st_ino)).encode())
    return Path(root) / "expert_tiles" / f"{index:02}_{digest.hexdigest()}.safetensors"


def tile(x):
    # Last two axes are [K, 32]. Within a tile store TL, TR, BL, BR.
    return x.view(-1, 2, 16, 2, 16).transpose(2, 3).contiguous().view(-1, 1024)


def build(ckpt, index):
    dst = artifact(ckpt, index)
    if dst is None:
        raise RuntimeError("Set INKLING_LOCAL to the model's cache directory")
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    w = {
        k: ckpt.tensor(f"layers.{index}.{k}", dtype=torch.bfloat16)
        for k in ("mlp.experts.w13_weight", "mlp.experts.w2_weight")
    }
    parts = [packing.expert(w, r) for r in range(4)]
    data = {k: torch.cat([tile(p[j]) for p in parts]) for j, k in enumerate(("w13", "w2"))}
    tmp = dst.with_suffix(f".{os.getpid()}.part")
    save_file(data, tmp)
    tmp.replace(dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--layers", type=int, nargs="+", default=range(24))
    a = ap.parse_args()
    ckpt = Checkpoint(a.checkpoint)
    torch.set_num_threads(6)
    for index in a.layers:
        start = perf_counter()
        build(ckpt, index)
        print("prepared", index, perf_counter() - start, flush=True)
