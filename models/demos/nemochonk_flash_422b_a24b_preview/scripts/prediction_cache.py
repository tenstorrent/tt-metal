# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Optional compact reference for repeated all-position Galaxy replays."""

import hashlib
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .compare_replays import reference_top1


def _update(digest, tensor):
    digest.update(f"{tensor.dtype} {tuple(tensor.shape)} ".encode())
    digest.update(tensor.detach().contiguous().view(torch.uint8).numpy())


class ReferenceTop1:
    """Reuse CPU head decisions. Never cache a device prediction or a pass/fail result."""

    def __init__(self, folder, ref):
        self.ref = ref
        weight = ref.head_weights()[2]
        self.vocab = len(weight)
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        # Changes to FP32 head math, input precision or actual head values require a fresh projection.
        root = Path(__file__).resolve().parents[1]
        self.base = hashlib.sha256(f"top1-v1 {torch.__version__} {torch.get_float32_matmul_precision()}".encode())
        self.base.update((root / "reference/model.py").read_bytes())
        self.base.update((root / "scripts/compare_replays.py").read_bytes())
        _update(self.base, weight)

    @staticmethod
    def _checksum(key, ids, gap):
        digest = hashlib.sha256(key.encode())
        _update(digest, ids)
        _update(digest, gap)
        return digest.hexdigest()

    def labels(self, hidden):
        # Include the exact ordered SP rows, so a different prompt, batch or permutation cannot alias.
        key = self.base.copy()
        _update(key, hidden)
        key = key.hexdigest()
        dest = self.folder / f"{key}.safetensors"
        if dest.is_file():
            with safe_open(dest, framework="pt") as file:
                ids, gap = file.get_tensor("ids"), file.get_tensor("gap")
                if (
                    ids.dtype != torch.int64
                    or gap.dtype != torch.float32
                    or ids.shape != (len(hidden),)
                    or gap.shape != ids.shape
                    or (ids < 0).any()
                    or (ids >= self.vocab).any()
                    or not torch.isfinite(gap).all()
                    or (gap < 0).any()
                    or (file.metadata() or {}).get("checksum") != self._checksum(key, ids, gap)
                ):
                    raise ValueError("Invalid cached reference labels")
            return ids, gap

        ids, gap = reference_top1(self.ref.logits(hidden))
        checksum = self._checksum(key, ids, gap)
        with tempfile.TemporaryDirectory(dir=self.folder) as staging:
            tmp = Path(staging) / dest.name
            save_file({"ids": ids, "gap": gap}, tmp, metadata={"checksum": checksum})
            tmp.replace(dest)
        return ids, gap
