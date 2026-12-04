"""On-demand fp32 weights from the bf16 safetensors checkpoint, and the PLE n-gram table read by row lookup.

The n-gram table (layer 1 `ple`, 128 shards x 1250028 rows x 128, bf16, ~41 GB) is memory-mapped; only the rows a
text touches are read and upcast. Shards are concatenated along rows in numeric order (shard_0, shard_1, ..., as
transformers' Concatenate(dim=0) with natural key order does).
"""

import json
import struct

import numpy as np
import torch
from safetensors import safe_open

from .common import CKPT

PREFIX = "model.language_model."
NGRAM = "layers.1.ple.ple_embedding.ngram_embedding.shard_{}.weight"


class Checkpoint:
    def __init__(self, path=CKPT):
        self.path = path
        self.weight_map = json.load(open(f"{path}/model.safetensors.index.json"))["weight_map"]
        self._handles = {}

    def _open(self, fname):
        if fname not in self._handles:
            self._handles[fname] = safe_open(f"{self.path}/{fname}", framework="pt")
        return self._handles[fname]

    def get(self, name, dtype=torch.float32):
        t = self._open(self.weight_map[name]).get_tensor(name)
        return t.to(dtype) if (dtype is not None and t.is_floating_point()) else t

    def text(self, name, dtype=torch.float32):
        return self.get(PREFIX + name, dtype)

    def layer(self, idx, dtype=torch.float32):
        """All tensors of text layer `idx` (key relative to the layer), fp32, without the n-gram table."""
        pre = f"{PREFIX}layers.{idx}."
        out = {}
        for k in self.weight_map:
            if k.startswith(pre) and "ngram_embedding.shard_" not in k:
                out[k[len(pre) :]] = self.get(k, dtype)
        return out

    def ngram_table(self):
        return NgramTable(self)


class NgramTable:
    """Row lookup into the sharded bf16 n-gram table via numpy memmap; returns fp32."""

    def __init__(self, ckpt: Checkpoint, num_shards=None):
        self.maps = []
        i = 0
        while True:
            name = PREFIX + NGRAM.format(i)
            if name not in ckpt.weight_map:
                break
            fname = f"{ckpt.path}/{ckpt.weight_map[name]}"
            with open(fname, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            info = header[name]
            assert info["dtype"] == "BF16"
            rows, dim = info["shape"]
            b0, b1 = info["data_offsets"]
            mm = np.memmap(fname, dtype=np.uint16, mode="r", offset=8 + n + b0, shape=(rows, dim))
            self.maps.append(mm)
            i += 1
        self.rows_per_shard = self.maps[0].shape[0]
        assert all(m.shape[0] == self.rows_per_shard for m in self.maps)
        self.dim = self.maps[0].shape[1]
        self.num_rows = self.rows_per_shard * len(self.maps)

    def lookup(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: int64 tensor of any shape -> fp32 [..., dim]."""
        flat = idx.reshape(-1).numpy()
        assert flat.min() >= 0 and flat.max() < self.num_rows
        out = np.empty((flat.size, self.dim), dtype=np.uint16)
        shard = flat // self.rows_per_shard
        row = flat % self.rows_per_shard
        for s in np.unique(shard):
            sel = np.nonzero(shard == s)[0]
            out[sel] = self.maps[s][row[sel]]
        bits = torch.from_numpy(out.astype(np.int32) << 16)
        return bits.view(torch.float32).reshape(*idx.shape, self.dim)
