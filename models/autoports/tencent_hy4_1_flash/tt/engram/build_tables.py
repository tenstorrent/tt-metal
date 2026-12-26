# SPDX-License-Identifier: Apache-2.0
"""Builds the packed engram tables once: <out>/layer<L>.e4m3 (98-byte rows, pack.cpp) and <out>/meta.npz (hash
moduli, multipliers, vocabulary map, per-head norm weights). No torch / ttnn import.
python tt/engram/build_tables.py <hf snapshot> <out dir> [threads]"""
import json
import os
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAYERS = (1, 11, 21, 31)


class Shards:
    def __init__(self, snap):
        self.snap = snap
        self.map = json.load(open(f"{snap}/model.safetensors.index.json"))["weight_map"]

    def locate(self, name):
        path = f"{self.snap}/{self.map[name]}"
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))[name]
        return path, 8 + n + h["data_offsets"][0], h

    def load(self, name):
        path, off, h = self.locate(name)
        dt = {"BF16": np.uint16, "I32": np.int32, "I64": np.int64, "F32": np.float32}[h["dtype"]]
        a = np.fromfile(path, dtype=dt, count=int(np.prod(h["shape"])), offset=off).reshape(h["shape"])
        return (a.astype(np.uint32) << 16).view(np.float32) if h["dtype"] == "BF16" else a


def main():
    snap, out = sys.argv[1:3]
    threads = sys.argv[3] if len(sys.argv) > 3 else "4"
    os.makedirs(out, exist_ok=True)
    exe = f"{out}/pack"
    subprocess.check_call(["g++", "-O3", "-march=native", "-pthread", f"{HERE}/pack.cpp", "-o", exe])
    s = Shards(snap)
    cfg = json.load(open(f"{snap}/config.json"))["text_config"]
    V = cfg["engram_n_head_per_ngram"]
    mod, mul, luts, norms = [], [], [], []
    for l in LAYERS:
        p = f"model.layers.{l}.engram_layer."
        mod.append([m for order in cfg["engram_layer_head_vocab_sizes"][str(l + 1)] for m in order])
        lut = s.load(p + "lookup_table").astype(np.int32)
        luts.append(lut)
        half = max(1, np.iinfo(np.int64).max // (int(lut.max()) + 1) // 2)  # as HF after loading: the mapped vocabulary
        g = np.random.default_rng(cfg["engram_seed"] + 10007 * (l + 1))
        mul.append(g.integers(0, half, size=cfg["engram_max_ngram_size"], dtype=np.int64) * 2 + 1)
        norms.append([s.load(p + f"lookup_per_head_norms.{h}.weight") for h in range(2 * V)])
    np.savez(f"{out}/meta.npz", layers=np.array(LAYERS), moduli=np.array(mod, np.int64), multipliers=np.array(mul),
             lookup=np.array(luts), norms=np.array(norms, np.float32), pad_id=np.array(cfg["engram_pad_id"]))  # fmt: skip
    for l, m in zip(LAYERS, mod):
        dst = f"{out}/layer{l}.e4m3"
        path, off, h = s.locate(f"model.layers.{l}.engram_layer.multi_head_embedding.embedding.weight")
        assert h["dtype"] == "BF16" and h["shape"] == [sum(m), 96], h
        if not os.path.exists(dst):
            print("layer", l, flush=True)
            subprocess.check_call([exe, path, str(off), str(h["shape"][0]), dst, threads])


main()
