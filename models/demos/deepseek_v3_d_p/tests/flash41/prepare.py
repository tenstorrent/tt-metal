# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Check Flash SC1 prerequisites before reserving the Galaxy.

Run with DSV41_HF, DSV41_GOLDEN_CHUNK and SC1_CACHE set. Use --pack with a
single writer to prepare a dedicated cache per checkpoint. Existing files are
checked for length only. Do not reuse caches from other revisions.
"""

import argparse
import json
import os
from pathlib import Path

from safetensors import safe_open

from models.demos.deepseek_v3_d_p.tests.flash41_checkpoint import check_flash_reference
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.checkpoint import PrefillCheckpoint
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.engram_cache import prepare
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.expert_cache import SHAPES, load_experts, pack_experts


def check_reference(chunk):
    golden = chunk.parent
    ids = json.loads((golden / "metadata.json").read_text())["token_ids"]
    if chunk.name != "chunk_10" or not chunk.is_dir() or len(ids) != 56320:
        raise ValueError("Expected the last chunk of a 56,320-token reference")
    drift = json.loads((golden / "drift-s56320.json").read_text())
    for layer in range(21):
        for suffix in ["", "_at_51200"] if layer < 20 else [""]:
            expected = {}
            if layer < 20:
                expected["window_kv"] = [128, 512]
            if layer in (2, 8, 14, 20) and not suffix:
                n = 56320 if layer == 20 else 28160
                expected.update(compress_kv=[n, 512], index_k=[n, 128])
            with safe_open(golden / "kv_cache" / f"layer_{layer}{suffix}.safetensors", framework="pt") as f:
                for kind, shape in expected.items():
                    actual = f.get_slice(f"{kind}_cache_layer_{layer}").get_shape()
                    if actual != shape or "pcc" not in drift[f"state_{kind}_L{layer:02d}"]:
                        raise ValueError(f"Invalid reference {kind}, layer {layer}, suffix {suffix}")


def check(root, chunk, cache, pack=False):
    check_flash_reference(root)
    check_reference(chunk)
    ck = PrefillCheckpoint(root)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {index[name] for name in ck.names}
    for file in sorted(shards):
        if not (root / file).is_file():
            raise FileNotFoundError(root / file)
    print(f"Flash SC1 reference and {len(shards)} required shard paths checked", flush=True)
    size = 0
    for layer in (1, 14):
        if not pack and not (cache / f"layers.{layer}.engram.embed.bfp8").is_file():
            raise FileNotFoundError(f"Missing prepared Engram table for layer {layer}")
        size += prepare(root, cache, layer).stat().st_size
    for layer in range(20):
        if pack:
            pack_experts(ck, cache, layer)
        for key in SHAPES:
            size += load_experts(cache, layer, key).nbytes
    print(f"Flash SC1 ready on host, 2 Engram tables and 20 expert blocks, {size} bytes", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pack", action="store_true")
    args = cli.parse_args()
    check(*(Path(os.environ[name]) for name in ("DSV41_HF", "DSV41_GOLDEN_CHUNK", "SC1_CACHE")), pack=args.pack)
