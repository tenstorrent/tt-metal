# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Check Flash SC1 prerequisites before reserving the Galaxy.

Run with DSV41_HF, DSV41_GOLDEN_CHUNK and SC1_CACHE set. Use --pack with a
single writer to prepare a dedicated cache per checkpoint. To adopt trusted
legacy Engram files, set SC1_CACHE to a new directory and
pass --adopt FROM. This samples Engram against the source and links the
originals read-only. Both modes build fresh routed experts on a mock Galaxy. Keep the originals immutable.
Use --cache-only for startup checks without a golden reference.
"""

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path

from safetensors import safe_open

import ttnn
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.engram_cache import engram_artifact, prepare
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.expert_cache import MESH, expert_cache, pack_experts
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.identity import FlashCheckpoint


def check_reference(chunk, roles):
    golden = chunk.parent
    ids = json.loads((golden / "metadata.json").read_text())["token_ids"]
    if chunk.name != "chunk_10" or not chunk.is_dir() or len(ids) != 56320:
        raise ValueError("Expected the last chunk of a 56,320-token reference")
    drift = json.loads((golden / "drift-s56320.json").read_text())
    for role in roles:
        layer = role.layer_id
        for suffix in ["", "_at_51200"] if not role.kv_only else [""]:
            expected = {}
            if not role.kv_only:
                expected["window_kv"] = [128, 512]
            if role.writes_compressed_kv and not suffix:
                n = 56320 // role.compress_ratio
                expected.update(compress_kv=[n, 512], index_k=[n, 128])
            with safe_open(golden / "kv_cache" / f"layer_{layer}{suffix}.safetensors", framework="pt") as f:
                for kind, shape in expected.items():
                    actual = f.get_slice(f"{kind}_cache_layer_{layer}").get_shape()
                    if actual != shape or "pcc" not in drift[f"state_{kind}_L{layer:02d}"]:
                        raise ValueError(f"Invalid reference {kind}, layer {layer}, suffix {suffix}")


def check(root, chunk, cache, pack=False, adopt=None):
    ck = FlashCheckpoint(root)
    if chunk is not None:
        check_reference(chunk, ck.roles)
    with ExitStack() as stack:
        mesh = None
        if pack or adopt is not None:
            if not os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
                raise ValueError("Set TT_METAL_MOCK_CLUSTER_DESC_PATH to blackhole_galaxy.yaml")
            mesh = ttnn.open_mesh_device(ttnn.MeshShape(*MESH))
            stack.callback(ttnn.close_mesh_device, mesh)
        if adopt is not None:
            cache.mkdir(parents=True, exist_ok=False)
        size = 0
        for role in ck.roles:
            layer = role.layer_id
            if role.engram:
                if mesh is not None:
                    prepare(ck, cache, layer, adopt=adopt)
                size += engram_artifact(ck, cache, layer).verify().stat().st_size
            if not role.kv_only:
                if mesh is not None:
                    pack_experts(ck, cache, layer, mesh)
                root = expert_cache(ck, cache, layer)
                size += sum(path.stat().st_size for path in root.glob("*.tensorbin"))
    print(f"Flash SC1 ready on host, {size} packed bytes", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--pack", action="store_true")
    mode.add_argument("--adopt", type=Path, metavar="FROM")
    cli.add_argument("--cache-only", action="store_true")
    args = cli.parse_args()
    chunk = None if args.cache_only else Path(os.environ["DSV41_GOLDEN_CHUNK"])
    check(Path(os.environ["DSV41_HF"]), chunk, Path(os.environ["SC1_CACHE"]), pack=args.pack, adopt=args.adopt)
