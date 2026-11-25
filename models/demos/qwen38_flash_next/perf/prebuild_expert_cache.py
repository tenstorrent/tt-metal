# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Write the routed experts' bfloat4_b device-weight cache files (QWEN38_MOE_EXPERT_WEIGHTS=bfp4 /
bfp4-gate-up) on the host, without the Galaxy.

The first model build with a new expert format converts every layer's experts from the checkpoint (~5 GB read per
layer, bfloat4_b packing of 512 experts, ~75 s per layer) while it holds the Galaxy. This script does that work ahead,
on the host: bfp4 gate / up / down for every layer (bfp4-gate-up reuses the gate / up files and the bf8 down).

It opens a MOCK 8x4 Blackhole Galaxy (TT_METAL_MOCK_CLUSTER_DESC_PATH, no /dev/tenstorrent access): the mesh object
only gives the mesh mappers and the chips' DRAM bank layout. ttnn.as_tensor(device=None) writes the same files, with
the same memory configs, the model's Qwen38MoE writes; a file that exists is skipped. Names and packing come from
tt/moe.py, so the model loads these files instead of reading the checkpoint.

  TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_galaxy.yaml \\
  TT_METAL_INSPECTOR_RPC=0 python models/demos/qwen38_flash_next/perf/prebuild_expert_cache.py \\
      --checkpoint $HF_MODEL --cache-dir ~/tt_cache/BHGLX/tensor_cache_bfp8_mesh8x4
"""

import argparse
import os
import time
from pathlib import Path

from loguru import logger

import ttnn
from models.demos.qwen38_flash_next.tt.moe import EXPERT_WEIGHTS, packed_local_experts
from models.demos.qwen38_flash_next.tt.weight_mapping import Qwen4ExpCheckpoint

HIDDEN, INTER, EXPERTS = 2560, 640, 512  # Flash-Next routed expert dims (checked against the checkpoint below)


def cache_file(cache_dir, name, dtype, layout=ttnn.TILE_LAYOUT):
    return Path(f"{cache_dir / name}_dtype_{dtype.name}_layout_{layout.name}.tensorbin")


def write(make, mapper, cache_dir, name, dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """One cache file as Qwen38MoE's put() writes it (as_tensor with the model's mapper and memory config)."""
    path = cache_file(cache_dir, name, dtype)
    if path.is_file():
        return False
    t = ttnn.as_tensor(
        make().contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=None,
        memory_config=memory_config,
        mesh_mapper=mapper,
        cache_file_name=str(cache_dir / name),
    )
    del t
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="Flash-Next checkpoint dir (HF_MODEL)")
    p.add_argument("--cache-dir", required=True, type=Path, help="the model's weight cache dir (layers.<i>/mlp below)")
    p.add_argument("--layers", type=int, nargs="*", help="layer indices (default: all)")
    a = p.parse_args()
    assert os.environ.get(
        "TT_METAL_MOCK_CLUSTER_DESC_PATH"
    ), "run on a mock cluster: set TT_METAL_MOCK_CLUSTER_DESC_PATH"

    mesh = ttnn.open_mesh_device(ttnn.MeshShape(8, 4))
    try:
        nd = mesh.get_num_devices()
        epd = EXPERTS // nd
        expert_shard = ttnn.ShardTensorToMesh(mesh, dim=1)
        logger.info(f"mock mesh {tuple(mesh.shape)}, {nd} chips")
        ckpt = Qwen4ExpCheckpoint(a.checkpoint)
        layers = a.layers if a.layers else list(ckpt.layer_indices)
        bfp4 = EXPERT_WEIGHTS["bfp4"][0]
        for i in layers:
            t0 = time.time()
            sd = ckpt.layer(i).sub(f"layers.{i}.mlp.")
            out = a.cache_dir / f"layers.{i}" / "mlp"
            out.mkdir(parents=True, exist_ok=True)
            gate_up = sd["experts.gate_up_proj"]  # [E, 2I, H]
            down = sd["experts.down_proj"]  # [E, H, I]
            assert tuple(gate_up.shape) == (EXPERTS, 2 * INTER, HIDDEN), gate_up.shape
            assert tuple(down.shape) == (EXPERTS, HIDDEN, INTER), down.shape
            written = []
            # bfp4 gate / up and down (bfp4-gate-up reuses the gate / up files and the bf8 down the model has)
            specs = [
                (lambda: packed_local_experts(gate_up[:, :INTER], nd, epd, HIDDEN, INTER), "experts_gate_packed"),
                (lambda: packed_local_experts(gate_up[:, INTER:], nd, epd, HIDDEN, INTER), "experts_up_packed"),
                (lambda: down.transpose(1, 2)[None], "experts_down"),
            ]
            for make, name in specs:
                if write(make, expert_shard, out, name, bfp4):
                    written.append(name)
            del gate_up, down, sd
            logger.info(f"layer {i}: wrote {written or 'nothing (all cached)'} in {time.time() - t0:.0f} s")
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
