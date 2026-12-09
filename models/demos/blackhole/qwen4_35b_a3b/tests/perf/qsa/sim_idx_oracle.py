# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""IDX R2 (ttsim ONLY: ``bin/sim.sh run c-idx -- python sim_idx_oracle.py``): the slow-chain STOCK paged writer ``paged_update_cache(idx_pool, key, update_idxs_tensor=block_idx, page_table=)``
is the oracle of the fused ``IDX_PAGED`` writers (R1): block ``b`` of user ``u`` lands in page ``table[u][b >> 5]``, row ``b & 31``; ``update_idx = -1`` skips the user (idle lane); every other
byte of the pool is untouched.  Checked against the host rule that R1 pins for the fused writers, so the two paths agree transitively.  Random bf16 keys, permuted tables, pool with random bytes.
"""

import os
import signal
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
if not os.environ.get("TT_METAL_SIMULATOR"):
    sys.exit("sim_idx_oracle.py: refuses to run without TT_METAL_SIMULATOR (use bin/sim.sh run c-idx -- python ...)")
signal.signal(signal.SIGTERM, signal.SIG_DFL)

import torch  # noqa: E402

import ttnn  # noqa: E402

TILE, BF, I32, RM = ttnn.TILE_LAYOUT, ttnn.bfloat16, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG
USERS, PAGES_PER_LANE, POOL = 4, 4, 24
CASES = {  # name -> block index per user (-1 = idle: skipped)
    "edges": [0, 31, 32, 127],
    "mid": [5, 36, 70, 100],
    "idle": [33, -1, 64, -1],
    "all_idle": [-1, -1, -1, -1],
}


def run(mesh, name, blocks, seed):
    g = torch.Generator().manual_seed(seed)
    pool0 = torch.randn(POOL, 1, 32, 128, generator=g).bfloat16()
    table = (
        (torch.randperm(POOL - 1, generator=g)[: USERS * PAGES_PER_LANE] + 1)
        .reshape(USERS, PAGES_PER_LANE)
        .to(torch.int32)
    )
    keys = torch.randn(1, USERS, 32, 128, generator=g).bfloat16()
    keys[:, :, 1:, :] = 0  # row 0 carries the key (the writer's tile row 0)
    cfg = ttnn.create_sharded_memory_config(
        (32, 128),
        ttnn.num_cores_to_corerangeset(USERS, ttnn.CoreCoord(8, 1), True),
        ttnn.ShardStrategy.HEIGHT,
        ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    pool = ttnn.from_torch(pool0, dtype=BF, layout=TILE, device=mesh, memory_config=DRAM)
    key = ttnn.to_memory_config(ttnn.from_torch(keys, dtype=BF, layout=TILE, device=mesh, memory_config=DRAM), cfg)
    idx = ttnn.from_torch(
        torch.tensor(blocks, dtype=torch.int32), dtype=I32, layout=RM, device=mesh, memory_config=DRAM
    )
    pt = ttnn.from_torch(table, dtype=I32, layout=RM, device=mesh, memory_config=DRAM)
    ttnn.experimental.paged_update_cache(pool, key, update_idxs_tensor=idx, page_table=pt)
    got = ttnn.to_torch(pool)
    want = pool0.clone()
    for u, b in enumerate(blocks):
        if b >= 0:
            want[table[u, b >> 5], 0, b & 31] = keys[0, u, 0]
    bad = int((got.view(torch.int16) != want.view(torch.int16)).sum())
    print(f"SUMMARY sim=1 case={name} ok={int(bad == 0)} mismatching_elements={bad}", flush=True)
    return bad == 0


def main():
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        ok = all([run(mesh, n, b, 11) for n, b in CASES.items()])
    finally:
        ttnn.close_mesh_device(mesh)
    print("RESULT", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
