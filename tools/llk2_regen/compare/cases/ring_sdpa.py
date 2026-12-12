# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Kernel-level cases for ring_joint_scaled_dot_product_attention (the ring SDPA compute kernel, 1.0 vs LLK 2.0).

Usage (board, one chip: a 1x1 mesh, ring size 1):
  compare.py kernel --case tools/llk2_regen/compare/cases/ring_sdpa.py:wan_1chip --mesh 1x1 --switch TT_LLK2 --out r.json
  timing.py kernel --case tools/llk2_regen/compare/cases/ring_sdpa.py:wan_1chip --mesh 1x1 --out t.json
ttsim 2x2 (ring size 2 on the sequence axis, 2 head shards, as the DiT's bh_qb_ge config; fast dispatch):
  TTSIM_FAST_DISPATCH=1 tools/llk2_regen/ttsim_env.sh bh_x4 -- python .../compare.py kernel \
      --case .../ring_sdpa.py:small_2x2 --mesh 2x2 --fabric FABRIC_1D --switch TT_LLK2 --out r.json

The DiT's call: Q/K/V bf16 [1, heads, seq, 128] sharded on the sequence over the ring axis (mesh axis 0) and on
heads over axis 1, joint tensors of length 0, logical_n as a device tensor (the traced has_logical_n_tensor=1),
q_chunk 128, k_chunk 512, HiFi2, 16-bit Dest, exp_approx_mode False, min_blocked_pack_tiles 2, Linear topology.
The output is the spatial output, tile padding included (rows past logical_n are compared as well).
Cases (FUNC(device, seed)):
  wan_1chip      the traced per-device Q shape (20 heads x 16384 x 128) on one chip; logical 16376 (a partial key
                 tile with 24 live columns, as Wan's 32760 on 2 chips)
  narrow_1chip   10 heads, logical 15990: the last K chunk has 4 live tiles, the last one partial (22 columns)
  small_1chip    4 heads x 2048, logical 2040 (quick)
  small_2x2      2x2 mesh: 8 heads x 4096 total (4 per device), logical 4088: ring size 2, one Q chunk per core
  staging_2x2    2x2 mesh: 24 heads x 4096 (12 per device), logical 3990: two Q chunks on most cores (staging through
                 the writer between ring iterations), the last K chunk narrowed to 13 tiles with a partial one
Negative control: REGEN_RING_NEGCTL=1 at launch (--b-env REGEN_RING_NEGCTL=1) passes a logical length one K chunk
(512 tokens) shorter, standing in for a kernel that drops a K chunk: the comparison must fail.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ttnn  # noqa: E402

from cmp_inputs import generate  # noqa: E402


def _ring_case(mesh, seed, heads, seq, logical, d=128, qc=128, kc=512, num_links=1, golden=False):
    """mesh: the harness's MeshDevice. Ring axis 0 (sequence), head axis 1."""
    rows, cols = tuple(mesh.shape)
    rp_axis, up_axis = 0, 1
    full = mesh.compute_with_storage_grid_size()
    # As the DiT (attention_wan.py): the last core column is reserved for the CCL, column-major CCL cores.
    sdpa_grid = (full.x - 1, full.y)
    ccl_offset = (full.x - 1, 0)
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(full.x - 1, full.y - 1))})
    sub_device_id = ttnn.SubDeviceId(0)
    manager = mesh.create_sub_device_manager([ttnn.SubDevice([crs])], 0)
    mesh.load_sub_device_manager(manager)
    mesh.set_sub_device_stall_group([sub_device_id])
    # Ping-pong semaphore pairs, as the DiT's CCL manager.
    sems = [[ttnn.create_global_semaphore(mesh, crs, 0) for _ in range(2)] for _ in range(2)]

    shard = [None, None]
    shard[rp_axis], shard[up_axis] = 2, 1
    ag_dims = [None, None]
    ag_dims[up_axis] = 1
    joint_dims = [None, None]
    joint_dims[up_axis] = 1

    def to_mesh(t, dims):
        return ttnn.from_torch(
            t,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(rows, cols), dims=dims),
        )

    q, k, v = (generate({"shape": [1, heads, seq, d], "dist": "activation"}, seed, i) for i in range(3))
    # Keys and values past the logical length are padding: zero, as the DiT pads them.
    for t in (q, k, v):
        t[:, :, logical:, :] = 0
    tq, tk, tv = (to_mesh(t, shard) for t in (q, k, v))
    jq, jk, jv = (to_mesh(torch.zeros(1, heads, 0, d), joint_dims) for _ in range(3))
    bufs = [[to_mesh(torch.zeros(1, heads, seq, d), ag_dims) for _ in range(2)] for _ in range(2)]

    def length_tensor(n):
        return ttnn.from_torch(
            torch.tensor([n], dtype=torch.int64).reshape(1, 1, 1, 1),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            device=mesh,
        )

    logical_t = length_tensor(logical)
    logical_negctl = length_tensor(logical - kc)
    pc = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=sdpa_grid,
        q_chunk_size=qc,
        k_chunk_size=kc,
        exp_approx_mode=False,
        min_blocked_pack_tiles=2,
    )
    ck = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )
    state = {"i": 0}

    def launch():
        i = state["i"] % 2
        state["i"] += 1
        out, _joint, _lse = ttnn.transformer.ring_joint_scaled_dot_product_attention(
            tq,
            tk,
            tv,
            jq,
            jk,
            jv,
            persistent_output_buffer_k=bufs[i][0],
            persistent_output_buffer_v=bufs[i][1],
            joint_strategy="rear",
            logical_n=logical_negctl if os.environ.get("REGEN_RING_NEGCTL") == "1" else logical_t,
            program_config=pc,
            compute_kernel_config=ck,
            dim=2,
            multi_device_global_semaphore=sems[i],
            num_links=num_links,
            cluster_axis=rp_axis,
            mesh_device=mesh,
            topology=ttnn.Topology.Linear,
            subdevice_id=sub_device_id,
            ccl_core_grid_offset=ccl_offset,
            use_column_major_ccl=True,
        )
        return out

    def run():
        out = launch()
        t = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(rows, cols), dims=shard))
        ttnn.deallocate(out)
        return t.float()

    def close():
        mesh.reset_sub_device_stall_group()
        mesh.clear_loaded_sub_device_manager()
        mesh.remove_sub_device_manager(manager)

    case = {
        "run": run,
        "launch": launch,
        "close": close,
        "meta": {
            "op": "RingJointSDPADeviceOperation",
            "mesh": [rows, cols],
            "shape_total": [1, heads, seq, d],
            "per_device_q": [1, heads // cols, seq // rows, d],
            "logical_n": logical,
            "chunks": [qc, kc],
            "logical_n_tensor": True,
        },
    }
    if golden:
        ref = torch.nn.functional.scaled_dot_product_attention(
            q[:, :, :logical].float(), k[:, :, :logical].float(), v[:, :, :logical].float()
        )
        case["golden"] = ref
    return case


def wan_1chip(device, seed):
    return _ring_case(device, seed, heads=20, seq=16384, logical=16376)


def narrow_1chip(device, seed):
    return _ring_case(device, seed, heads=10, seq=16384, logical=15990)


def small_1chip(device, seed):
    return _ring_case(device, seed, heads=4, seq=2048, logical=2040)


def small_2x2(device, seed):
    return _ring_case(device, seed, heads=8, seq=4096, logical=4088)


def staging_2x2(mesh, seed):
    # 12 heads per device x 16 Q chunks: more Q chunks than cores, so cores hold 2 (staging between ring iterations);
    # logical 3990: device 1's share ends 13 tiles into its last K chunk, the last tile partial (22 live columns).
    return _ring_case(mesh, seed, heads=24, seq=4096, logical=3990)
