# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""`swiglu_last_chunk` for all_gather_minimal_matmul_async on the Blackhole galaxy.

One op over [W_a (plain chunks) | W_b (tile-pair-interleaved gate/up)] must write the same bytes as the two ops it
replaces: the chunked matmul over W_a and the fused-SwiGLU matmul over W_b. The shapes give each separate op one N
block per core, so both sum K in the order the grouped split uses. The first fused call builds one program; calls on
fresh activations take it from the cache. The grouped split runs on the 1D fabric Ring unicast path only: Fabric2D,
use_mcast and Linear are refused.
"""

import pytest
import torch
import ttnn
from tt_py_test_utils_common.utility_functions import is_wormhole_b0

from models.common.utility_functions import comp_pcc
from models.tt_dit.utils.tensor import prepare_for_fused_swiglu

TILE = 32
M, K = 8192, 3072
PLAIN_CHUNK = 768  # per device; three plain chunks
SWIGLU_OUT = 1152  # per device; the SwiGLU chunk's weight is twice as wide
CORE_GRID = ttnn.CoreCoord(12, 9)  # transposed: 9 N cores, 8 tiles of each group per core


def router_config(max_payload_size):
    config = ttnn.FabricRouterConfig()
    config.max_packet_payload_size_bytes = max_payload_size
    return config


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True, ids=["4x8"])
@pytest.mark.parametrize(
    "device_params",
    [
        {
            "fabric_config": ttnn.FabricConfig.FABRIC_1D_RING,
            "fabric_router_config": router_config(4096),
        },
        {
            "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
            "fabric_router_config": router_config(4096),
        },
    ],
    indirect=True,
    ids=["fabric_ring", "fabric_2d"],
)
def test_all_gather_minimal_matmul_swiglu_last_chunk(mesh_device, expect_error):
    if is_wormhole_b0():
        pytest.skip("core grid (12, 9) exceeds wormhole_b0 compute grid (8x8), blackhole-only config")

    cluster_axis, sp_axis = 0, 1
    tp, sp = mesh_device.shape[cluster_axis], mesh_device.shape[sp_axis]
    m_local = M // sp
    torch.manual_seed(0)
    x = torch.randn(M, K).bfloat16()
    w_plain = [(torch.randn(K, 3 * PLAIN_CHUNK) * K**-0.5).bfloat16() for _ in range(tp)]
    gate_up = [(torch.randn(K, 2 * SWIGLU_OUT) * K**-0.5).bfloat16() for _ in range(tp)]
    w_swiglu = [prepare_for_fused_swiglu(w, ndev=1, gate_is_first=True) for w in gate_up]

    def shard(t, dims):
        return ttnn.from_torch(
            t,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
        )

    x_dims = [None, None]
    x_dims[cluster_axis], x_dims[sp_axis] = 1, 0
    w_dims = [None, None]
    w_dims[cluster_axis] = 1
    tt_x = shard(x, x_dims)
    tt_w_plain = shard(torch.cat(w_plain, dim=-1), w_dims)
    tt_w_swiglu = shard(torch.cat(w_swiglu, dim=-1), w_dims)
    tt_w_both = ttnn.concat([tt_w_plain, tt_w_swiglu], dim=-1)

    ccl_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(11, 8))})
    ag_buffer = shard(torch.zeros(m_local, K), [None, None])
    compute_config = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    default_config = ttnn.MinimalMatmulConfig(
        M_block_size=8,
        K_block_size=8,
        N_block_size=8,
        subblock_h=2,
        subblock_w=1,
        compute_with_storage_grid_size=CORE_GRID,
    )

    def agmm(weight, act=tt_x, config=default_config, topology=ttnn.Topology.Ring, **kwargs):
        return ttnn.experimental.all_gather_minimal_matmul_async(
            act,
            weight,
            config=config,
            compute_kernel_config=compute_config,
            persistent_output_buffer=ag_buffer,
            multi_device_global_semaphore=[ttnn.create_global_semaphore(mesh_device, ccl_cores, 0) for _ in range(2)],
            num_links=2,
            topology=topology,
            cluster_axis=cluster_axis,
            force_transpose=True,
            num_workers_per_link=6,
            **kwargs,
        )

    plain_sizes = [PLAIN_CHUNK] * 3
    fused_args = dict(chunks=4, chunk_sizes=plain_sizes + [2 * SWIGLU_OUT], swiglu_last_chunk=True)
    if ttnn.get_fabric_config() == ttnn.FabricConfig.FABRIC_2D_TORUS_XY:
        with expect_error(RuntimeError, "the transposed grid is not ported to Fabric2D"):
            agmm(tt_w_both, **fused_args)
        return

    def run(x, act, config=None):
        """Fused vs torch (PCC) on `x`, and on the default config vs the two separate ops (bit-equal); returns the
        programs it added."""
        if config is None:
            separate = list(agmm(tt_w_plain, act, chunks=3, chunk_sizes=plain_sizes))
            separate += list(agmm(tt_w_swiglu, act, fuse_swiglu=True))
        programs_before = mesh_device.num_program_cache_entries()
        fused = agmm(tt_w_both, act, config=config or default_config, **fused_args)
        added = mesh_device.num_program_cache_entries() - programs_before
        assert len(fused) == 4

        for c, b in enumerate(fused):
            for i, db in enumerate(ttnn.get_device_tensors(b)):
                out = ttnn.to_torch(db)
                if config is None:
                    expected = ttnn.to_torch(ttnn.get_device_tensors(separate[c])[i])
                    assert torch.equal(expected.view(torch.int16), out.view(torch.int16)), f"chunk {c} device {i}"
                t, s = divmod(i, sp)
                x_s = x[s * m_local : (s + 1) * m_local].float()
                if c < 3:
                    ref = x_s @ w_plain[t][:, c * PLAIN_CHUNK : (c + 1) * PLAIN_CHUNK].float()
                else:
                    gate, up = (x_s @ gate_up[t].float()).chunk(2, dim=-1)
                    ref = torch.nn.functional.silu(gate) * up
                passing, pcc = comp_pcc(ref, out.reshape(ref.shape).float(), 0.999)
                assert passing, f"chunk {c} device {i}: pcc {pcc}"
        return added

    # One program for the fused config: the calls on fresh activations (new input and output buffers) hit the cache.
    others = [torch.randn(M, K).bfloat16() for _ in range(2)]
    assert [run(xi, tt_x if xi is x else shard(xi, x_dims)) for xi in [x, *others]] == [1, 0, 0]
    # two SwiGLU blocks per core (even) with several M blocks per core: the deferred writes wrap the output buffer and
    # go from half-width SwiGLU blocks back to full-width plain blocks
    two_swiglu_blocks = ttnn.MinimalMatmulConfig(
        M_block_size=1,
        K_block_size=8,
        N_block_size=4,
        subblock_h=1,
        subblock_w=1,
        compute_with_storage_grid_size=CORE_GRID,
    )
    assert [run(xi, shard(xi, x_dims), two_swiglu_blocks) for xi in others] == [1, 0]

    with expect_error(RuntimeError, "swiglu_last_chunk"):
        agmm(tt_w_both, swiglu_last_chunk=True)
    with expect_error(RuntimeError, "1D fabric Ring unicast path only"):
        agmm(tt_w_both, use_mcast=True, **fused_args)
    with expect_error(RuntimeError, "1D fabric Ring unicast path only"):
        agmm(tt_w_both, topology=ttnn.Topology.Linear, **fused_args)
    # Without a config the op takes the whole 12 x 10 grid and its default blocks: 72 tiles of each group do not split
    # over 10 N cores, which validation refuses before any program is built
    with expect_error(RuntimeError, "must split evenly over the 10 N cores"):
        agmm(tt_w_both, config=None, **fused_args)
    with expect_error(RuntimeError, "needs the transposed core grid"):
        agmm(tt_w_both, transpose_core_grid=False, **fused_args)
    with expect_error(RuntimeError, "does not combine with fuse_swiglu"):
        agmm(tt_w_both, fuse_swiglu=True, **fused_args)
    # one SwiGLU block per core (odd) with several M blocks per core would read past the output buffer: refused
    several_m_blocks = ttnn.MinimalMatmulConfig(
        M_block_size=1,
        K_block_size=8,
        N_block_size=8,
        subblock_h=1,
        subblock_w=1,
        compute_with_storage_grid_size=CORE_GRID,
    )
    with expect_error(RuntimeError, "SwiGLU blocks per core"):
        agmm(tt_w_both, config=several_m_blocks, **fused_args)
