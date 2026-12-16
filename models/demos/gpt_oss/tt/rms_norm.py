# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from torch import nn

import ttnn
from models.demos.gpt_oss.config import MeshConfig, ModeConfig
from models.demos.gpt_oss.settings import flag
from models.demos.gpt_oss.tt.norm import rms_norm as blocksq_rms_norm
from models.demos.gpt_oss.tt.topo import ring_topology as _ring_topology
from models.demos.gpt_oss.utils.general_utils import get_cache_file_name, get_default_num_links


def prefill_norm_compute():
    """GPT_OSS_PREFILL_NORM_FP32=1 (gpt-oss-20b release settings) gives the (prefill) ttnn.rms_norm FP32 accumulation,
    HiFi4 and the exact rsqrt; without a compute config the op sums the squares in a BF16 DST and uses approximate math,
    which underestimates the variance (normed output ~4-5% too large, measured per layer against the reference)."""
    if not flag("GPT_OSS_PREFILL_NORM_FP32"):
        return None
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )


def tile_weight(w):
    """A ROW_MAJOR [.., hidden / 32, 32] norm weight as TILE-layout [1, 1, 1, hidden] (lets ttnn.rms_norm stream the row
    when full-width circular buffers do not fit in the free L1; see RMSNorm.set_small)."""
    h = 1
    for d in w.shape:
        h *= int(d)
    r = ttnn.reshape(ttnn.to_layout(w, ttnn.ROW_MAJOR_LAYOUT), [1, 1, 1, h])
    return ttnn.to_layout(r, ttnn.TILE_LAYOUT)


class RMSNorm(nn.Module):
    def __init__(self, mesh_device, hf_config, state_dict, tensor_cache_path=None, mesh_config=None):
        super().__init__()
        self.prefill_compute = prefill_norm_compute()
        if state_dict:
            torch_weight = state_dict["weight"].reshape((1, 1, -1, ttnn.TILE_SIZE))
        else:
            torch_weight = None

        # Use MeshConfig for clean parallelization
        self.mesh_config = mesh_config or MeshConfig(mesh_device.shape, decode=ModeConfig(tp=mesh_device.shape[1]))
        self.is_distributed = False  # self.mesh_config.tp > 1
        self.tt_weight = ttnn.as_tensor(
            torch_weight,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            cache_file_name=get_cache_file_name(tensor_cache_path, "weight"),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=(
                self.mesh_config.shard_mapper(mesh_device, mesh_dims=(None, -2)) if self.is_distributed else None
            ),
        )

        self.eps = hf_config.rms_norm_eps
        self.mesh_device = mesh_device
        self.small_w = None  # TILE-layout [1, 1, 1, hidden] weight of the streaming form (set_small)

    def set_small(self, on):
        """Run forward (prefill) with a TILE-layout weight. ttnn.rms_norm's interleaved programme sizes its circular
        buffers from the allocator's free L1 and streams the row in blocks when full-width ones do not fit, but only
        for a TILE-layout weight: with the ROW_MAJOR one it keeps full-width buffers (ending near 1 MB of L1 for
        gpt-oss-20b's hidden size), which clash with a caller's resident L1 below that (the batched DFlash runners with
        the batch-1 one). Allocates the weight now (before any trace capture)."""
        if on and self.small_w is None:
            self.small_w = tile_weight(self.tt_weight)
        elif not on and self.small_w is not None:
            self.small_w.deallocate(True)
            self.small_w = None

    def forward(self, x):
        if self.is_distributed:
            activation_grid_bounding_box_size = x.memory_config().shard_spec.grid.bounding_box().grid_size()
            shard_height, shard_width = x.memory_config().shard_spec.shape
            program_config = ttnn.LayerNormShardedMultiCoreProgramConfig(
                compute_with_storage_grid_size=activation_grid_bounding_box_size,
                subblock_w=1,
                block_h=ttnn.core.divup(shard_height, ttnn.TILE_SIZE),
                block_w=ttnn.core.divup(shard_width, ttnn.TILE_SIZE),
                inplace=False,
            )
            # If the activation is sharded, we need to use an optimized rmsnorm

            tt_gathered_stats_memory_config = ttnn.create_sharded_memory_config(
                shape=[1, 1, 32, 32 * self.mesh_shape[1]],
                core_grid=ttnn.CoreGrid(y=1, x=1),
                strategy=ttnn.ShardStrategy.WIDTH,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
            )
            # Run distributed rmsnorm part 1
            tt_stats = ttnn.rms_norm_pre_all_gather(x, program_config=program_config, dtype=ttnn.bfloat16)

            # AllGather stats
            tt_gathered_stats = ttnn.all_gather(
                tt_stats,
                dim=3,
                num_links=get_default_num_links(self.mesh_device),
                cluster_axis=1,
                mesh_device=self.mesh_device,
                memory_config=tt_gathered_stats_memory_config,
                topology=_ring_topology(),
            )
            ttnn.deallocate(tt_stats)

            # Run distributed rmsnorm part 2
            tt_output = ttnn.rms_norm_post_all_gather(
                x,
                tt_gathered_stats,
                program_config=program_config,
                epsilon=self.eps,
                weight=self.tt_weight,
                dtype=ttnn.bfloat16,
                stats=tt_gathered_stats,
            )
            ttnn.deallocate(tt_gathered_stats)
            return tt_output
        elif self.small_w is not None and not x.is_sharded():
            # (TT_LN_RMS_BLOCKSQ=1: the calls whose full-width buffers do not fit run the model-local block-squared
            # plan, tt/norm; every other call is ttnn.rms_norm)
            return blocksq_rms_norm(
                x, weight=self.small_w, epsilon=self.eps, compute_kernel_config=self.prefill_compute
            )
        else:
            tt_output = ttnn.rms_norm(
                x,
                weight=self.tt_weight,
                epsilon=self.eps,
                # program_config=program_config,
                compute_kernel_config=self.prefill_compute,
            )
            return tt_output

    def forward_sharded(self, x):
        """Batched decode residual stream (batched_decode.py): width-sharded multi-core norm on the activation's own
        shards."""
        from .batched_decode import sharded_norm_program_config

        return ttnn.rms_norm(
            x,
            weight=self.tt_weight,
            epsilon=self.eps,
            program_config=sharded_norm_program_config(x.memory_config()),
            memory_config=x.memory_config(),
        )
