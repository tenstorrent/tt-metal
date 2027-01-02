# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.common.utility_functions import copy_to_buffer
from models.ttt_compat.tt.common import Mode

TILE = 32
SHARD_HEIGHT = TILE  # Current ttnn.rms_norm implementation requires shard height to be a single tile


class RMSNorm(LightweightModule):
    """
    RMSNorm supporting replication over a MeshDevice and sharding within devices.

    This class implements a Root Mean Square Normalization (RMSNorm) that can be
    distributed across multiple devices and cores. If the `device` parameter is a
    MeshDevice, the weights and computations are replicated across all devices in
    the mesh. Expects an interleaved input tensor, can optionally output a sharded tensor.

    Args:
        device: The device or MeshDevice on which to perform the computations.
        state_dict: The state dictionary containing the model parameters.
        dim: Input dimension (e.g. model hidden dimension size).
        layer_num: The layer number to determine the weight key in the state dictionary.
        weight_key: The key for retrieving the weight from the state dictionary.
        weight_cache_path: Optional path for caching the tilized weights.
        weight_memory_config: Configuration for the weight memory, default is DRAM_MEMORY_CONFIG.
        weight_dtype: The data type for the tensors, bfp8_b hits >0.999 PCC in the models we tested.
        model_config: Optional configuration dictionary for the model.
        eps (float): Small value to avoid division by zero in normalization, default is 1e-05.

    If model_config is provided, it must specify SHARDED_NORM_INPUT_MEMCFG, SHARDED_NORM_PRGM_CFG
    and SHARDED_NORM_OUTPUT_MEMCFG. If not provided, default configurations will be generated.
    """

    # Per-core tiles of one block-sharded short-prefill norm buffer. The factory also keeps two Float32 buffers of
    # the same size, so 128 tiles fills a core's L1; 64 is the largest size measured to allocate.
    MAX_SHORT_PREFILL_BLOCK_TILES = 64

    def __init__(
        self,
        device,
        dim,
        state_dict,
        weight_key,
        layer_num=None,
        state_dict_prefix=None,
        weight_cache_path=None,
        weight_memory_config=ttnn.DRAM_MEMORY_CONFIG,
        weight_dtype=ttnn.bfloat16,
        is_distributed=None,
        eps: float = 1e-05,
        add_unit_offset=False,
        sharded_program_config=None,
        sharded_output_config=None,
        output_mem_config=None,
        ccl_topology=ttnn.Topology.Ring,
        tt_ccl=None,
        fp32_dest_acc_en=True,
    ):
        super().__init__()
        self.device = device
        self.eps = eps
        self._short_prefill_configs = {}
        self.is_distributed = is_distributed
        self.ccl_topology = ccl_topology
        self.tt_ccl = tt_ccl
        self.add_unit_offset = add_unit_offset

        if state_dict_prefix:
            weight_name = f"{state_dict_prefix}{weight_key}.weight"
        else:
            if layer_num is None:
                weight_name = f"{weight_key}.weight"
            else:
                weight_name = f"layers.{layer_num}.{weight_key}.weight"

        torch_weight = (
            state_dict[weight_name].unsqueeze(0).view(1, 1, dim).reshape([1, 1, dim // SHARD_HEIGHT, SHARD_HEIGHT])
        )

        # Add offset before caching
        if add_unit_offset:
            torch_weight = torch_weight + 1.0

        # Compatibility with models that don't use mesh devices (e.g. single-chip Mistral-7b)
        is_mesh_device = device.__class__.__name__ == "MeshDevice"

        self.weight = ttnn.as_tensor(
            torch_weight,
            device=device,
            dtype=weight_dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=weight_memory_config,
            cache_file_name=None if weight_cache_path is None else weight_cache_path / weight_name,
            mesh_mapper=ttnn.ReplicateTensorToMesh(device) if is_mesh_device else None,
        )

        if self.is_distributed:
            self.weight_distributed = ttnn.as_tensor(
                torch_weight,
                device=device,
                dtype=weight_dtype,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=weight_memory_config,
                cache_file_name=(
                    None if weight_cache_path is None else weight_cache_path / (weight_name + "_distributed")
                ),
                mesh_mapper=(
                    ttnn.ShardTensor2dMesh(device, dims=(None, 2), mesh_shape=list(device.shape))
                    if is_mesh_device
                    else None
                ),
            )

        self.sharded_output_config = sharded_output_config
        self.sharded_program_config = sharded_program_config
        self.output_mem_config = output_mem_config

        self.compute_kernel_config_hifi2 = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=fp32_dest_acc_en,
            packer_l1_acc=True,
        )

    def update(self, *, weight: ttnn.Tensor) -> None:
        """In-place replace the RMSNorm gamma via ``ttnn.copy``.

        HF-format input: ``weight`` is HF ``...norm.weight``, shape
        ``(1, 1, 1, dim)``, bf16, TILE, DRAM-interleaved, replicated.

        ``copy_to_buffer`` reshapes to the storage shape
        ``(1, 1, dim // SHARD_HEIGHT, SHARD_HEIGHT)`` and TILE -> ROW_MAJOR to
        match ``self.weight``. ``add_unit_offset`` is not supported (see
        assert): the caller must ship a gamma that already includes the +1.

        When ``self.weight_distributed`` (the column-sharded mirror) exists it's
        kept in sync on device: project ``self.weight`` into the sharded layout
        via ``ttnn.mesh_partition`` (the inverse of the constructor's
        ``ShardTensor2dMesh(dims=(None, 2))``, hence ``dim=2, cluster_axis=1``)
        and ``ttnn.copy`` into it. Both buffers keep their address, so captured
        traces and the prefetcher's recorded addresses stay valid.
        """
        assert not self.add_unit_offset, "RMSNorm.update does not support add_unit_offset=True"
        copy_to_buffer(weight, self.weight, self.weight.dtype)

        if getattr(self, "weight_distributed", None) is not None:
            partitioned = ttnn.mesh_partition(
                self.weight,
                memory_config=self.weight_distributed.memory_config(),
                dim=2,
                cluster_axis=1,
            )
            copy_to_buffer(partitioned, self.weight_distributed, self.weight_distributed.dtype)

    def forward(
        self,
        x: ttnn.Tensor,
        mode: Mode | str,
        in_sharded=False,
        out_sharded=False,
        norm_config=None,
    ) -> ttnn.Tensor:
        if isinstance(mode, str):
            try:
                mode = Mode(mode)
            except ValueError:
                raise ValueError(f"Invalid mode: {mode}")
        elif not isinstance(mode, Mode):
            raise ValueError(f"Invalid mode: {mode}")

        sharded_program_config = norm_config.get("sharded_program_config") if norm_config else None
        sharded_output_config = norm_config.get("sharded_output_config") if norm_config else None
        output_mem_config = norm_config.get("output_mem_config") if norm_config else None
        # Optional L1 placement for the distributed 3-op outputs (pre/gather/post); None -> DRAM default.
        distributed_out_mc = norm_config.get("distributed_output_mem_config") if norm_config else None

        # If input is sharded do sharded RMSNorm and optionally return sharded output
        program_config = sharded_program_config if in_sharded else None
        memory_config = sharded_output_config if out_sharded else None
        distributed = self.is_distributed and self.is_distributed(mode)
        weight = self.weight_distributed if distributed else self.weight

        if in_sharded:
            assert not distributed, "Distributed RMSNorm does not support sharded inputs"
        else:
            assert not out_sharded, "Non-sharded version of RMSNorm cannot output a sharded tensor"

        if distributed:
            x = self._distributed_rmsnorm(
                x,
                epsilon=self.eps,
                weight=weight,
                compute_kernel_config=self.compute_kernel_config_hifi2,
                output_memory_config=distributed_out_mc,
            )
        elif (
            mode == Mode.PREFILL and not in_sharded and (block_plan := self._short_prefill_block_config(x, norm_config))
        ):
            # The interleaved norm splits by tile rows only, so a short prompt runs on <= 4 cores.
            if len(block_plan) == 1:
                x = self._block_rms_norm(x, block_plan[0][2], weight)
            else:
                # A batch too tall for one block config is normed in row chunks with the same width split.
                dim = x.shape[-1]
                outs = [
                    self._block_rms_norm(ttnn.slice(x, [0, 0, start, 0], [1, 1, start + rows, dim]), config, weight)
                    for start, rows, config in block_plan
                ]
                x = ttnn.concat(outs, dim=-2, memory_config=x.memory_config())
                for out in outs:
                    ttnn.deallocate(out)
        else:
            x = ttnn.rms_norm(
                x,
                epsilon=self.eps,
                weight=weight,
                program_config=program_config,
                memory_config=memory_config,
                compute_kernel_config=self.compute_kernel_config_hifi2,
            )

        if in_sharded and not out_sharded:
            return ttnn.sharded_to_interleaved(x)
        else:
            if output_mem_config is not None:
                x = ttnn.to_memory_config(x, output_mem_config)
            return x

    def _block_rms_norm(self, x, block_config, weight):
        block_mem_config, block_program_config = block_config
        x_block = ttnn.to_memory_config(x, block_mem_config)
        y_block = ttnn.rms_norm(
            x_block,
            epsilon=self.eps,
            weight=weight,
            program_config=block_program_config,
            memory_config=block_mem_config,
            compute_kernel_config=self.compute_kernel_config_hifi2,
        )
        ttnn.deallocate(x_block)
        y = ttnn.to_memory_config(y_block, x.memory_config())
        ttnn.deallocate(y_block)
        return y

    def _short_prefill_block_config(self, x, norm_config=None):
        """List of (first row, rows, block config) covering x, or None for the interleaved norm."""
        if x.is_sharded() or x.layout != ttnn.TILE_LAYOUT or x.shape[0] * x.shape[1] != 1:
            return None
        rows_per_user = norm_config.get("rows_per_user") if norm_config else None
        key = (x.shape[-2], x.shape[-1], rows_per_user)
        if key not in self._short_prefill_configs:
            self._short_prefill_configs[key] = self._build_short_prefill_block_plan(x, rows_per_user)
        return self._short_prefill_configs[key]

    def _build_short_prefill_block_plan(self, x, rows_per_user=None):
        seq, dim = x.shape[-2], x.shape[-1]
        config = self._build_short_prefill_block_config(x, rows_per_user)
        if config is not None or rows_per_user is None or seq % ttnn.TILE_SIZE or dim % ttnn.TILE_SIZE:
            return None if config is None else [(0, seq, config)]
        grid = x.device().compute_with_storage_grid_size()
        width_tiles = dim // ttnn.TILE_SIZE
        cols = max(c for c in range(1, min(8, grid.x) + 1) if width_tiles % c == 0)
        max_block_h = max(1, self.MAX_SHORT_PREFILL_BLOCK_TILES // (width_tiles // cols))
        # Chunks of grid.y * block_h tile rows, then one of grid.y * k, then the rest at block_h 1.
        plan, start, tile_rows = [], 0, seq // ttnn.TILE_SIZE
        while tile_rows:
            chunk = min(max_block_h, tile_rows // grid.y) * grid.y or tile_rows
            chunk_shape = SimpleNamespace(shape=(1, 1, chunk * ttnn.TILE_SIZE, dim), device=x.device)
            config = self._build_short_prefill_block_config(chunk_shape, rows_per_user)
            if config is None:
                return None
            plan.append((start, chunk * ttnn.TILE_SIZE, config))
            start, tile_rows = start + chunk * ttnn.TILE_SIZE, tile_rows - chunk
        return plan

    def _build_short_prefill_block_config(self, x, rows_per_user=None):
        # Batched prefill passes rows_per_user: a batch of short prompts takes the same width split as one short
        # prompt, stacking block_h tile rows per core row, so each row is normed to the same bits either way.
        seq, dim = x.shape[-2], x.shape[-1]
        user_rows = seq if rows_per_user is None else rows_per_user
        if (
            seq % ttnn.TILE_SIZE
            or dim % ttnn.TILE_SIZE
            or user_rows % ttnn.TILE_SIZE
            or user_rows // ttnn.TILE_SIZE > 4
        ):
            return None
        grid = x.device().compute_with_storage_grid_size()
        tile_rows, width_tiles = seq // ttnn.TILE_SIZE, dim // ttnn.TILE_SIZE
        if width_tiles < 16:
            return None
        rows = max(r for r in range(1, grid.y + 1) if tile_rows % r == 0)
        block_h = tile_rows // rows
        if block_h > 1 and rows_per_user is None:
            return None
        cols = max(c for c in range(1, min(8, grid.x) + 1) if width_tiles % c == 0)
        if cols <= 1:
            return None
        block_w = width_tiles // cols
        if block_h > 1 and block_h * block_w > self.MAX_SHORT_PREFILL_BLOCK_TILES:
            return None
        mem_config = ttnn.create_sharded_memory_config(
            (seq, dim),
            core_grid=ttnn.CoreGrid(y=rows, x=cols),
            strategy=ttnn.ShardStrategy.BLOCK,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
        )
        program_config = ttnn.LayerNormShardedMultiCoreProgramConfig(
            compute_with_storage_grid_size=(cols, rows),
            subblock_w=max(b for b in range(1, 5) if block_w % b == 0),
            block_h=block_h,
            block_w=block_w,
            inplace=False,
        )
        return mem_config, program_config

    def _distributed_rmsnorm(
        self,
        inp,
        epsilon=None,
        weight=None,
        program_config=None,
        memory_config=None,
        compute_kernel_config=None,
        output_memory_config=None,
    ):
        assert program_config is None, "Distributed RMSNorm does not support sharded inputs"
        assert memory_config is None, "Distributed RMSNorm does not support sharded outputs"
        assert self.tt_ccl is not None, "Distributed RMSNorm requires tt_ccl"

        # Interleaved output placement for the 3 ops; default DRAM (matches the prior hardcoded behavior).
        mc = output_memory_config if output_memory_config is not None else ttnn.DRAM_MEMORY_CONFIG

        # Run distributed rmsnorm part 1
        tt_stats = ttnn.rms_norm_pre_all_gather(
            inp, compute_kernel_config=compute_kernel_config, dtype=ttnn.bfloat16, memory_config=mc
        )
        # AllGather stats
        tt_stats = ttnn.experimental.all_gather_async(
            tt_stats,
            persistent_output_buffer=None,
            dim=3,
            multi_device_global_semaphore=self.tt_ccl.get_and_cycle_ag_semaphore_handles(),
            num_links=1,
            topology=self.ccl_topology,
            memory_config=mc,
            barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(),
            chunks_per_sync=10,
            num_workers_per_link=2,
            num_buffers_per_channel=2,
        )
        # Run distributed rmsnorm part 2
        tt_out = ttnn.rms_norm_post_all_gather(
            inp,
            tt_stats,
            epsilon=epsilon,
            weight=weight,
            compute_kernel_config=compute_kernel_config,
            memory_config=mc,
        )
        tt_stats.deallocate(True)

        return tt_out
