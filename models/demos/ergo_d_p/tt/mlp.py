# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo's ungated ReLU^2 MLP, tensor-parallel over the TP columns.

``down(relu(up(x))^2)``: the dense MLP of layer 0 (8192 -> 32768) and the shared expert of every MoE layer
(8192 -> 8192). ``up`` is column-parallel, ``down`` row-parallel, and the partial sums are reduce-scattered
over TP into the hidden slice of the sharded residual stream, fused with ``down`` in one op.

The shared expert runs on its own sub-device beside the MoE dispatch, as DeepSeek prefill's TtMoe runs its shared
expert, so every op is confined to that sub-device: ``up`` takes a 2D config sized to its grid, ReLU and the square run
as one op on its cores, and the fused ``down`` and reduce-scatter on its grid, Linear because a ring reduce-scatter
beside dispatch deadlocks the fabric routers (DeepSeek TtMoe). The ``up`` config is ttnn's all-DRAM auto config for the
grid it runs on. Its K block depends only on the grid's column count, and the sub-device keeps every column, so each
output tile of ``up`` sums its K products in the order the full grid does.
"""

import ttnn
from models.demos.gpt_oss_d_p.utils.general_utils import get_cache_file_name

# Half-sync DST holds 4 fp32 tiles.
FP32_DST_TILES = 4
RELU_SQUARED = [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU), ttnn.UnaryWithParam(ttnn.UnaryOpType.SQUARE)]


def _program_config(
    grid: ttnn.CoreCoord, m_tiles: int, k_tiles: int, n_tiles: int
) -> ttnn.MatmulMultiCoreReuseMultiCastProgramConfig:
    """ttnn's all-DRAM 2D auto config on ``grid``: M over rows, N over columns, K block ``k_tiles / columns`` or 1,
    and the largest subblock the fp32 DST holds, squarest first."""
    per_core_m = -(-m_tiles // grid.y)
    per_core_n = -(-n_tiles // grid.x)
    subblock_h, subblock_w = max(
        (
            (h, w)
            for h in range(1, per_core_m + 1)
            for w in range(1, per_core_n + 1)
            if per_core_m % h == 0 and per_core_n % w == 0 and h * w <= FP32_DST_TILES
        ),
        key=lambda hw: (hw[0] * hw[1], -abs(hw[0] - hw[1]), hw[0]),
    )
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=grid,
        in0_block_w=k_tiles // grid.x if k_tiles % grid.x == 0 else 1,
        out_subblock_h=subblock_h,
        out_subblock_w=subblock_w,
        per_core_M=per_core_m,
        per_core_N=per_core_n,
        transpose_mcast=False,
        fuse_batch=False,
    )


class ReluSquaredMLP:
    def __init__(
        self,
        mesh_device,
        up,
        down,
        ccl_manager,
        mesh_config,
        cache_path,
        sub_device_id: ttnn.SubDeviceId | None = None,
        sub_device_cores: ttnn.CoreRangeSet | None = None,
    ):
        """``up`` ``[hidden, inter]`` and ``down`` ``[inter, hidden]`` as ``[in, out]``, or None from cache.

        Runs on the cores of sub-device ``sub_device_id`` when given, else on the whole grid."""
        self.ccl = ccl_manager
        self.mesh_config = mesh_config
        self.sub_device_id = sub_device_id
        self.sub_device_cores = sub_device_cores
        self.grid = (
            mesh_device.compute_with_storage_grid_size()
            if sub_device_cores is None
            else sub_device_cores.bounding_box().grid_size()
        )
        self.up, down = (
            ttnn.as_tensor(
                None if w is None else w[None, None],
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=mapper,
                cache_file_name=get_cache_file_name(cache_path, name),
            )
            for w, mapper, name in (
                (up, mesh_config.column_parallel(mesh_device), "up"),
                (down, mesh_config.row_parallel(mesh_device), "down"),
            )
        )
        # The fused down takes a (K, N) weight.
        self.down = ttnn.reshape(down, (down.shape[-2], down.shape[-1]))
        self.compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.down_compute = ttnn.ComputeConfigDescriptor(math_fidelity=self.compute.math_fidelity)

    def _linear(self, x: ttnn.Tensor, w: ttnn.Tensor) -> ttnn.Tensor:
        """``x @ w`` in bf16 on this MLP's grid, in DRAM: an L1 output could land on running dispatch CBs."""
        m_tiles = x.padded_shape[-2] // ttnn.TILE_SIZE
        k_tiles = w.padded_shape[-2] // ttnn.TILE_SIZE
        n_tiles = w.padded_shape[-1] // ttnn.TILE_SIZE
        return ttnn.linear(
            x,
            w,
            dtype=ttnn.bfloat16,
            program_config=_program_config(self.grid, m_tiles, k_tiles, n_tiles),
            compute_kernel_config=self.compute,
            sub_device_id=self.sub_device_id,
        )

    def project_up(self, x: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """``x @ up`` and the two buffers ``finish`` fills, the first half of the MLP: the caller may launch other work
        before ``finish``, which allocates nothing, so it cannot write into a buffer that work has freed but still reads.
        """
        h = self._linear(x, self.up)
        out_shape = (*tuple(h.shape)[:-1], x.shape[-1] // self.mesh_config.tp)
        squared, out = (
            ttnn.empty(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, x.device(), ttnn.DRAM_MEMORY_CONFIG)
            for shape in (h.shape, out_shape)
        )
        return h, squared, out

    def finish(self, projected: tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]) -> ttnn.Tensor:
        """``down(relu(h)^2)`` reduce-scattered over TP, from ``project_up``'s tensors. Frees all but the output."""
        h, squared, out = projected
        ttnn.unary_chain(h, RELU_SQUARED, output_tensor=squared, sub_core_grids=self.sub_device_cores)
        h.deallocate(True)
        ttnn.experimental.matmul_reduce_scatter_prefill(
            squared,
            self.down,
            cluster_axis=self.mesh_config.tp_axis,
            scatter_dim=-1,
            topology=self.ccl.topology if self.sub_device_id is None else ttnn.Topology.Linear,
            num_links=self.ccl.num_links,
            compute_kernel_config=self.down_compute,
            output_tensor=out,
            use_column_major_ccl=True,
            subdevice_id=self.sub_device_id,
        )
        squared.deallocate(True)
        return out

    def __call__(self, x: ttnn.Tensor) -> ttnn.Tensor:
        return self.finish(self.project_up(x))
