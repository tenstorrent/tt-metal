# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Exact TP4 gated residual for Qwen3.8-Flash-Next decode.

The persistent residual is ``[1, 4, 1, 640]`` per coordinate (dim 1: the four hyper-connection branches, each holding
the coordinate's hidden slice); its tiles also read as one flat ``[1, 1, 1, 2560]`` (branch, local hidden) row for the
decode matmuls. The 1/4 branch mean is folded into the RMS gamma (a power-of-two scale is exact in BF16). The down and
injection projections are row-parallel: their outputs are partial sums until the explicit all-reduce.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.checkpoint import INDEX_SHA256, Qwen38Checkpoint
from models.demos.blackhole.qwen38_flash_next.config import Qwen38Placement
from models.demos.blackhole.qwen38_flash_next.tt.gr import Qwen38GatedResidualWeights
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    CHUNK_ROW_COUNTS,
    CHUNK_ROWS,
    MESH_SHAPE,
    TP_SIZE,
    Qwen38MeshContract,
    TensorPlacement,
    is_slab_rows,
    replicate_tensor_2d_mesh_mapper,
    require_lane_count,
    same_buffer,
    slab_l1_memory_config,
    slab_working_memory_config,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import (
    dram_sharded_matmul_configs,
    dram_sharded_row_tiles,
    dram_sharded_weight_memory_config,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.prefill_dense import Qwen38TTNNPrefillDense

TP_AXIS = 1
HIDDEN_SIZE = 2560
LOCAL_HIDDEN_SIZE = HIDDEN_SIZE // TP_SIZE
RESIDUAL_BRANCHES = 4
RESIDUAL_RANK = 320
RESIDUAL_LOCAL_SHAPE = (1, RESIDUAL_BRANCHES, 1, LOCAL_HIDDEN_SIZE)
# The branch-major residual read as one row.  Tile pages of [1,4,32,640] and
# [1,1,32,2560] coincide ((branch b, tile j) -> page 20b+j), so the view moves
# no data; (branch, local hidden) is K for down/injection and N for up.
FLAT_LOCAL_WIDTH = RESIDUAL_BRANCHES * LOCAL_HIDDEN_SIZE
FLAT_LOCAL_SHAPE = (1, 1, 1, FLAT_LOCAL_WIDTH)
BLOCK_LOCAL_SHAPE = (1, 1, 1, LOCAL_HIDDEN_SIZE)
INJECTION_SHAPE = (1, 1, 1, RESIDUAL_BRANCHES)
# One FP32 tile row carries both TP4 partials: ten down tiles, the tile holding
# the four injection coefficients, then one zero tile (zero weight columns pad
# both).  Twelve tiles let the K-padded up matmul split the whole row over two
# storage cores in one K block (decode_matmul needs K % (32 x cores) == 0).
PARTIAL_WIDTH = RESIDUAL_RANK + 2 * 32
PARTIAL_REDUCTION_SHAPE = (1, 1, 1, PARTIAL_WIDTH)
PARTIAL_REDUCTION_PADDED_SHAPE = (1, 1, 32, PARTIAL_WIDTH)
# The prefill chunk's 32-row forms.  With 32 tokens the flat (branch, local hidden) row of token j
# spans the four branch tile row-blocks, so the two zero-copy views of the 1-row read become real
# permutes; every matmul still sees one 32-row tile and keeps its decode program.
RESIDUAL_ROWS_LOCAL_SHAPE = (1, RESIDUAL_BRANCHES, CHUNK_ROWS, LOCAL_HIDDEN_SIZE)
TOKEN_MAJOR_ROWS_SHAPE = (1, CHUNK_ROWS, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE)
FLAT_ROWS_LOCAL_SHAPE = (1, 1, CHUNK_ROWS, FLAT_LOCAL_WIDTH)
BLOCK_ROWS_LOCAL_SHAPE = (1, 1, CHUNK_ROWS, LOCAL_HIDDEN_SIZE)
INJECTION_ROWS_SHAPE = (1, 1, CHUNK_ROWS, RESIDUAL_BRANCHES)
PARTIAL_REDUCTION_ROWS_SHAPE = (1, 1, CHUNK_ROWS, PARTIAL_WIDTH)


PARTIAL_DTYPE = ttnn.bfloat16  # the slab's low-rank partials on their way to the other devices


def residual_rows_shape(rows: int) -> tuple[int, int, int, int]:
    """Branch-major residual rows of a chunk form (32 or 128 rows), of a prefill slab, or of 1..32 batched lanes."""

    lanes = not isinstance(rows, bool) and type(rows) is int and 1 <= rows <= CHUNK_ROWS
    if rows not in CHUNK_ROW_COUNTS and not is_slab_rows(rows) and not lanes:
        raise ValueError(
            f"GR rows path admits 1..{CHUNK_ROWS} rows, {CHUNK_ROW_COUNTS} rows or a slab row count, got {rows}"
        )
    return (1, RESIDUAL_BRANCHES, rows, LOCAL_HIDDEN_SIZE)


def block_rows_shape(rows: int) -> tuple[int, int, int, int]:
    return (1, 1, residual_rows_shape(rows)[2], LOCAL_HIDDEN_SIZE)


def injection_rows_shape(rows: int) -> tuple[int, int, int, int]:
    return (1, 1, residual_rows_shape(rows)[2], RESIDUAL_BRANCHES)


# Resident weights: local shape, dtype, mesh shard dim.  The two matmul weights
# are DRAM width-sharded across the banks for the decode program.
DEVICE_WEIGHTS = {
    "norm_scale": ((1, RESIDUAL_BRANCHES, 1, LOCAL_HIDDEN_SIZE), ttnn.float32, 3),
    "down_inject": ((1, 1, FLAT_LOCAL_WIDTH, PARTIAL_WIDTH), ttnn.bfloat16, 2),
    "up": ((1, 1, PARTIAL_WIDTH, FLAT_LOCAL_WIDTH), ttnn.bfloat16, 3),
}
MATMUL_WEIGHTS = ("down_inject", "up")
# The matmul weights' storage dtype: QWEN38_GR_WEIGHT_DTYPE = bf8 (both; the default at TP=4) | bf16 (the default at TP=8)
# | bf8-down (down_inject only) | bf8-up (up only). BF8 halves their DRAM bytes (2 x 0.98 MB per call); the kernels
# unpack it like the other BF8 matmul weights. BF8 caches use their own file names, so BF16 caches stay valid.
GR_WEIGHT_DTYPES = {
    "bf16": {},
    "bf8": {"down_inject": ttnn.bfloat8_b, "up": ttnn.bfloat8_b},
    "bf8-down": {"down_inject": ttnn.bfloat8_b},
    "bf8-up": {"up": ttnn.bfloat8_b},
}


def weight_dtype(name: str):
    choice = os.environ.get("QWEN38_GR_WEIGHT_DTYPE", "bf8" if TP_SIZE == 4 else "bf16")
    if choice not in GR_WEIGHT_DTYPES:
        raise ValueError(f"QWEN38_GR_WEIGHT_DTYPE must be one of {sorted(GR_WEIGHT_DTYPES)}, got {choice!r}")
    return GR_WEIGHT_DTYPES[choice].get(name, DEVICE_WEIGHTS[name][1])


def gr_rows_shapes(rows_or_shape, *, label: str = "GR rows") -> dict[str, Any]:
    """The rows path's local shapes for ``rows`` tokens (32 = the chunk constants above, 1..32 = batched lanes).

    ``rows_or_shape`` is the row count or a rank-4 local shape whose dim 2 is the row count.  The flat and partial
    tensors are one 32-row tile tall whatever the row count (the DRAM-sharded matmuls keep the decode program).
    """

    rows = rows_or_shape
    if isinstance(rows_or_shape, tuple):
        if len(rows_or_shape) != 4:
            raise ValueError(f"{label} must be rank 4 [1,4,rows,640] / [1,1,rows,...], got {list(rows_or_shape)}")
        rows = rows_or_shape[2]
    rows = require_lane_count(rows, label=label)
    return {
        "rows": rows,
        "residual": (1, RESIDUAL_BRANCHES, rows, LOCAL_HIDDEN_SIZE),
        "token_major": (1, rows, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE),
        "flat": (1, 1, rows, FLAT_LOCAL_WIDTH),
        "flat_padded": (1, 1, CHUNK_ROWS, FLAT_LOCAL_WIDTH),
        "block": (1, 1, rows, LOCAL_HIDDEN_SIZE),
        "injection": (1, 1, rows, RESIDUAL_BRANCHES),
        "partial": (1, 1, rows, PARTIAL_WIDTH),
        "partial_padded": (1, 1, CHUNK_ROWS, PARTIAL_WIDTH),
    }


def _shape(tensor) -> tuple[int, ...]:
    return tuple(int(item) for item in tensor.shape)


def _padded_shape(tensor) -> tuple[int, ...]:
    return tuple(int(item) for item in tensor.padded_shape)


def _deallocate(*tensors) -> None:
    for tensor in tensors:
        if tensor is not None:
            ttnn.deallocate(tensor)


def _tensor_key(tensor) -> tuple[str, int]:
    return (str(tensor.device()), int(tensor.tensor_id))


def _cache_dir(
    root: str | Path,
    checkpoint: Qwen38Checkpoint,
    mesh_contract: Qwen38MeshContract,
    tt_metal_sha: str,
    namespace: str,
    layer_index: int,
    block: str,
) -> Path:
    if namespace not in {"backbone", "mtp"}:
        raise ValueError(f"unsupported GR namespace {namespace!r}")
    if block not in {"attn", "mlp"}:
        raise ValueError(f"GR block must be attn or mlp, got {block!r}")
    if layer_index < 0:
        raise ValueError("GR layer index must be nonnegative")
    if len(tt_metal_sha) != 40 or any(character not in "0123456789abcdef" for character in tt_metal_sha):
        raise ValueError(f"tt_metal_sha must be a lowercase 40-hex revision, got {tt_metal_sha!r}")
    physical = "-".join(str(value) for value in mesh_contract.physical_ids)
    path = (
        Path(root).resolve()
        / "gr"
        / f"index-{INDEX_SHA256}"
        / f"config-{checkpoint.config.config_sha256}"
        / f"tt-metal-{tt_metal_sha}"
        / f"mesh-1x{TP_SIZE}-physical-{physical}"
        / namespace
        / f"layer-{layer_index:02d}"
        / f"{block}-gr"
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


def _validate_exact_config(source: Qwen38GatedResidualWeights) -> None:
    config = source.config
    exact = {
        "hidden_size": HIDDEN_SIZE,
        "residual_branches": RESIDUAL_BRANCHES,
        "residual_rank": RESIDUAL_RANK,
    }
    for name, expected in exact.items():
        actual = int(getattr(config, name))
        if actual != expected:
            raise ValueError(f"Qwen3.8 GR requires {name}={expected}, got {actual}")
    if float(config.rms_norm_eps) != 1e-6:
        raise ValueError(f"Qwen3.8 GR requires rms_norm_eps=1e-6, got {config.rms_norm_eps}")
    # The mesh mappers split one axis contiguously in mesh-column order; the
    # per-device weight blocks below are stacked in that same order.
    mesh_ranges = tuple((index * LOCAL_HIDDEN_SIZE, (index + 1) * LOCAL_HIDDEN_SIZE) for index in range(TP_SIZE))
    if tuple(source.placement.hidden_ranges) != mesh_ranges:
        raise ValueError(f"Qwen3.8 GR requires hidden ranges {mesh_ranges}, got {source.placement.hidden_ranges}")


def _prepare_host_weights(source: Qwen38GatedResidualWeights) -> dict[str, torch.Tensor]:
    """Put every weight in its device-local decode layout before mesh sharding.

    Each matmul weight's sharded axis is ordered (device, branch, local hidden). ``down`` and ``inject`` stack their
    input-branch blocks along K into one weight whose N is the fused partial row (ten rank tiles, the injection tile, a
    zero tile); ``up`` stacks its output-branch blocks along N with K zero-padded to that row.
    """

    _validate_exact_config(source)
    norm = source.norm.unflatten(0, (RESIDUAL_BRANCHES, HIDDEN_SIZE))
    shards = [source.device_shard(device) for device in range(TP_SIZE)]
    injection_pad = torch.zeros(
        FLAT_LOCAL_WIDTH, PARTIAL_WIDTH - RESIDUAL_RANK - RESIDUAL_BRANCHES, dtype=source.inject.dtype
    )
    up_pad = torch.zeros(PARTIAL_WIDTH - RESIDUAL_RANK, TP_SIZE * FLAT_LOCAL_WIDTH, dtype=source.up.dtype)
    prepared = {
        # Zero-centred RMSNorm: gamma = 1 + checkpoint weight, kept in FP32 with the 1/4 branch mean folded in (an
        # exact exponent shift); the activation is cast to BF16 only after this multiply. Branch-major, as the residual.
        "norm_scale": ((1.0 + norm.float()) / RESIDUAL_BRANCHES)
        .reshape(1, RESIDUAL_BRANCHES, 1, HIDDEN_SIZE)
        .contiguous(),
        "down_inject": torch.cat(
            [
                torch.cat(
                    [
                        # [rank, input_branch, local hidden]
                        #     -> [(input_branch, local hidden), rank]
                        shard.down.permute(1, 2, 0).reshape(FLAT_LOCAL_WIDTH, RESIDUAL_RANK),
                        # [output_branch, input_branch, local hidden]
                        #     -> [(input_branch, local hidden), output_branch]
                        shard.inject.permute(1, 2, 0).reshape(FLAT_LOCAL_WIDTH, RESIDUAL_BRANCHES),
                        injection_pad,
                    ],
                    dim=1,
                )
                for shard in shards
            ],
            dim=0,
        ).reshape(1, 1, TP_SIZE * FLAT_LOCAL_WIDTH, PARTIAL_WIDTH),
        # [output_branch, local hidden, rank] -> [rank | zero pad, (output_branch, local hidden)]
        "up": torch.cat(
            [
                torch.cat(
                    [shard.up.permute(2, 0, 1).reshape(RESIDUAL_RANK, FLAT_LOCAL_WIDTH) for shard in shards],
                    dim=1,
                ),
                up_pad,
            ],
            dim=0,
        ).reshape(1, 1, PARTIAL_WIDTH, TP_SIZE * FLAT_LOCAL_WIDTH),
    }
    expected = {
        "norm_scale": (1, RESIDUAL_BRANCHES, 1, HIDDEN_SIZE),
        "down_inject": (1, 1, TP_SIZE * FLAT_LOCAL_WIDTH, PARTIAL_WIDTH),
        "up": (1, 1, PARTIAL_WIDTH, TP_SIZE * FLAT_LOCAL_WIDTH),
    }
    for name, value in prepared.items():
        if tuple(value.shape) != expected[name]:
            raise RuntimeError(f"prepared GR {name} has shape {tuple(value.shape)}, expected {expected[name]}")
    return prepared


@dataclass(frozen=True)
class Qwen38TTNNGatedResidualWeights:
    """Resident BF16/FP32 tensors for one attention or MLP GR read/write."""

    norm_scale: Any
    down_inject: Any
    up: Any
    replicated_anchor: Any
    epsilon: float
    layer_index: int
    block: Literal["attn", "mlp"]
    namespace: Literal["backbone", "mtp"]
    # norm_scale with its one row repeated over the 32 tile rows, [1, 4, 32, local] fp32: the fused read's gamma
    # operand (its reader streams tiles as they are).
    norm_scale_rows: Any = None
    # down_inject and up in ttnn/fused/gr_span's worker layout, bfp8 (None where that program does not serve)
    span: Any = None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Qwen38Checkpoint,
        placement: Qwen38Placement,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        cache_root: str | Path,
        *,
        layer_index: int,
        block: Literal["attn", "mlp"],
        namespace: Literal["backbone", "mtp"] = "backbone",
        tt_metal_sha: str,
    ) -> "Qwen38TTNNGatedResidualWeights":
        mesh_contract.validate_mesh(mesh_device)
        if namespace == "backbone":
            source = Qwen38GatedResidualWeights.from_checkpoint(
                checkpoint,
                placement,
                layer_index=layer_index,
                block=block,
            )
        elif namespace == "mtp":
            source = Qwen38GatedResidualWeights.from_mtp_checkpoint(
                checkpoint,
                placement,
                mtp_layer_index=layer_index,
                block=block,
            )
        else:
            raise ValueError(f"unsupported GR namespace {namespace!r}")
        prepared = _prepare_host_weights(source)
        cache_dir = _cache_dir(
            cache_root,
            checkpoint,
            mesh_contract,
            tt_metal_sha,
            namespace,
            layer_index,
            block,
        )

        hidden_output_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3))
        hidden_input_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 2))

        def upload(value: torch.Tensor, name: str, dtype, mapper, memory_config):
            return ttnn.as_tensor(
                value.contiguous(),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=memory_config,
                mesh_mapper=mapper,
                cache_file_name=cache_dir / name,
            )

        # New cache names: the quarter-scaled gamma and the twelve-tile row
        # weights must never load a stale cache written by the unfolded read.
        norm_scale = upload(
            prepared["norm_scale"], "norm_scale_q_bm", ttnn.float32, hidden_output_mapper, ttnn.DRAM_MEMORY_CONFIG
        )
        norm_scale_rows = upload(
            prepared["norm_scale"].expand(-1, -1, ttnn.TILE_SIZE, -1),
            "norm_scale_rows_q_bm",
            ttnn.float32,
            hidden_output_mapper,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        # The matmul weights are DRAM width-sharded for the decode program.
        down_dtype, up_dtype = weight_dtype("down_inject"), weight_dtype("up")
        down_inject = upload(
            prepared["down_inject"],
            "down_inject_w384_dram_sharded" + ("_bf8" if down_dtype == ttnn.bfloat8_b else ""),
            down_dtype,
            hidden_input_mapper,
            dram_sharded_weight_memory_config(mesh_device, FLAT_LOCAL_WIDTH, PARTIAL_WIDTH),
        )
        up = upload(
            prepared["up"],
            "up_k384_dram_sharded" + ("_bf8" if up_dtype == ttnn.bfloat8_b else ""),
            up_dtype,
            hidden_output_mapper,
            dram_sharded_weight_memory_config(mesh_device, PARTIAL_WIDTH, FLAT_LOCAL_WIDTH),
        )
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_span

        span = None
        if TP_SIZE == 4 and gr_span.wanted() and (down_dtype, up_dtype) == (ttnn.bfloat8_b, ttnn.bfloat8_b):
            local = lambda name, dim: prepared[name][0, 0].chunk(TP_SIZE, dim=dim)
            blocks = [gr_span.block_weights(d, u) for d, u in zip(local("down_inject", 0), local("up", 1))]
            span = upload(
                torch.stack(blocks).reshape(1, 1, -1, 32),
                "span_bf8",
                ttnn.bfloat8_b,
                hidden_input_mapper,
                ttnn.DRAM_MEMORY_CONFIG,
            )
        replicated_anchor = ttnn.from_torch(
            torch.zeros((1, 1, 1, 1), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
        )
        weights = cls(
            norm_scale=norm_scale,
            down_inject=down_inject,
            up=up,
            replicated_anchor=replicated_anchor,
            epsilon=float(source.config.rms_norm_eps),
            layer_index=layer_index,
            block=block,
            namespace=namespace,
            norm_scale_rows=norm_scale_rows,
            span=span,
        )
        weights.validate(mesh_contract)
        return weights

    def validate(self, mesh_contract: Qwen38MeshContract) -> None:
        for name, (expected_shape, expected_dtype, shard_dim) in DEVICE_WEIGHTS.items():
            tensor = getattr(self, name)
            if name in MATMUL_WEIGHTS:
                expected_dtype = weight_dtype(name)
            if _shape(tensor) != expected_shape or tensor.dtype != expected_dtype or tensor.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError(
                    f"GR {name} must be TILE {expected_dtype} with local shape {expected_shape}; "
                    f"got {tensor.layout} {tensor.dtype} {_shape(tensor)}"
                )
            if (name in MATMUL_WEIGHTS) != (
                tensor.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
            ):
                raise RuntimeError(f"GR {name} has memory layout {tensor.memory_config().memory_layout}")
            mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=shard_dim)
        mesh_contract.validate_tensor(self.replicated_anchor, placement=TensorPlacement.REPLICATED)
        if _shape(self.replicated_anchor) != (1, 1, 1, 1):
            raise RuntimeError("GR replicated topology anchor must have local shape [1,1,1,1]")
        if float(self.epsilon) != 1e-6:
            raise RuntimeError(f"GR epsilon must be 1e-6, got {self.epsilon}")


@dataclass(frozen=True)
class Qwen38TTNNGatedResidualState:
    """State retained between one GR read and its matching write."""

    residual: Any
    injection: Any


class Qwen38TTNNGatedResidual:
    """One exact global-B1 TP4 gated-residual module."""

    # The prefill slab's dense linears (ttnn/prefill_dense); the decode linears never read it.
    prefill_dense: Qwen38TTNNPrefillDense | None = None
    # A slab's read and write run the fused programs of ttnn/fused/slab_gr; False: the composed chain (tests).
    slab_fused = True

    def __init__(
        self,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        weights: Qwen38TTNNGatedResidualWeights,
        *,
        tt_ccl,
        collective_topology=None,
        prefill_dense: Qwen38TTNNPrefillDense | None = None,
    ) -> None:
        mesh_contract.validate_mesh(mesh_device)
        weights.validate(mesh_contract)
        self.mesh_device = mesh_device
        self.mesh_contract = mesh_contract
        self.weights = weights
        self.tt_ccl = tt_ccl
        self.collective_topology = collective_topology or ttnn.Topology.Linear
        self.prefill_dense = Qwen38TTNNPrefillDense.resolve(prefill_dense, mesh_device)
        self.compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        # Decode matmul configs.  The flat normalized row splits its K=2560
        # over five cores (eight-tile K blocks); the twelve-tile low-rank row
        # splits over two cores (one six-tile K block) for the wide up weight.
        self.down_inject_act_memory_config, self.down_inject_program_config = dram_sharded_matmul_configs(
            mesh_device, FLAT_LOCAL_WIDTH, PARTIAL_WIDTH, num_cores=5
        )
        self.up_act_memory_config, self.up_program_config = dram_sharded_matmul_configs(
            mesh_device, PARTIAL_WIDTH, FLAT_LOCAL_WIDTH, num_cores=2
        )
        # The gamma multiply runs on the flat row (see _normalize); this view
        # shares the resident weight's buffer.
        self.norm_scale_flat = ttnn.experimental.view(weights.norm_scale, FLAT_LOCAL_SHAPE)
        # The read resolves through the fused registry at construction (ttnn/fused/gr_read when on by default or via
        # QWEN38_FUSED=gr_read; QWEN38_FUSED_OFF keeps the chain) and stays so through trace capture. read() is the
        # composed chain the fused kernel is gated against.
        from models.demos.blackhole.qwen38_flash_next.ttnn import fused as fused_kernels

        fused_kernels.row_reduce.prepare(
            mesh_device
        )  # the row-packed output reduce's global semaphores, before any trace capture
        fused_kernels.row_gather.prepare(
            mesh_device, LOCAL_HIDDEN_SIZE // 32
        )  # the barrier-free gather's landing buffer + semaphores
        if fused_kernels.enabled("gr_read") and fused_kernels.enabled("gr_recip_last"):
            fused_kernels.gr_recip_last.prepare_front(
                mesh_device
            )  # front v2 / v3 (flag on): the landing buffers of the decode row counts, not at the first warm call
        self._read_fused = None
        if fused_kernels.enabled("gr_read"):
            name = "gr_read"
            if fused_kernels.enabled("gr_recip_last"):
                # The COMPONENT-class front ttnn/fused/gr_recip_last (the rsqrt after the down projection) runs on
                # gr_fold's line transports, whose global semaphores must exist before any trace capture;
                # QWEN38_FUSED_OFF=gr_recip_last keeps gr_read's stock collectives.
                name = "gr_recip_last"
                fused_kernels.gr_fold.line_semaphores(mesh_device)
                if fused_kernels.enabled("gr_head"):
                    # one program, one in-kernel round per one-row read (opt-in); its landing buffer and arrival
                    # counter must exist before any trace capture
                    name = "gr_head"
                    fused_kernels.gr_head.resources(mesh_device)
            self._read_fused = fused_kernels.kernel(name).fused
            self._read_valid_rows = name == "gr_recip_last"  # its merged read takes the verify's valid rows
            self.read = functools.partial(self._read_fused, self)
        # gr_write (a default): write and write_rows (one tile row) resolve to ttnn/fused/gr_write the same way.
        self._write_fused = None
        if fused_kernels.enabled("gr_write"):
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_write as fused_gr_write

            self._write_fused = fused_gr_write.gr_write
            self.write = functools.partial(fused_gr_write.write_fused, self)
            self.write_rows = functools.partial(fused_gr_write.write_rows_fused, self)
        # The row_reduce program also writes the new residual that
        # gr_write would.  read / read_rows leave their (residual, injection) state for the block's reduce
        # (row_reduce.PENDING); write / write_rows hand back the residual that program wrote for the block output, and run the
        # write program only when there is none.
        rr_module = fused_kernels.row_reduce

        def _after_read(inner):
            def read(*args, **kwargs):
                result = inner(*args, **kwargs)
                rr_module.set_pending(result[1])
                return result

            return read

        def _written(inner):
            def write(block_output, state, *args, **kwargs):
                written = rr_module.take_written(block_output, state)
                return written if written is not None else inner(block_output, state, *args, **kwargs)

            return write

        self.read = _after_read(self.read)
        self.read_rows = _after_read(self.read_rows)
        self.write = _written(self.write)
        self.write_rows = _written(self.write_rows)

    def _validate_residual(self, residual) -> None:
        if _shape(residual) != RESIDUAL_LOCAL_SHAPE:
            raise ValueError(
                f"GR residual must have local branch-major shape {RESIDUAL_LOCAL_SHAPE}, got {_shape(residual)}"
            )
        if residual.layout != ttnn.TILE_LAYOUT or residual.dtype != ttnn.bfloat16:
            raise ValueError("GR residual must be TILE BFLOAT16")
        self.mesh_contract.validate_tensor(
            residual,
            placement=TensorPlacement.HIDDEN_SHARDED,
            shard_dim=3,
        )

    def _validate_block(self, block_output) -> None:
        if _shape(block_output) != BLOCK_LOCAL_SHAPE:
            raise ValueError(f"GR block output must have local shape {BLOCK_LOCAL_SHAPE}, got {_shape(block_output)}")
        if block_output.layout != ttnn.TILE_LAYOUT or block_output.dtype != ttnn.bfloat16:
            raise ValueError("GR block output must be TILE BFLOAT16")
        self.mesh_contract.validate_tensor(
            block_output,
            placement=TensorPlacement.HIDDEN_SHARDED,
            shard_dim=3,
        )

    def _mark_partial(self, tensor, expected_shape: tuple[int, ...]) -> None:
        self.mesh_contract.mark_local_partial(
            tensor,
            replicated_reference=self.weights.replicated_anchor,
            expected_shape=expected_shape,
        )

    def _all_reduce_partial(self, tensor, expected_shape: tuple[int, ...]):
        if expected_shape != PARTIAL_REDUCTION_SHAPE:
            raise RuntimeError(f"GR partial reduction shape {expected_shape} is not the fused down+injection tile row")
        self._mark_partial(tensor, expected_shape)
        if (
            _padded_shape(tensor) != PARTIAL_REDUCTION_PADDED_SHAPE
            or tensor.dtype != ttnn.float32
            or tensor.layout != ttnn.TILE_LAYOUT
            or tensor.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        ):
            raise RuntimeError(
                "GR partial reduction requires its exact FP32 TILE DRAM logical/padded contract; "
                f"got {_shape(tensor)}/{_padded_shape(tensor)} {tensor.dtype} {tensor.layout}"
            )
        if self.collective_topology != ttnn.Topology.Linear:
            raise RuntimeError("GR partial reduction is qualified only for TP4 Linear topology")
        if self.tt_ccl is None:
            raise RuntimeError("GR partial reduction requires the builder-owned TT-CCL manager")
        num_links = self.tt_ccl.get_num_links(TP_AXIS)
        if type(num_links) is not int or num_links < 1:
            raise RuntimeError(f"GR partial reduction received invalid TP-axis link count {num_links!r}")

        original_shape = tensor.shape
        gathered = ttnn.experimental.all_gather_async(
            tensor,
            persistent_output_buffer=None,
            dim=0,
            multi_device_global_semaphore=self.tt_ccl.get_and_cycle_ag_semaphore_handles(TP_AXIS),
            num_links=num_links,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=ttnn.Topology.Linear,
            barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(TP_AXIS),
            chunks_per_sync=1,
            num_workers_per_link=1,
            num_buffers_per_channel=2,
        )
        reduced = ttnn.experimental.fast_reduce_nc(
            gathered,
            dims=[0],
            output=None,
            compute_kernel_config=self.compute_config,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        reduced = ttnn.reshape(reduced, original_shape, reduced.padded_shape)
        _deallocate(gathered)
        self.mesh_contract.validate_tensor(reduced, placement=TensorPlacement.REPLICATED)
        if (
            _shape(reduced) != expected_shape
            or _padded_shape(reduced) != PARTIAL_REDUCTION_PADDED_SHAPE
            or reduced.dtype != ttnn.float32
            or reduced.layout != ttnn.TILE_LAYOUT
            or reduced.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        ):
            raise RuntimeError(
                "GR partial reduction returned a different FP32 TILE DRAM logical/padded contract; "
                f"got {_shape(reduced)}/{_padded_shape(reduced)} {reduced.dtype} {reduced.layout}"
            )
        return reduced

    def _normalize(self, residual):
        """Per-branch distributed zero-centred RMSNorm over global H=2560, scaled by gamma/4.

        Returns the normalized residual as the flat (branch, local hidden) row
        in the down+inject matmul's width-sharded L1 activation layout.
        """

        stats = ttnn.rms_norm_pre_all_gather(
            residual,
            # The post-all-gather kernel consumes the canonical BF16 stats tile.
            # FP32 here changes that tile encoding and produces incorrect norms.
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        stats = ttnn.reshape(stats, (1, RESIDUAL_BRANCHES, 1, 32))
        self.mesh_contract.validate_tensor(stats, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        gathered_stats = ttnn.all_gather(
            stats,
            dim=3,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(stats)
        self.mesh_contract.validate_tensor(gathered_stats, placement=TensorPlacement.REPLICATED)
        if _shape(gathered_stats) != (1, RESIDUAL_BRANCHES, 1, 32 * TP_SIZE):
            raise RuntimeError(f"GR gathered RMS statistics have shape {_shape(gathered_stats)}, expected [1,4,1,128]")
        unit = ttnn.rms_norm_post_all_gather(
            residual,
            gathered_stats,
            epsilon=self.weights.epsilon,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
            dtype=ttnn.bfloat16,
        )
        _deallocate(gathered_stats)
        self.mesh_contract.validate_tensor(unit, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        # The fused post kernel broadcasts one hidden-width gamma over the rows, but each branch has its own scale, so
        # the branch-major scale (carrying the 1/4 mean) is applied elementwise after the unscaled RMS unit, through
        # the flat views, straight into the down+inject activation shard.
        normalized_ws = ttnn.multiply(
            ttnn.experimental.view(unit, FLAT_LOCAL_SHAPE),
            self.norm_scale_flat,
            dtype=ttnn.bfloat16,
            memory_config=self.down_inject_act_memory_config,
        )
        _deallocate(unit)
        self.mesh_contract.validate_tensor(normalized_ws, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if (
            _shape(normalized_ws) != FLAT_LOCAL_SHAPE
            or normalized_ws.memory_config() != self.down_inject_act_memory_config
        ):
            raise RuntimeError(
                f"GR normalization produced {_shape(normalized_ws)} {normalized_ws.memory_config()}, "
                f"expected {FLAT_LOCAL_SHAPE} in the down+inject activation layout"
            )
        return normalized_ws

    def read(self, residual, prefetch=None) -> tuple[Any, Qwen38TTNNGatedResidualState]:
        """Read the H-wide block input and retain the exact write state (the composed chain; see __init__).
        ``prefetch``: the next program's weight prefetch, carried by the fused merged read only."""

        self._validate_residual(residual)
        # The flat (branch, local hidden) row, already scaled by 1/4, in the
        # fused projection's activation layout; the gate multiply reads the
        # same shard at the end of the read.
        normalized_ws = self._normalize(residual)

        # Every coordinate owns its hidden/K slice of all four branches: one
        # K=2560 matmul sums the branches, then the collective sums the
        # distinct hidden-slice contributions across TP4.
        partial_ws = ttnn.linear(
            normalized_ws,
            self.weights.down_inject,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.down_inject_program_config,
            # Do not round the K-partials to BF16 before the TP sum.
            dtype=ttnn.float32,
            compute_kernel_config=self.compute_config,
        )
        partial = ttnn.to_memory_config(partial_ws, ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(partial_ws)
        if _shape(partial) != PARTIAL_REDUCTION_SHAPE:
            raise RuntimeError(f"GR fused down+injection projection has unexpected shape {_shape(partial)}")
        reduced = self._all_reduce_partial(partial, PARTIAL_REDUCTION_SHAPE)
        _deallocate(partial)
        # One BF16 rounding of the TP sum; the row already carries both 1/4
        # means through the folded gamma.  The injection tile is split off at
        # the tile boundary before the SiLU.
        reduced_bf16 = ttnn.typecast(reduced, ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(reduced)
        inject_row = ttnn.slice(
            reduced_bf16,
            (0, 0, 0, RESIDUAL_RANK),
            (1, 1, 1, RESIDUAL_RANK + RESIDUAL_BRANCHES),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        # SiLU over the whole row, written straight into the up matmul's
        # two-core activation shard: columns 320-383 meet the zero K rows of
        # the padded up weight, so no slice is needed on the down half.
        low_rank_ws = ttnn.silu(reduced_bf16, memory_config=self.up_act_memory_config)
        _deallocate(reduced_bf16)
        if _shape(low_rank_ws) != PARTIAL_REDUCTION_SHAPE or _shape(inject_row) != INJECTION_SHAPE:
            raise RuntimeError(
                f"GR partial split produced {_shape(low_rank_ws)} and {_shape(inject_row)}, "
                f"expected {PARTIAL_REDUCTION_SHAPE} and {INJECTION_SHAPE}"
            )
        if low_rank_ws.memory_config() != self.up_act_memory_config:
            raise RuntimeError(f"GR low-rank row has memory config {low_rank_ws.memory_config()}")
        self.mesh_contract.validate_tensor(low_rank_ws, placement=TensorPlacement.REPLICATED)

        # The up weight stacks its four output-branch matrices along N, so the
        # now-global row yields the flat branch-major gate in one matmul.  Up
        # shards only N/hidden, so no reduction is missing here.
        up_ws = ttnn.linear(
            low_rank_ws,
            self.weights.up,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.up_program_config,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(low_rank_ws)
        up_flat = ttnn.to_memory_config(up_ws, ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(up_ws)
        self.mesh_contract.validate_tensor(up_flat, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if _shape(up_flat) != FLAT_LOCAL_SHAPE:
            raise RuntimeError(f"GR up projection has unexpected shape {_shape(up_flat)}")
        # The gate multiplies the normalized shard in place: sharded lhs,
        # interleaved rhs, interleaved product.  The branch-major view owns
        # gated_flat's buffer from here on.
        gate_flat = ttnn.sigmoid(up_flat, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(up_flat)
        gated_flat = ttnn.multiply(normalized_ws, gate_flat, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(gate_flat, normalized_ws)
        gated = ttnn.experimental.view(gated_flat, RESIDUAL_LOCAL_SHAPE)
        # Branch mean without a permute: fast_reduce_nc sums the four branch row-blocks (the 1/4 is already in
        # normalized_ws). It reports the 32-row tile padding as its row count; restore the logical shape without
        # moving data.
        gated_sum = ttnn.experimental.fast_reduce_nc(
            gated,
            dims=[1],
            output=None,
            compute_kernel_config=self.compute_config,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        block_input = ttnn.reshape(gated_sum, BLOCK_LOCAL_SHAPE, gated_sum.padded_shape)
        _deallocate(gated)
        self._validate_block(block_input)

        # 2 * sigmoid in one kernel: the fused input activation packs
        # BF16(sigmoid) before the exact x2, the same two rounding points as
        # separate sigmoid and multiply ops (vector mode RC, accurate mode).
        injection = ttnn.multiply(
            inject_row,
            2.0,
            input_tensor_a_activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID, 4.0, 0.0)],
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(inject_row)
        self.mesh_contract.validate_tensor(injection, placement=TensorPlacement.REPLICATED)
        if _shape(injection) != INJECTION_SHAPE:
            raise RuntimeError(f"GR injection has shape {_shape(injection)}, expected {INJECTION_SHAPE}")
        return block_input, Qwen38TTNNGatedResidualState(residual=residual, injection=injection)

    def write(self, block_output, state: Qwen38TTNNGatedResidualState):
        """Write one block result into every persistent hidden-sharded branch."""

        self._validate_block(block_output)
        self._validate_residual(state.residual)
        self.mesh_contract.validate_tensor(state.injection, placement=TensorPlacement.REPLICATED)
        if _shape(state.injection) != INJECTION_SHAPE:
            raise ValueError(f"GR injection must have shape {INJECTION_SHAPE}, got {_shape(state.injection)}")
        coefficient = ttnn.reshape(state.injection, (1, RESIDUAL_BRANCHES, 1, 1))
        update = ttnn.multiply(block_output, coefficient, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(coefficient)
        self.mesh_contract.validate_tensor(update, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if _shape(update) != RESIDUAL_LOCAL_SHAPE:
            raise RuntimeError(f"GR branch update has shape {_shape(update)}, expected {RESIDUAL_LOCAL_SHAPE}")
        output = ttnn.add(state.residual, update, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(update)
        self._validate_residual(output)
        return output

    # ------------------------------------------------------------------ rows path (prefill chunk)
    # read_rows / write_rows are read / write over the rows of one chunk (32 or 128), row for row; the zero-copy views
    # become permutes at 32 rows and branch slices + concats at 128. The DRAM-sharded matmuls read one 32-row tile per
    # call, so at 128 rows the four row tiles run the same program and every row matches the 32-row result.

    def _validate_rows(self, tensor, expected: tuple[int, ...], *, label: str, dtypes=None) -> None:
        dtypes = dtypes or (ttnn.bfloat16,)
        if _shape(tensor) != expected or tensor.layout != ttnn.TILE_LAYOUT or tensor.dtype not in dtypes:
            raise ValueError(
                f"{label} must be TILE {'BF16' if len(dtypes) == 1 else 'BF16 or BFP8'} {expected}, got {tensor.layout} {tensor.dtype} {_shape(tensor)}"
            )
        self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)

    def _read_slab(self, residual_rows, rows: int, dtype) -> tuple[Any, Qwen38TTNNGatedResidualState]:
        """:meth:`read_rows` for a slab on the fused programs of ``ttnn/fused/slab_gr`` and the two dense projections."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import slab_gr

        l1 = slab_working_memory_config(rows)
        sliced = slab_gr.supports_slices(self.mesh_device)
        stats, resident = slab_gr.load(residual_rows) if sliced else (slab_gr.stats(residual_rows), None)
        gathered_stats = ttnn.all_gather(stats, dim=3, cluster_axis=TP_AXIS, memory_config=l1)
        _deallocate(stats)
        if sliced:
            partial, normalized = slab_gr.down(
                resident,
                gathered_stats,
                self.weights.norm_scale_rows,
                self.prefill_dense.copy(self.weights.down_inject),
                residual_rows,
                epsilon=self.weights.epsilon,
                memory_config=l1,
            )
            _deallocate(gathered_stats)
            gathered = ttnn.all_gather(partial, dim=0, cluster_axis=TP_AXIS, memory_config=l1)
            _deallocate(partial)
            block_rows, injection = slab_gr.up(
                gathered, normalized, self.prefill_dense.copy(self.weights.up), residual_rows, dtype=dtype
            )
            _deallocate(gathered, normalized)
            self._validate_rows(block_rows, block_rows_shape(rows), label="GR slab block input", dtypes=(dtype,))
            return block_rows, Qwen38TTNNGatedResidualState(residual=residual_rows, injection=injection)
        normalized = slab_gr.norm(
            residual_rows,
            gathered_stats,
            self.weights.norm_scale_rows,
            epsilon=self.weights.epsilon,
            memory_config=l1,
        )
        _deallocate(gathered_stats)
        partial = self.prefill_dense.linear(
            normalized,
            self.weights.down_inject,
            self.prefill_dense.program_config(rows, FLAT_LOCAL_WIDTH, PARTIAL_WIDTH),
            compute_kernel_config=self.compute_config,
            dtype=PARTIAL_DTYPE,
            memory_config=l1,
        )
        self._mark_partial(partial, (1, 1, rows, PARTIAL_WIDTH))
        gathered = ttnn.all_gather(partial, dim=0, cluster_axis=TP_AXIS, memory_config=l1)
        _deallocate(partial)
        low_rank, injection = slab_gr.low_rank(gathered)
        _deallocate(gathered)
        up = self.prefill_dense.linear(
            low_rank,
            self.weights.up,
            self.prefill_dense.program_config(rows, PARTIAL_WIDTH, FLAT_LOCAL_WIDTH),
            compute_kernel_config=self.compute_config,
            memory_config=slab_l1_memory_config(rows),
        )
        _deallocate(low_rank)
        block_rows = slab_gr.gate(up, normalized)
        _deallocate(up, normalized)
        self._validate_rows(block_rows, block_rows_shape(rows), label="GR slab block input")
        return block_rows, Qwen38TTNNGatedResidualState(residual=residual_rows, injection=injection)

    def read_rows(
        self,
        residual_rows,
        *,
        flat_views: bool = False,
        live_rows: int | None = None,
        valid_rows: int | None = None,
        prefetch=None,
        slab_dtype=None,
    ) -> tuple[Any, Qwen38TTNNGatedResidualState]:
        """:meth:`read` for the residual rows ``[1,4,rows,640]`` of a chunk -> block rows ``[1,1,rows,640]``.

        ``flat_views`` (at most 32 rows) walks branch-major <-> flat through ``ttnn.experimental.view`` (the same
        pages); the default permutes. Below 32 rows the fast_reduce_nc results report the padded tile as their rows
        and the logical rows are restored. ``valid_rows``: the leading rows that carry data (the fused read's row
        forms then compute only those and zero the others); None: every row. ``live_rows``: the same promise to the
        live-row read, taken where the valid-row forms do not serve. ``prefetch``: the next program's weight
        prefetch, carried by the fused merged read of the valid rows only.  ``slab_dtype``: a slab's block rows, bf16 (the default) or bfp8
        (half the time of their all-gather).
        """

        rows = _shape(residual_rows)[2]  # residual_rows_shape admits 1..32, 128 and the slab counts
        self._validate_rows(residual_rows, residual_rows_shape(rows), label="GR residual rows")
        if is_slab_rows(rows) and self.slab_fused:
            return self._read_slab(residual_rows, rows, slab_dtype or ttnn.bfloat16)
        if flat_views and getattr(self, "_read_fused", None) is not None:
            if valid_rows is not None and getattr(self, "_read_valid_rows", False):
                return self._read_fused(self, residual_rows, prefetch=prefetch, valid_rows=valid_rows)
            if live_rows is not None and getattr(self._read_fused, "supports_live_rows", False):
                return self._read_fused(self, residual_rows, live_rows=live_rows)
            return self._read_fused(self, residual_rows)
        flat_rows_shape = (1, 1, rows, FLAT_LOCAL_WIDTH)
        tile_rows = max(rows, CHUNK_ROWS)
        flat_rows_padded = (1, 1, tile_rows, FLAT_LOCAL_WIDTH)
        dram = ttnn.DRAM_MEMORY_CONFIG
        stats = ttnn.rms_norm_pre_all_gather(
            residual_rows, dtype=ttnn.bfloat16, memory_config=dram, compute_kernel_config=self.compute_config
        )
        stats = ttnn.reshape(stats, (1, RESIDUAL_BRANCHES, rows, 32))
        self.mesh_contract.validate_tensor(stats, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        gathered_stats = ttnn.all_gather(stats, dim=3, cluster_axis=TP_AXIS, memory_config=dram)
        _deallocate(stats)
        self.mesh_contract.validate_tensor(gathered_stats, placement=TensorPlacement.REPLICATED)
        if _shape(gathered_stats) != (1, RESIDUAL_BRANCHES, rows, 32 * TP_SIZE):
            raise RuntimeError(f"GR rows RMS statistics have shape {_shape(gathered_stats)}, expected [1,4,{rows},128]")
        unit = ttnn.rms_norm_post_all_gather(
            residual_rows,
            gathered_stats,
            epsilon=self.weights.epsilon,
            memory_config=dram,
            compute_kernel_config=self.compute_config,
            dtype=ttnn.bfloat16,
        )
        _deallocate(gathered_stats)
        self._validate_rows(unit, residual_rows_shape(rows), label="GR rows RMS unit")
        # Branch-major -> one flat (branch, local hidden) row per token.  At 128 rows the four branches are
        # whole row-tile blocks: sliced out and concatenated on the width, no token-major intermediate (whose
        # 4-row branch dim would pad to a tile: 8x the bytes through a permute and a reshape).
        if flat_views:
            if rows > CHUNK_ROWS:
                raise ValueError(f"GR rows flat views are the option of at most {CHUNK_ROWS} rows, got {rows} rows")
            unit_flat = ttnn.experimental.view(unit, flat_rows_shape)  # the view owns unit's buffer
        elif rows > CHUNK_ROWS:
            branches = [
                ttnn.slice(unit, (0, b, 0, 0), (1, b + 1, rows, LOCAL_HIDDEN_SIZE), memory_config=dram)
                for b in range(RESIDUAL_BRANCHES)
            ]
            _deallocate(unit)
            unit_flat = ttnn.concat(branches, dim=3, memory_config=dram)
            _deallocate(*branches)
        else:
            unit_tokens = ttnn.permute(unit, (0, 2, 1, 3), memory_config=dram)
            _deallocate(unit)
            unit_flat = ttnn.reshape(unit_tokens, flat_rows_shape)
            if not same_buffer(
                unit_flat, unit_tokens
            ):  # the reshape copies when the last dim changes; never free a view's source
                _deallocate(unit_tokens)
        if _shape(unit_flat) != flat_rows_shape or _padded_shape(unit_flat) != flat_rows_padded:
            raise RuntimeError(
                f"GR rows flat unit must be {flat_rows_shape} backed by {flat_rows_padded}, "
                f"got {_shape(unit_flat)}/{_padded_shape(unit_flat)}"
            )
        # One tile is normalized straight into the down+inject activation shard; the long chunk normalizes
        # interleaved (the same elementwise multiply) and moves each row tile into the shard for its call.
        normalized_ws = ttnn.multiply(
            unit_flat,
            self.norm_scale_flat,
            dtype=ttnn.bfloat16,
            memory_config=self.down_inject_act_memory_config if rows <= CHUNK_ROWS else dram,
        )
        _deallocate(unit_flat)
        self.mesh_contract.validate_tensor(normalized_ws, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if _shape(normalized_ws) != flat_rows_shape or (
            rows <= CHUNK_ROWS and normalized_ws.memory_config() != self.down_inject_act_memory_config
        ):
            raise RuntimeError(
                f"GR rows normalization produced {_shape(normalized_ws)} {normalized_ws.memory_config()}, "
                f"expected {flat_rows_shape} in the down+inject activation layout"
            )
        if self.collective_topology != ttnn.Topology.Linear or self.tt_ccl is None:
            raise RuntimeError("GR rows partial reduction requires the TP4 Linear topology and the TT-CCL manager")

        slab = is_slab_rows(rows)
        normalized_tiles = (
            [normalized_ws]
            if rows <= CHUNK_ROWS
            else []
            if slab
            else dram_sharded_row_tiles(normalized_ws, self.down_inject_act_memory_config)
        )
        partial_tiles = []
        for normalized_tile in normalized_tiles:
            partial_ws = ttnn.linear(
                normalized_tile,
                self.weights.down_inject,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.down_inject_program_config,
                dtype=ttnn.float32,
                compute_kernel_config=self.compute_config,
            )
            partial_tiles.append(ttnn.to_memory_config(partial_ws, dram))
            _deallocate(partial_ws)
        partial_rows_shape = (1, 1, rows, PARTIAL_WIDTH)
        partial_rows_padded = (1, 1, tile_rows, PARTIAL_WIDTH)
        if slab:
            # The slab: one 2D-multicast matmul over every row on an interleaved copy of the weight (fp32 out).
            partial = self.prefill_dense.linear(
                normalized_ws,
                self.weights.down_inject,
                self.prefill_dense.program_config(rows, FLAT_LOCAL_WIDTH, PARTIAL_WIDTH),
                compute_kernel_config=self.compute_config,
                dtype=ttnn.float32,
            )
        elif rows <= CHUNK_ROWS:
            partial = partial_tiles[0]
        else:
            # The four FP32 tile partials stacked on the rows: one gather and one reduce for the 128 rows (the
            # same four device terms per element, summed in the same device order).
            _deallocate(*normalized_tiles)
            partial = ttnn.concat(partial_tiles, dim=2, memory_config=dram)
            _deallocate(*partial_tiles)
        self._mark_partial(partial, partial_rows_shape)
        if (
            _shape(partial) != partial_rows_shape
            or _padded_shape(partial) != partial_rows_padded
            or partial.dtype != ttnn.float32
            or partial.layout != ttnn.TILE_LAYOUT
            or partial.memory_config() != dram
        ):
            raise RuntimeError(
                f"GR rows partial must be FP32 TILE DRAM {partial_rows_shape}; "
                f"got {_shape(partial)}/{_padded_shape(partial)} {partial.dtype} {partial.layout}"
            )
        # The 1-row partial reduction over the row tiles: the same gather + fast reduce, the logical shape already the
        # padded one. The slab gathers the same [4, rows, 384] fp32 bytes in the same page order with the generic
        # all_gather, which is faster there than the async op.
        if slab:
            gathered = ttnn.all_gather(partial, dim=0, cluster_axis=TP_AXIS, memory_config=dram)
        else:
            gathered = ttnn.experimental.all_gather_async(
                partial,
                persistent_output_buffer=None,
                dim=0,
                multi_device_global_semaphore=self.tt_ccl.get_and_cycle_ag_semaphore_handles(TP_AXIS),
                num_links=self.tt_ccl.get_num_links(TP_AXIS),
                cluster_axis=TP_AXIS,
                memory_config=dram,
                topology=ttnn.Topology.Linear,
                barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(TP_AXIS),
                chunks_per_sync=1,
                num_workers_per_link=1,
                num_buffers_per_channel=2,
            )
        _deallocate(partial)
        if slab and _shape(gathered) != (TP_SIZE, 1, rows, PARTIAL_WIDTH):
            raise RuntimeError(
                f"GR rows partial gather returned {_shape(gathered)}, expected [{TP_SIZE},1,{rows},{PARTIAL_WIDTH}]"
            )
        reduced = ttnn.experimental.fast_reduce_nc(
            gathered, dims=[0], output=None, compute_kernel_config=self.compute_config, memory_config=dram
        )
        _deallocate(gathered)
        if rows < CHUNK_ROWS and _shape(reduced) == partial_rows_padded:
            reduced = ttnn.reshape(reduced, partial_rows_shape, reduced.padded_shape)  # the tile reported as rows
        self.mesh_contract.validate_tensor(reduced, placement=TensorPlacement.REPLICATED)
        if _shape(reduced) != partial_rows_shape or reduced.dtype != ttnn.float32:
            raise RuntimeError(
                f"GR rows partial reduction returned {_shape(reduced)} {reduced.dtype}, "
                f"expected FP32 {partial_rows_shape}"
            )
        reduced_bf16 = ttnn.typecast(reduced, ttnn.bfloat16, memory_config=dram)
        _deallocate(reduced)
        inject_rows = ttnn.slice(
            reduced_bf16,
            (0, 0, 0, RESIDUAL_RANK),
            (1, 1, rows, RESIDUAL_RANK + RESIDUAL_BRANCHES),
            memory_config=dram,
        )
        if _shape(inject_rows) != injection_rows_shape(rows):
            raise RuntimeError(
                f"GR rows partial split produced {_shape(inject_rows)}, expected {injection_rows_shape(rows)}"
            )

        up_tiles = []
        low_rank_tile_shape = (1, 1, min(rows, CHUNK_ROWS), PARTIAL_WIDTH)
        for tile in range(0 if slab else tile_rows // CHUNK_ROWS):
            reduced_tile = (
                reduced_bf16
                if rows <= CHUNK_ROWS
                else ttnn.slice(
                    reduced_bf16,
                    (0, 0, tile * CHUNK_ROWS, 0),
                    (1, 1, (tile + 1) * CHUNK_ROWS, PARTIAL_WIDTH),
                    memory_config=dram,
                )
            )
            low_rank_ws = ttnn.silu(reduced_tile, memory_config=self.up_act_memory_config)
            _deallocate(reduced_tile)
            if _shape(low_rank_ws) != low_rank_tile_shape:
                raise RuntimeError(f"GR rows low-rank tile is {_shape(low_rank_ws)}, expected {low_rank_tile_shape}")
            if low_rank_ws.memory_config() != self.up_act_memory_config:
                raise RuntimeError(f"GR rows low-rank rows have memory config {low_rank_ws.memory_config()}")
            self.mesh_contract.validate_tensor(low_rank_ws, placement=TensorPlacement.REPLICATED)
            up_ws = ttnn.linear(
                low_rank_ws,
                self.weights.up,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.up_program_config,
                compute_kernel_config=self.compute_config,
            )
            _deallocate(low_rank_ws)
            up_tiles.append(ttnn.to_memory_config(up_ws, dram))
            _deallocate(up_ws)
        if slab:
            low_rank = ttnn.silu(reduced_bf16, memory_config=dram)
            up_flat = self.prefill_dense.linear(
                low_rank,
                self.weights.up,
                self.prefill_dense.program_config(rows, PARTIAL_WIDTH, FLAT_LOCAL_WIDTH),
                compute_kernel_config=self.compute_config,
            )
            _deallocate(low_rank, reduced_bf16)
        elif rows <= CHUNK_ROWS:
            up_flat = up_tiles[0]
        else:
            up_flat = ttnn.concat(up_tiles, dim=2, memory_config=dram)
            _deallocate(*up_tiles)
        self.mesh_contract.validate_tensor(up_flat, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        if _shape(up_flat) != flat_rows_shape:
            raise RuntimeError(f"GR rows up projection has unexpected shape {_shape(up_flat)}")
        gate_flat = ttnn.sigmoid(up_flat, memory_config=dram)
        _deallocate(up_flat)
        gated_flat = ttnn.multiply(normalized_ws, gate_flat, memory_config=dram)
        _deallocate(gate_flat, normalized_ws)
        # Flat rows -> branch-major, then the branch mean (the 1/4 is in norm_scale).  At 128 rows the four
        # branch columns are sliced out and stacked on dim 1 (the fold's inverse, no token-major intermediate).
        if flat_views:
            gated = ttnn.experimental.view(gated_flat, residual_rows_shape(rows))  # owns gated_flat's buffer
        elif rows > CHUNK_ROWS:
            branches = [
                ttnn.slice(
                    gated_flat,
                    (0, 0, 0, b * LOCAL_HIDDEN_SIZE),
                    (1, 1, rows, (b + 1) * LOCAL_HIDDEN_SIZE),
                    memory_config=dram,
                )
                for b in range(RESIDUAL_BRANCHES)
            ]
            _deallocate(gated_flat)
            gated = ttnn.concat(branches, dim=1, memory_config=dram)
            _deallocate(*branches)
        else:
            gated_tokens = ttnn.reshape(gated_flat, (1, rows, RESIDUAL_BRANCHES, LOCAL_HIDDEN_SIZE))
            if not same_buffer(gated_tokens, gated_flat):
                _deallocate(gated_flat)
            gated = ttnn.permute(gated_tokens, (0, 2, 1, 3), memory_config=dram)
            _deallocate(gated_tokens)
        self._validate_rows(gated, residual_rows_shape(rows), label="GR rows gated unit")
        block_rows = ttnn.experimental.fast_reduce_nc(
            gated, dims=[1], output=None, compute_kernel_config=self.compute_config, memory_config=dram
        )
        _deallocate(gated)
        if rows < CHUNK_ROWS and _shape(block_rows) == (1, 1, CHUNK_ROWS, LOCAL_HIDDEN_SIZE):
            block_rows = ttnn.reshape(block_rows, block_rows_shape(rows), block_rows.padded_shape)  # the tile as rows
        self._validate_rows(block_rows, block_rows_shape(rows), label="GR rows block input")

        injection = ttnn.multiply(
            inject_rows,
            2.0,
            input_tensor_a_activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID, 4.0, 0.0)],
            memory_config=dram,
        )
        _deallocate(inject_rows)
        self.mesh_contract.validate_tensor(injection, placement=TensorPlacement.REPLICATED)
        if _shape(injection) != injection_rows_shape(rows):
            raise RuntimeError(
                f"GR rows injection has shape {_shape(injection)}, expected {injection_rows_shape(rows)}"
            )
        return block_rows, Qwen38TTNNGatedResidualState(residual=residual_rows, injection=injection)

    def write_partial(self, partial, state: Qwen38TTNNGatedResidualState, *, slab_memory_config=None):
        """:meth:`write_rows` of a slab from each device's ``[1, 1, rows, 2560]`` part of the block rows' sum: the parts go to the
        devices that own the columns, which add them and write the residual, as one program (ttnn/fused/slab_scatter).
        """

        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import slab_scatter

        rows = _shape(state.residual)[2]
        self._validate_rows(state.residual, residual_rows_shape(rows), label="GR residual rows")
        output = slab_scatter.write_partial(
            state.residual, partial, state.injection, memory_config=slab_memory_config or slab_l1_memory_config(rows)
        )
        self._validate_rows(output, residual_rows_shape(rows), label="GR slab output")
        return output

    def write_rows(
        self,
        block_rows,
        state: Qwen38TTNNGatedResidualState,
        valid_rows: int | None = None,
        *,
        slab_memory_config=None,
    ):
        """:meth:`write` for the block rows of a chunk into its branch-major residual rows (the chain computes every
        row; ``valid_rows`` serves the fused write's row forms). A slab's residual lives in L1 unless
        ``slab_memory_config`` places it."""

        rows = _shape(state.residual)[2]
        fused_slab = is_slab_rows(rows) and self.slab_fused
        dtypes = (ttnn.bfloat16, ttnn.bfloat8_b) if fused_slab else (ttnn.bfloat16,)
        self._validate_rows(block_rows, block_rows_shape(rows), label="GR block rows", dtypes=dtypes)
        self._validate_rows(state.residual, residual_rows_shape(rows), label="GR residual rows")
        if fused_slab:
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import slab_gr

            output = slab_gr.write(
                state.residual,
                block_rows,
                state.injection,
                memory_config=slab_memory_config or slab_l1_memory_config(rows),
            )
            self._validate_rows(output, residual_rows_shape(rows), label="GR slab output")
            return output
        self.mesh_contract.validate_tensor(state.injection, placement=TensorPlacement.REPLICATED)
        if _shape(state.injection) != injection_rows_shape(rows):
            raise ValueError(
                f"GR rows injection must have shape {injection_rows_shape(rows)}, got {_shape(state.injection)}"
            )
        # [1,1,rows,4] -> [1,4,rows,1]: branch b's coefficient column, broadcast over the local hidden.
        coefficient = ttnn.permute(state.injection, (0, 3, 2, 1), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if _shape(coefficient) != (1, RESIDUAL_BRANCHES, rows, 1):
            raise RuntimeError(f"GR rows coefficient has shape {_shape(coefficient)}, expected [1,4,{rows},1]")
        update = ttnn.multiply(block_rows, coefficient, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(coefficient)
        self._validate_rows(update, residual_rows_shape(rows), label="GR rows branch update")
        output = ttnn.add(state.residual, update, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(update)
        self._validate_rows(output, residual_rows_shape(rows), label="GR rows output")
        return output
