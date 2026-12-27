# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Fixed-row true-global Qwen4Exp MoE on a 1x4 Blackhole mesh.

Two routed-expert placements (``QWEN38_MOE_PLACEMENT``, ``bf4.py``). ``expert-parallel``: the fused all-to-all
dispatch cannot represent one interactive token on EP4, so each coordinate runs its 128 resident BF4_B experts on the
replicated rows (``cluster_axis=0``) with ``moe_compute``. ``expert-split``: every coordinate holds gate/up columns
``[160d, 160d + 160)`` and the matching down rows of all 512 experts (bank-blocked) and runs the selected experts
as one program per up to 8 rows (``fused.split_routed``), so the four chips do equal work. A prefill slab runs
``fused.slab_experts`` on the same tensors in either placement. Either way the
normalized top-10 scores weight the experts, the dynamically gated shared-expert partial is added and the sum is
reduce-scattered over the mesh.
"""

from __future__ import annotations

import hashlib
import os
import warnings
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import torch
from ttnn.experimental.moe_compute_utils import auto_output_width_shard_dim, effective_matmul_ring_size
from ttnn.operations.ccl import MoEActivationFunction

import ttnn
from models.demos.blackhole.qwen38_flash_next.checkpoint import INDEX_SHA256, Qwen38Checkpoint
from models.demos.blackhole.qwen38_flash_next.config import Qwen38Placement
from models.demos.blackhole.qwen38_flash_next.tt.moe import Qwen38MoEWeights
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import (
    PLACEMENT_EXPERT_PARALLEL,
    PLACEMENT_EXPERT_SPLIT,
    PLACEMENTS,
    SPLIT_DEVICES,
    SPLIT_LOCAL_INTERMEDIATE,
    split_local_shape,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    CHUNK_ROWS,
    DEFAULT_SLAB_ROWS,
    LONG_CHUNK_ROWS,
    MAX_LANES,
    MESH_SHAPE,
    TP_SIZE,
    Qwen38MeshContract,
    Qwen38SlabRefused,
    TensorPlacement,
    is_slab_rows,
    replicate_tensor_2d_mesh_mapper,
    same_buffer,
    slab_l1_memory_config,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import (
    dense_dtype_tag,
    dense_math_fidelity_name,
    dense_weight_name,
    dram_sharded_matmul_configs,
    dram_sharded_row_tiles,
    dram_sharded_weight_memory_config,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mm_stream as fused_mm_stream
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import moe_experts as fused_moe_experts
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import slab_experts as fused_slab_experts
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import slab_moe as fused_slab_moe
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import slab_routed as fused_slab_routed
from models.demos.blackhole.qwen38_flash_next.ttnn.prefill_dense import Qwen38TTNNPrefillDense
from models.ttt_compat.tt.ccl import tt_all_reduce

HIDDEN_SIZE = 2560
INTERMEDIATE_SIZE = 640
SHARED_LOCAL_INTERMEDIATE = 160
SHARED_PADDED_INTERMEDIATE = SHARED_LOCAL_INTERMEDIATE * TP_SIZE
assert SHARED_PADDED_INTERMEDIATE >= INTERMEDIATE_SIZE
ROUTED_EXPERTS = 512
EXPERTS_PER_DEVICE = ROUTED_EXPERTS // TP_SIZE


def pad_shared_intermediate(weight: torch.Tensor, dim: int) -> torch.Tensor:
    """Zero-pad a full shared-expert weight along its intermediate dim to SHARED_PADDED_INTERMEDIATE (identity at TP=4)."""

    pad = SHARED_PADDED_INTERMEDIATE - weight.shape[dim]
    if pad == 0:
        return weight
    shape = list(weight.shape)
    shape[dim] = pad
    return torch.cat([weight, torch.zeros(shape, dtype=weight.dtype)], dim=dim)


TOP_K = 10
LOCAL_COMBINE_AXIS = 0
SLAB_ROWS_MULTIPLE = 256  # of a slab's rows
EP_AXIS = 1
TARGET_VERIFIER_ROWS = 5
PREFILL_CHUNK_ROWS = CHUNK_ROWS
LONG_PREFILL_CHUNK_ROWS = LONG_CHUNK_ROWS
SUPPORTED_ROWS = (
    *range(1, MAX_LANES + 1),
    LONG_PREFILL_CHUNK_ROWS,
)  # 1 = decode, 5 = MTP verify, 32 = chunk or B lanes, 128
# moe_compute processes the tokens of one expert in 32-token chunks and admits at most
# TOKEN_SIZE x num_data_parallel_cores x output_height_shard_dim tokens per call; num_data_parallel_cores is
# the largest d <= 4 dividing both the hidden tile count (80) and the live DRAM bank count (the matmul ring).
MOE_COMPUTE_TOKEN_SIZE = 32
MOE_COMPUTE_HIDDEN_TILES = HIDDEN_SIZE // 32
# The router weight's storage dtype: QWEN38_ROUTER_WEIGHT_DTYPE = bf8 (default) | bf16. Every chip reads the replicated
# 2560x512 router once per layer; BF8 halves those bytes. The matmul keeps HiFi4 with fp32 accumulation either way.
ROUTER_DTYPE_ENV = "QWEN38_ROUTER_WEIGHT_DTYPE"
ROUTER_WEIGHT_DTYPES = {"bf8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16}


def router_weight_dtype():
    choice = os.environ.get(ROUTER_DTYPE_ENV, "bf8").strip().lower()
    if choice not in ROUTER_WEIGHT_DTYPES:
        raise ValueError(f"{ROUTER_DTYPE_ENV} must be one of {tuple(ROUTER_WEIGHT_DTYPES)}, got {choice!r}")
    return ROUTER_WEIGHT_DTYPES[choice]


def moe_compute_output_height_shard_dim(rows: int, *, matmul_ring_size: int) -> int:
    """The smallest ``output_height_shard_dim`` under which ``moe_compute`` admits ``rows`` tokens (a slab makes no call)."""

    if is_slab_rows(rows):
        return 1
    data_parallel_cores = max(d for d in range(1, 5) if MOE_COMPUTE_HIDDEN_TILES % d == 0 and matmul_ring_size % d == 0)
    return -(-rows // (MOE_COMPUTE_TOKEN_SIZE * data_parallel_cores))


# The multi-row counts share moe_compute's one code path past rows == 1; each was checked bitwise against the one-row
# calls on device.
ROWS5_HARDWARE_PROVEN = True
ROWS32_HARDWARE_PROVEN = True
ROWS128_HARDWARE_PROVEN = True
# The 128-row chunk's routed stream: one moe_compute call of 128 tokens, so the union of the chunk's experts
# streams from DRAM once instead of once per row tile.  32 selects the per-tile form (four calls of the 32-row
# program; the micro-tests' oracle).
LONG_CHUNK_ROUTED_TOKENS_PER_CALL = LONG_PREFILL_CHUNK_ROWS


def routed_tokens_per_call_for(rows: int) -> int:
    """The token count of one ``moe_compute`` call of a ``rows``-row instance by default: the rows up to 32,
    ``LONG_CHUNK_ROUTED_TOKENS_PER_CALL`` for the 128-row chunk; a slab routes all its rows in one program of its own.
    """

    if is_slab_rows(rows):
        return rows
    if rows == LONG_PREFILL_CHUNK_ROWS:
        return LONG_CHUNK_ROUTED_TOKENS_PER_CALL
    return min(rows, CHUNK_ROWS)


# ``expert-split`` (default at TP=4, the only size it is laid out for) | ``expert-parallel`` (default at TP=8): the
# routed-expert placement, read once per process by the builder (the BF4 cache identity) and every MoE instance. One copy
# of the experts is resident: decode, verify, chunks and slabs all read the placement's layout.
MOE_PLACEMENT_ENV = "QWEN38_MOE_PLACEMENT"


def verify_row_ccl() -> bool:
    """The split MoE's collectives on 2..row_ccl.ROWS_MAX rows through row_ccl, bitwise the ttnn collectives on the
    valid rows (``QWEN38_MTP_ROW_CCL=0``: the ttnn collectives)."""
    return os.environ.get("QWEN38_MTP_ROW_CCL", "1") != "0"


def resolve_moe_placement(raw: str | None = None) -> str:
    """The routed-expert placement named by ``raw`` (default: ``$QWEN38_MOE_PLACEMENT``, else expert-split at TP=4 and
    expert-parallel at TP=8)."""

    if raw is None:
        raw = os.environ.get(MOE_PLACEMENT_ENV, "") or (
            PLACEMENT_EXPERT_SPLIT if TP_SIZE == SPLIT_DEVICES else PLACEMENT_EXPERT_PARALLEL
        )
    key = raw.strip().lower()
    if key not in PLACEMENTS:
        raise ValueError(f"{MOE_PLACEMENT_ENV} must be one of {PLACEMENTS}, got {raw!r}")
    if key == PLACEMENT_EXPERT_SPLIT and TP_SIZE != SPLIT_DEVICES:
        raise ValueError(f"{MOE_PLACEMENT_ENV}={key} is laid out for {SPLIT_DEVICES} devices, got TP={TP_SIZE}")
    return key


def split_routed_reference(
    hidden: torch.Tensor, indices: torch.Tensor, scores: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor
) -> torch.Tensor:
    """One device's split routed partial in fp32: ``hidden`` ``[rows, 2560]``, ``indices``/``scores`` ``[rows, 10]``,
    the device's ``gate_up`` ``[512, 2560, 320]`` and ``down`` ``[512, 160, 2560]``; returns ``[rows, 2560]``.

    The four devices' partials sum to the routed experts' output (each holds 160 of the 640 intermediate columns)."""

    gate_up = gate_up.float()[indices.long()]  # [rows, 10, 2560, 320]
    projected = torch.einsum("rh,rkhn->rkn", hidden.float(), gate_up)
    gate, up = projected.split(SPLIT_LOCAL_INTERMEDIATE, dim=-1)
    intermediate = torch.nn.functional.silu(gate) * up * scores.float()[..., None]
    return torch.einsum("rki,rkin->rn", intermediate, down.float()[indices.long()])


BLACKHOLE_MOE_NUMERIC_ISSUE = "https://github.com/tenstorrent/tt-metal/issues/50038"
MOE_STAGE_FENCES = (
    "all-gather-hidden",
    "route",
    "shared-partial",
    "routed-partial",
    "local-add-mark",
    "final-all-reduce",
)
MOE_PHASE_STAGES = (
    "hidden-all-gather",
    "router-logits",
    "router-topk",
    "shared-partial",
    "routed-dispatch",
    "moe-compute-launch",
    "selective-reduce",
    "partial-combine",
    "output-reduce-scatter",
    "output-release",
)


class Qwen38TTNNMoESyncPolicy(str, Enum):
    """Host-drain policy for the six named MoE dependency boundaries.

    ``CORRECTNESS_FENCED`` (the default) drains at each boundary. ``RESIDENT_ASYNC`` (resident builder only) keeps the
    expert weights owned for the graph lifetime and releases each temporary only after its last same-queue consumer is
    enqueued.
    """

    CORRECTNESS_FENCED = "correctness-fenced"
    RESIDENT_ASYNC = "resident-async"


def _shape(tensor) -> tuple[int, ...]:
    return tuple(int(item) for item in tensor.shape)


def _tensor_key(tensor) -> tuple[str, int]:
    return (str(tensor.device()), int(tensor.tensor_id))


def _deallocate(*tensors) -> None:
    for tensor in tensors:
        if tensor is not None:
            ttnn.deallocate(tensor)


def _ignore_phase(_phase: str) -> None:
    return None


@dataclass(frozen=True)
class Qwen38TTNNMoERowContract:
    """Exact logical shapes for ordinary decode (1 row), target verification (5) or a prefill chunk (32).

    ``admitted_rows`` widens ``SUPPORTED_ROWS`` for this instance alone (the prefill slab and MTP verify rows).
    """

    rows: int = 1
    admitted_rows: tuple[int, ...] = SUPPORTED_ROWS

    def __post_init__(self) -> None:
        if not isinstance(self.admitted_rows, tuple) or not self.admitted_rows:
            raise ValueError(f"MoE admitted rows must be a non-empty tuple, got {self.admitted_rows!r}")
        for count in self.admitted_rows:
            if (
                isinstance(count, bool)
                or type(count) is not int
                or not (1 <= count <= LONG_PREFILL_CHUNK_ROWS or is_slab_rows(count))
            ):
                raise ValueError(
                    f"MoE admitted rows must be ints in [1, {LONG_PREFILL_CHUNK_ROWS}] or a slab row count, "
                    f"got {self.admitted_rows!r}"
                )
        if type(self.rows) is not int or self.rows not in self.admitted_rows:
            raise ValueError(f"MoE rows must be exactly one of {self.admitted_rows}, got {self.rows!r}")

    @property
    def hidden_sharded(self) -> tuple[int, int, int, int]:
        return (1, 1, self.rows, HIDDEN_SIZE // TP_SIZE)

    @property
    def full_hidden(self) -> tuple[int, int, int, int]:
        return (1, 1, self.rows, HIDDEN_SIZE)

    @property
    def routing(self) -> tuple[int, int, int, int]:
        return (1, 1, self.rows, TOP_K)

    @property
    def moe_sparse_input(self) -> tuple[int, ...]:
        # One row keeps the rank-four layout; several rows go in dimension 1 because moe_compute counts dims 0 * 1.
        if self.rows == 1:
            return self.full_hidden
        return (1, self.rows, HIDDEN_SIZE)

    @property
    def moe_routing(self) -> tuple[int, int, int]:
        return (1, self.rows, TOP_K)

    @property
    def routing_shard(self) -> tuple[int, int]:
        return (self.rows, TOP_K)

    @property
    def local_combine(self) -> tuple[int, int, int]:
        return (TOP_K, self.rows, HIDDEN_SIZE)

    @property
    def fast_reduce_input(self) -> tuple[int, int, int, int]:
        return (TOP_K, 1, self.rows, HIDDEN_SIZE)

    @property
    def fast_reduce_scores(self) -> tuple[int, int, int, int]:
        # deepseek_moe_fast_reduce_nc_fused reads score dim 0 as tokens.
        return (self.rows, 1, 1, TOP_K)

    @property
    def output_sharded(self) -> tuple[int, int, int, int]:
        return self.hidden_sharded

    @property
    def row_tiles(self) -> int:
        """Row tiles per DRAM-sharded linear call: one up to 32 rows, four for the long prefill chunk."""

        return -(-self.rows // CHUNK_ROWS)


def allocate_local_combine_output(mesh_device, mesh_contract: Qwen38MeshContract, rows: int):
    """The ``[10, rows, 2560]`` ROW_MAJOR BF16 local-combine buffer ``moe_compute`` writes (replicated: every
    device combines its own experts); one per row instance, one shared by the 48 long-chunk instances."""

    contract = Qwen38TTNNMoERowContract(rows)
    tensor = ttnn.from_torch(
        torch.zeros(contract.local_combine, dtype=torch.bfloat16),
        device=mesh_device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
    )
    mesh_contract.validate_tensor(tensor, placement=TensorPlacement.LOCAL_PARTIAL)
    return tensor


def _expert_owner_mapping() -> torch.Tensor:
    """Return replicated routing metadata for TP_SIZE disjoint EXPERTS_PER_DEVICE-expert shards."""

    owners = torch.arange(ROUTED_EXPERTS, dtype=torch.int32) // EXPERTS_PER_DEVICE
    if tuple(torch.bincount(owners, minlength=TP_SIZE).tolist()) != (EXPERTS_PER_DEVICE,) * TP_SIZE:
        raise AssertionError(f"routed expert ownership must be exactly {EXPERTS_PER_DEVICE} experts per device")
    return owners.unsqueeze(0).repeat(TP_SIZE, 1).contiguous()


def _layer_cache_dir(
    root: str | Path,
    checkpoint: Qwen38Checkpoint,
    mesh_contract: Qwen38MeshContract,
    tt_metal_sha: str,
    namespace: str,
    layer_index: int,
) -> Path:
    if namespace not in {"backbone", "mtp"}:
        raise ValueError(f"unsupported MoE namespace {namespace!r}")
    if layer_index < 0:
        raise ValueError("layer index must be nonnegative")
    if len(tt_metal_sha) != 40 or any(character not in "0123456789abcdef" for character in tt_metal_sha):
        raise ValueError(f"tt_metal_sha must be a lowercase 40-hex revision, got {tt_metal_sha!r}")
    physical = "-".join(str(value) for value in mesh_contract.physical_ids)
    path = (
        Path(root).resolve()
        / "moe-small"
        / f"index-{INDEX_SHA256}"
        / f"config-{checkpoint.config.config_sha256}"
        / f"tt-metal-{tt_metal_sha}"
        / f"mesh-1x{TP_SIZE}-physical-{physical}"
        / namespace
        / f"layer-{layer_index:02d}"
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass(frozen=True)
class Qwen38TTNNMoEWeights:
    """Small resident tensors; streamed routed BF4 tensors are separate."""

    router: Any
    shared_gate: Any
    shared_up: Any
    shared_down: Any
    shared_scalar_gate: Any
    shared_gate_up_scalar: Any = None  # [gate | up | scalar | 0] per device, only when the fused shared expert is on
    shared_dtype: Any = (
        ttnn.bfloat16
    )  # the shared expert weights' dtype (QWEN38_DENSE_WEIGHT_DTYPE); the router's is router_weight_dtype()
    # expert-split only: the shared expert bank-blocked for fused.split_routed ([gate | up | scalar | 0] 11 columns, and
    # the down rows), same dtype as the other shared weights, and the router bank-blocked (BF8, replicated)
    split_shared_gate_up: Any = None
    split_shared_down: Any = None
    split_router: Any = None
    split_router_plan: Any = None  # per router helper (bank, run row) of split_router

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
        namespace: str = "backbone",
        tt_metal_sha: str,
        shared_dtype=None,
    ) -> "Qwen38TTNNMoEWeights":
        mesh_contract.validate_mesh(mesh_device)
        if shared_dtype is None:
            shared_dtype = ttnn.bfloat16  # the production path
        dense_dtype_tag(shared_dtype)
        if namespace == "backbone":
            source = Qwen38MoEWeights(checkpoint, placement, layer_index=layer_index)
        elif namespace == "mtp":
            source = Qwen38MoEWeights(checkpoint, placement, mtp_layer_index=layer_index)
        else:
            raise ValueError(f"unsupported MoE namespace {namespace!r}")

        cache_dir = _layer_cache_dir(
            cache_root,
            checkpoint,
            mesh_contract,
            tt_metal_sha,
            namespace,
            layer_index,
        )
        output_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3))
        input_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 2))
        replicate_mapper = replicate_tensor_2d_mesh_mapper(mesh_device)

        def upload(value: torch.Tensor, name: str, mapper, memory_config, dtype=ttnn.bfloat16):
            # a matmul weight of another dtype packs on the host (bf16 -> bfp8 / bfp4) into a tagged tensorbin
            return ttnn.as_tensor(
                value.to(torch.bfloat16).contiguous(),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=memory_config,
                mesh_mapper=mapper,
                cache_file_name=cache_dir / dense_weight_name(name, dtype),
            )

        # TTNN linear consumes [K,N]; checkpoint Linear weights are [N,K].
        # Weights are DRAM width-sharded for the decode matmul program; the
        # renamed tensorbins deliberately orphan interleaved caches.  The
        # 2.6 MB router is replicated so every device computes all 512 logits
        # locally; no logits all-gather.
        local_intermediate = SHARED_LOCAL_INTERMEDIATE
        router = upload(
            source.router_weight.transpose(0, 1).reshape(1, 1, HIDDEN_SIZE, ROUTED_EXPERTS),
            "router_replicated_dram_sharded",
            replicate_mapper,
            dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, ROUTED_EXPERTS),
            dtype=router_weight_dtype(),
        )
        shared_gate = upload(
            pad_shared_intermediate(source.shared_gate_proj.transpose(0, 1), 1).reshape(
                1, 1, HIDDEN_SIZE, SHARED_PADDED_INTERMEDIATE
            ),
            "shared_gate_dram_sharded",
            output_mapper,
            dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, local_intermediate),
            dtype=shared_dtype,
        )
        shared_up = upload(
            pad_shared_intermediate(source.shared_up_proj.transpose(0, 1), 1).reshape(
                1, 1, HIDDEN_SIZE, SHARED_PADDED_INTERMEDIATE
            ),
            "shared_up_dram_sharded",
            output_mapper,
            dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, local_intermediate),
            dtype=shared_dtype,
        )
        shared_down = upload(
            pad_shared_intermediate(source.shared_down_proj.transpose(0, 1), 0).reshape(
                1, 1, SHARED_PADDED_INTERMEDIATE, HIDDEN_SIZE
            ),
            "shared_down_dram_sharded",
            input_mapper,
            dram_sharded_weight_memory_config(mesh_device, local_intermediate, HIDDEN_SIZE),
            dtype=shared_dtype,
        )
        shared_scalar_gate = upload(
            source.shared_scalar_gate.transpose(0, 1).reshape(1, 1, HIDDEN_SIZE, 1),
            "shared_scalar_gate_replicated_dram_sharded",
            replicate_mapper,
            dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, 1),
            dtype=shared_dtype,
        )

        mesh_contract.validate_tensor(router, placement=TensorPlacement.REPLICATED)
        mesh_contract.validate_tensor(shared_gate, placement=TensorPlacement.INTERMEDIATE_SHARDED, shard_dim=3)
        mesh_contract.validate_tensor(shared_up, placement=TensorPlacement.INTERMEDIATE_SHARDED, shard_dim=3)
        mesh_contract.validate_tensor(shared_down, placement=TensorPlacement.INTERMEDIATE_SHARDED, shard_dim=2)
        mesh_contract.validate_tensor(shared_scalar_gate, placement=TensorPlacement.REPLICATED)
        shared_gate_up_scalar = None
        if fused.resolve("shared_expert") is fused.kernel("shared_expert").fused:
            # the fused shared expert's one linear (ttnn/fused/shared_expert): device d's [gate | up | scalar | 0]
            shared_gate_up_scalar = upload(
                fused.shared_expert.concat_shared_weights(
                    pad_shared_intermediate(source.shared_gate_proj.transpose(0, 1), 1),
                    pad_shared_intermediate(source.shared_up_proj.transpose(0, 1), 1),
                    source.shared_scalar_gate.transpose(0, 1),
                ).reshape(1, 1, HIDDEN_SIZE, MESH_SHAPE[1] * fused.shared_expert.CAT_WIDTH),
                "shared_gate_up_scalar_dram_sharded",
                output_mapper,
                dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, fused.shared_expert.CAT_WIDTH),
                dtype=shared_dtype,
            )
            mesh_contract.validate_tensor(
                shared_gate_up_scalar, placement=TensorPlacement.INTERMEDIATE_SHARDED, shard_dim=3
            )
        split_shared_gate_up = split_shared_down = split_router = split_router_plan = None
        if resolve_moe_placement() == PLACEMENT_EXPERT_SPLIT:
            banks = int(mesh_device.dram_grid_size().x)
            cat = fused.shared_expert.concat_shared_weights(
                source.shared_gate_proj.transpose(0, 1),
                source.shared_up_proj.transpose(0, 1),
                source.shared_scalar_gate.transpose(0, 1),
            )
            width = fused.shared_expert.CAT_WIDTH
            down_t = source.shared_down_proj.transpose(0, 1)  # [640, 2560]
            split_fused = fused.split_routed
            gu_blocks = [split_fused.bank_block_columns(cat[:, d * width : (d + 1) * width], banks) for d in range(4)]
            d_blocks = [
                split_fused.bank_block_shared_down(
                    down_t[d * SPLIT_LOCAL_INTERMEDIATE : (d + 1) * SPLIT_LOCAL_INTERMEDIATE], banks
                )
                for d in range(4)
            ]
            split_shared_gate_up = upload(
                torch.cat(gu_blocks, dim=1)[None, None],
                f"split_shared_gate_up_bank{banks}",
                output_mapper,
                split_fused.bank_memory_config(*gu_blocks[0].shape, banks),
                dtype=shared_dtype,
            )
            split_shared_down = upload(
                torch.cat(d_blocks, dim=1)[None, None],
                f"split_shared_down_bank{banks}",
                output_mapper,
                split_fused.bank_memory_config(*d_blocks[0].shape, banks),
                dtype=shared_dtype,
            )
            split_router_plan = split_fused.router_bank_plan(mesh_device, banks)
            router_blocks = split_fused.bank_block_router(
                source.router_weight.transpose(0, 1).contiguous(), split_router_plan, banks
            )
            plan_tag = hashlib.sha256(repr(split_router_plan).encode()).hexdigest()[:12]
            split_router = upload(
                router_blocks[None, None],
                f"split_router_bank{banks}_plan{plan_tag}",
                replicate_mapper,
                split_fused.bank_memory_config(*router_blocks.shape, banks),
                dtype=ttnn.bfloat8_b,  # BF8: half the read (BYTES' BF8 router passed tier 2 on the unfused path)
            )
        return cls(
            router,
            shared_gate,
            shared_up,
            shared_down,
            shared_scalar_gate,
            shared_gate_up_scalar,
            shared_dtype,
            split_shared_gate_up,
            split_shared_down,
            split_router,
            split_router_plan,
        )


@dataclass(frozen=True)
class Qwen38TTNNRouting:
    """The ROW_MAJOR top-k scores (BF16) and indices (UINT16) ``[1,1,rows,10]``; ``tiles`` holds the same per
    32-row tile when the routed stream runs one ``moe_compute`` call per tile (the long chunk's oracle form);
    ``masks`` the slab's token bits per local expert."""

    scores: Any
    indices: Any
    tiles: tuple["Qwen38TTNNRouting", ...] | None = None
    masks: Any = None


@dataclass(frozen=True)
class Qwen38TTNNSharedPartial:
    """The fused shared expert's ungated down-linear shard and its column-broadcast sigmoid tile; ``moe_post``
    multiplies and adds them (ttnn/fused/shared_expert)."""

    partial: Any
    sigmoid: Any


@dataclass(frozen=True)
class Qwen38TTNNMoEResult:
    hidden_sharded: Any
    routing: Qwen38TTNNRouting | None = None


class Qwen38TTNNMoE:
    """One exact fixed-row MoE layer with streamed BF4_B routed weights."""

    placement = PLACEMENT_EXPERT_PARALLEL
    split = False
    moe_post_fused = False
    shared_expert_fused = False
    moe_dense_fused = False
    routing_in_l1 = False
    expert_owner = None
    expert_owner_spread = None
    _row_gather = None
    _row_reduce_scatter = None
    # The prefill slab's dense linears (ttnn/prefill_dense) for the shared expert; the router and every decode linear
    # never read it.
    prefill_dense: Qwen38TTNNPrefillDense | None = None

    def __init__(
        self,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        weights: Qwen38TTNNMoEWeights,
        *,
        tt_ccl,
        collective_topology=None,
        rows: int = 1,
        synchronization_policy: Qwen38TTNNMoESyncPolicy = Qwen38TTNNMoESyncPolicy.CORRECTNESS_FENCED,
        local_combine_output=None,
        routed_tokens_per_call: int | None = None,
        admitted_rows: tuple[int, ...] = SUPPORTED_ROWS,
        prefill_dense: Qwen38TTNNPrefillDense | None = None,
    ) -> None:
        """``routed_tokens_per_call`` is the token count of one ``moe_compute`` call: the rows up to 32; 128 (default)
        or 32 (four calls of the 32-row program, the micro-tests' oracle) for the 128-row form; a slab makes none. ``local_combine_output`` lends a shared
        ``[10, routed_tokens_per_call, 2560]`` ROW_MAJOR BF16 combine buffer, which ``release_owned_buffers`` leaves to
        its owner."""

        if type(synchronization_policy) is not Qwen38TTNNMoESyncPolicy:
            raise TypeError(
                "MoE synchronization_policy must be an exact Qwen38TTNNMoESyncPolicy, "
                f"got {synchronization_policy!r}"
            )
        row_contract = Qwen38TTNNMoERowContract(rows, admitted_rows)
        mesh_contract.validate_mesh(mesh_device)
        self.mesh_device = mesh_device
        self.mesh_contract = mesh_contract
        self.tt_ccl = tt_ccl
        # Resident router/shared weights are borrowed.  A rows=5 verifier or a
        # rows=32 prefill instance can therefore be constructed from an ordinary
        # layer's exact same ``weights`` object without another copy.
        self.weights = weights
        self.collective_topology = collective_topology or ttnn.Topology.Linear
        self.prefill_dense = Qwen38TTNNPrefillDense.resolve(prefill_dense, mesh_device)
        self.row_contract = row_contract
        self.rows = self.row_contract.rows
        self.routed_tokens = (
            routed_tokens_per_call_for(self.rows) if routed_tokens_per_call is None else routed_tokens_per_call
        )
        if (
            self.routed_tokens not in (self.rows, CHUNK_ROWS)
            or self.rows % self.routed_tokens
            or (self.slab and self.routed_tokens != self.rows)
        ):
            raise ValueError(
                f"routed tokens per call must be the rows ({self.rows}) or, for {LONG_PREFILL_CHUNK_ROWS} rows, "
                f"{CHUNK_ROWS}, got {routed_tokens_per_call!r}"
            )
        self.placement = resolve_moe_placement()
        self.split = self.placement == PLACEMENT_EXPERT_SPLIT
        # The decode, verify and chunk rows of the split placement run fused.split_routed, which takes the whole instance in
        # one routed call (it blocks the rows itself); a slab runs its own programs on either placement's weights.
        self.split_routed = self.split and not self.slab
        self.routed_calls = 1 if self.split else self.rows // self.routed_tokens
        if self.slab and self.rows % SLAB_ROWS_MULTIPLE:
            raise Qwen38SlabRefused(f"a slab takes a multiple of {SLAB_ROWS_MULTIPLE} rows, got {self.rows}")
        if self.slab and self.split and int(mesh_device.dram_grid_size().x) != fused_slab_experts.BANKS:
            raise Qwen38SlabRefused(f"a slab reads the split experts from {fused_slab_experts.BANKS} DRAM banks")
        # The one-tile router tail (rows <= 32): the fused program (ttnn/fused/router_tail) by default, the composed
        # chain under QWEN38_FUSED_OFF=router_tail; the long chunk and the slab keep their inline chain.
        self._route_tail = fused.resolve("router_tail") if self.row_contract.row_tiles == 1 else None
        if self._route_tail is fused.kernel("router_tail").fused:
            fused.router_tail.router_tail_prepare(mesh_device)  # the placement reads, before any trace capture
        # One-tile rows only: the MoE post program (ttnn/fused/moe_post: fill, tilize, weighted reduce and partial add
        # as one program) and the fused shared expert (ttnn/fused/shared_expert: one concatenated linear, one eltwise
        # program, the down linear); with the fused tail the routing rows land in moe_compute's drain-core shards.
        one_tile = self.row_contract.row_tiles == 1
        # moe_post and the dense composite read moe_compute's combine and drain-core routing: expert-parallel only.
        self.moe_post_fused = (
            not self.split and one_tile and fused.resolve("moe_post") is fused.kernel("moe_post").fused
        )
        self.shared_expert_fused = one_tile and fused.resolve("shared_expert") is fused.kernel("shared_expert").fused
        self.routing_in_l1 = self.moe_post_fused and self._route_tail is fused.kernel("router_tail").fused
        # the routed experts of the decode step (fused post form, rows <= MOE_EXPERTS_MAX_ROWS) as one program; its
        # kernels index 64 local experts, so with another count per device (128 at TP=4) moe_compute runs them
        self.moe_experts_on = (
            EXPERTS_PER_DEVICE == fused_moe_experts.EXPERTS_PER_DEVICE
            and self.moe_post_fused
            and self.routing_in_l1
            and self.rows <= fused_moe_experts.max_rows()
            and self.routed_calls == 1
        )
        self._experts_exclude = fused_moe_experts.model_exclude(mesh_device) if self.moe_experts_on else ()
        if self.shared_expert_fused and weights.shared_gate_up_scalar is None:
            raise ValueError("the fused shared expert needs weights loaded with it on (shared_gate_up_scalar is None)")
        # The MoE dense composite (ttnn/fused/moe_dense): the fused top-k, the fused shared expert's eltwise and down
        # linear and the routed dispatch untilize as ONE program on disjoint cores (the shared work runs under the
        # top-k); it hosts those three fused forms, so it serves only with all of them on.
        self.moe_dense_fused = (
            self.routing_in_l1
            and self.shared_expert_fused
            and fused.resolve("moe_dense") is fused.kernel("moe_dense").fused
        )
        if self.moe_dense_fused:
            try:
                fused.moe_dense.plan_for(mesh_device)  # the core placement and the NoC map, before any trace capture
            except RuntimeError as error:
                # a die where the composite's groups do not fit beside the reserved cores, or whose devices map their
                # NoC differently, keeps the four programs (a production default never raises on such a mesh)
                warnings.warn(f"MoE dense composite not placed on this mesh; the four programs serve: {error}")
                self.moe_dense_fused = False
        # the routed experts run as kernel groups of the moe_dense program (one row, the
        # two-core fast top-k), prefetching the hidden rows under the top-k and waiting for its indices on a semaphore
        self.moe_fuse_on = self.moe_experts_on and self.moe_dense_fused and self.rows == 1
        self.synchronization_policy = synchronization_policy
        self.expert_mapping = None
        self.local_combine_output = None
        self._owns_local_combine_output = local_combine_output is None
        self._owned_buffers_released = False
        self._poisoned_error: BaseException | None = None
        self._poisoned_device_owners: list[Any] = []
        self.compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        # The shared-expert linears run the fidelity of their weight format (decode_matmul: HiFi4 for bf16, HiFi2 for
        # bf8, LoFi for bf4); the router and every other program keep compute_config.
        self.shared_compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, dense_math_fidelity_name(weights.shared_dtype)),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        ring_size = effective_matmul_ring_size(mesh_device)
        output_width_shard_dim = auto_output_width_shard_dim(HIDDEN_SIZE)
        self.output_height_shard_dim = moe_compute_output_height_shard_dim(
            self.routed_tokens, matmul_ring_size=ring_size
        )
        drain = ttnn.experimental.get_moe_tilize_drain_core(
            mesh_device,
            1,
            output_width_shard_dim,
            HIDDEN_SIZE,
        )
        drain_cores = ttnn.CoreRangeSet({ttnn.CoreRange(drain, drain)})
        self.routing_l1_memory_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(drain_cores, [self.routed_tokens, TOP_K], ttnn.ShardOrientation.ROW_MAJOR),
        )
        # DRAM-sharded decode matmul configs.  Every K=2560 linear (router,
        # shared gate/up/scalar) reads the gathered hidden, which the hidden
        # all-gather writes straight into the five-core width-sharded layout.  The
        # replicated router's 512 logits are 16 output tiles, four per core on
        # four of the five.  The shared chain stays on that grid: gate/up
        # outputs feed silu/mul/down without resharding, and the down input
        # splits its 160-column K into exactly one tile per core.
        local_intermediate = SHARED_LOCAL_INTERMEDIATE
        self.hidden_act_memory_config, self.router_program_config = dram_sharded_matmul_configs(
            mesh_device, HIDDEN_SIZE, ROUTED_EXPERTS, num_cores=5
        )
        _, self.shared_gate_up_program_config = dram_sharded_matmul_configs(
            mesh_device, HIDDEN_SIZE, local_intermediate, num_cores=5
        )
        self.shared_intermediate_memory_config, self.shared_down_program_config = dram_sharded_matmul_configs(
            mesh_device, local_intermediate, HIDDEN_SIZE, num_cores=5
        )
        _, self.shared_scalar_program_config = dram_sharded_matmul_configs(mesh_device, HIDDEN_SIZE, 1, num_cores=5)
        _, self.shared_gate_up_scalar_program_config = dram_sharded_matmul_configs(
            mesh_device, HIDDEN_SIZE, fused.shared_expert.CAT_WIDTH, num_cores=5
        )
        # The gathered hidden lands in the five-core shard the dense linears read; the long chunk gathers its four
        # row tiles interleaved and moves each tile into that shard per linear.
        self.hidden_gather_memory_config = (
            self.hidden_act_memory_config
            if self.row_contract.row_tiles == 1
            else slab_l1_memory_config(self.rows)
            if self.slab
            else ttnn.DRAM_MEMORY_CONFIG
        )

        # Decode rows (one, or up to row_ccl.ROWS_MAX verify rows): the hidden gather and the output reduce-scatter as
        # one-core in-kernel fabric programs (ttnn/fused/row_ccl), or the ttnn collectives; the split program reads the
        # gathered rows from L1 interleaved.
        if TP_SIZE == 4 and (
            self.rows == 1 or (self.split_routed and self.rows <= fused.row_ccl.ROWS_MAX and verify_row_ccl())
        ):
            self._row_gather = fused.row_ccl.resolve("row_gather", mesh_device, self.rows)
            self._row_reduce_scatter = fused.row_ccl.resolve("row_reduce_scatter", mesh_device, self.rows)
            if self._row_gather is not None and self.split_routed:
                self.hidden_gather_memory_config = ttnn.L1_MEMORY_CONFIG

        if self.split:
            self._init_split(local_combine_output)
            return
        try:
            mapping = _expert_owner_mapping()
            self.expert_mapping = ttnn.from_torch(
                mapping,
                device=mesh_device,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                dtype=ttnn.uint16,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
            )
            if self.slab:
                self._owns_local_combine_output = False
            elif local_combine_output is None:
                local_combine_output = allocate_local_combine_output(mesh_device, mesh_contract, self.routed_tokens)
            self.local_combine_output = local_combine_output
            if (
                not self._owns_local_combine_output
                and not self.slab
                and (
                    _shape(self.local_combine_output) != (TOP_K, self.routed_tokens, HIDDEN_SIZE)
                    or self.local_combine_output.dtype != ttnn.bfloat16
                    or self.local_combine_output.layout != ttnn.ROW_MAJOR_LAYOUT
                )
            ):
                raise RuntimeError(
                    f"MoE local combine buffer must be ROW_MAJOR BF16 {(TOP_K, self.routed_tokens, HIDDEN_SIZE)}, got "
                    f"{self.local_combine_output.layout} {self.local_combine_output.dtype} "
                    f"{_shape(self.local_combine_output)}"
                )
            mesh_contract.validate_tensor(self.expert_mapping, placement=TensorPlacement.REPLICATED)
            if not self.slab:
                mesh_contract.validate_tensor(self.local_combine_output, placement=TensorPlacement.LOCAL_PARTIAL)
            if self.moe_post_fused:
                # device d's [1, 512] expert owner row (the post program has no mesh coordinate)
                self.expert_owner = ttnn.from_torch(
                    fused.moe_post.owner_rows(MESH_SHAPE[1]),
                    device=mesh_device,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    dtype=ttnn.uint16,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 0)),
                )
                mesh_contract.validate_tensor(self.expert_owner, placement=TensorPlacement.EXPERT_SHARDED, shard_dim=0)
                # the same owner row in one page per DRAM bank: the 80 post cores read different banks
                self.expert_owner_spread = ttnn.from_torch(
                    fused.moe_post.owner_rows(MESH_SHAPE[1]).repeat_interleave(fused.moe_post.OWNER_PAGES, 0),
                    device=mesh_device,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    dtype=ttnn.uint16,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 0)),
                )
        except BaseException as initialization_error:
            try:
                self.release_owned_buffers()
            except BaseException as cleanup_error:
                raise RuntimeError(
                    f"MoE owned-buffer initialization failed and cleanup also failed: {cleanup_error}"
                ) from initialization_error
            raise

    def _init_split(self, local_combine_output) -> None:
        """The split path runs ``fused.split_routed`` (one program per decode row) on the bank-blocked split cache; it
        owns no buffers but the guess page of ``fused.expert_rows``. A lent combine buffer stays its owner's and unused.
        """

        self._owns_local_combine_output = False
        self.split_banks = int(self.mesh_device.dram_grid_size().x)
        if self._expert_rows() or self.stages_experts:
            self.expert_guess = fused.expert_rows.first_guess(self.mesh_device)
        if not fused.split_routed.fits(self.mesh_device):
            grid = self.mesh_device.compute_with_storage_grid_size()
            raise RuntimeError(f"the split MoE program needs an 11 x 10 worker grid, got {grid.x} x {grid.y}")

    def release_owned_buffers(self) -> None:
        """Retry-safe release of this row instance's two private buffers (router/shared weights are borrowed).

        Each successful release clears its attribute, so a later call retries only a still-owned tensor.
        """

        if self._poisoned_error is not None:
            raise RuntimeError(
                "cannot release MoE buffers after an asynchronous forward failure; "
                "live device owners are retained for process/mesh teardown"
            ) from self._poisoned_error

        failures: list[tuple[str, BaseException]] = []
        for name in ("expert_mapping", "local_combine_output", "expert_owner", "expert_owner_spread", "expert_guess"):
            tensor = getattr(self, name, None)
            if tensor is None:
                continue
            try:
                if name != "local_combine_output" or self._owns_local_combine_output:
                    ttnn.deallocate(tensor)
            except BaseException as error:
                failures.append((name, error))
            else:
                setattr(self, name, None)
        self._owned_buffers_released = (
            self.expert_mapping is None and self.local_combine_output is None and self.expert_owner is None
        )
        if failures:
            names = ", ".join(name for name, _error in failures)
            raise RuntimeError(f"failed to release MoE instance-owned buffer(s): {names}") from failures[0][1]

    def _require_owned_buffers(self) -> None:
        if self._poisoned_error is not None:
            raise RuntimeError(
                "MoE instance is poisoned after an asynchronous forward failure"
            ) from self._poisoned_error
        names = ()
        if not self.split:
            names = ("expert_mapping",) + (() if self.slab else ("local_combine_output",))
            names += ("expert_owner",) if self.moe_post_fused else ()
        missing = tuple(name for name in names if getattr(self, name, None) is None)
        if self._owned_buffers_released or missing:
            raise RuntimeError(f"MoE instance-owned buffers are unavailable: {missing or 'released'}")

    def _synchronize_stage(self, stage: str) -> None:
        """Apply the configured policy at one named dependency boundary."""

        if stage not in MOE_STAGE_FENCES:
            raise ValueError(f"unknown production MoE stage fence {stage!r}")
        if self.synchronization_policy is Qwen38TTNNMoESyncPolicy.RESIDENT_ASYNC:
            return
        if self.synchronization_policy is Qwen38TTNNMoESyncPolicy.CORRECTNESS_FENCED:
            ttnn.synchronize_device(self.mesh_device)
            return
        raise RuntimeError(f"unknown MoE synchronization policy {self.synchronization_policy!r}")

    def _retain_async_failure_owners(self, error: BaseException, *owners: Any) -> None:
        """Poison the instance and retain every live wrapper through teardown."""

        if self._poisoned_error is None:
            self._poisoned_error = error
        retained_ids = {id(owner) for owner in self._poisoned_device_owners}
        for owner in owners:
            if owner is None or id(owner) in retained_ids:
                continue
            self._poisoned_device_owners.append(owner)
            retained_ids.add(id(owner))

    @property
    def tile_io(self) -> bool:
        """The verify rows' collectives can read their rows from the 32-row tile and write the output into one
        (``forward(..., tile_io=True)``): the row collectives serve this instance."""
        return self._lane_ccl or (
            self._row_gather is not None
            and self._row_reduce_scatter is not None
            and self.rows <= fused.row_ccl.ROWS_MAX
        )

    @property
    def _lane_ccl(self) -> bool:
        """The lanes pass's rows: its own collectives (``fused.lane_ccl``) around the ``expert_rows`` program."""

        return self.split and self._expert_rows() and fused.lane_ccl.serves(self.mesh_device, self.rows)

    def _all_gather_hidden(self, hidden_sharded, tile_io: bool = False):
        if tile_io:
            if _shape(hidden_sharded) != (1, 1, CHUNK_ROWS, self.row_contract.hidden_sharded[3]):
                raise ValueError(f"tile_io takes the 32-row hidden tile, got {_shape(hidden_sharded)}")
            self.mesh_contract.validate_tensor(hidden_sharded, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
            if self._lane_ccl:
                full_hidden = fused.lane_ccl.gather(
                    hidden_sharded, self.rows, ttnn.L1_MEMORY_CONFIG, out_rows=self.row_contract.full_hidden[2]
                )
            else:
                full_hidden = self._row_gather(hidden_sharded, self.hidden_gather_memory_config, rows=self.rows)
            self.mesh_contract.validate_tensor(full_hidden, placement=TensorPlacement.REPLICATED)
            if _shape(full_hidden) != self.row_contract.full_hidden:
                raise RuntimeError(
                    f"hidden row gather produced {_shape(full_hidden)}, expected {self.row_contract.full_hidden}"
                )
            return full_hidden
        if _shape(hidden_sharded) != self.row_contract.hidden_sharded:
            raise ValueError(
                f"hidden_sharded must have local shape {self.row_contract.hidden_sharded} on every coordinate; "
                f"got {_shape(hidden_sharded)}"
            )
        self.mesh_contract.validate_tensor(hidden_sharded, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        # Written in the dense linears' five-core layout; the routed untilize
        # reads the same shard, so the tensor stays allocated through the layer
        # (32 KB per core).  The long chunk's four row tiles are gathered
        # interleaved and moved into that layout one tile at a time per linear.
        if self._row_gather is not None and fused.row_ccl.admits_gather(hidden_sharded):
            full_hidden = self._row_gather(hidden_sharded, self.hidden_gather_memory_config)
        else:
            full_hidden = fused.resolve_admitted("row_gather")(
                hidden_sharded,
                cluster_axis=EP_AXIS,
                memory_config=self.hidden_gather_memory_config,
            )
        self.mesh_contract.validate_tensor(full_hidden, placement=TensorPlacement.REPLICATED)
        if _shape(full_hidden) != self.row_contract.full_hidden:
            raise RuntimeError(
                f"hidden all-gather produced {_shape(full_hidden)}, expected {self.row_contract.full_hidden}"
            )
        return full_hidden

    def _route(self, full_hidden, *, hidden_tiles=None, phase_observer=None, real_rows=None) -> Qwen38TTNNRouting:
        if phase_observer is None:
            phase_observer = _ignore_phase
        if self.slab:
            return self._route_slab(full_hidden, phase_observer, real_rows)
        # The router is a DRAM-sharded decode linear (one row tile per call). The long chunk runs it per row tile,
        # concatenates the four FP32 logit tiles and runs the softmax, top-k and normalization once on 128 rows; every
        # tail op is per row, so row j sees the 32-row form's programs on the same values.
        if self.row_contract.row_tiles == 1:
            hidden_tiles = [full_hidden]
        elif hidden_tiles is None or len(hidden_tiles) != self.row_contract.row_tiles:
            raise ValueError(f"the long chunk's router needs its {self.row_contract.row_tiles} hidden row tiles")
        phase_observer("before-router-logits")
        logits_tiles = []
        for hidden_tile in hidden_tiles:
            logits_ws = fused_mm_stream.linear(
                hidden_tile,
                self.weights.router,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.router_program_config,
                compute_kernel_config=self.compute_config,
            )
            if self.routing_in_l1:
                return self._route_into_shards(logits_ws, phase_observer)
            # The reference evaluates the router softmax in FP32 although the projection is BF16: the drain of the
            # router's L1 shard widens the logits exactly, FP32 is kept through top-k renormalization, and only the
            # selected scores go back to BF16 for moe_compute.
            logits_tiles.append(ttnn.to_memory_config(logits_ws, ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.float32))
            _deallocate(logits_ws)
        expected_logits = (1, 1, self.rows, ROUTED_EXPERTS)
        logits = logits_tiles[0]
        if self.row_contract.row_tiles != 1:  # the long chunk's four tiles
            logits = ttnn.concat(logits_tiles, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(*logits_tiles)
        self.mesh_contract.validate_tensor(logits, placement=TensorPlacement.REPLICATED)
        if _shape(logits) != expected_logits or logits.dtype != ttnn.float32:
            raise RuntimeError(
                f"router produced {_shape(logits)} {logits.dtype}, expected {expected_logits} {ttnn.float32}"
            )
        phase_observer("after-router-logits")

        phase_observer("before-router-topk")
        if self._route_tail is not None:
            scores_rm, indices_rm = self._route_tail(logits, top_k=TOP_K, compute_kernel_config=self.compute_config)
            _deallocate(logits)
            if _shape(scores_rm) != self.row_contract.routing or _shape(indices_rm) != self.row_contract.routing:
                raise RuntimeError(
                    f"router tail shapes must be {self.row_contract.routing}, got scores={_shape(scores_rm)} "
                    f"indices={_shape(indices_rm)}"
                )
            self.mesh_contract.validate_tensor(scores_rm, placement=TensorPlacement.REPLICATED)
            self.mesh_contract.validate_tensor(indices_rm, placement=TensorPlacement.REPLICATED)
            phase_observer("after-router-topk")
            return Qwen38TTNNRouting(scores_rm, indices_rm, None)
        probabilities = ttnn.softmax(
            logits,
            dim=-1,
            numeric_stable=True,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(logits)
        scores, indices = ttnn.topk(
            probabilities,
            k=TOP_K,
            dim=-1,
            largest=True,
            sorted=True,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        _deallocate(probabilities)
        denominator = ttnn.sum(
            scores,
            dim=-1,
            keepdim=True,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        normalized_fp32 = ttnn.div(scores, denominator, memory_config=ttnn.L1_MEMORY_CONFIG)
        _deallocate(scores, denominator)
        normalized = ttnn.typecast(normalized_fp32, ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
        _deallocate(normalized_fp32)
        dram = ttnn.DRAM_MEMORY_CONFIG
        tiles = None
        if self.routed_calls != 1:
            # The per-tile routed stream reads the 32-row program's ROW_MAJOR routing per tile: whole 32-row
            # tiles sliced from the TILE results (the same values; literal bounds), converted as the 32-row form
            # converts them.
            tiles = tuple(
                self._routing_rows(normalized_tile, indices_tile)
                for normalized_tile, indices_tile in zip(
                    dram_sharded_row_tiles(normalized, None), dram_sharded_row_tiles(indices, None)
                )
            )
        scores_rm = ttnn.to_layout(normalized, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        indices_rm = ttnn.to_layout(indices, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        _deallocate(normalized, indices)
        if indices_rm.dtype != ttnn.uint16:
            converted = ttnn.typecast(indices_rm, ttnn.uint16, memory_config=dram)
            _deallocate(indices_rm)
            indices_rm = converted
        if _shape(scores_rm) != self.row_contract.routing or _shape(indices_rm) != self.row_contract.routing:
            raise RuntimeError(
                f"router top-k shapes must be {self.row_contract.routing}, got scores={_shape(scores_rm)} "
                f"indices={_shape(indices_rm)}"
            )
        self.mesh_contract.validate_tensor(scores_rm, placement=TensorPlacement.REPLICATED)
        self.mesh_contract.validate_tensor(indices_rm, placement=TensorPlacement.REPLICATED)
        phase_observer("after-router-topk")
        return Qwen38TTNNRouting(scores_rm, indices_rm, tiles)

    def _route_slab(self, full_hidden, phase_observer, real_rows=None) -> Qwen38TTNNRouting:
        """The slab's routing: the bf16 logits of every row in one matmul (the decode linear's K order and HiFi4), the top-k
        on the logits (the softmax keeps their order and ties) and the scores normalized over the ten.  ``real_rows``: the
        pad rows of a short slab are routed to no expert (the longer slab's routed program takes ten of every row)."""

        phase_observer("before-router-logits")
        logits = self.prefill_dense.linear(
            full_hidden,
            self.weights.router,
            self._slab_program_config(HIDDEN_SIZE, ROUTED_EXPERTS),
            compute_kernel_config=self.compute_config,
        )
        self.mesh_contract.validate_tensor(logits, placement=TensorPlacement.REPLICATED)
        phase_observer("after-router-logits")
        phase_observer("before-router-topk")
        values, ids = ttnn.topk(
            logits, k=TOP_K, dim=-1, largest=True, sorted=True, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        _deallocate(logits)
        scores_rm, ids_rm, masks = fused_slab_moe.routing_rows(
            values,
            ids,
            experts_per_device=ROUTED_EXPERTS if self.split else EXPERTS_PER_DEVICE,
            split=self.split,
            real_rows=real_rows if self.rows <= DEFAULT_SLAB_ROWS else None,
        )
        _deallocate(values, ids)
        self.mesh_contract.validate_tensor(scores_rm, placement=TensorPlacement.REPLICATED)
        self.mesh_contract.validate_tensor(ids_rm, placement=TensorPlacement.REPLICATED)
        phase_observer("after-router-topk")
        return Qwen38TTNNRouting(scores_rm, ids_rm, masks=masks)

    def _moe_compute(self, sparse_input, indices_l1, scores_l1, packed_w0_w1, packed_w2):
        """This instance's moe_compute call on the local output path: returns the combine buffer it wrote (slot 5 of
        the six outputs) and frees the other slots."""

        outputs = ttnn.experimental.moe_compute(
            sparse_input,
            indices_l1,
            scores_l1,
            self.expert_mapping,
            packed_w0_w1,
            packed_w2,
            layer_id=0,
            output_height_shard_dim=self.output_height_shard_dim,
            intermediate_size=INTERMEDIATE_SIZE,
            has_bias=False,
            cluster_axis=LOCAL_COMBINE_AXIS,
            topology=None,
            num_links=None,
            mux_core_range_set=None,
            output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            optional_output_tensor=self.local_combine_output,
            optional_cross_device_semaphore=None,
            activation_type=MoEActivationFunction.SILU,
            compute_only=False,
            num_shared_experts_per_device=0,
        )
        # Slot 5 matched by buffer: while a graph capture runs, ttnn gives an op's outputs new tensor ids.
        if len(outputs) != 6 or not same_buffer(outputs[5], self.local_combine_output):
            raise RuntimeError("local moe_compute did not return the persistent six-slot output")
        # Slots 3/4 alias one L1 backing buffer; freeing slot 4 releases it.
        _deallocate(outputs[0], outputs[1], outputs[2], outputs[4])
        return outputs[5]

    def _routed_partial(
        self,
        full_hidden,
        routing: Qwen38TTNNRouting,
        packed_w0_w1,
        packed_w2,
        *,
        phase_observer=None,
    ):
        if phase_observer is None:
            phase_observer = _ignore_phase
        if _shape(full_hidden) != self.row_contract.full_hidden:
            raise ValueError(f"routed MoE input must be {self.row_contract.full_hidden}, got {_shape(full_hidden)}")
        if self.split_routed:
            return self._routed_partial_split(full_hidden, packed_w0_w1, packed_w2, phase_observer)
        if _shape(routing.indices) != self.row_contract.routing or _shape(routing.scores) != self.row_contract.routing:
            raise ValueError(
                f"routing must retain external shape {self.row_contract.routing}, got "
                f"scores={_shape(routing.scores)} indices={_shape(routing.indices)}"
            )
        self.mesh_contract.validate_tensor(packed_w0_w1, placement=TensorPlacement.EXPERT_SHARDED, shard_dim=2)
        self.mesh_contract.validate_tensor(packed_w2, placement=TensorPlacement.EXPERT_SHARDED, shard_dim=2)
        for name, tensor in (("packed_w0_w1", packed_w0_w1), ("packed_w2", packed_w2)):
            shape = _shape(tensor)
            # A TTNN mesh tensor exposes its coordinate-local logical shape;
            # topology supplies the TP_SIZE-way global composition.  Requiring
            # EXPERTS_PER_DEVICE here plus PlacementShard(dim=2) proves 512/TP_SIZE ownership and
            # rejects a replicated 512-expert cache.
            if len(shape) < 3 or shape[2] != EXPERTS_PER_DEVICE:
                raise RuntimeError(
                    f"{name} must expose exactly {EXPERTS_PER_DEVICE} local experts with dimension 2 "
                    f"sharded across EP{TP_SIZE}, got {shape}"
                )
        if packed_w0_w1.dtype != ttnn.bfloat4_b or packed_w2.dtype != ttnn.bfloat4_b:
            raise RuntimeError("routed expert tensors must be BFLOAT4_B")

        if self.slab:
            raise RuntimeError("the slab sums its routed and shared partials in one program (_local_sum_slab)")
        if self.routed_calls != 1:
            return self._routed_partial_tiles(full_hidden, routing, packed_w0_w1, packed_w2, phase_observer)
        phase_observer("before-routed-dispatch")
        # One row keeps the rank-four input; a multi-row instance exposes its rows in dim 1 (moe_compute derives
        # total_tokens from sparse_input.shape[0:2]). The rows are untilized first and reshaped ROW_MAJOR (same bytes).
        sparse_input = ttnn.to_layout(
            full_hidden,
            ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if self.rows != 1:
            # A ROW_MAJOR reshape is a zero-cost view: a new tensor id over the same buffer, so freeing the source would
            # free the rows the view still reads. The source is freed only when the reshape produced its own buffer.
            untilized_rows = sparse_input
            sparse_input = ttnn.reshape(untilized_rows, self.row_contract.moe_sparse_input)
            if not same_buffer(sparse_input, untilized_rows):
                _deallocate(untilized_rows)
        if _shape(sparse_input) != self.row_contract.moe_sparse_input:
            raise RuntimeError(
                f"moe_compute sparse input must be {self.row_contract.moe_sparse_input}, got {_shape(sparse_input)}"
            )
        self.mesh_contract.validate_tensor(sparse_input, placement=TensorPlacement.REPLICATED)

        indices_rank3 = ttnn.reshape(routing.indices, self.row_contract.moe_routing)
        scores_rank3 = ttnn.reshape(routing.scores, self.row_contract.moe_routing)
        indices_l1 = ttnn.to_memory_config(indices_rank3, self.routing_l1_memory_config)
        scores_l1 = ttnn.to_memory_config(scores_rank3, self.routing_l1_memory_config)
        if _shape(indices_l1) != self.row_contract.moe_routing or _shape(scores_l1) != self.row_contract.moe_routing:
            raise RuntimeError(
                f"moe_compute routing must be {self.row_contract.moe_routing}, got "
                f"scores={_shape(scores_l1)} indices={_shape(indices_l1)}"
            )
        if (
            indices_l1.layout != ttnn.ROW_MAJOR_LAYOUT
            or indices_l1.dtype != ttnn.uint16
            or indices_l1.memory_config() != self.routing_l1_memory_config
        ):
            raise RuntimeError("moe_compute indices are not RM UINT16 on the exact L1 drain-core shard")
        if (
            scores_l1.layout != ttnn.ROW_MAJOR_LAYOUT
            or scores_l1.dtype != ttnn.bfloat16
            or scores_l1.memory_config() != self.routing_l1_memory_config
        ):
            raise RuntimeError("moe_compute scores are not RM BF16 on the exact L1 drain-core shard")
        self.mesh_contract.validate_tensor(indices_l1, placement=TensorPlacement.REPLICATED)
        self.mesh_contract.validate_tensor(scores_l1, placement=TensorPlacement.REPLICATED)
        phase_observer("after-routed-dispatch")

        # Local combine writes only owned k slots; clear every invocation so a masked 0 * uninitialized NaN cannot
        # poison fast-reduce. The long chunk's shared buffer is zero at allocation and only ever holds finite expert
        # outputs (unowned slots are multiplied by an exact 0), so it skips the fill.
        if self.rows != LONG_PREFILL_CHUNK_ROWS:
            zeroed = ttnn.fill(self.local_combine_output, 0.0, output_tensor=self.local_combine_output)
            if zeroed.tensor_id != self.local_combine_output.tensor_id:
                raise RuntimeError("ttnn.fill did not update the persistent local-combine buffer in place")

        phase_observer("before-moe-compute-launch")
        combine = self._moe_compute(sparse_input, indices_l1, scores_l1, packed_w0_w1, packed_w2)
        phase_observer("after-moe-compute-launch")
        self.mesh_contract.validate_tensor(combine, placement=TensorPlacement.LOCAL_PARTIAL)
        if _shape(combine) != self.row_contract.local_combine:
            raise RuntimeError(f"local combine produced {_shape(combine)}, expected {self.row_contract.local_combine}")

        _deallocate(sparse_input, indices_l1, scores_l1)
        phase_observer("before-selective-reduce")
        local_stack = ttnn.unsqueeze(combine, dim=1)
        if _shape(local_stack) != self.row_contract.fast_reduce_input:
            raise RuntimeError(
                f"weighted-reduce input must be {self.row_contract.fast_reduce_input}, got {_shape(local_stack)}"
            )
        if self.rows == LONG_PREFILL_CHUNK_ROWS:
            # The combine tilized as one [1280, 2560] tile grid (the tilize spreads its 40 tile rows over the grid) and
            # viewed back as the reduce's [10, 1, 128, 2560] (the same tile order; the view owns the buffer).
            combine_flat = ttnn.to_layout(
                ttnn.reshape(combine, (TOP_K * self.rows, HIDDEN_SIZE)),
                ttnn.TILE_LAYOUT,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                pad_value=0.0,
            )
            local_stack_tiled = ttnn.experimental.view(combine_flat, self.row_contract.fast_reduce_input)
        else:
            local_stack_tiled = ttnn.to_layout(
                local_stack, ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG, pad_value=0.0
            )
        # Preserve the externally visible [1,1,rows,10] routing tensor.  The
        # fused reducer independently treats score dim 0 as the token count.
        fast_reduce_scores = routing.scores
        if self.rows != 1:
            fast_reduce_scores = ttnn.reshape(routing.scores, self.row_contract.fast_reduce_scores)
        if _shape(fast_reduce_scores) != self.row_contract.fast_reduce_scores:
            raise RuntimeError(
                f"fast-reduce scores must be {self.row_contract.fast_reduce_scores}, "
                f"got {_shape(fast_reduce_scores)}"
            )
        fast_outputs = ttnn.experimental.deepseek_moe_fast_reduce_nc_fused(
            local_stack_tiled,
            routing.indices,
            self.expert_mapping,
            reduce_dim=0,
            split_size=HIDDEN_SIZE,
            cluster_axis=LOCAL_COMBINE_AXIS,
            output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            scores_tensor=fast_reduce_scores,
            num_shared_experts=0,
            shared_expert_scale=1.0,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(local_stack_tiled)
        if len(fast_outputs) != 1 or _shape(fast_outputs[0]) != self.row_contract.full_hidden:
            raise RuntimeError(
                f"weighted routed reduce must return one {self.row_contract.full_hidden} partial, got "
                f"{tuple(_shape(item) for item in fast_outputs)}"
            )
        self.mesh_contract.validate_tensor(fast_outputs[0], placement=TensorPlacement.LOCAL_PARTIAL)
        phase_observer("after-selective-reduce")
        return fast_outputs[0]

    def _split_packed_partial(self):
        """row_ccl's packed partial when the split program's partial goes to the row reduce-scatter, else None: the
        split program then also writes the reduce-scatter's packed rows."""
        if (
            self.split
            and self.rows <= fused.row_ccl.ROWS_MAX
            and self._row_reduce_scatter is not None
            and fused.row_ccl.packed_input()
        ):
            return fused.row_ccl.packed_partial(self.mesh_device)
        return None

    def _expert_rows(self) -> bool:
        """Whether the split half runs as ``fused.expert_rows``: the lanes pass's rows, more than the row collectives
        take, up to its 16 (``QWEN38_EXPERT_ROWS=0``: one ``split_routed`` program per 8 rows)."""

        return (
            fused.row_ccl.ROWS_MAX < self.rows <= fused.expert_rows.ROWS_MAX
            and self.split_banks == fused.expert_rows.BANKS
            and fused.expert_rows.fits(self.mesh_device)
            and os.environ.get("QWEN38_EXPERT_ROWS", "1") != "0"
        )

    @property
    def stages_experts(self) -> bool:
        """Whether :meth:`forward_lanes_staged` serves this instance's rows: two or four users' (the lanes pass) or one user's
        four (``QWEN38_ROWS_EXPERTS=0``: ``split_routed``), behind ``gr_span``."""

        rows, expert_rows = self.rows, fused.expert_rows
        if not self.split or self.slab or rows > expert_rows.ROWS_MAX:
            return False
        return self._expert_rows() or (
            rows == fused.gr_span.ROWS
            and fused.gr_span.serves(self.mesh_device, rows)
            and self.split_banks == expert_rows.BANKS
            and expert_rows.fits(self.mesh_device)
            and os.environ.get("QWEN38_ROWS_EXPERTS", "1") != "0"
        )

    def forward_rows_partial(self, full_hidden, packed_w0_w1, packed_w2):
        """The verify rows' MoE half from the gathered ``[1, 1, rows, 2560]`` L1 interleaved hidden rows (consumed) up
        to its local partial, whose rows are left in ``row_ccl.packed_partial`` for the caller's next program."""

        self._require_owned_buffers()
        if self._split_packed_partial() is None or self.slab:
            raise RuntimeError(f"this {self.rows}-row MoE instance does not leave a packed partial")
        partial = self._routed_partial(full_hidden, None, packed_w0_w1, packed_w2)
        _deallocate(full_hidden)
        return partial

    @property
    def lanes_partial(self) -> bool:
        """Whether :meth:`forward_lanes_partial` serves this instance's rows."""

        return self.split and not self.slab and self._expert_rows()

    def forward_lanes_partial(self, full_hidden, packed_w0_w1, packed_w2, packed):
        """The lanes pass's MoE half from the gathered ``[1, 1, rows, 2560]`` L1 interleaved hidden rows (consumed) to its
        local partial, whose rows are left in ``packed`` (``gr_span``'s pages for that many rows) as well."""

        self._require_owned_buffers()
        if not self._expert_rows() or self.slab:
            raise RuntimeError(f"this {self.rows}-row MoE instance is not the lanes pass's")
        weights = self.weights
        partial = fused.expert_rows.expert_rows(
            full_hidden,
            weights.split_router,
            packed_w0_w1,
            packed_w2,
            weights.split_shared_gate_up,
            weights.split_shared_down,
            guess=self.expert_guess,
            banks=self.split_banks,
            router_plan=weights.split_router_plan,
            packed=packed,
        )
        _deallocate(full_hidden)
        return partial

    def lanes_preload(self, span, packed_w0_w1, packed_w2):
        """What ``span`` (``gr_span``'s resources) loads for :meth:`forward_lanes_staged`: the router weight and the experts
        this layer's last passes make likely; None where that does not serve."""

        split_routed, weights = fused.split_routed, self.weights
        if not self.stages_experts or weights.split_router.dtype != ttnn.bfloat8_b:
            return None
        run = lambda core: split_routed.router_run(core, weights.split_router_plan)
        loading = fused.expert_rows.preload(
            packed_w0_w1, packed_w2, self.expert_guess, span.beside, self.rows, span.spare
        )
        return fused.gr_span.Preload(weights.split_router, split_routed.ROUTER_RUN_BYTES, run, loading)

    def lanes_prediction(self, span):
        """What the attention half runs beside itself for :meth:`lanes_preload`, when ``span`` (``gr_span``'s resources) left
        its hidden rows in the stage: this layer's guess of experts from them; None where that does not serve."""

        weights = self.weights
        if not self.stages_experts or weights.split_router.dtype != ttnn.bfloat8_b:
            return None
        return fused.expert_rows.Prediction(
            weights.split_router, weights.split_router_plan, self.expert_guess, span.beside, self.rows
        )

    def forward_lanes_staged(self, span, packed_w0_w1, packed_w2, loading, ahead=None, tile_output=False):
        """:meth:`forward_lanes_partial` right after a call of ``span`` (``gr_span``'s resources) that left the hidden rows in
        its stage and :meth:`lanes_preload` (``loading``: its experts, consumed) beside it; the rows of the local partial go
        to ``span.packed`` and, with ``tile_output``, to the tensor returned (else None). ``ahead``: the next layer's
        ``fused.gdn_in.WeightAhead``."""

        self._require_owned_buffers()
        split_routed, weights = fused.split_routed, self.weights
        region = span.reserve_preload(split_routed.ROUTER_RUN_BYTES)
        partial = fused.expert_rows.expert_rows(
            None,
            weights.split_router,
            packed_w0_w1,
            packed_w2,
            weights.split_shared_gate_up,
            weights.split_shared_down,
            guess=self.expert_guess,
            banks=self.split_banks,
            router_plan=weights.split_router_plan,
            packed=span.packed,
            staged=split_routed.Staged(span.stage.tensor, region),
            rows=self.rows,
            tile_output=tile_output,
            loaded=loading,
            ahead=ahead,
        )
        loading.release()
        return partial if tile_output else None

    def staged_preload(self):
        """The router weight as gr_span preloads it for :meth:`forward_rows_staged`; None where that does not serve."""

        split_routed, weights = fused.split_routed, self.weights
        if self._split_packed_partial() is None or self.slab or not split_routed.staged_rows(self.rows):
            return None
        return fused.gr_span.Preload(
            weights.split_router,
            split_routed.ROUTER_RUN_BYTES,
            lambda core: split_routed.router_run(core, weights.split_router_plan),
        )

    def forward_rows_staged(self, resources, packed_w0_w1, packed_w2):
        """:meth:`forward_rows_partial` right after a gr_span call that left the hidden rows in ``resources``' stage and
        :meth:`staged_preload` beside it; returns ``resources.packed`` (not the caller's to release)."""

        self._require_owned_buffers()
        split_routed, weights = fused.split_routed, self.weights
        region = resources.reserve_preload(split_routed.ROUTER_RUN_BYTES)
        return split_routed.split_routed(
            None,
            weights.split_router,
            packed_w0_w1,
            packed_w2,
            weights.split_shared_gate_up,
            weights.split_shared_down,
            banks=self.split_banks,
            router_plan=weights.split_router_plan,
            packed=resources.packed,
            staged=split_routed.Staged(resources.stage.tensor, region),
            rows=self.rows,
        )

    def reduce_rows_partial(self, partial):
        """:meth:`forward_rows_partial`'s partial (consumed) reduce-scattered into the 32-row hidden tile."""

        output = self._row_reduce_scatter(partial, packed=self._split_packed_partial(), out_rows=CHUNK_ROWS)
        self.mesh_contract.mark_collective_shard(
            output,
            replicated_reference=partial,
            shard_dim=3,
            expected_local_shape=(1, 1, CHUNK_ROWS, self.row_contract.output_sharded[3]),
        )
        _deallocate(partial)
        return output

    def _routed_partial_split(self, full_hidden, w_gate_up, w_down, phase_observer):
        """The split local sum ``[1, 1, rows, 2560]``: this device's 160 intermediate columns of every expert the
        program's router selects, weighted by its scores and summed over the slots, plus its 1/4 of the gated shared
        expert, one ``fused.split_routed`` program per 8 rows (MTP verify and B <= 8 take one); the reduce-scatter sums
        the four devices."""

        banks = self.split_banks
        for name, tensor in (("gate/up", w_gate_up), ("down", w_down)):
            if tensor.dtype != ttnn.bfloat4_b:
                raise RuntimeError(f"split routed {name} weights must be BFLOAT4_B")
        if _shape(w_gate_up) != split_local_shape("w0_w1", banks) or _shape(w_down) != split_local_shape("w2", banks):
            raise RuntimeError(
                f"split routed weights must be {split_local_shape('w0_w1', banks)} and "
                f"{split_local_shape('w2', banks)} per device, got {_shape(w_gate_up)} and {_shape(w_down)}"
            )
        self.mesh_contract.validate_tensor(w_gate_up, placement=TensorPlacement.INTERMEDIATE_SHARDED, shard_dim=3)
        self.mesh_contract.validate_tensor(w_down, placement=TensorPlacement.INTERMEDIATE_SHARDED, shard_dim=3)
        phase_observer("before-routed-dispatch")
        dram = ttnn.DRAM_MEMORY_CONFIG
        chunk = fused.split_routed.ROWS_MAX
        if self._expert_rows():
            # the lanes pass: every row in one program, each core with whole experts
            hidden = ttnn.to_memory_config(full_hidden, ttnn.L1_MEMORY_CONFIG)
            phase_observer("after-routed-dispatch")
            partial = fused.expert_rows.expert_rows(
                hidden,
                self.weights.split_router,
                w_gate_up,
                w_down,
                self.weights.split_shared_gate_up,
                self.weights.split_shared_down,
                guess=self.expert_guess,
                banks=banks,
                router_plan=self.weights.split_router_plan,
                packed=self._split_packed_partial(),
            )
            if not same_buffer(hidden, full_hidden):
                _deallocate(hidden)
            self.mesh_contract.mark_local_partial(
                partial, replicated_reference=full_hidden, expected_shape=self.row_contract.full_hidden
            )
            phase_observer("after-selective-reduce")
            return partial
        if self.rows <= chunk:
            # the gathered hidden's width shard moved interleaved: the program reads rows 0..rows-1 of each tile page
            rows = [ttnn.to_memory_config(full_hidden, ttnn.L1_MEMORY_CONFIG)]
        else:
            # long chunks and slabs: one program per 8 rows
            rows = [
                ttnn.slice(
                    full_hidden, (0, 0, r, 0), (1, 1, min(r + chunk, self.rows), HIDDEN_SIZE), memory_config=dram
                )
                for r in range(0, self.rows, chunk)
            ]
        phase_observer("after-routed-dispatch")
        phase_observer("before-moe-compute-launch")
        partials = []
        for hidden in rows:
            partials.append(
                fused.split_routed.split_routed(
                    hidden,
                    self.weights.split_router,
                    w_gate_up,
                    w_down,
                    self.weights.split_shared_gate_up,
                    self.weights.split_shared_down,
                    banks=banks,
                    router_plan=self.weights.split_router_plan,
                    packed=self._split_packed_partial(),
                )
            )
            if not same_buffer(hidden, full_hidden):
                _deallocate(hidden)
        phase_observer("after-moe-compute-launch")
        phase_observer("before-selective-reduce")
        partial = partials[0] if len(partials) == 1 else ttnn.concat(partials, dim=2, memory_config=dram)
        if len(partials) > 1:
            _deallocate(*partials)
        self.mesh_contract.mark_local_partial(
            partial, replicated_reference=full_hidden, expected_shape=self.row_contract.full_hidden
        )
        phase_observer("after-selective-reduce")
        return partial

    def _routed_local_sum(
        self,
        full_hidden,
        routing: Qwen38TTNNRouting,
        packed_w0_w1,
        packed_w2,
        shared,
        *,
        phase_observer,
        sparse_rows=None,
        experts_done=False,
    ):
        """The fused post form (``moe_post``, a default): ``moe_compute`` on the routing rows (in the drain-core
        shards already when the fused tail wrote them there), then one program for the weighted reduce of the owned
        slots, the shared partial's ``x sigmoid`` (a ``Qwen38TTNNSharedPartial``) and the partial add; no fill, no
        tilize, no copies.  Returns the layer's local sum ``[1, 1, rows, 2560]``."""

        if _shape(full_hidden) != self.row_contract.full_hidden:
            raise ValueError(f"routed MoE input must be {self.row_contract.full_hidden}, got {_shape(full_hidden)}")
        routing_shape = self.row_contract.moe_routing if self.routing_in_l1 else self.row_contract.routing
        if _shape(routing.indices) != routing_shape or _shape(routing.scores) != routing_shape:
            raise ValueError(
                f"routing must retain shape {routing_shape}, got scores={_shape(routing.scores)} "
                f"indices={_shape(routing.indices)}"
            )
        self.mesh_contract.validate_tensor(packed_w0_w1, placement=TensorPlacement.EXPERT_SHARDED, shard_dim=2)
        self.mesh_contract.validate_tensor(packed_w2, placement=TensorPlacement.EXPERT_SHARDED, shard_dim=2)
        for name, tensor in (("packed_w0_w1", packed_w0_w1), ("packed_w2", packed_w2)):
            shape = _shape(tensor)
            if len(shape) < 3 or shape[2] != EXPERTS_PER_DEVICE:
                raise RuntimeError(
                    f"{name} must expose exactly {EXPERTS_PER_DEVICE} local experts with dimension 2 "
                    f"sharded across EP{TP_SIZE}, got {shape}"
                )
        if packed_w0_w1.dtype != ttnn.bfloat4_b or packed_w2.dtype != ttnn.bfloat4_b:
            raise RuntimeError("routed expert tensors must be BFLOAT4_B")
        if self.moe_experts_on:
            # ONE program for the routed experts (ttnn/fused/moe_experts, bitwise moe_compute's local
            # output): reads the gathered hidden's L1 shard and the drain-core indices as they are, writes only the owned
            # pages of the combine buffer; no untilize view, no tilize cores, no ring.
            phase_observer("before-moe-compute-launch")
            if not experts_done:  # the moe_dense program ran them
                fused_moe_experts.moe_experts(
                    full_hidden,
                    routing.indices,
                    self.expert_owner,
                    packed_w0_w1,
                    packed_w2,
                    self.local_combine_output,
                    exclude=self._experts_exclude,
                )
            phase_observer("after-moe-compute-launch")
            combine = self.local_combine_output
        else:
            phase_observer("before-routed-dispatch")
            # The untilize reads the width-sharded hidden at any row count; several rows then take the ROW_MAJOR view
            # moe_compute counts (dims 0 x 1), with no un-sharding of the tiles first.
            if sparse_rows is None:
                sparse_input = ttnn.to_layout(full_hidden, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            else:
                sparse_input = sparse_rows  # the MoE dense composite's untilize (the same rows, one program earlier)
            if self.rows != 1:
                sparse_input = ttnn.reshape(sparse_input, self.row_contract.moe_sparse_input)
            if _shape(sparse_input) != self.row_contract.moe_sparse_input:
                raise RuntimeError(
                    f"moe_compute sparse input must be {self.row_contract.moe_sparse_input}, got {_shape(sparse_input)}"
                )
            self.mesh_contract.validate_tensor(sparse_input, placement=TensorPlacement.REPLICATED)
            if self.routing_in_l1:
                indices_l1, scores_l1 = routing.indices, routing.scores
            else:
                indices_l1 = ttnn.to_memory_config(
                    ttnn.reshape(routing.indices, self.row_contract.moe_routing), self.routing_l1_memory_config
                )
                scores_l1 = ttnn.to_memory_config(
                    ttnn.reshape(routing.scores, self.row_contract.moe_routing), self.routing_l1_memory_config
                )
            self._check_routing_shards(indices_l1, scores_l1)
            phase_observer("after-routed-dispatch")
            phase_observer("before-moe-compute-launch")
            combine = self._moe_compute(sparse_input, indices_l1, scores_l1, packed_w0_w1, packed_w2)
            phase_observer("after-moe-compute-launch")
            self.mesh_contract.validate_tensor(combine, placement=TensorPlacement.LOCAL_PARTIAL)
            if _shape(combine) != self.row_contract.local_combine:
                raise RuntimeError(
                    f"local combine produced {_shape(combine)}, expected {self.row_contract.local_combine}"
                )
            if sparse_rows is None or not same_buffer(sparse_input, sparse_rows):
                # own rows or a copying reshape; a view of the caller's rows shares their buffer and the caller frees it
                _deallocate(sparse_input)
            if not self.routing_in_l1:
                _deallocate(indices_l1, scores_l1)
        phase_observer("before-selective-reduce")
        if isinstance(shared, Qwen38TTNNSharedPartial):
            shared_partial, sigmoid = shared.partial, shared.sigmoid
        else:
            shared_partial, sigmoid = shared, None
        local_sum = fused.moe_post.moe_post(
            combine,
            routing.scores,
            routing.indices,
            self.expert_owner,
            shared_partial,
            sigmoid=sigmoid,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            owner_spread=self.expert_owner_spread,
        )
        if _shape(local_sum) != self.row_contract.full_hidden:
            raise RuntimeError(
                f"MoE post program produced {_shape(local_sum)}, expected {self.row_contract.full_hidden}"
            )
        phase_observer("after-selective-reduce")
        return local_sum

    def _dense_composite(self, full_hidden, phase_observer, experts=None):
        """The MoE dense composite (``moe_dense`` in the registry): the router linear and its fp32 drain, the shared
        ``[gate | up | scalar]`` linear, then ONE program for the top-k (into the drain-core shards), the shared
        eltwise + down linear and the routed dispatch untilize.  Returns the routing, the shared partial (ungated, with
        its sigmoid tile, for ``moe_post``) and ``moe_compute``'s ROW_MAJOR rows."""

        l1_ws = ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG
        phase_observer("before-router-logits")
        logits_ws = fused_mm_stream.linear(
            full_hidden,
            self.weights.router,
            memory_config=l1_ws,
            program_config=self.router_program_config,
            compute_kernel_config=self.compute_config,
            f32_dram=True,
        )
        if logits_ws.dtype == ttnn.float32 and not logits_ws.memory_config().is_sharded():
            # the streamed router writes the fp32 DRAM tile (the drain's result) itself
            logits = logits_ws
        else:
            logits = ttnn.to_memory_config(logits_ws, ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.float32)  # the proven drain
            _deallocate(logits_ws)
        phase_observer("after-router-logits")
        phase_observer("before-shared-partial")
        gate_up_scalar_ws = fused_mm_stream.linear(
            full_hidden,
            self.weights.shared_gate_up_scalar,
            memory_config=l1_ws,
            program_config=self.shared_gate_up_scalar_program_config,
            compute_kernel_config=self.shared_compute_config,
        )
        if _shape(gate_up_scalar_ws) != (1, 1, self.rows, fused.shared_expert.CAT_WIDTH):
            raise RuntimeError(
                f"concatenated shared linear produced {_shape(gate_up_scalar_ws)}, expected "
                f"[1, 1, {self.rows}, {fused.shared_expert.CAT_WIDTH}]"
            )
        phase_observer("before-router-topk")
        routing_shape = ttnn.Shape(list(self.row_contract.moe_routing))
        scores_l1 = ttnn.allocate_tensor_on_device(
            routing_shape, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh_device, self.routing_l1_memory_config
        )
        indices_l1 = ttnn.allocate_tensor_on_device(
            routing_shape, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, self.mesh_device, self.routing_l1_memory_config
        )
        fused.program.stamp_topology(scores_l1, full_hidden)
        fused.program.stamp_topology(indices_l1, full_hidden)
        try:
            scores_l1, indices_l1, partial, sigmoid, sparse_rows = fused.moe_dense.moe_dense(
                logits,
                gate_up_scalar_ws,
                self.weights.shared_down,
                full_hidden,
                scores=scores_l1,
                indices=indices_l1,
                top_k=TOP_K,
                compute_kernel_config=self.shared_compute_config,
                partial_memory_config=self.hidden_act_memory_config,
                **({} if experts is None else {"experts": experts}),
                # MOE_EXPERTS_MAX_ROWS > 2: moe_experts reads the hidden itself, so G4's untilized rows are unused
                **(
                    {"untilize": False}
                    if experts is None and self.moe_experts_on and fused_moe_experts.max_rows() > 2
                    else {}
                ),
            )
        except BaseException:
            _deallocate(logits, gate_up_scalar_ws, scores_l1, indices_l1)
            raise
        _deallocate(logits, gate_up_scalar_ws)
        self._check_routing_shards(indices_l1, scores_l1)
        self.mesh_contract.validate_tensor(scores_l1, placement=TensorPlacement.REPLICATED)
        self.mesh_contract.validate_tensor(indices_l1, placement=TensorPlacement.REPLICATED)
        phase_observer("after-router-topk")
        self.mesh_contract.mark_local_partial(
            partial, replicated_reference=full_hidden, expected_shape=self.row_contract.full_hidden
        )
        phase_observer("after-shared-partial")
        return Qwen38TTNNRouting(scores_l1, indices_l1, None), Qwen38TTNNSharedPartial(partial, sigmoid), sparse_rows

    def _check_routing_shards(self, indices_l1, scores_l1) -> None:
        if _shape(indices_l1) != self.row_contract.moe_routing or _shape(scores_l1) != self.row_contract.moe_routing:
            raise RuntimeError(
                f"moe_compute routing must be {self.row_contract.moe_routing}, got "
                f"scores={_shape(scores_l1)} indices={_shape(indices_l1)}"
            )
        if (
            indices_l1.layout != ttnn.ROW_MAJOR_LAYOUT
            or indices_l1.dtype != ttnn.uint16
            or indices_l1.memory_config() != self.routing_l1_memory_config
        ):
            raise RuntimeError("moe_compute indices are not RM UINT16 on the exact L1 drain-core shard")
        if (
            scores_l1.layout != ttnn.ROW_MAJOR_LAYOUT
            or scores_l1.dtype != ttnn.bfloat16
            or scores_l1.memory_config() != self.routing_l1_memory_config
        ):
            raise RuntimeError("moe_compute scores are not RM BF16 on the exact L1 drain-core shard")

    def _route_into_shards(self, logits_ws, phase_observer) -> Qwen38TTNNRouting:
        """The fused tail on the drained fp32 logits, writing its rows into the drain-core shards moe_compute reads.

        Uses the chain's own drain: the TensorAccessor misreads the router's bf16 L1 width shard on the upper tiles."""

        logits = ttnn.to_memory_config(logits_ws, ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.float32)
        _deallocate(logits_ws)
        phase_observer("after-router-logits")
        phase_observer("before-router-topk")
        routing_shape = ttnn.Shape(list(self.row_contract.moe_routing))
        scores_l1 = ttnn.allocate_tensor_on_device(
            routing_shape, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh_device, self.routing_l1_memory_config
        )
        indices_l1 = ttnn.allocate_tensor_on_device(
            routing_shape, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, self.mesh_device, self.routing_l1_memory_config
        )
        fused.program.stamp_topology(scores_l1, logits_ws)
        fused.program.stamp_topology(indices_l1, logits_ws)
        fused.router_tail.router_tail_into(logits, scores_l1, indices_l1, top_k=TOP_K)
        _deallocate(logits)
        self._check_routing_shards(indices_l1, scores_l1)
        self.mesh_contract.validate_tensor(scores_l1, placement=TensorPlacement.REPLICATED)
        self.mesh_contract.validate_tensor(indices_l1, placement=TensorPlacement.REPLICATED)
        phase_observer("after-router-topk")
        return Qwen38TTNNRouting(scores_l1, indices_l1, None)

    def _routing_rows(self, normalized, indices) -> Qwen38TTNNRouting:
        """One row tile's top-k as the 32-row program's ROW_MAJOR BF16 scores and UINT16 indices ``[1,1,32,10]``."""

        scores_rm = ttnn.to_layout(normalized, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        indices_rm = ttnn.to_layout(indices, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(normalized, indices)
        if indices_rm.dtype != ttnn.uint16:
            converted = ttnn.typecast(indices_rm, ttnn.uint16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(indices_rm)
            indices_rm = converted
        expected = (1, 1, CHUNK_ROWS, TOP_K)
        if _shape(scores_rm) != expected or _shape(indices_rm) != expected:
            raise RuntimeError(
                f"router top-k tile shapes must be {expected}, got scores={_shape(scores_rm)} indices={_shape(indices_rm)}"
            )
        self.mesh_contract.validate_tensor(scores_rm, placement=TensorPlacement.REPLICATED)
        self.mesh_contract.validate_tensor(indices_rm, placement=TensorPlacement.REPLICATED)
        return Qwen38TTNNRouting(scores_rm, indices_rm)

    @property
    def slab(self) -> bool:
        """A prefill-slab instance: 2D-multicast dense linears over every row and the routed experts, their weighted reduce and
        the sum with the shared partial on the programs of ``ttnn/fused/slab_experts`` and ``slab_moe`` (no ``moe_compute``).
        """

        return is_slab_rows(self.rows)

    def _slab_program_config(self, k: int, n: int):
        """The slab's 2D-multicast matmul config for one dense linear, built once per (k, n)."""

        configs = self.__dict__.setdefault("_slab_program_configs", {})
        if (k, n) not in configs:
            configs[k, n] = self.prefill_dense.program_config(self.rows, k, n)
        return configs[k, n]

    def _local_sum_slab(self, full_hidden, routing: Qwen38TTNNRouting, packed_w0_w1, packed_w2, shared, phase_observer):
        """The slab's routed stream: every expert's rows (ttnn/fused/slab_experts: its weights stream from DRAM once per 128 of
        them), then one program sums every token's score-weighted rows and its gated shared partial (ttnn/fused/slab_moe).
        """

        phase_observer("before-routed-dispatch")
        wide = (
            self.split and self.rows > DEFAULT_SLAB_ROWS
        )  # a short slab's output rows are few enough to go through DRAM
        hidden_rows = (
            full_hidden
            if wide  # untilized as they come
            else ttnn.to_layout(full_hidden, ttnn.ROW_MAJOR_LAYOUT, memory_config=slab_l1_memory_config(self.rows))
        )
        phase_observer("after-routed-dispatch")
        phase_observer("before-moe-compute-launch")
        if wide:
            partial = fused_slab_routed.routed_sum(
                hidden_rows,
                routing.indices,
                routing.scores,
                routing.masks,
                packed_w0_w1,
                packed_w2,
                shared.partial,
                shared.sigmoid,
            )
            _deallocate(routing.masks)
            phase_observer("after-moe-compute-launch")
            phase_observer("before-selective-reduce")
        else:
            expert_rows = fused_slab_experts.split_expert_rows if self.split else fused_slab_experts.expert_rows
            rows = expert_rows(hidden_rows, routing.indices, routing.masks, packed_w0_w1, packed_w2)
            _deallocate(hidden_rows, routing.masks)
            phase_observer("after-moe-compute-launch")
            phase_observer("before-selective-reduce")
            partial = fused_slab_moe.reduce(
                rows,
                routing.indices,
                routing.scores,
                shared.partial,
                shared.sigmoid,
                experts_per_device=ROUTED_EXPERTS if self.split else EXPERTS_PER_DEVICE,
                split=self.split,
            )
            _deallocate(rows)
        self.mesh_contract.mark_local_partial(
            partial, replicated_reference=full_hidden, expected_shape=self.row_contract.full_hidden
        )
        phase_observer("after-selective-reduce")
        return partial

    def _routed_partial_tiles(self, full_hidden, routing: Qwen38TTNNRouting, packed_w0_w1, packed_w2, phase_observer):
        """The routed stream one 32-row tile at a time: the 32-row instance's ``moe_compute`` and weighted reduce
        on each tile (its rows and its ROW_MAJOR routing), the partials concatenated; bitwise the 32-row chunk."""

        if routing.tiles is None or len(routing.tiles) != self.routed_calls:
            raise ValueError(f"the per-tile routed stream needs {self.routed_calls} routing tiles")
        phase_observer("before-routed-dispatch")
        tile_rows = (1, 1, self.routed_tokens, HIDDEN_SIZE)
        sparse_shape = (1, self.routed_tokens, HIDDEN_SIZE)
        routing_shape = (1, self.routed_tokens, TOP_K)
        combine_shape = (TOP_K, self.routed_tokens, HIDDEN_SIZE)
        partials = []
        for rows, tile_routing in zip(dram_sharded_row_tiles(full_hidden, None), routing.tiles):
            if _shape(rows) != tile_rows:
                raise RuntimeError(f"routed tile rows are {_shape(rows)}, expected {tile_rows}")
            sparse_input = ttnn.to_layout(
                ttnn.reshape(rows, sparse_shape), ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            _deallocate(rows)
            if _shape(sparse_input) != sparse_shape:
                raise RuntimeError(f"moe_compute sparse input must be {sparse_shape}, got {_shape(sparse_input)}")
            indices_l1 = ttnn.to_memory_config(
                ttnn.reshape(tile_routing.indices, routing_shape), self.routing_l1_memory_config
            )
            scores_l1 = ttnn.to_memory_config(
                ttnn.reshape(tile_routing.scores, routing_shape), self.routing_l1_memory_config
            )
            if (
                _shape(indices_l1) != routing_shape
                or indices_l1.layout != ttnn.ROW_MAJOR_LAYOUT
                or indices_l1.dtype != ttnn.uint16
                or _shape(scores_l1) != routing_shape
                or scores_l1.layout != ttnn.ROW_MAJOR_LAYOUT
                or scores_l1.dtype != ttnn.bfloat16
            ):
                raise RuntimeError("moe_compute tile routing is not RM UINT16 / BF16 on the exact L1 drain-core shard")
            zeroed = ttnn.fill(self.local_combine_output, 0.0, output_tensor=self.local_combine_output)
            if zeroed.tensor_id != self.local_combine_output.tensor_id:
                raise RuntimeError("ttnn.fill did not update the persistent local-combine buffer in place")
            phase_observer("before-moe-compute-launch")
            combine = self._moe_compute(sparse_input, indices_l1, scores_l1, packed_w0_w1, packed_w2)
            phase_observer("after-moe-compute-launch")
            if _shape(combine) != combine_shape:
                raise RuntimeError(f"local combine produced {_shape(combine)}, expected {combine_shape}")
            _deallocate(sparse_input, indices_l1, scores_l1)
            local_stack_tiled = ttnn.to_layout(
                ttnn.unsqueeze(combine, dim=1), ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG, pad_value=0.0
            )
            fast_outputs = ttnn.experimental.deepseek_moe_fast_reduce_nc_fused(
                local_stack_tiled,
                tile_routing.indices,
                self.expert_mapping,
                reduce_dim=0,
                split_size=HIDDEN_SIZE,
                cluster_axis=LOCAL_COMBINE_AXIS,
                output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
                scores_tensor=ttnn.reshape(tile_routing.scores, (self.routed_tokens, 1, 1, TOP_K)),
                num_shared_experts=0,
                shared_expert_scale=1.0,
                compute_kernel_config=self.compute_config,
            )
            _deallocate(local_stack_tiled)
            if len(fast_outputs) != 1 or _shape(fast_outputs[0]) != tile_rows:
                raise RuntimeError(
                    f"weighted routed reduce must return one {tile_rows} partial, got "
                    f"{tuple(_shape(item) for item in fast_outputs)}"
                )
            partials.append(fast_outputs[0])
        phase_observer("after-routed-dispatch")
        partial = ttnn.concat(partials, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(*partials)
        self.mesh_contract.mark_local_partial(
            partial, replicated_reference=full_hidden, expected_shape=self.row_contract.full_hidden
        )
        phase_observer("before-selective-reduce")
        phase_observer("after-selective-reduce")
        return partial

    def _shared_partial_slab(self, full_hidden):
        """The shared-expert chain over every slab row: gate, up and the scalar gate as one linear on the resident prefill
        weight (a linear's cost over these rows hardly depends on its few columns), then down; the ungated partial and its
        sigmoid gate."""

        local_intermediate = SHARED_LOCAL_INTERMEDIATE
        dense = self.prefill_dense
        if dense.resident("shared_gate_up_scalar") is None:
            raise RuntimeError(
                "the slab's shared expert needs the resident [gate | up | scalar] prefill weight, which the builder "
                "attaches to a target built with enable_prefill_slab"
            )
        gate_up_scalar = dense.fused_linear(
            full_hidden, "shared_gate_up_scalar", self.rows, compute_kernel_config=self.shared_compute_config
        )
        intermediate, scalar_gate = fused_slab_moe.shared_intermediate(gate_up_scalar)
        _deallocate(gate_up_scalar)
        dense.retag_sharded(intermediate, reference=full_hidden, shard_dim=3)
        fused.program.stamp_topology(scalar_gate, full_hidden)
        self.mesh_contract.validate_tensor(intermediate, placement=TensorPlacement.INTERMEDIATE_SHARDED, shard_dim=3)
        self.mesh_contract.validate_tensor(scalar_gate, placement=TensorPlacement.REPLICATED)
        partial = self.prefill_dense.linear(
            intermediate,
            self.weights.shared_down,
            self._slab_program_config(local_intermediate, HIDDEN_SIZE),
            compute_kernel_config=self.shared_compute_config,
        )
        _deallocate(intermediate)
        self.mesh_contract.mark_local_partial(
            partial, replicated_reference=full_hidden, expected_shape=self.row_contract.full_hidden
        )
        return Qwen38TTNNSharedPartial(partial, scalar_gate)  # slab_moe.reduce multiplies and adds them

    def _shared_partial(self, hidden_sharded, full_hidden, hidden_tiles=None):
        if _shape(hidden_sharded) != self.row_contract.hidden_sharded:
            raise ValueError(
                f"shared-expert hidden shard must be {self.row_contract.hidden_sharded}, got {_shape(hidden_sharded)}"
            )
        if _shape(full_hidden) != self.row_contract.full_hidden:
            raise ValueError(
                f"shared-expert full hidden must be {self.row_contract.full_hidden}, got {_shape(full_hidden)}"
            )
        # The four shared-expert linears are DRAM-sharded decode linears (one row tile per call): the long
        # chunk runs the whole shared chain per row tile (``hidden_tiles``: the router's tiles, moved into the
        # activation shard once per layer) and concatenates the gated partials.
        tile_shape = self.row_contract.full_hidden
        if self.slab:
            return self._shared_partial_slab(full_hidden)
        if self.shared_expert_fused:
            partial, sigmoid = fused.shared_expert.shared_expert(
                full_hidden,
                self.weights.shared_gate_up_scalar,
                self.weights.shared_down,
                gate_up_scalar_program_config=self.shared_gate_up_scalar_program_config,
                down_program_config=self.shared_down_program_config,
                intermediate_memory_config=self.shared_intermediate_memory_config,
                compute_kernel_config=self.shared_compute_config,
            )
            self.mesh_contract.mark_local_partial(
                partial, replicated_reference=full_hidden, expected_shape=self.row_contract.full_hidden
            )
            return Qwen38TTNNSharedPartial(partial, sigmoid)
        if self.row_contract.row_tiles == 1:
            hidden_tiles = [full_hidden]
        elif hidden_tiles is None or len(hidden_tiles) != self.row_contract.row_tiles:
            raise ValueError(f"the long chunk's shared experts need its {self.row_contract.row_tiles} hidden row tiles")
        else:
            tile_shape = (1, 1, CHUNK_ROWS, HIDDEN_SIZE)
        gated_partials = []
        for hidden_tile in hidden_tiles:
            gate = ttnn.linear(
                hidden_tile,
                self.weights.shared_gate,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.shared_gate_up_program_config,
                compute_kernel_config=self.shared_compute_config,
            )
            up = ttnn.linear(
                hidden_tile,
                self.weights.shared_up,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.shared_gate_up_program_config,
                compute_kernel_config=self.shared_compute_config,
            )
            self.mesh_contract.validate_tensor(gate, placement=TensorPlacement.INTERMEDIATE_SHARDED, shard_dim=3)
            self.mesh_contract.validate_tensor(up, placement=TensorPlacement.INTERMEDIATE_SHARDED, shard_dim=3)
            gate_activated = ttnn.silu(gate, memory_config=self.shared_intermediate_memory_config)
            intermediate = ttnn.mul(gate_activated, up, memory_config=self.shared_intermediate_memory_config)
            _deallocate(gate, gate_activated, up)
            partial = ttnn.linear(
                intermediate,
                self.weights.shared_down,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.shared_down_program_config,
                compute_kernel_config=self.shared_compute_config,
            )
            _deallocate(intermediate)
            self.mesh_contract.mark_local_partial(
                partial,
                replicated_reference=full_hidden,
                expected_shape=tile_shape,
            )

            scalar_ws = ttnn.linear(
                hidden_tile,
                self.weights.shared_scalar_gate,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.shared_scalar_program_config,
                compute_kernel_config=self.shared_compute_config,
            )
            scalar = ttnn.to_memory_config(scalar_ws, ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(scalar_ws)
            self.mesh_contract.validate_tensor(scalar, placement=TensorPlacement.REPLICATED)
            scalar_gate = ttnn.sigmoid(scalar, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            # The five-core partial is read in place; the scalar gate broadcasts
            # from DRAM and the product lands interleaved for the branch add.
            gated_partials.append(ttnn.mul(partial, scalar_gate, memory_config=ttnn.DRAM_MEMORY_CONFIG))
            _deallocate(partial, scalar, scalar_gate)
        gated_partial = gated_partials[0]
        if self.row_contract.row_tiles != 1:
            gated_partial = ttnn.concat(gated_partials, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(*gated_partials)
        self.mesh_contract.mark_local_partial(
            gated_partial,
            replicated_reference=full_hidden,
            expected_shape=self.row_contract.full_hidden,
        )
        return gated_partial

    def forward(
        self,
        hidden_sharded,
        packed_w0_w1,
        packed_w2,
        *,
        return_routing: bool = False,
        phase_observer=None,
        tile_io: bool = False,
        partial_output: bool = False,
        real_rows=None,
    ) -> Qwen38TTNNMoEResult:
        """Execute the exact MoE at this instance's row count (1-row decode, 5-row verifier, 32-row prefill chunk).

        ``partial_output`` (a slab): the result is this device's part of the output's sum, ``[1, 1, rows, 2560]``, for
        ``GR.write_partial``.

        ``real_rows`` (a slab): UINT32 ``[1, 1, rows, 1]``, 0 for a pad row, which no expert runs for.

        ``tile_io`` (``self.tile_io`` instances): ``hidden_sharded`` is the 32-row tile whose first ``rows`` rows are
        this instance's, and the output is a 32-row tile with those rows (the others are not written)."""

        if phase_observer is not None and not callable(phase_observer):
            raise TypeError("MoE phase observer must be callable")
        self._require_owned_buffers()
        deferred_phase_errors: list[BaseException] = []

        def observe(phase: str) -> None:
            boundary, separator, stage = phase.partition("-")
            if separator != "-" or boundary not in {"before", "after"} or stage not in MOE_PHASE_STAGES:
                raise RuntimeError(f"invalid internal MoE phase {phase!r}")
            if phase_observer is None:
                return
            try:
                phase_observer(phase)
            except BaseException as error:
                deferred_phase_errors.append(error)

        def raise_deferred_phase_error() -> None:
            if deferred_phase_errors:
                raise deferred_phase_errors[0]

        routing = None
        split_packed = None  # the packed rows the split program wrote for this call's local sum (row_ccl)
        temporaries = {
            "full_hidden": None,
            "hidden_tiles": None,
            "routing_scores": None,
            "routing_indices": None,
            "routing_tiles": None,
            "shared_partial": None,
            "gated_shared_partial": None,
            "sparse_rows": None,
            "routed_partial": None,
            "local_sum": None,
            "output": None,
        }

        def release(name: str) -> None:
            tensor = temporaries[name]
            if tensor is None:
                return
            if name == "routing_tiles":
                for tile in tensor:
                    ttnn.deallocate(tile.scores)
                    ttnn.deallocate(tile.indices)
            elif name == "hidden_tiles":
                for tile in tensor:
                    ttnn.deallocate(tile)
            elif isinstance(tensor, Qwen38TTNNSharedPartial):
                ttnn.deallocate(tensor.partial)
                ttnn.deallocate(tensor.sigmoid)
            else:
                ttnn.deallocate(tensor)
            # Clear immediately after each successful release so a later
            # release failure never retries an already-freed device owner.
            temporaries[name] = None

        def release_many(*names: str) -> None:
            for name in names:
                release(name)

        if tile_io and not self.tile_io:
            raise ValueError(f"this {self.rows}-row MoE instance has no row collectives for tile_io")
        output_shape = (
            (1, 1, CHUNK_ROWS, self.row_contract.output_sharded[3]) if tile_io else self.row_contract.output_sharded
        )
        try:
            # The six dependency boundaries stay explicit: fenced construction drains at each; a resident graph visits
            # them without a host call, keeping each producer owned until its last same-CQ consumer is enqueued.
            observe("before-hidden-all-gather")
            raise_deferred_phase_error()
            temporaries["full_hidden"] = self._all_gather_hidden(hidden_sharded, tile_io)
            self._synchronize_stage("all-gather-hidden")
            observe("after-hidden-all-gather")
            raise_deferred_phase_error()

            # The gathered width-sharded hidden feeds the router, every shared-expert linear and the routed untilize;
            # it is owned until the reduce-scatter enqueue returns. The long chunk moves its four row tiles into the
            # dense linears' shard once and lets them go before the expert stream.
            if self.row_contract.row_tiles != 1:
                if not self.slab:  # the slab's linears take the interleaved rows whole
                    temporaries["hidden_tiles"] = dram_sharded_row_tiles(
                        temporaries["full_hidden"], self.hidden_act_memory_config
                    )
            if self.moe_dense_fused:
                # the MoE dense composite: the router linear and drain, the shared [gate | up | scalar] linear, then
                # one program for the top-k, the shared eltwise + down linear and the routed dispatch untilize
                routing, shared, sparse_rows = self._dense_composite(
                    temporaries["full_hidden"],
                    observe,
                    experts=(
                        dict(
                            w0_w1=packed_w0_w1,
                            w2=packed_w2,
                            owner=self.expert_owner,
                            out=self.local_combine_output,
                            exclude=sorted(self._experts_exclude),
                        )
                        if self.moe_fuse_on
                        else None
                    ),
                )
                temporaries["shared_partial"], temporaries["sparse_rows"] = shared, sparse_rows
            elif self.split_routed:
                if return_routing:
                    raise RuntimeError("the expert-split MoE half routes inside its program and returns no routing")
                routing = None  # fused.split_routed routes in L1
            else:
                routing = self._route(
                    temporaries["full_hidden"],
                    hidden_tiles=temporaries["hidden_tiles"],
                    phase_observer=observe,
                    **({} if real_rows is None else {"real_rows": real_rows}),
                )
            if routing is not None:
                temporaries["routing_scores"] = routing.scores
                temporaries["routing_indices"] = routing.indices
                temporaries["routing_tiles"] = routing.tiles
            self._synchronize_stage("route")
            raise_deferred_phase_error()

            if not self.moe_dense_fused and not self.split_routed:
                observe("before-shared-partial")
                raise_deferred_phase_error()
                temporaries["shared_partial"] = self._shared_partial(
                    hidden_sharded, temporaries["full_hidden"], temporaries["hidden_tiles"]
                )
            release("hidden_tiles")
            self._synchronize_stage("shared-partial")
            if not self.moe_dense_fused and not self.split_routed:
                observe("after-shared-partial")
            raise_deferred_phase_error()

            if self.moe_post_fused:
                # the fused post program returns the local sum (routed + shared) itself
                temporaries["local_sum"] = self._routed_local_sum(
                    temporaries["full_hidden"],
                    routing,
                    packed_w0_w1,
                    packed_w2,
                    temporaries["shared_partial"],
                    phase_observer=observe,
                    sparse_rows=temporaries[
                        "sparse_rows"
                    ],  # the composite's rows: owned here until moe_compute has them
                    experts_done=self.moe_fuse_on,
                )
                release("sparse_rows")
            elif self.slab:
                temporaries["local_sum"] = self._local_sum_slab(
                    temporaries["full_hidden"],
                    routing,
                    packed_w0_w1,
                    packed_w2,
                    temporaries["shared_partial"],
                    phase_observer=observe,
                )
            else:
                temporaries["routed_partial"] = self._routed_partial(
                    temporaries["full_hidden"],
                    routing,
                    packed_w0_w1,
                    packed_w2,
                    phase_observer=observe,
                )
            self._synchronize_stage("routed-partial")
            raise_deferred_phase_error()

            observe("before-partial-combine")
            raise_deferred_phase_error()
            if self.moe_post_fused or self.slab:
                release("shared_partial")
            elif self.split_routed:
                # the split program's partial already carries this device's gated shared expert
                temporaries["local_sum"] = temporaries["routed_partial"]
                temporaries["routed_partial"] = None
                split_packed = self._split_packed_partial()
            else:
                shared = temporaries["shared_partial"]
                if isinstance(shared, Qwen38TTNNSharedPartial):
                    # the fused shared expert leaves the x sigmoid to moe_post: the composed sum gates it here
                    temporaries["gated_shared_partial"] = fused.shared_expert.gate_partial(
                        shared.partial, shared.sigmoid, self.rows
                    )
                    release("shared_partial")
                    shared = temporaries["gated_shared_partial"]
                temporaries["local_sum"] = ttnn.add(
                    temporaries["routed_partial"],
                    shared,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                release_many("routed_partial", "shared_partial", "gated_shared_partial")
            self.mesh_contract.mark_local_partial(
                temporaries["local_sum"],
                replicated_reference=temporaries["full_hidden"],
                expected_shape=self.row_contract.full_hidden,
            )
            self._synchronize_stage("local-add-mark")
            observe("after-partial-combine")
            raise_deferred_phase_error()

            # cluster_axis=0 on (1,4) selects the whole-line minimal reduce-scatter with the model-scoped, cyclic
            # TT_CCL semaphore pool (the Qwen3.6 TP4 line-mesh path). Its link count would default to axis 0's (one on
            # (1,4)), so the call names the line's.
            observe("before-output-reduce-scatter")
            raise_deferred_phase_error()
            if partial_output:
                result = Qwen38TTNNMoEResult(temporaries["local_sum"])
                temporaries["local_sum"] = None
                release_many("full_hidden", "routing_tiles", "routing_scores", "routing_indices")
                return result
            if tile_io and self._lane_ccl:
                temporaries["output"] = fused.lane_ccl.reduce_scatter(
                    temporaries["local_sum"], self.rows, out_rows=CHUNK_ROWS
                )
            elif self._row_reduce_scatter is not None and fused.row_ccl.admits_reduce_scatter(temporaries["local_sum"]):
                temporaries["output"] = self._row_reduce_scatter(
                    temporaries["local_sum"], packed=split_packed, out_rows=CHUNK_ROWS if tile_io else None
                )
            elif fused.row_reduce.admits(temporaries["local_sum"], cluster_axis=EP_AXIS):
                # bf16 rows <= 2 (more with the unicast form): the row-packed reduce-scatter (bitwise the line reduce-scatter
                # below); the local sum stays allocated (released with the layer's temporaries)
                temporaries["output"] = fused.row_reduce.row_reduce(
                    temporaries["local_sum"], cluster_axis=EP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG
                )
            else:
                temporaries["output"] = tt_all_reduce(
                    temporaries["local_sum"],
                    self.mesh_device,
                    self.tt_ccl,
                    cluster_axis=0,
                    dim=3,
                    num_reduce_scatter_links=self.tt_ccl.get_num_links(EP_AXIS),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    topology=self.collective_topology,
                )
            self.mesh_contract.mark_collective_shard(
                temporaries["output"],
                replicated_reference=temporaries["full_hidden"],
                shard_dim=3,
                expected_local_shape=output_shape,
            )
            if _shape(temporaries["output"]) != output_shape:
                raise RuntimeError(
                    f"MoE reduce-scatter produced {_shape(temporaries['output'])}, expected {output_shape}"
                )
            self._synchronize_stage("final-all-reduce")
            observe("after-output-reduce-scatter")
            raise_deferred_phase_error()

            # The reduce-scatter is asynchronous.  Retain its direct input and
            # replicated reference through the final boundary.  In resident
            # async mode, successful reduce-scatter enqueue is the legal
            # same-CQ ownership boundary; fenced mode additionally drains.
            observe("before-output-release")
            raise_deferred_phase_error()
            release_many("local_sum", "full_hidden", "routing_tiles")

            if return_routing:
                # The long chunk's routing tiles are released above; the caller reads scores/indices.
                result = Qwen38TTNNMoEResult(temporaries["output"], routing)
                temporaries["output"] = None
                temporaries["routing_scores"] = None
                temporaries["routing_indices"] = None
                observe("after-output-release")
                if deferred_phase_errors:
                    temporaries["output"] = result.hidden_sharded
                    temporaries["routing_scores"] = routing.scores
                    temporaries["routing_indices"] = routing.indices
                    raise_deferred_phase_error()
                return result
            release_many("routing_scores", "routing_indices")
            routing = None
            result = Qwen38TTNNMoEResult(temporaries["output"])
            temporaries["output"] = None
            observe("after-output-release")
            if deferred_phase_errors:
                temporaries["output"] = result.hidden_sharded
                raise_deferred_phase_error()
            return result
        except BaseException as forward_error:
            if self.synchronization_policy is Qwen38TTNNMoESyncPolicy.RESIDENT_ASYNC:
                # No host drain has established completion.  Retain borrowed
                # producers and every still-live result instead of submitting
                # cleanup to a queue whose ownership is now ambiguous.  The
                # enclosing model also poisons itself; recovery is teardown.
                self._retain_async_failure_owners(
                    forward_error,
                    hidden_sharded,
                    packed_w0_w1,
                    packed_w2,
                    *temporaries.values(),
                )
                raise RuntimeError(
                    "asynchronous MoE forward failed; live device owners retained and cleanup skipped"
                ) from forward_error
            cleanup_failures: list[tuple[str, BaseException]] = []
            for name in (
                "output",
                "local_sum",
                "routed_partial",
                "shared_partial",
                "gated_shared_partial",
                "sparse_rows",
                "hidden_tiles",
                "full_hidden",
                "routing_scores",
                "routing_indices",
                "routing_tiles",
            ):
                try:
                    release(name)
                except BaseException as cleanup_error:
                    cleanup_failures.append((name, cleanup_error))
            if cleanup_failures:
                failed = ", ".join(name for name, _error in cleanup_failures)
                raise RuntimeError(f"MoE forward failed and temporary cleanup also failed: {failed}") from forward_error
            raise
