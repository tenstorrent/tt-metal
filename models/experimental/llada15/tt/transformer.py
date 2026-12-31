# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""LLaDA 1.5 transformer: a Llama-style block with bidirectional attention, tensor parallel over ``mesh_axis``.

Activations are [1, 1, sequence, width] tiles. The residual stream stays split by width over the mesh axis; each
sub-layer gathers its normalized input, and its output projection reduce-scatters back to the split width.

Precision: the residual stream is FLOAT32, everything else BFLOAT16. A few activations reach 1000 times the typical
size, and BFLOAT16 sums round away the updates next to them. With both, the logits are as close to the FP32 reference
as the reference's own BFLOAT16 run.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn
from models.experimental.llada15.tt.attention import attention
from models.experimental.llada15.tt.residual_norm import ResidualNorm
from models.tt_dit.layers.embeddings import Embedding
from models.tt_dit.layers.linear import ColParallelLinear, RowParallelLinear, prepare_chunked_linear_output
from models.tt_dit.layers.module import Module, ModuleList
from models.tt_dit.layers.normalization import DistributedRMSNorm
from models.tt_dit.utils.matmul import get_matmul_config, register_matmul_configs
from models.tt_dit.utils.substate import rename_substate
from models.tt_dit.utils.tensor import from_torch


@dataclass(frozen=True)
class Precision:
    """Formats and fidelities of the blocks and the LM head. The residual stream and the logits stay FLOAT32."""

    weights: ttnn.DataType = ttnn.bfloat16
    activations: ttnn.DataType = ttnn.bfloat16  # between the norm and the residual add, also over the fabric
    # HiFi2 skips the lowest mantissa bit of one BFLOAT16 operand: every matmul then comes out about 0.4 % small.
    linear_fidelity: ttnn.MathFidelity = ttnn.MathFidelity.HiFi3
    linear_fp32: bool = True  # off: 16-bit registers in the blocks' matmuls; the LM head's stay 32-bit
    sdpa_fidelity: ttnn.MathFidelity = ttnn.MathFidelity.HiFi4
    sdpa_fp32: bool = True  # off: 16-bit registers and SDPA's faster streaming kernel


LOSSLESS = Precision()
# 98.3 % top-1 agreement with the CPU reference on 1,024 masked positions, against 99.7 % lossless.
LOW_PRECISION = Precision(
    weights=ttnn.bfloat8_b,
    activations=ttnn.bfloat8_b,
    linear_fidelity=ttnn.MathFidelity.LoFi,
    linear_fp32=False,
    sdpa_fidelity=ttnn.MathFidelity.HiFi2,
    sdpa_fp32=False,
)

# (rows, in, out) per chip on a 1x4 mesh with 768 tokens: qkv_proj, attn_out, up_gate, ff_out. Swept on a P300.
register_matmul_configs(
    {
        "11x10": {
            (768, 4096, 3072): (3, 4, 9, (3, 1)),
            (768, 1024, 4096): (3, 2, 6, (3, 1)),
            (768, 4096, 6144): (3, 4, 6, (3, 1)),
            (768, 3072, 4096): (3, 4, 6, (3, 1)),
            (256, 4096, 31616): (1, 4, 20, (1, 4)),  # LM head, DRAM-bound: any blocks do that fit beside L1 activations
        }
    }
)

# Every activation between the weights fits L1: 6 MB for the widest, over 110 cores.
ACTIVATION_MEMORY = ttnn.L1_MEMORY_CONFIG
REDUCE_SCATTER = {"chunks_per_sync": 16, "num_workers_per_link": 4, "num_buffers_per_channel": 2}

# Multiply this chip's part of the input while the other parts arrive.
FUSED_GATHER = True
# out width per chip: (K block, N block) on 11x8 cores, 3 rows of tiles per core
FUSED_GATHER_BLOCKS = {3072: (4, 6), 6144: (4, 6)}

# Reduce ff_out's blocks while the matmul computes the next ones. For attn_out, a smaller matmul, it is slower.
FUSED_REDUCE_SCATTER = True

# The LM head is limited by reading its weights: let every core read its own columns, and keep the logits in L1.
HEAD_1D = True

# RoPE and attention in one program, for BFLOAT16 activations and FP32 registers.
FUSED_ATTENTION = True

# Add an update to the residual and normalize the sum in one program, on a ring of four P150 chips.
FUSED_NORM = True

# Finite, so that a row with every key masked cannot produce NaN.
MASKED = -(2.0**127)


@dataclass(frozen=True)
class LLaDAConfig:
    vocab_size: int = 126464
    d_model: int = 4096
    n_heads: int = 32
    n_layers: int = 32
    mlp_hidden_size: int = 12288
    rope_theta: float = 500000.0
    rms_norm_eps: float = 1e-5
    precision: Precision = LOSSLESS

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


def _compute_config(mesh_device, fidelity, *, packer_l1_acc=False, fp32=True):
    return ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32,
        packer_l1_acc=packer_l1_acc,
    )


def _subblock_width(layer) -> int:
    """Of the blocks' matmuls, whose subblocks are 3 high: DST holds 4 tiles of 32 bits or 8 of 16."""
    return 1 if layer.compute_config.fp32_dest_acc_en else 2


def _linear_args(precision, mesh_device, ccl_manager, mesh_axis, *, fp32=None):
    return {
        "bias": False,
        "dtype": precision.weights,
        "mesh_device": mesh_device,
        "mesh_axis": mesh_axis,
        "ccl_manager": ccl_manager,
        "compute_kernel_config": _compute_config(
            mesh_device,
            precision.linear_fidelity,
            packer_l1_acc=True,
            fp32=precision.linear_fp32 if fp32 is None else fp32,
        ),
    }


def _matmul(layer, x: ttnn.Tensor, *, dtype=None, memory_config=None) -> ttnn.Tensor:
    """x @ the weight of a tt_dit parallel linear layer, without the layer's collectives. Keeps x's dtype by default."""
    weight = layer.weight.data
    grid = x.device().compute_with_storage_grid_size()
    config = get_matmul_config(x.padded_shape[-2], weight.padded_shape[-2], weight.padded_shape[-1], grid)
    if config.subblock_h == 3 and config.N_block_size % 2 == 0:
        config.subblock_w = _subblock_width(layer)
    return ttnn.experimental.minimal_matmul(
        input_tensor=x,
        weight_tensor=weight,
        config=config,
        compute_kernel_config=layer.compute_config,
        fuse_swiglu=getattr(layer, "fuse_swiglu", False),
        dtype=dtype or x.dtype,
        memory_config=memory_config or ACTIVATION_MEMORY,
    )


def _head_matmul(layer, x: ttnn.Tensor) -> ttnn.Tensor:
    """FLOAT32 logits, each core computing the same number of vocabulary columns for all rows."""
    grid = x.device().compute_with_storage_grid_size()
    rows, columns = x.padded_shape[-2] // 32, layer.weight.data.padded_shape[-1] // 32
    per_core = -(-columns // (grid.x * grid.y))
    if not HEAD_1D or per_core % 3 or rows > 8:  # what fits beside the blocks' L1 buffers, with subblocks 3 wide
        return _matmul(layer, x, dtype=ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return ttnn.linear(
        x,
        layer.weight.data,
        program_config=ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=grid,
            in0_block_w=2,
            out_subblock_h=1,
            out_subblock_w=3,
            per_core_M=rows,
            per_core_N=per_core,
            fuse_batch=True,
            fused_activation=None,
            mcast_in0=True,
        ),
        compute_kernel_config=layer.compute_config,
        dtype=ttnn.float32,
        memory_config=ACTIVATION_MEMORY,
    )


def _gather_matmul(layer, x: ttnn.Tensor) -> ttnn.Tensor:
    """x, split by width over the mesh axis, @ the weight of a column-parallel layer."""
    ccl, axis = layer.ccl_manager, layer.mesh_axis
    out_width = layer.weight.data.padded_shape[-1]
    grid = x.device().compute_with_storage_grid_size()
    ring = ccl.get_topology(axis) == ttnn.Topology.Ring
    swept = (grid.x, grid.y) == (11, 10) and x.shape[-2] == 768 and out_width in FUSED_GATHER_BLOCKS
    if not (FUSED_GATHER and ring and swept):
        x = ccl.all_gather_persistent_buffer(
            x, dim=3, mesh_axis=axis, use_hyperparams=True, memory_config=ACTIVATION_MEMORY
        )
        return _matmul(layer, x)
    k_block, n_block = FUSED_GATHER_BLOCKS[out_width]
    config = ttnn.MinimalMatmulConfig(
        M_block_size=3,
        K_block_size=k_block,
        N_block_size=n_block,
        subblock_h=3,
        subblock_w=_subblock_width(layer),
        compute_with_storage_grid_size=ttnn.CoreCoord(11, 8),  # the gather's own cores take the other rows
    )
    return ttnn.experimental.all_gather_minimal_matmul_async(
        input_tensor=x,
        weight_tensor=layer.weight.data,
        config=config,
        compute_kernel_config=layer.compute_config,
        persistent_output_buffer=ccl.get_ag_ping_pong_buffer(
            x.shape, 3, axis, dtype=x.dtype, memory_config=ACTIVATION_MEMORY
        ),
        multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(axis),
        num_links=ccl.num_links,
        topology=ttnn.Topology.Ring,
        cluster_axis=axis,
        force_transpose=False,
        num_workers_per_link=4,
        num_buffers_per_channel=24,
        chunks=1,
        fuse_swiglu=getattr(layer, "fuse_swiglu", False),
        memory_config=ACTIVATION_MEMORY,
    )[0]


def _fused_matmul_reduce_scatter(layer, x: ttnn.Tensor) -> ttnn.Tensor:
    """``_matmul_reduce_scatter`` as one op, for the shapes it was swept on."""
    ccl, axis = layer.ccl_manager, layer.mesh_axis
    grid = x.device().compute_with_storage_grid_size()
    ring = ccl.get_topology(axis) == ttnn.Topology.Ring
    if not (FUSED_REDUCE_SCATTER and ring and (grid.x, grid.y) == (11, 10) and x.shape[-2] == 768):
        return _matmul_reduce_scatter(layer, x)
    config = ttnn.MinimalMatmulConfig(
        M_block_size=3,
        K_block_size=4,
        N_block_size=6,
        subblock_h=3,
        subblock_w=_subblock_width(layer),
        compute_with_storage_grid_size=ttnn.CoreCoord(11, 8),
    )
    return ttnn.experimental.minimal_matmul_strided_reduce_scatter_async(
        input_tensor=x,
        weight_tensor=layer.weight.data,
        dim=3,
        multi_device_global_semaphore=ccl.get_rs_ping_pong_semaphore(axis),
        reduce_scatter_core_grid_offset=ttnn.CoreCoord(0, 8),
        num_links=ccl.num_links,
        config=config,
        chunk_width_in_mm_blocks=1,
        num_workers_per_link=3,
        memory_config_mm=ttnn.DRAM_MEMORY_CONFIG,
        rs_intermediate_mem_config=ACTIVATION_MEMORY,
        rs_output_mem_config=ACTIVATION_MEMORY,
        topology=ttnn.Topology.Ring,
        cluster_axis=axis,
        compute_kernel_config=layer.compute_config,
        barrier_semaphore=ccl.get_barrier_semaphore(axis),
        using_persistent_buffers=False,
        mm_progress_counters=ccl.get_mm_progress_counters_buffer(),
    )[1]


def _matmul_reduce_scatter(layer, x: ttnn.Tensor) -> ttnn.Tensor:
    """Output projection of a sub-layer: its input and output are split by width."""
    return layer.ccl_manager.reduce_scatter(
        _matmul(layer, x),
        dim=3,
        mesh_axis=layer.mesh_axis,
        use_persistent_buffer=True,
        memory_config=ACTIVATION_MEMORY,
        hyperparams=REDUCE_SCATTER,
    )


def rope_tables(
    config: LLaDAConfig, sequence_length: int, *, device: ttnn.MeshDevice
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """cos and sin of every position, [1, 1, sequence, head_dim], for the half-rotating (Hugging Face) RoPE.

    FLOAT32, as the model's ``rope_full_precision`` asks.
    """
    exponent = torch.arange(0, config.head_dim, 2, dtype=torch.float64) / config.head_dim
    angles = torch.outer(torch.arange(sequence_length, dtype=torch.float64), config.rope_theta**-exponent)
    angles = torch.cat([angles, angles], dim=-1)[None, None]
    return tuple(from_torch(t.float(), device=device, dtype=ttnn.float32) for t in (angles.cos(), angles.sin()))


def padding_mask(keep: torch.Tensor, *, device: ttnn.MeshDevice, on_host: bool = False) -> ttnn.Tensor:
    """Additive attention mask [1, 1, sequence, sequence] that hides the keys where ``keep`` [sequence] is 0.

    A trace holds the address of the mask it was captured with. For the next request, write a mask made with
    ``on_host`` into that tensor with ``ttnn.copy_host_to_device_tensor``. A forward without a mask is another
    program, so a trace that must also serve unpadded prompts takes an all-ones ``keep``.
    """
    mask = torch.where(keep.bool(), 0.0, MASKED).expand(keep.shape[0], -1)
    return from_torch(mask[None, None].contiguous(), device=device, on_host=on_host, mesh_axes=[None] * 4)


class LLaDAAttention(Module):
    """Bidirectional multi-head attention. Input and output split by width."""

    def __init__(self, config: LLaDAConfig, *, mesh_device, ccl_manager, mesh_axis: int = 1) -> None:
        super().__init__()
        self._num_devices = mesh_device.shape[mesh_axis]
        self._num_local_heads = config.n_heads // self._num_devices
        self._grid = mesh_device.compute_with_storage_grid_size()

        linear_args = _linear_args(config.precision, mesh_device, ccl_manager, mesh_axis)
        self.qkv_proj = ColParallelLinear(config.d_model, 3 * config.d_model, **linear_args)
        self.attn_out = RowParallelLinear(config.d_model, config.d_model, **linear_args)

        self._fp32 = config.precision.sdpa_fp32
        self._sdpa_fidelity = config.precision.sdpa_fidelity
        self._rope_compute_config = _compute_config(mesh_device, ttnn.MathFidelity.HiFi4)
        self._sdpa_compute_config = _compute_config(
            mesh_device, config.precision.sdpa_fidelity, fp32=config.precision.sdpa_fp32
        )

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        names = [f"{n}_proj.weight" for n in "qkv"]
        if all(name in state for name in names):
            state["qkv_proj.weight"] = torch.cat([state.pop(name) for name in names])
            prepare_chunked_linear_output(state, prefix="qkv_proj", device_count=self._num_devices, chunks=3)

    def forward(self, x: ttnn.Tensor, *, rope: tuple[ttnn.Tensor, ttnn.Tensor], mask: ttnn.Tensor | None = None):
        qkv = _gather_matmul(self.qkv_proj, x)
        if FUSED_ATTENTION and self._fp32 and qkv.dtype == ttnn.bfloat16:
            x = attention(
                qkv,
                num_heads=self._num_local_heads,
                rope=rope,
                mask=mask,
                math_fidelity=self._sdpa_fidelity,
                memory_config=ACTIVATION_MEMORY,
            )
            ttnn.deallocate(qkv)
            return _matmul_reduce_scatter(self.attn_out, x)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv,
            num_heads=self._num_local_heads,
            num_kv_heads=self._num_local_heads,
            transpose_k_heads=False,
            memory_config=ACTIVATION_MEMORY,
        )
        ttnn.deallocate(qkv)
        q, k = (
            ttnn.experimental.rotary_embedding_hf(
                t,
                *rope,
                is_decode_mode=False,
                memory_config=ACTIVATION_MEMORY,
                compute_kernel_config=self._rope_compute_config,
            )
            for t in (q, k)
        )
        x = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            is_causal=False,
            program_config=ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=self._grid, q_chunk_size=64, k_chunk_size=128, exp_approx_mode=False
            ),
            compute_kernel_config=self._sdpa_compute_config,
            memory_config=ACTIVATION_MEMORY,
        )
        x = ttnn.experimental.nlp_concat_heads(x, memory_config=ACTIVATION_MEMORY)
        return _matmul_reduce_scatter(self.attn_out, x)


class LLaDAMLP(Module):
    """SwiGLU, down(silu(gate(x)) * up(x)). Input and output split by width."""

    def __init__(self, config: LLaDAConfig, *, mesh_device, ccl_manager, mesh_axis: int = 1) -> None:
        super().__init__()
        linear_args = _linear_args(config.precision, mesh_device, ccl_manager, mesh_axis)
        self.up_gate = ColParallelLinear(config.d_model, config.mlp_hidden_size, activation_fn="swiglu", **linear_args)
        self.ff_out = RowParallelLinear(config.mlp_hidden_size, config.d_model, **linear_args)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        # The checkpoint's gate, the half that goes through SiLU, is ff_proj. The fused layer takes [up | gate].
        if "up_proj.weight" in state and "ff_proj.weight" in state:
            state["up_gate.weight"] = torch.cat([state.pop("up_proj.weight"), state.pop("ff_proj.weight")])

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        return _fused_matmul_reduce_scatter(self.ff_out, _gather_matmul(self.up_gate, x))


def _residual_norm(config: LLaDAConfig, *, mesh_device, ccl_manager, mesh_axis: int) -> ResidualNorm | None:
    """The fused residual add and norm, or None where only the separate ops run."""
    shape = (1, 1, 768, config.d_model // mesh_device.shape[mesh_axis])
    topology = ccl_manager.get_topology(mesh_axis)
    if FUSED_NORM and mesh_axis == 1 and ResidualNorm.supports(mesh_device, topology, ccl_manager.num_links, shape):
        return ResidualNorm(mesh_device, epsilon=config.rms_norm_eps)
    return None


class LLaDABlock(Module):
    """Pre-norm block. Input and output FLOAT32, split by width.

    ``residual_norm``: the instance that all blocks of a model share. A block on its own makes one.
    """

    def __init__(
        self,
        config: LLaDAConfig,
        *,
        mesh_device,
        ccl_manager,
        mesh_axis: int = 1,
        residual_norm: ResidualNorm | None = None,
    ) -> None:
        super().__init__()
        parallel = {"mesh_device": mesh_device, "mesh_axis": mesh_axis, "ccl_manager": ccl_manager}
        self._ccl_manager = ccl_manager
        self._mesh_axis = mesh_axis
        self._residual_norm = residual_norm or _residual_norm(config, **parallel)
        self._activation_dtype = config.precision.activations
        self.attn_norm = DistributedRMSNorm(config.d_model, norm_eps=config.rms_norm_eps, **parallel)
        self.attn = LLaDAAttention(config, **parallel)
        self.ff_norm = DistributedRMSNorm(config.d_model, norm_eps=config.rms_norm_eps, **parallel)
        self.mlp = LLaDAMLP(config, **parallel)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        for name in ("q_proj", "k_proj", "v_proj", "attn_out"):
            rename_substate(state, name, f"attn.{name}")
        for name in ("ff_proj", "up_proj", "ff_out"):
            rename_substate(state, name, f"mlp.{name}")

    def _add(self, x: ttnn.Tensor, update: ttnn.Tensor) -> ttnn.Tensor:
        update = ttnn.typecast(update, ttnn.float32, memory_config=ACTIVATION_MEMORY)
        return ttnn.add(x, update, memory_config=ACTIVATION_MEMORY)

    def _norm(self, norm: DistributedRMSNorm, x: ttnn.Tensor) -> ttnn.Tensor:
        return norm.forward(x, dtype=self._activation_dtype, memory_config=ACTIVATION_MEMORY)

    def _add_and_norm(self, x: ttnn.Tensor, update: ttnn.Tensor, norm: DistributedRMSNorm, *, stay: bool):
        """x + update, and that sum normalized. With ``stay`` only another call can take the sum, see ResidualNorm."""
        fused, axis = self._residual_norm, self._mesh_axis
        if fused and fused.supports(
            x.device(), self._ccl_manager.get_topology(axis), self._ccl_manager.num_links, update.shape
        ):
            return fused(
                x,
                update,
                weight=norm.weight.data,
                dtype=self._activation_dtype,
                stay=stay,
                memory_config=ACTIVATION_MEMORY,
            )
        x = self._add(x, update)
        return x, self._norm(norm, x)

    def forward(
        self,
        x: ttnn.Tensor,
        *,
        rope: tuple[ttnn.Tensor, ttnn.Tensor],
        mask: ttnn.Tensor | None = None,
        normalized: ttnn.Tensor | None = None,
        next_norm: DistributedRMSNorm | None = None,
    ):
        """The block's output. With ``next_norm``, also that output normalized by it: ``x`` and ``normalized`` of the next block."""
        if normalized is None:
            normalized = self._norm(self.attn_norm, x)
        update = self.attn.forward(normalized, rope=rope, mask=mask)
        x, normalized = self._add_and_norm(x, update, self.ff_norm, stay=next_norm is not None)
        update = self.mlp.forward(normalized)
        if next_norm is None:
            return self._add(x, update)
        return self._add_and_norm(x, update, next_norm, stay=True)


class LLaDALMHead(Module):
    """Final norm and projection to the vocabulary, for the last ``rows`` positions only."""

    def __init__(self, config: LLaDAConfig, *, mesh_device, ccl_manager, mesh_axis: int = 1) -> None:
        super().__init__()
        self._ccl_manager = ccl_manager
        self._mesh_axis = mesh_axis

        parallel = {"mesh_device": mesh_device, "mesh_axis": mesh_axis, "ccl_manager": ccl_manager}
        self.ln_f = DistributedRMSNorm(config.d_model, norm_eps=config.rms_norm_eps, **parallel)
        self.ff_out = ColParallelLinear(
            config.d_model,
            config.vocab_size,
            **_linear_args(config.precision, mesh_device, ccl_manager, mesh_axis, fp32=True),
        )

    def forward(self, x: ttnn.Tensor, *, rows: int) -> ttnn.Tensor:
        """[1, 1, rows, vocab / devices] FLOAT32 logits, split over the mesh axis as ``LLaDASampler`` takes them.

        They are in L1 and the blocks need that memory: free them before the next forward.
        """
        _, _, sequence, width = x.shape
        x = ttnn.slice(x, [0, 0, sequence - rows, 0], [1, 1, sequence, width], memory_config=ACTIVATION_MEMORY)
        x = self._ccl_manager.all_gather_persistent_buffer(
            self.ln_f.forward(x, dtype=ttnn.bfloat16, memory_config=ACTIVATION_MEMORY),
            dim=3,
            mesh_axis=self._mesh_axis,
            use_hyperparams=True,
            memory_config=ACTIVATION_MEMORY,
        )
        # BFLOAT16 steps are 0.125 between 16 and 32, where confident logits lie: they would tie.
        return _head_matmul(self.ff_out, x)


class LLaDATransformer(Module):
    """Token ids to the logits of the generated positions: one denoising step without the sampler."""

    def __init__(self, config: LLaDAConfig, *, mesh_device, ccl_manager, mesh_axis: int = 1) -> None:
        super().__init__()
        parallel = {"mesh_device": mesh_device, "mesh_axis": mesh_axis, "ccl_manager": ccl_manager}
        self.wte = Embedding(config.vocab_size, config.d_model, device=mesh_device, mesh_axis=mesh_axis)
        residual_norm = _residual_norm(config, **parallel) if config.n_layers else None
        self.blocks = ModuleList(
            LLaDABlock(config, residual_norm=residual_norm, **parallel) for _ in range(config.n_layers)
        )
        self.lm_head = LLaDALMHead(config, **parallel)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        """Takes the checkpoint's names below ``model.transformer.``."""
        for name in ("ln_f", "ff_out"):
            rename_substate(state, name, f"lm_head.{name}")

    def embed(self, ids: ttnn.Tensor) -> ttnn.Tensor:
        """[1, 1, sequence, width / devices] FLOAT32 from row-major UINT32 ids [1, sequence]."""
        return ttnn.typecast(ttnn.unsqueeze_to_4D(self.wte.forward(ids)), ttnn.float32)

    def forward(
        self,
        ids: ttnn.Tensor,
        *,
        rope: tuple[ttnn.Tensor, ttnn.Tensor],
        mask: ttnn.Tensor | None = None,
        gen_length: int = 256,
    ) -> ttnn.Tensor:
        x = self.embed(ids)
        blocks, normalized = list(self.blocks), None
        for block, following in zip(blocks, blocks[1:]):
            x, normalized = block.forward(
                x, rope=rope, mask=mask, normalized=normalized, next_norm=following.attn_norm
            )
        if blocks:
            x = blocks[-1].forward(x, rope=rope, mask=mask, normalized=normalized)
        return self.lm_head.forward(x, rows=gen_length)
