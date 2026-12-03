# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math

import torch

import ttnn
from models.common.utility_functions import is_blackhole

from ....layers.linear import ColParallelLinear
from ....layers.module import Module
from ....layers.normalization import DistributedRMSNorm
from ....parallel.config import DiTParallelConfig
from ....parallel.manager import CCLManager
from ....pipelines.minimax_h3.vsa_geometry import VSA_TILE_TOKENS
from ....utils.mochi import get_rot_transformation_mat
from ....utils.substate import pop_substate, rename_substate
from ....utils.tensor import bf16_tensor
from .agmm_config import AgmmMode, agmm_kwargs, agmm_pins
from .sol_attn import MiniMaxH3SolConfig
from .sol_prepass import BLOCK as SOL_BLOCK
from .sol_prepass import SolPrepass
from .vsa_prepass import MiniMaxH3VSAConfig, VSAPrepass

# The sparse op's smallest K piece. The piece grows with the rung so a shard never holds more than the 64 pieces the
# op tracks.
VSA_K_CHUNK = 256


def vsa_k_chunk_size(rows_per_device: int) -> int:
    return max(VSA_K_CHUNK, math.ceil(math.ceil(rows_per_device / 64) / VSA_TILE_TOKENS) * VSA_TILE_TOKENS)


def rope_channel_permutation(head_dim: int, rotary_dim: int) -> torch.Tensor:
    """Reorder a head's channels from MiniMax-H3's half-split RoPE layout to the interleaved one.

    The fused RoPE inside `dit_fused_distributed_rmsnorm` rotates by multiplying every 32-column tile
    by one 32x32 matrix, which pairs *adjacent* channels: `out[2i] = -in[2i+1]`, `out[2i+1] = in[2i]`.
    MiniMax-H3's reference instead pairs `i` with `i + rotary_dim/2`. The two are the same operation
    under this permutation of the rotary channels -- `out[2i] = in[i]`, `out[2i+1] = in[i + rot/2]` --
    with the `head_dim - rotary_dim` pass-through channels left where they are.

    Applied identically to the Q and K projection output channels, the QK-norm affine weight and the
    cos/sin tables. Attention sees Q and K only through `q . k`, which any *shared* permutation of the
    channel axis leaves unchanged, and V and `to_out` are untouched -- so the relayout is numerically
    neutral, not an approximation. Same trick as `transformer_ideogram4.rope_halfsplit_to_interleaved_perm`,
    extended to a rotary_dim narrower than head_dim.
    """
    half = rotary_dim // 2
    rotary = torch.stack([torch.arange(half), torch.arange(half) + half], dim=1).flatten()
    return torch.cat([rotary, torch.arange(rotary_dim, head_dim)])


def prepare_rope_tables(cos: torch.Tensor, sin: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn the reference's `[.., rotary_dim]` cos/sin into what the fused RoPE consumes.

    Permutes the rotary channels into the interleaved layout (see `rope_channel_permutation`) and pads
    out to `head_dim` with cos=1 / sin=0. Those pad channels are the ones MiniMax-H3 passes through
    unrotated: because the fused rotate only ever mixes channels *within* a 32-column tile, and the
    pass-through channels occupy whole tiles of their own, `sin=0` there makes the rotate an exact
    identity. That is what lets a partial-head-dim RoPE run on an op that has no notion of one.
    """
    rotary_dim = cos.shape[-1]
    perm = rope_channel_permutation(rotary_dim, rotary_dim)  # permute the rotary block only
    cos, sin = cos[..., perm], sin[..., perm]
    pad = head_dim - rotary_dim
    if pad:
        ones = torch.ones(*cos.shape[:-1], pad, dtype=cos.dtype)
        zeros = torch.zeros(*sin.shape[:-1], pad, dtype=sin.dtype)
        cos, sin = torch.cat([cos, ones], dim=-1), torch.cat([sin, zeros], dim=-1)
    return cos, sin


class MiniMaxH3Attention(Module):
    """Full self-attention over one packed sequence. MiniMax-H3 has no cross-attention.

    Two things differ from `WanAttention` and drive the shape of this module:

    * The attention inner dim (`num_heads * head_dim` = 7168) is *larger* than the residual stream
      (`hidden_size` = 5376), so `to_q/k/v` widen 5376 -> 7168 and `to_out` narrows 7168 -> 5376.
      Nothing here may assume `inner_dim == hidden_size`. Every projection is bias-free.
    * The query/key norms are RMSNorms over `head_dim` (128), not over the TP-sharded residual
      stream. They use `DistributedRMSNorm` in `per_head_norm` mode, which reduces over each head's
      head_dim *locally* -- no all-gather, since a head's channels all live on one device -- and in
      the same op splits the heads and applies RoPE. So one fused op replaces the norm, the head
      split and the whole rotary sequence. See `rope_channel_permutation` for how MiniMax-H3's
      partial, half-split rotary is made to fit an op that implements a full-width interleaved one.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        rotary_dim: int | None = None,
        qk_norm_eps: float = 1e-5,
        mesh_device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
        parallel_config: DiTParallelConfig,
        is_fsdp: bool = False,
        is_sequence_parallel: bool = True,
        kv_gather_capacity: int | None = None,
        use_persistent_ccl_buffers: bool = True,
        dynamic_length: bool = False,
        norm_row_capacity: int | None = None,
        agmm_mode: AgmmMode | str | None = None,
        vsa_config: MiniMaxH3VSAConfig | None = None,
        sol_config: MiniMaxH3SolConfig | None = None,
        sol_prepass: SolPrepass | None = None,
    ) -> None:
        """`dynamic_length` freezes every length-keyed choice at construction (one program per op for every
        length); `norm_row_capacity` (per-device rows) sizes the fused QK norms' program on that path, and
        `agmm_mode` picks its all-gather matmul pins (`resolve_agmm_mode`)."""
        super().__init__()

        self.kv_gather_capacity = kv_gather_capacity
        self.use_persistent_ccl_buffers = use_persistent_ccl_buffers
        self.dynamic_length = dynamic_length
        # The projections' persistent all-gather pairs are sized at the norms' row capacity on the dynamic-length
        # path, so every length shares one pair instead of pinning a pair per length served.
        self.ag_row_capacity = norm_row_capacity if dynamic_length else None

        # is_sequence_parallel=False means the sequence is *replicated* on the SP axis rather than
        # fractured across it, so attention runs locally with plain SDPA and no ring all-gather. The
        # token refiner uses that: its text stream is short and every SP device holds all of it.
        self.is_sequence_parallel = is_sequence_parallel

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        # Channels [rotary_dim, head_dim) pass through the rotary embedding unrotated. None means
        # the whole head rotates, which is what the token refiner (no RoPE at all) leaves unused.
        self.rotary_dim = head_dim if rotary_dim is None else rotary_dim
        self.qk_norm_eps = qk_norm_eps

        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.parallel_config = parallel_config

        tp_factor = parallel_config.tensor_parallel.factor
        assert num_heads % tp_factor == 0, f"{num_heads} heads must divide across TP={tp_factor}"
        self.n_local_heads = num_heads // tp_factor
        self.tp_mesh_axis = parallel_config.tensor_parallel.mesh_axis
        self.sp_mesh_axis = parallel_config.sequence_parallel.mesh_axis
        # Fractured sequence means attention has to gather K/V around the ring.
        self.use_ring = is_sequence_parallel and parallel_config.sequence_parallel.factor > 1

        fsdp_mesh_axis = self.sp_mesh_axis if is_fsdp else None

        # Fused QKV: one matmul, output split into three. The state dict is rearranged in
        # `_prepare_torch_state` so that column-parallel fracturing hands each device the same
        # 14 heads of q, k and v.
        self.to_qkv = ColParallelLinear(
            hidden_size,
            3 * self.inner_dim,
            chunks=3,
            bias=False,
            mesh_device=mesh_device,
            mesh_axis=self.tp_mesh_axis,
            fsdp_mesh_axis=fsdp_mesh_axis,
            ccl_manager=ccl_manager,
        )
        self.to_out = ColParallelLinear(
            self.inner_dim,
            hidden_size,
            bias=False,
            mesh_device=mesh_device,
            mesh_axis=self.tp_mesh_axis,
            fsdp_mesh_axis=fsdp_mesh_axis,
            ccl_manager=ccl_manager,
        )

        # QK-norm + head split + RoPE in one fused op. embedding_dim is the *inner* dim so the
        # per-device weight slice covers n_local_heads * head_dim; `per_head_norm=True` at the call
        # site makes the reduction per head and device-local.
        qk_norm_kwargs = dict(
            embedding_dim=self.inner_dim,
            norm_eps=qk_norm_eps,
            norm_elementwise_affine=True,
            mesh_axis=self.tp_mesh_axis,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            **({"row_capacity": norm_row_capacity} if dynamic_length else {}),
        )
        self.norm_q = DistributedRMSNorm(**qk_norm_kwargs)
        self.norm_k = DistributedRMSNorm(**qk_norm_kwargs)
        self.rope_trans_mat = bf16_tensor(get_rot_transformation_mat(), device=mesh_device)

        # VSA (video sparse attention): selected when a config is given and a geometry-bound pre-pass is set
        # (`set_vsa_prepass`). The sequence must then be in that geometry's tile order.
        self.vsa_config = vsa_config
        self.vsa_prepass: VSAPrepass | None = None
        if vsa_config is not None:
            # Column fracturing hands device d heads [d*n_local, (d+1)*n_local), the heads of its V shard.
            self.to_gate_compress = ColParallelLinear(
                hidden_size,
                self.inner_dim,
                bias=False,
                mesh_device=mesh_device,
                mesh_axis=self.tp_mesh_axis,
                fsdp_mesh_axis=fsdp_mesh_axis,
                ccl_manager=ccl_manager,
            )

        # Sol-Attn: every forward runs the block-sparse ring attention over `sol_prepass`'s mask. The transformer's
        # layers share the pre-pass, which bakes the request length into host constants, so the length is bucketed.
        if (sol_config is None) != (sol_prepass is None):
            raise ValueError("Sol-Attn needs both sol_config and sol_prepass")
        self.sol_config = sol_config
        self.sol_prepass = sol_prepass
        if sol_config is not None:
            if not self.use_ring:
                raise ValueError("Sol-Attn is a ring attention: it needs a sequence-parallel attention")
            if dynamic_length:
                raise ValueError("Sol-Attn needs the bucketed path: dynamic_length must be off")
            if vsa_config is not None:
                raise ValueError("Sol-Attn and VSA are exclusive attention backends")

        # all_gather_minimal_matmul_async folds the TP all-gather into the matmul. Ring only: on a
        # line topology WanAttention measured the unfused path faster, so match that condition.
        self.use_fused_agmm = ccl_manager.topology == ttnn.Topology.Ring and tp_factor > 1

        # Ring SDPA reuses the joint-attention entry point with empty joint inputs, as WanAttention does.
        self.dummy_joint_input = bf16_tensor(torch.zeros((1, self.n_local_heads, 0, head_dim)), device=mesh_device)

        full_grid = mesh_device.compute_with_storage_grid_size()
        self.full_grid = full_grid
        self.sdpa_worker_grid = (full_grid.x - 1, full_grid.y)  # reserve last column for CCL
        # The op chooses the chunk sizes on these grids (exp ring may also narrow its grid). On the dynamic-length
        # path the ring op chooses them from the gather buffer's capacity, one program for every length.
        self.sdpa_program_config = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=full_grid)
        self.ring_sdpa_program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(*self.sdpa_worker_grid)
        )

        # Dynamic-length pins per length class, resolved once: no table scan and no orientation flip per call.
        self.mm_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=True,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self._qkv_pins = self._out_pins = None
        if dynamic_length and self.use_fused_agmm:
            pin_kwargs = dict(
                full_grid=full_grid,
                num_links=ccl_manager.num_links,
                compute_kernel_config=self.mm_compute_kernel_config,
                mode=agmm_mode,
            )
            self._qkv_pins = agmm_pins(hidden_size, 3 * self.inner_dim // tp_factor, **pin_kwargs)
            self._out_pins = agmm_pins(self.inner_dim, hidden_size // tp_factor, **pin_kwargs)
        self.use_exp_ring_sdpa = (
            self.use_ring
            and ccl_manager.topology == ttnn.Topology.Ring
            and not dynamic_length  # the exp ring op keys its program on the length
            and is_blackhole()
            and tp_factor == 4
            and parallel_config.sequence_parallel.factor == 32
        )

        # Was HiFi2 without FP32 accumulation.
        self.sdpa_precision = ttnn.SDPAPrecision.STANDARD

    # ------------------------------------------------------------------ weights

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        rename_substate(state, "to_out.0", "to_out")

        if self.vsa_config is not None:
            if "to_gate_compress.weight" not in state:
                # The base H3 checkpoint carries no gate; a zero gate makes the coarse branch contribute nothing.
                state["to_gate_compress.weight"] = torch.zeros(self.inner_dim, self.hidden_size)

        def _interleave_heads(tensors: list[torch.Tensor]) -> torch.Tensor:
            """Reorder [out, in] weights so TP column-fracturing gives each device matching heads.

            Out dim is `num_heads * head_dim`. Reshaping it to [n_dev, n_local_heads, head_dim] and
            concatenating the tensors on the heads axis puts device `d`'s q, k and v heads
            contiguously inside shard `d`, which is also the order `chunks=3` splits them back out in.
            Device `d` therefore owns canonical heads `[d * n_local, (d + 1) * n_local)`, so simply
            all-gathering the attention output on TP rebuilds the canonical 7168-channel order that
            `to_out` expects.
            """
            n_dev = self.parallel_config.tensor_parallel.factor
            tensors = [t.T for t in tensors]  # -> [in, out]
            tensors = [t.reshape(t.shape[0], n_dev, self.n_local_heads, self.head_dim) for t in tensors]
            merged = torch.cat(tensors, dim=2)
            merged = merged.reshape(merged.shape[0], len(tensors) * self.inner_dim)
            return merged.T

        q_state = pop_substate(state, "to_q")
        k_state = pop_substate(state, "to_k")
        v_state = pop_substate(state, "to_v")

        # Relayout Q and K into the interleaved rotary channel order the fused RoPE consumes. Shared
        # between Q and K and absent from V, so Q.K is unchanged (see `rope_channel_permutation`).
        perm = rope_channel_permutation(self.head_dim, self.rotary_dim)

        def _permute_rotary(weight: torch.Tensor) -> torch.Tensor:
            # [out, in] with out == num_heads * head_dim; permute within each head.
            return weight.reshape(self.num_heads, self.head_dim, -1)[:, perm].reshape(weight.shape)

        state["to_qkv.weight"] = _interleave_heads(
            [_permute_rotary(q_state["weight"]), _permute_rotary(k_state["weight"]), v_state["weight"]]
        )

        # The reference's QK-norm affine is one head_dim vector shared by every head. The fused op
        # wants it spanning the whole inner dim, so permute it the same way and repeat per head.
        for name in ("norm_q", "norm_k"):
            sub = pop_substate(state, name)
            if "weight" in sub:
                state[f"{name}.weight"] = sub["weight"][perm].repeat(self.num_heads)

    # ------------------------------------------------------------------ helpers

    # ------------------------------------------------------------------ vsa

    def set_vsa_prepass(self, prepass: VSAPrepass | None) -> None:
        assert self.vsa_config is not None, "set_vsa_prepass requires the attention to be built with vsa_config"
        self.vsa_prepass = prepass

    def _vsa_program_config(self, rows_per_device: int) -> ttnn.SDPAProgramConfig:
        # q_chunk is the op's 64-row block. k_chunk 256 measured fastest at both production rungs: fine attention
        # 5.21 / 24.59 ms at 5 s / 15 s, against 8.02 / 25.59 ms at 384 and 8.30 / 38.47 ms at 512.
        return ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(*self.sdpa_worker_grid),
            q_chunk_size=VSA_TILE_TOKENS,
            k_chunk_size=vsa_k_chunk_size(rows_per_device),
        )

    def _sparse_attention(self, q_BHNE, k_BHNE, v_BHNE, routing: dict) -> ttnn.Tensor:
        """Block-sparse ring attention over `routing["block_mask"]`, kept blocks only.

        `logical_n` is the rung (it is compiled into the program, so a per-request value would recompile and break
        the rung's trace); `block_counts` masks the real tail and the pad rows of partial blocks.
        """
        rows = q_BHNE.shape[2]
        return ttnn.transformer.sparse_ring_sdpa(
            q_BHNE,
            k_BHNE,
            v_BHNE,
            routing["block_mask"],
            persistent_output_buffer_k=self.ccl_manager.get_ag_ping_pong_buffer(
                k_BHNE.shape, 2, self.sp_mesh_axis, dtype=k_BHNE.dtype, capacity=self.kv_gather_capacity
            ),
            persistent_output_buffer_v=self.ccl_manager.get_ag_ping_pong_buffer(
                v_BHNE.shape, 2, self.sp_mesh_axis, dtype=v_BHNE.dtype, capacity=self.kv_gather_capacity
            ),
            logical_n=rows * self.parallel_config.sequence_parallel.factor,
            program_config=self._vsa_program_config(rows),
            precision=self.sdpa_precision,
            dim=2,
            multi_device_global_semaphore=self.ccl_manager.get_ag_ping_pong_semaphore(self.sp_mesh_axis),
            num_links=self.ccl_manager.num_links,
            cluster_axis=self.sp_mesh_axis,
            mesh_device=self.mesh_device,
            topology=self.ccl_manager.topology,
            subdevice_id=self.ccl_manager.ccl_sub_device_id,
            ccl_core_grid_offset=(self.sdpa_worker_grid[0], 0),
            use_column_major_ccl=True,
            block_counts=routing["block_counts"],
        )

    # ------------------------------------------------------------------ forward

    def forward(
        self,
        spatial_1BND: ttnn.Tensor,
        logical_n: ttnn.Tensor | None = None,
        rope_cos: ttnn.Tensor | None = None,
        rope_sin: ttnn.Tensor | None = None,
        addcmul_residual: ttnn.Tensor | None = None,
        addcmul_gate: ttnn.Tensor | None = None,
        cu_window_seqlens: ttnn.Tensor | None = None,
    ) -> ttnn.Tensor:
        """
        spatial_1BND: fractured hidden_size on TP; fractured N on SP when `is_sequence_parallel`,
            otherwise replicated on SP.
        rope_cos/rope_sin: [1, 1, N_local, rotary_dim], fractured N on SP, replicated on TP. Both
            None skips the rotary embedding entirely, as the token refiner requires.
        logical_n: logical (unfractured) sequence length as a [1, 1, 1, 1] uint32 device tensor;
            `None` on the non-ring path (token refiner).
        addcmul_residual/addcmul_gate: when both are given, the gated residual
            `addcmul_residual + to_out(...) * addcmul_gate` is folded into the to_out matmul's
            epilogue instead of running as separate ops. Both must be TP-fractured like the output.
        cu_window_seqlens: cumulative block-diagonal window boundaries `[0, ..., N]` (1-D int device
            tensor), plain-SDPA (non-ring) path only.

        Returns the attention output with the same distribution as the input.
        """
        assert (addcmul_residual is None) == (addcmul_gate is None), "addcmul residual/gate come as a pair"
        assert (
            cu_window_seqlens is None or not self.use_ring
        ), "cu_window_seqlens is only for the plain-SDPA (non-ring) path"
        assert (rope_cos is None) == (rope_sin is None), "rope_cos and rope_sin must be given together"
        # The fused RoPE consumes head_dim-wide tables, not the reference's rotary_dim-wide ones: the
        # pass-through channels must be present as cos=1 / sin=0. Passing the raw reference tables
        # here is silently wrong rather than a shape error, so check it. See `prepare_rope_tables`.
        if rope_cos is not None and rope_cos.shape[-1] != self.head_dim:
            msg = (
                f"rope tables must be head_dim ({self.head_dim}) wide, got {rope_cos.shape[-1]}; "
                "build them with prepare_rope_tables()"
            )
            raise ValueError(msg)

        tp_factor = self.parallel_config.tensor_parallel.factor
        assert not (self.use_ring and logical_n is None), "ring attention needs the logical sequence length logical_n"

        # Passing parallel_config puts ColParallelLinear on all_gather_minimal_matmul_async: the TP
        # all-gather of the K-fractured input folds into the matmul that consumes it, instead of
        # running as a separate op. Only on ring topologies -- on a line the unfused path is faster,
        # which is the same condition WanAttention uses.
        # Swept block sizes fit the fused op's CBs; the unfused matmul overruns L1 with them at long seq.
        matmul_parallel_config = self.parallel_config if self.use_fused_agmm else None
        if not self.use_fused_agmm and tp_factor > 1:
            spatial_1BND = self.ccl_manager.all_gather(
                spatial_1BND,
                dim=3,
                mesh_axis=self.tp_mesh_axis,
                use_hyperparams=False,
            )

        q_1BNF, k_1BNF, v_1BNF = self.to_qkv(
            spatial_1BND,
            parallel_config=matmul_parallel_config,
            force_transpose=False,
            use_persistent_buffer=self.use_persistent_ccl_buffers,
            persistent_buffer_rows=self.ag_row_capacity,
            **self._agmm_kwargs(self._qkv_pins, self.hidden_size, 3 * self.inner_dim // tp_factor, spatial_1BND),
        )

        def create_heads(inp: ttnn.Tensor) -> ttnn.Tensor:
            out, _, _ = ttnn.experimental.nlp_create_qkv_heads(
                inp,
                num_heads=self.n_local_heads,
                num_kv_heads=0,
                transpose_k_heads=False,
                runtime_rows=self.dynamic_length,
            )
            return out

        # One fused op per stream: per-head RMSNorm over head_dim, head split, and RoPE. It emits
        # head-split [B, n_local_heads, N, head_dim] directly, so Q and K need no create_heads.
        norm_kwargs = dict(
            num_heads_per_device=self.n_local_heads,
            per_head_norm=True,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            trans_mat=self.rope_trans_mat if rope_cos is not None else None,
        )
        q_BHNE = self.norm_q(q_1BNF, **norm_kwargs)
        k_BHNE = self.norm_k(k_1BNF, **norm_kwargs)
        v_BHNE = create_heads(v_1BNF)
        # Release each [rows, H * D] activation at its last use: VSA keeps more of them alive than dense (coarse
        # branch, gate, gated sum), and its top rungs only fit a Wormhole 4x8's DRAM this way.
        for t in (q_1BNF, k_1BNF, v_1BNF):
            ttnn.deallocate(t)

        block_input_1BND = spatial_1BND
        coarse_1BND = None
        if self.vsa_prepass is not None:
            spatial_BHNE, coarse_1BND = self._vsa_attention(q_BHNE, k_BHNE, v_BHNE)
        elif self.sol_prepass is not None:
            spatial_BHNE = self._sol_attention(q_BHNE, k_BHNE, v_BHNE, logical_n)
        elif self.use_ring:
            spatial_BHNE = self._ring_attention(q_BHNE, k_BHNE, v_BHNE, logical_n)
        else:
            spatial_BHNE = self._local_attention(q_BHNE, k_BHNE, v_BHNE, cu_window_seqlens)
        for t in (q_BHNE, k_BHNE, v_BHNE):
            ttnn.deallocate(t)
        spatial_1BND = ttnn.transformer.concatenate_heads(spatial_BHNE, runtime_rows=self.dynamic_length)
        spatial_1BND = ttnn.unsqueeze(spatial_1BND, 0)
        ttnn.deallocate(spatial_BHNE)
        if coarse_1BND is not None:
            # Gate and coarse output are both [1, 1, rows, H * D], so the gated add needs no head split.
            gate_1BND = self.to_gate_compress(
                block_input_1BND,
                parallel_config=matmul_parallel_config,
                force_transpose=False,
                use_persistent_buffer=self.use_persistent_ccl_buffers,
                persistent_buffer_rows=self.ag_row_capacity,
                **self._agmm_kwargs(None, self.hidden_size, self.inner_dim // tp_factor, block_input_1BND),
            )
            gated_1BND = ttnn.addcmul(spatial_1BND, gate_1BND, coarse_1BND)
            ttnn.deallocate(spatial_1BND)
            ttnn.deallocate(gate_1BND)
            ttnn.deallocate(coarse_1BND)
            spatial_1BND = gated_1BND

        # Each device holds canonical heads [d * n_local, (d+1) * n_local), so gathering on TP
        # rebuilds the full inner_dim in canonical order for to_out -- fused into the matmul when
        # use_fused_agmm.
        if not self.use_fused_agmm and tp_factor > 1:
            spatial_1BND = self.ccl_manager.all_gather(
                spatial_1BND,
                dim=3,
                mesh_axis=self.tp_mesh_axis,
                use_hyperparams=False,
            )

        # The gated residual rides along in the matmul epilogue on the fused path; on the unfused
        # path the op has no addcmul, so apply it afterwards.
        fuse_gate = addcmul_residual is not None and self.use_fused_agmm
        out = self.to_out(
            spatial_1BND,
            parallel_config=matmul_parallel_config,
            force_transpose=False,
            addcmul_a=addcmul_residual if fuse_gate else None,
            addcmul_b=addcmul_gate if fuse_gate else None,
            use_persistent_buffer=self.use_persistent_ccl_buffers,
            persistent_buffer_rows=self.ag_row_capacity,
            **self._agmm_kwargs(self._out_pins, self.inner_dim, self.hidden_size // tp_factor, spatial_1BND),
        )
        if addcmul_residual is not None and not fuse_gate:
            out = ttnn.addcmul(addcmul_residual, out, addcmul_gate)
        return out

    # ------------------------------------------------------------------ attention backends

    def _vsa_attention(self, q_BHNE, k_BHNE, v_BHNE) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """VSA: the fine branch over the routed blocks and the coarse branch's output (gated in by the caller)."""
        routing = self.vsa_prepass(q_BHNE, k_BHNE, v_BHNE)
        spatial_BHNE = self._sparse_attention(q_BHNE, k_BHNE, v_BHNE, routing)
        ttnn.deallocate(routing["block_mask"])
        return spatial_BHNE, routing["coarse_out"]

    def _sol_attention(self, q_BHNE, k_BHNE, v_BHNE, logical_n: ttnn.Tensor) -> ttnn.Tensor:
        """Sol-Attn: the pre-pass picks each Q block's exact K blocks; every other block enters the same softmax
        through its pooled K / V."""
        if ttnn.is_trace_capture_active(self.mesh_device):
            raise RuntimeError("Sol-Attn is eager-only: its pre-pass uploads per-request host constants")
        prepass = self.sol_prepass
        geo = getattr(prepass, "geo", None)
        rows = q_BHNE.shape[2]
        if geo is None:
            raise RuntimeError("the transformer's set_sol_request must run before a Sol-Attn forward")
        if geo.rows != rows:
            raise RuntimeError(f"Sol-Attn was prepared for {geo.rows} rows/device, the forward has {rows}")
        length_tensor = self.sol_config.length_tensor
        routed = prepass(
            q_BHNE, k_BHNE, v_BHNE, scale=self.head_dim**-0.5, report_density=self.sol_config.report_density
        )
        out = ttnn.transformer.sparse_ring_sdpa(
            q_BHNE,
            k_BHNE,
            v_BHNE,
            routed["block_mask"],
            routed["pooled_k"],
            routed["pooled_v"],
            persistent_output_buffer_k=self.ccl_manager.get_ag_ping_pong_buffer(
                k_BHNE.shape, 2, self.sp_mesh_axis, dtype=k_BHNE.dtype, capacity=self.kv_gather_capacity
            ),
            persistent_output_buffer_v=self.ccl_manager.get_ag_ping_pong_buffer(
                v_BHNE.shape, 2, self.sp_mesh_axis, dtype=v_BHNE.dtype, capacity=self.kv_gather_capacity
            ),
            # With the length tensor the host length is a placeholder: the padded length keeps it out of the program hash.
            logical_n=rows * self.parallel_config.sequence_parallel.factor if length_tensor else geo.logical_n,
            program_config=ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(*self.sdpa_worker_grid),
                q_chunk_size=SOL_BLOCK,
                k_chunk_size=self.sol_config.k_chunk_for(rows),
            ),
            precision=self.sdpa_precision,
            dim=2,
            multi_device_global_semaphore=self.ccl_manager.get_ag_ping_pong_semaphore(self.sp_mesh_axis),
            num_links=self.ccl_manager.num_links,
            cluster_axis=self.sp_mesh_axis,
            mesh_device=self.mesh_device,
            topology=self.ccl_manager.topology,
            subdevice_id=self.ccl_manager.ccl_sub_device_id,
            ccl_core_grid_offset=(self.sdpa_worker_grid[0], 0),
            use_column_major_ccl=True,
            block_size=SOL_BLOCK,
            logical_n_tensor=logical_n if length_tensor else None,
        )
        for t in routed.values():
            ttnn.deallocate(t)
        return out

    def _ring_attention(self, q_BHNE, k_BHNE, v_BHNE, logical_n: ttnn.Tensor) -> ttnn.Tensor:
        """Dense ring attention: the exp ring op on the Blackhole Ring it serves, else the ring joint op. The op
        chooses the chunk sizes. The packed sequence is one attention document and logical_n masks the pad tail, so
        no mask."""
        if self.use_exp_ring_sdpa:
            spatial_BHNE, _prompt, _lse = ttnn.transformer.exp_ring_joint_scaled_dot_product_attention(
                q_BHNE,
                k_BHNE,
                v_BHNE,
                self.dummy_joint_input,
                self.dummy_joint_input,
                self.dummy_joint_input,
                persistent_output_buffer_k=self.ccl_manager.get_ag_ping_pong_buffer(
                    k_BHNE.shape, 2, self.sp_mesh_axis, dtype=k_BHNE.dtype, capacity=self.kv_gather_capacity
                ),
                persistent_output_buffer_v=self.ccl_manager.get_ag_ping_pong_buffer(
                    v_BHNE.shape, 2, self.sp_mesh_axis, dtype=v_BHNE.dtype, capacity=self.kv_gather_capacity
                ),
                joint_strategy="rear",
                logical_n=logical_n,
                program_config=self.sdpa_program_config,
                precision=self.sdpa_precision,
                dim=2,
                multi_device_global_semaphore=self.ccl_manager.get_exp_ring_ping_pong_semaphore(self.sp_mesh_axis),
                num_links=self.ccl_manager.num_links,
                cluster_axis=self.sp_mesh_axis,
                mesh_device=self.mesh_device,
                topology=self.ccl_manager.topology,
                subdevice_id=self.ccl_manager.ccl_sub_device_id,
                num_workers_per_link=5,
                num_buffers_per_channel=32,
            )
            return spatial_BHNE
        spatial_BHNE, _prompt, _lse = ttnn.transformer.ring_joint_scaled_dot_product_attention(
            input_tensor_q=q_BHNE,
            input_tensor_k=k_BHNE,
            input_tensor_v=v_BHNE,
            joint_tensor_q=self.dummy_joint_input,
            joint_tensor_k=self.dummy_joint_input,
            joint_tensor_v=self.dummy_joint_input,
            persistent_output_buffer_k=self.ccl_manager.get_ag_ping_pong_buffer(
                k_BHNE.shape, 2, self.sp_mesh_axis, dtype=k_BHNE.dtype, capacity=self.kv_gather_capacity
            ),
            persistent_output_buffer_v=self.ccl_manager.get_ag_ping_pong_buffer(
                v_BHNE.shape, 2, self.sp_mesh_axis, dtype=v_BHNE.dtype, capacity=self.kv_gather_capacity
            ),
            joint_strategy="rear",
            logical_n=logical_n,
            program_config=self.ring_sdpa_program_config,
            precision=self.sdpa_precision,
            dim=2,
            multi_device_global_semaphore=self.ccl_manager.get_ag_ping_pong_semaphore(self.sp_mesh_axis),
            num_links=self.ccl_manager.num_links,
            cluster_axis=self.sp_mesh_axis,
            mesh_device=self.mesh_device,
            topology=self.ccl_manager.topology,
            subdevice_id=self.ccl_manager.ccl_sub_device_id,
            ccl_core_grid_offset=(self.sdpa_worker_grid[0], 0),
            use_column_major_ccl=True,
            dynamic_local_n=self.dynamic_length,
        )
        return spatial_BHNE

    def _local_attention(self, q_BHNE, k_BHNE, v_BHNE, cu_window_seqlens: ttnn.Tensor | None) -> ttnn.Tensor:
        """Plain SDPA over a sequence every device holds whole (the token refiner)."""
        return ttnn.transformer.scaled_dot_product_attention(
            q_BHNE,
            k_BHNE,
            v_BHNE,
            cu_window_seqlens=cu_window_seqlens,
            is_causal=False,
            program_config=self.sdpa_program_config,
            precision=self.sdpa_precision,
        )

    def _agmm_kwargs(self, pins: dict | None, k: int, n: int, x: ttnn.Tensor) -> dict:
        """The fused all-gather matmul's blocking and compute kwargs at `x`'s per-device rows (class pin or swept
        table); only the compute config on the unfused path, whose matmul overruns L1 with the swept blockings at
        long sequence lengths."""
        if not self.use_fused_agmm:
            return {"compute_kernel_config": self.mm_compute_kernel_config}
        return agmm_kwargs(pins, k, n, x.padded_shape[-2], self.mm_compute_kernel_config)
