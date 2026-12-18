# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""DFlash drafter prefill module.

Front-loads the DFlash drafter's *context* KV cache during the verifier (DeepSeek/Kimi MLA)
prefill. Runs ONLY the drafter's KV-processing path — "MM, norm, ROPE, kv-update" — and skips
q_proj / SDPA / o_proj / MLP (attention + feedforward), which are decode-only.

The FC context projection is decomposed across target layers because
``Linear(concat[h_1..h_6]) == sum_i fc_slice_i @ h_i`` — so it accumulates as the verifier streams
its layers.

SHARDING (sequence-parallel):
  * hidden is TP-sharded on the verifier residual stream -> the FC tap is row-parallel with a fused TP reduce-scatter.
  * k_proj/v_proj are column-parallel: KV heads are split across the TP axis (kv_heads/tp per device) —
    num_kv_heads=8, head_dim=128.
  * the sequence is SP-sharded — each SP chip builds + holds ONLY its cache_seq/sp tokens (separate GQA
    K/V caches, SP-sharded on seq + TP-sharded on kv-head); the caller feeds SP-sharded seq (NO SP-gather).
    The drafter KV-build is token-parallel (no cross-seq op), so only the RoPE table is SP-sharded
    (absolute positions). Decode/migration-aligned, ~sp_factor× less work.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Optional, Tuple, Union

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_drafter_config import DFlashDrafterConfig
from models.demos.deepseek_v3_d_p.tt.dflash_prefill.utils import build_drafter_rope_hf_config, validate_drafter_weights
from models.demos.deepseek_v3_d_p.tt.mla.rope import RotarySetup, interleaved_to_halfsplit_perm
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm, _supports_high_bw_all_gather
from models.demos.deepseek_v3_d_p.utils.weight_cache_dump import weight_cache_dump_mode

WEIGHT_DTYPE = ttnn.bfloat8_b  # fc / k_proj / v_proj projection weights
NORM_WEIGHT_DTYPE = ttnn.bfloat16  # k_norm RMSNorm weight


class TtDFlashDrafter:
    # safetensors key templates for the 20-tensor prefill subset.
    _K_PROJ = "layers.{i}.self_attn.k_proj.weight"
    _V_PROJ = "layers.{i}.self_attn.v_proj.weight"
    _K_NORM = "layers.{i}.self_attn.k_norm.weight"

    def __init__(
        self,
        mesh_device: ttnn.MeshDevice,
        config: DFlashDrafterConfig,
        state_dict: Optional[dict] = None,
        *,
        sp_axis: int = 0,
        tp_axis: int = 1,
        max_seq_len: Optional[int] = None,
        chunk_size: Optional[int] = None,
        num_links: int = 1,
        topology: Union[ttnn.Topology, Tuple[ttnn.Topology, ttnn.Topology]] = ttnn.Topology.Linear,
        owned_target_layer_ids: Optional[tuple] = None,
        build_kv_tail: bool = True,
        weight_cache_path: Optional[Path] = None,
    ):
        self.mesh_device = mesh_device
        self.config = config
        self.sp_axis = sp_axis
        self.tp_axis = tp_axis
        self.tp_factor = mesh_device.shape[tp_axis]
        self.sp_factor = mesh_device.shape[sp_axis]
        self.num_links = num_links
        self.weight_cache_path = Path(weight_cache_path) if weight_cache_path is not None else None
        # The tap and distributed norm use the TP topology. The SP gather resolves its own axis.
        self.topology = topology[tp_axis] if isinstance(topology, tuple) else topology
        # Pipeline distribution: each rank taps only the target layers it owns (default = ALL, for single-rank),
        # and only the KV-tail rank (build_kv_tail) builds hidden_norm + the per-draft-layer k/v tail.
        self.owned_target_layer_ids = (
            tuple(owned_target_layer_ids) if owned_target_layer_ids is not None else tuple(config.target_layer_ids)
        )
        self._owned_set = set(self.owned_target_layer_ids)
        assert self._owned_set <= set(config.target_layer_ids), (
            f"owned_target_layer_ids {self.owned_target_layer_ids} must be a subset of "
            f"config.target_layer_ids {tuple(config.target_layer_ids)}"
        )
        self.build_kv_tail = build_kv_tail
        # Global positions span max_seq_len, including for drafters with a shorter physical cache.
        self.cache_seq = max_seq_len if max_seq_len is not None else config.context_len
        self.chunk_size = chunk_size

        assert (
            self.cache_seq % self.sp_factor == 0
        ), f"seq-parallel needs cache_seq {self.cache_seq} divisible by sp {self.sp_factor}"

        self._validate_tail_geometry()

        self.default_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )
        # matmul_reduce_scatter_prefill takes a ComputeConfigDescriptor, not a ComputeKernelConfig.
        self._fused_tap_compute_config = ttnn.ComputeConfigDescriptor(
            math_fidelity=self.default_compute_kernel_config.math_fidelity
        )

        if self.build_kv_tail and config.rope_convention != "interleaved":
            raise NotImplementedError(
                f"rope_convention={config.rope_convention!r} is not supported for DFlash: use 'interleaved'"
            )
        if state_dict is None and self.weight_cache_path is not None:
            if not self.check_cache_complete(
                self.weight_cache_path,
                config,
                owned_target_layer_ids=self.owned_target_layer_ids,
                build_kv_tail=self.build_kv_tail,
                tp_factor=self.tp_factor,
                tp_axis=self.tp_axis,
            ):
                raise FileNotFoundError(f"Incomplete drafter cache at {self.weight_cache_path}")
            # Shape-only tensors have no storage to serialize if a file disappears during the load.
            with ttnn.as_tensor_cache_repair(False):
                self._load_weights(None)
        else:
            self._load_weights(state_dict or {})
        self._rope: Optional[dict] = None
        if self.build_kv_tail:
            assert self.chunk_size is not None, "chunk_size is required to build the drafter rope table (KV-tail rank)"
            hf = build_drafter_rope_hf_config(self.config, max_seq_len=self.cache_seq)
            self._rope = RotarySetup(hf, self.mesh_device, sp_axis=self.sp_axis).get_rope_tensors_indexed(
                cache_seq_len_global=self.cache_seq,
                chunk_size_global=self.chunk_size,
                tail_slack=True,
            )
        # K/V caches are owned by the CALLER (see allocate_dflash_kv_cache) and passed into
        # forward() — the drafter does not hold them, mirroring the MLA prefill model's kvpe_cache.
        self._reduced_accum: Optional[ttnn.Tensor] = None  # running TP-reduced FC sum [1,1,seq,H/tp]
        # Scratch for the non-first tap's matmul. Both this and _reduced_accum are allocated ONCE (on the
        # first tap, which happens during the runtime's pre-capture warmup) and then written in place, so a
        # trace capture of the verifier forward records no allocation, no deallocate and no shape change.
        self._tap_scratch: Optional[ttnn.Tensor] = None
        # The lowest target layer this rank owns. Taps fire in ascending layer order within a forward, so
        # this one OVERWRITES the accumulator and the rest add into it: that removes the per-chunk reset
        # (nothing to zero) and makes the op sequence identical on every chunk, which is what a captured
        # program requires. Constant per rank, so the branch below is decided at build time, not per call.
        self._first_owned_id: Optional[int] = min(self._owned_set) if self._owned_set else None
        # Partial forwarded from upstream pipeline ranks (import_partial), already reduce_scattered to
        # [1,1,seq,H/tp]; summed into this rank's finalized partial. None on rank 0 / single-rank.
        self._running_sharded: Optional[ttnn.Tensor] = None
        # False when _running_sharded is the caller's persistent buffer (import_partial(owned=False)).
        self._running_owned = True
        # Persistent DRAM scratch for high_bw_all_gather of target_hidden [1,1,seq,H]; allocated once during
        # pre-capture warmup and reused across forwards so traced replays stay allocation-free.
        self._target_hidden_gathered: Optional[ttnn.Tensor] = None
        self._target_hidden_from_scratch = False

    # ------------------------------------------------------------------ setup
    def _validate_tail_geometry(self) -> None:
        """Attention-mode-specific shape checks, run before any weight is loaded. GQA splits its kv-heads
        across TP (column-parallel k/v_proj)."""
        assert self.config.is_mla is False, "TtDFlashDrafter is the GQA drafter; use TtDFlashMlaDrafter for MLA"
        assert (
            self.config.num_key_value_heads % self.tp_factor == 0
        ), f"num_kv_heads {self.config.num_key_value_heads} must be divisible by tp {self.tp_factor}"
        self.kv_heads_local = self.config.num_key_value_heads // self.tp_factor

    def _mesh_mappers(self):
        """Row-parallel (shard tensor dim 0 on TP) and column-parallel (shard tensor dim 1 on TP)
        2D-weight mappers, replicating on the SP axis.
        """
        row = [None, None]
        row[self.tp_axis] = 0  # shard the contraction (input) dim across TP
        col = [None, None]
        col[self.tp_axis] = 1  # shard the output dim across TP
        col[self.sp_axis] = None
        mapper_row = ttnn.ShardTensor2dMesh(self.mesh_device, mesh_shape=tuple(self.mesh_device.shape), dims=row)
        mapper_col = ttnn.ShardTensor2dMesh(self.mesh_device, mesh_shape=tuple(self.mesh_device.shape), dims=col)
        return mapper_row, mapper_col

    def _cache_name(self, name: str) -> Optional[str]:
        return str(self.weight_cache_path / f"dflash.{name}") if self.weight_cache_path is not None else None

    @staticmethod
    def _cache_file(cache_path: Path, name: str, dtype: ttnn.DataType, layout: ttnn.Layout) -> Path:
        return cache_path / f"dflash.{name}_dtype_{dtype.name}_layout_{layout.name}.tensorbin"

    @classmethod
    def _fc_cache_key(cls, target_layer_idx: int, tp_factor: int, tp_axis: int) -> str:
        return f"fc_slice.target_{target_layer_idx}.tp{tp_factor}.tpaxis{tp_axis}"

    @classmethod
    def _tail_cache_files(cls, cache_path: Path, config: DFlashDrafterConfig) -> list[Path]:
        files: list[Path] = []
        for i in range(config.num_hidden_layers):
            files.append(cls._cache_file(cache_path, f"layer_{i}.k_proj", WEIGHT_DTYPE, ttnn.TILE_LAYOUT))
            files.append(cls._cache_file(cache_path, f"layer_{i}.v_proj", WEIGHT_DTYPE, ttnn.TILE_LAYOUT))
            files.append(cls._cache_file(cache_path, f"layer_{i}.k_norm", NORM_WEIGHT_DTYPE, ttnn.ROW_MAJOR_LAYOUT))
        return files

    @classmethod
    def check_cache_complete(
        cls,
        cache_path: Path,
        config: DFlashDrafterConfig,
        *,
        owned_target_layer_ids: tuple,
        build_kv_tail: bool,
        tp_factor: int,
        tp_axis: int,
    ) -> bool:
        """Whether every drafter weight this rank loads is already present in ``cache_path``."""
        cache_path = Path(cache_path)
        if not cache_path.is_dir():
            return False
        for target_id in owned_target_layer_ids:
            if not cls._cache_file(
                cache_path, cls._fc_cache_key(target_id, tp_factor, tp_axis), WEIGHT_DTYPE, ttnn.TILE_LAYOUT
            ).is_file():
                return False
        if not build_kv_tail:
            return True
        hidden = cls._cache_file(cache_path, "hidden_norm_weight", NORM_WEIGHT_DTYPE, ttnn.ROW_MAJOR_LAYOUT)
        return hidden.is_file() and all(p.is_file() for p in cls._tail_cache_files(cache_path, config))

    def _linear_w(self, torch_w: torch.Tensor, mapper, cache_name: Optional[str] = None) -> ttnn.Tensor:
        """HF Linear weight [out, in] -> device [in, out] (what ttnn.linear wants), bf8, DRAM."""
        t = torch_w.transpose(-2, -1).contiguous()
        return ttnn.as_tensor(
            t,
            device=self.mesh_device,
            dtype=WEIGHT_DTYPE,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
            cache_file_name=cache_name,
            cache_dump_mode=weight_cache_dump_mode(),
        )

    def _norm_w(self, torch_w: torch.Tensor, cache_name: Optional[str] = None) -> ttnn.Tensor:
        """RMSNorm weight [dim] -> [1, 1, dim/32, 32] ROW_MAJOR bf16, replicated (matches ttMLA)."""
        t = torch_w.reshape(1, 1, -1, ttnn.TILE_SIZE)
        return ttnn.as_tensor(
            t,
            device=self.mesh_device,
            dtype=NORM_WEIGHT_DTYPE,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            cache_file_name=cache_name,
            cache_dump_mode=weight_cache_dump_mode(),
        )

    def _load_weights(self, state_dict: Optional[dict]):
        cfg = self.config
        if state_dict is not None:
            validate_drafter_weights(state_dict, cfg, self.owned_target_layer_ids, self.build_kv_tail)
        H = cfg.hidden_size
        mapper_row, _ = self._mesh_mappers()
        _linear_w = self._linear_w

        # FC context projection, one row-parallel block per target layer: fc(concat[h_1..h_n]) == Σ_i fc_slice_i
        # @ h_i, so it accumulates at tap time. Build only this rank's owned blocks (columns keyed by target id).
        all_targets = list(cfg.target_layer_ids)
        fc_full = state_dict.get("fc.weight") if state_dict is not None else None
        self.fc_slices = {}  # global_layer_idx -> device tensor [H(in), H(out)]
        for global_idx in self.owned_target_layer_ids:
            if fc_full is not None:
                pos = all_targets.index(global_idx)  # this layer's column block within the full fc
                sl = fc_full[:, pos * H : (pos + 1) * H]  # [H(out), H(in)]
            else:
                sl = torch.empty(H, H, device="meta")
            cache_name = self._cache_name(self._fc_cache_key(global_idx, self.tp_factor, self.tp_axis))
            self.fc_slices[global_idx] = _linear_w(sl, mapper_row, cache_name=cache_name)

        # The tail (hidden_norm + per-draft-layer k/v/norm/rope) runs ONLY on the build_kv_tail rank; non-tail
        # ranks accumulate + forward the FC partial and skip materializing these tensors.
        if not self.build_kv_tail:
            self.hidden_norm = None
            self._clear_tail_weights()
            return

        # hidden_norm spans the full H=7168 → it MUST be the DISTRIBUTED (TP-sharded) norm, exactly
        # like the model's attn_norm/ffn_norm. A plain ttnn.rms_norm over the replicated 7168 forces
        # one core to hold 7168-wide (224-tile) CBs and overflows L1. cluster_axis=tp_axis matches the
        # H/tp shard it consumes (see tap(): fused reduce-scatter; forward(): norm -> all_gather).
        hidden_norm_w = state_dict["hidden_norm.weight"] if state_dict is not None else torch.empty(H, device="meta")
        self.hidden_norm = TtDistributedRmsNorm(
            mesh_device=self.mesh_device,
            emb_dim=cfg.hidden_size,
            epsilon=cfg.rms_norm_eps,
            torch_weight=hidden_norm_w,
            cluster_axis=self.tp_axis,
            num_links=self.num_links,
            topology=self.topology,
            weight_cache_path=self.weight_cache_path,
            cache_name_prefix="dflash.hidden_norm" if self.weight_cache_path is not None else None,
        )
        self._load_tail_weights(state_dict)

    def _clear_tail_weights(self) -> None:
        """Non-tail ranks hold no per-draft-layer tensors."""
        self.k_proj, self.v_proj, self.k_norm = [], [], []

    def _load_tail_weights(self, state_dict: Optional[dict]) -> None:
        """Per-draft-layer GQA tail: k/v proj column-parallel (KV heads split across TP), k_norm replicated."""
        cfg = self.config
        H, kv_dim, D = cfg.hidden_size, cfg.kv_dim, cfg.head_dim
        _, mapper_col = self._mesh_mappers()
        _linear_w, _norm_w = self._linear_w, self._norm_w
        src = torch.argsort(interleaved_to_halfsplit_perm(D))  # [0, 64, 1, 65, ...] for head_dim=128

        # Per draft layer: k/v proj column-parallel (KV heads split across TP), per-head k_norm replicated.
        self.k_proj, self.v_proj, self.k_norm = [], [], []
        for i in range(cfg.num_hidden_layers):
            k_key, v_key, n_key = self._K_PROJ.format(i=i), self._V_PROJ.format(i=i), self._K_NORM.format(i=i)
            if state_dict is not None:
                kw = state_dict[k_key]  # [kv_dim, H]; output rows are per-head head_dim blocks
                vw = state_dict[v_key]
                kn = state_dict[n_key]  # [head_dim], shared across heads, applied before rope
                # kw'[h*D + j, :] = kw[h*D + src[j], :] for every head h; kn'[j] = kn[src[j]].
                kw = kw.view(cfg.num_key_value_heads, D, H)[:, src, :].reshape(kv_dim, H).contiguous()
                kn = kn[src].contiguous()
                if cfg.is_dspark:
                    # DSpark's yarn scales cos/sin by this but mla/rope.py's tables don't; RoPE is linear, so it folds
                    # exactly into the gain.
                    dspark_attention_factor = 0.1 * math.log(cfg.rope_factor) + 1.0
                    kn = kn * dspark_attention_factor
            else:
                kw = torch.empty(kv_dim, H, device="meta")
                vw = torch.empty(kv_dim, H, device="meta")
                kn = torch.empty(D, device="meta")
            self.k_proj.append(_linear_w(kw, mapper_col, cache_name=self._cache_name(f"layer_{i}.k_proj")))
            self.v_proj.append(_linear_w(vw, mapper_col, cache_name=self._cache_name(f"layer_{i}.v_proj")))
            self.k_norm.append(_norm_w(kn, cache_name=self._cache_name(f"layer_{i}.k_norm")))
        assert kv_dim == cfg.num_key_value_heads * D

    def reset(self):
        """Clear the FC accumulator + any imported upstream partial — call at the start of each prefill
        sequence/chunk."""
        # _reduced_accum is deliberately NOT freed or nulled: it is the persistent tap accumulator, and
        # the next chunk's first owned tap overwrites it wholesale. Freeing it here would reintroduce a
        # per-chunk allocation, which is exactly what a trace capture of the verifier forward cannot have.
        if self._running_sharded is not None and self._running_owned:
            ttnn.deallocate(self._running_sharded)
        self._running_sharded = None

    def is_target_layer(self, global_layer_idx: int) -> bool:
        return global_layer_idx in self.config.target_layer_ids

    def tap(self, hidden_states: ttnn.Tensor, global_layer_idx: int) -> None:
        """FC context tap at a verifier target layer. ``hidden_states`` is the residual-stream output
        [1, 1, seq, hidden/tp], TP-sharded on hidden and SP-sharded on seq (each chip taps only its own
        slice — NO SP-gather).

        Streams the FC-slice matmul with the cross-TP reduce-scatter fused in, and accumulates the reduced
        [1,1,seq,H/tp] shards (scatter-then-sum == sum-then-scatter up to rounding).
        The caller RETAINS ownership of ``hidden_states`` — this only reads it for the matmul (does not
        store or free it). Silently skips a target layer this rank does not own (its fc block lives on
        another pipeline rank)."""
        if global_layer_idx not in self._owned_set:
            return
        first = global_layer_idx == self._first_owned_id
        if self._reduced_accum is None:
            # First tap ever: let ttnn size the buffer, then keep it forever. This runs during the
            # runtime's warmup forward, BEFORE any trace capture, so the allocation is never recorded.
            self._reduced_accum = self._tap_matmul(hidden_states, global_layer_idx)
            return
        if first:
            # Overwrite: this is chunk N's first contribution, so the previous chunk's sum must not leak in.
            self._tap_matmul(hidden_states, global_layer_idx, out=self._reduced_accum)
            return
        if self._tap_scratch is None:
            self._tap_scratch = self._tap_matmul(hidden_states, global_layer_idx)
        else:
            self._tap_matmul(hidden_states, global_layer_idx, out=self._tap_scratch)
        ttnn.add(self._reduced_accum, self._tap_scratch, output_tensor=self._reduced_accum)

    def _tap_matmul(self, hidden_states: ttnn.Tensor, global_layer_idx: int, out: Optional[ttnn.Tensor] = None):
        """``hidden_states @ fc_slice``, summed across TP and scattered on hidden: [1,1,seq,H/tp] (full H when
        tp==1). Under TP the reduce-scatter is fused into the matmul, whose semaphores and mailbox are the mesh's
        (already made by MLA and KDA, in L1_SMALL), so the drafter adds no persistent regular-L1 buffers; a
        standalone reduce_scatter would create four regular-L1 semaphores below ring_mla's static circular buffers."""
        weight = self.fc_slices[global_layer_idx]
        if self.tp_factor > 1:
            return ttnn.experimental.matmul_reduce_scatter_prefill(
                hidden_states,
                weight,
                cluster_axis=self.tp_axis,
                scatter_dim=-1,
                topology=self.topology,
                num_links=min(self.num_links, 2),  # the fused op supports 1 or 2 links
                compute_kernel_config=self._fused_tap_compute_config,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                output_tensor=out,
            )
        return ttnn.linear(
            hidden_states,
            weight,
            compute_kernel_config=self.default_compute_kernel_config,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            optional_output_tensor=out,
        )

    def import_partial(self, sharded: ttnn.Tensor, *, owned: bool = True) -> None:
        """Seed the running partial with the upstream rank's finalized sharded partial [1,1,seq,H/tp]
        (from its export_partial). Non-first pipeline ranks call this once per chunk, before the tap phase.
        ``owned=False``: a caller-owned persistent buffer, read but never freed (traced path)."""
        assert self._running_sharded is None, "import_partial called twice without reset()"
        self._running_sharded = sharded
        self._running_owned = owned

    def _finalize_sharded_partial(self, *, in_place: bool = False) -> Tuple[ttnn.Tensor, bool]:
        """Add any partial forwarded from upstream ranks to this rank's accumulated, already TP-reduced FC
        shard [1,1,seq,H/tp]. Correct by linearity: Σ_r reduce_scatter(A_r) == reduce_scatter(Σ_r A_r).
        Returns ``(tensor, caller_owns)``.

        When ``in_place=True``, writes the sum into ``self._reduced_accum`` (or passes through a persistent
        ``_running_sharded`` on 0-tap ranks) with zero allocation and zero clone; the caller must NOT
        deallocate the returned tensor when ``caller_owns`` is False."""
        if self._reduced_accum is None:
            # This rank owns no target layer this chunk — pass the upstream partial straight through.
            assert self._running_sharded is not None, "_finalize: this rank neither tapped nor imported a partial"
            if in_place:
                out, owned = self._running_sharded, self._running_owned
            else:
                out = self._running_sharded if self._running_owned else ttnn.clone(self._running_sharded)
                owned = True
            self._running_sharded = None
            return out, owned
        # PERSISTENT: _reduced_accum is allocated once and rewritten in place by tap(), so it is neither
        # nulled nor deallocated here. The next chunk's first owned tap overwrites it, which is what
        # replaces the old per-chunk reset -- and what lets the verifier forward be trace-captured.
        if self._running_sharded is None:
            if in_place:
                return self._reduced_accum, False
            return ttnn.clone(self._reduced_accum), True
        if in_place:
            ttnn.add(self._reduced_accum, self._running_sharded, output_tensor=self._reduced_accum)
            if self._running_owned:
                ttnn.deallocate(self._running_sharded)
            self._running_sharded = None
            return self._reduced_accum, False
        reduced = ttnn.add(self._reduced_accum, self._running_sharded)  # += upstream ranks' partial (same layout)
        if self._running_owned:
            ttnn.deallocate(self._running_sharded)
        self._running_sharded = None
        return reduced, True

    def export_partial(self, *, in_place: bool = False) -> ttnn.Tensor:
        """Non-tail ranks: return this rank's finalized sharded partial [1,1,seq,H/tp] to forward to the
        next pipeline rank. With ``in_place=True`` (traced separate-segment D2D send), reuses the persistent
        accumulator or imported buffer directly with zero allocation and zero clone; otherwise returns a
        caller-owned tensor."""
        out, _ = self._finalize_sharded_partial(in_place=in_place)
        return out

    def _split_heads(self, proj: ttnn.Tensor) -> ttnn.Tensor:
        """[1, 1, seq, kv_heads_local*head_dim] -> [1, kv_heads_local, seq, head_dim].

        num_kv_heads=0 selects the single-tensor "Q-path" reshape (take the first output);
        transpose_k_heads=False keeps [.., heads, seq, head_dim] (NOT the QKᵀ transpose).
        head_dim + seq are inferred from the tensor width/shape.
        """
        heads, _, _ = ttnn.experimental.nlp_create_qkv_heads(
            proj,
            num_heads=self.kv_heads_local,
            num_kv_heads=0,
            transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return heads

    def forward(
        self,
        k_cache: ttnn.Tensor,
        v_cache: ttnn.Tensor,
        kv_actual_global: int = 0,
        *,
        slot_idx: int = 0,
        actual_end: Optional[int] = None,
        d2h_service=None,
        metadata_msg: Optional[ttnn.Tensor] = None,
        on_layer_complete: Optional[Callable[[int], None]] = None,
        layer_ack_base: int = 0,
        metadata: Optional[tuple] = None,
        trace_controller=None,
    ) -> None:
        """Finalize into the caller-owned ``k_cache``/``v_cache`` (allocate via
        ``allocate_dflash_kv_cache``): consume the accumulated TP-reduced FC shard,
        hidden_norm, then per draft layer project/norm/rope K and project V, writing each into its cache
        slot. The caches are passed in (not owned by the drafter) so the runner drives their lifecycle +
        dtype, exactly like the MLA prefill model takes ``kvpe_cache`` in ``forward()``.

        ``kv_actual_global`` is the chunk's absolute KV offset in **GLOBAL** tokens (the same unit and the
        same argument the MLA path passes to ``update_padded_kv_cache``; cf. ``mla.py``'s chunked-prefill
        write), so chunk c of a sequence passes ``c * chunk_global`` and a multi-turn resume passes the
        reused prefix length. It must be tile-aligned — align DOWN to the previous 32 and replay the ≤31
        dropped tokens rather than rounding up, since sub-tile offsets are rejected outright and the kernel's
        tile-granular staircase and the host mirror disagree off-tile.

        ``slot_idx`` selects which user's cache slot to fill; the cache is user-major
        (``slot_idx * num_hidden_layers + layer_idx``), as ``allocate_dflash_kv_cache`` lays it out.

        ``actual_end`` is the end of the chunk's real tokens: given it, the writes skip the padded tail,
        so only the real tokens have to fit (the same clamp the verifier's KVPE write uses).

        ``d2h_service`` / ``metadata_msg`` / ``on_layer_complete`` carry the per-draft-layer migration ack,
        mirroring the verifier block's two ack paths (cf. ``tt_prefill_block.forward``): a device op on the
        same CQ right after the layer's cache writes, or a host callback that needs an explicit flush first.
        Without them a consumer acting on the verifier's last ack would migrate draft chunks this chunk has
        not written, since these writes land after the verifier's forward returns.

        ``layer_ack_base`` is the global layer id this drafter's layer 0 acks as, i.e. the verifier's total
        layer count (draft layer i -> global ``layer_ack_base + i``). Used by the host-callback path only;
        the device path labels records by position (``LayerAckService``) and checks the record's identity.

        ``metadata``: (slot_id, actual_start, actual_end) device tensors, replacing the host scalars for
        tracing. ``trace_controller`` routes the host-callback ack via ``layer_ack``.

        The taps for this chunk need NOT be seq-contiguous: token ids entering the transformer are already
        block-cyclic-gathered, so each chip's tap slice is exactly the rows its cache shard will hold, and
        the interleaved indexed rope op derives each chip's shard offset on-device from the whole-cache table
        built once in ``__init__``."""
        self._check_forward_args(d2h_service, metadata_msg)
        cfg = self.config
        # Sanity-check the un-sharded cache dims (layer/head_dim are not seq/SP-sharded, so .shape is
        # unambiguous here); the seq (dim 2) capacity is checked in GLOBAL tokens below.
        # dim0 is num_users * num_hidden_layers (user-major), so derive the slot count from it.
        for name, cache in (("k", k_cache), ("v", v_cache)):
            assert cache.shape[0] % cfg.num_hidden_layers == 0, (
                f"{name}_cache batch dim {cache.shape[0]} is not a multiple of num_hidden_layers "
                f"{cfg.num_hidden_layers} (allocate with allocate_dflash_kv_cache)"
            )
        num_slots = k_cache.shape[0] // cfg.num_hidden_layers
        assert (
            v_cache.shape[0] // cfg.num_hidden_layers == num_slots
        ), f"k/v caches disagree on slot count ({num_slots} vs {v_cache.shape[0] // cfg.num_hidden_layers})"
        assert metadata is not None or 0 <= slot_idx < num_slots, f"slot_idx {slot_idx} out of range [0, {num_slots})"
        assert (
            k_cache.shape[-1] == cfg.head_dim and v_cache.shape[-1] == cfg.head_dim
        ), f"kv cache head_dim {k_cache.shape[-1]}/{v_cache.shape[-1]} != {cfg.head_dim}"
        target_hidden = self._context_feature(kv_actual_global, actual_end=actual_end, metadata=metadata)

        for i in range(cfg.num_hidden_layers):
            k = ttnn.linear(
                target_hidden,
                self.k_proj[i],
                compute_kernel_config=self.default_compute_kernel_config,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            v = ttnn.linear(
                target_hidden,
                self.v_proj[i],
                compute_kernel_config=self.default_compute_kernel_config,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            k = self._split_heads(k)  # [1, kvh_local, seq, head_dim]
            v = self._split_heads(v)
            k = ttnn.rms_norm(
                k,
                weight=self.k_norm[i],
                epsilon=cfg.rms_norm_eps,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=self.default_compute_kernel_config,
            )
            k = self._rope_indexed(k, kv_actual_global, metadata)
            # The cache is bf8 (align w/ the decode KV cache) while k/v leave the projections in bf16;
            # update_padded_kv_cache FATALs unless cache and input dtypes match exactly, so typecast down
            # first — TILE both sides, so no relayout (mirrors MLA _to_cache_format). Keyed off *_cache.dtype
            # so a bf16-cache caller (override) still works.
            if k.dtype != k_cache.dtype:
                k_cast = ttnn.typecast(k, k_cache.dtype)
                ttnn.deallocate(k)
                k = k_cast
            if v.dtype != v_cache.dtype:
                v_cast = ttnn.typecast(v, v_cache.dtype)
                ttnn.deallocate(v)
                v = v_cast
            # Write this chunk into slot `slot_idx`, draft layer `i` (see _write_cache).
            for cache, tensor in ((k_cache, k), (v_cache, v)):
                self._write_cache(cache, tensor, i, slot_idx, kv_actual_global, actual_end, metadata)
            ttnn.deallocate(k)
            ttnn.deallocate(v)
            # Ack AFTER both caches are written, so one ack means draft layer i is complete for K and V.
            self._ack_layer(i, d2h_service, metadata_msg, on_layer_complete, layer_ack_base, trace_controller)
        self._release_context_feature(target_hidden)

    # ------------------------------------------------------------------ shared finalize helpers
    def _check_forward_args(self, d2h_service, metadata_msg) -> None:
        assert self.build_kv_tail, (
            "forward() on a non-tail drafter (build_kv_tail=False); non-tail ranks forward the partial "
            "via export_partial instead"
        )
        assert d2h_service is None or metadata_msg is not None, "metadata_msg required when d2h_service is set"

    def _gather_with_scratch(self, tensor, *, dim: int, axis: int, scratch):
        """Return the gathered tensor and its persistent buffer (None for a transient result)."""
        if not _supports_high_bw_all_gather(tensor, axis):
            if scratch is not None:
                ttnn.deallocate(scratch)
            return ttnn.all_gather(tensor, dim=dim, cluster_axis=axis), None

        shape = list(tensor.shape)
        shape[dim] *= self.mesh_device.shape[axis]
        if (
            scratch is None
            or list(scratch.shape) != shape
            or scratch.dtype != tensor.dtype
            or scratch.layout != tensor.layout
        ):
            if scratch is not None:
                ttnn.deallocate(scratch)
            scratch = ttnn.empty(
                shape,
                dtype=tensor.dtype,
                layout=tensor.layout,
                device=self.mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        gathered = ttnn.experimental.high_bw_all_gather(
            tensor, dim=dim, cluster_axis=axis, output_tensor=scratch, num_links=self.num_links
        )
        return gathered, scratch

    def _context_feature(
        self, kv_actual_global: int, *, actual_end: Optional[int], metadata: Optional[tuple], partial=None
    ) -> ttnn.Tensor:
        """The drafter's context feature ``hidden_norm(fc(concat taps))`` for this chunk, replicated on TP
        ``[1, 1, seq_local, H]``. Consumes the FC accumulator (and any imported upstream partial) and checks
        the chunk's offset/extent against the cache depth and the rope table. Shared by every attention mode:
        the context feature is what both the GQA k/v_proj and MLA's kv_a_proj_with_mqa read."""
        # Combine this rank's accumulated FC partials across TP and add any upstream partial in place.
        if partial is None:
            reduced, reduced_owned = self._finalize_sharded_partial(in_place=True)
        else:
            # A packed forward has already combined the ranks and owns this chunk's slice.
            reduced, reduced_owned = partial, True
        seq = reduced.shape[2]  # PER-CHIP seq (dim2, unchanged by the hidden scatter) == chunk_local
        chunk_global = seq * self.sp_factor
        # Mirror the MLA chunked-prefill write's guards (cf. mla.py). NOTE the units: kv_actual_global and
        # cache_seq are GLOBAL token counts while `seq` is per-chip — comparing a global offset against a
        # per-chip capacity is an sp_factor-sized error that shows up as a spurious capacity failure.
        assert chunk_global % (ttnn.TILE_SIZE * self.sp_factor) == 0, (
            f"chunk_global ({chunk_global}) must be a multiple of TILE_SIZE * sp "
            f"({ttnn.TILE_SIZE * self.sp_factor})"
        )
        if metadata is None:
            assert (
                kv_actual_global % ttnn.TILE_SIZE == 0
            ), f"kv_actual_global ({kv_actual_global}) must be tile-aligned (a multiple of {ttnn.TILE_SIZE})"
            # With actual_end the writes are clamped to the real tokens, so that is what must fit.
            write_end = (
                -(-actual_end // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
                if actual_end is not None
                else kv_actual_global + chunk_global
            )
            assert write_end <= self.cache_seq, (
                f"this chunk writes up to {write_end} (kv_actual_global={kv_actual_global}, "
                f"chunk_global={chunk_global}, actual_end={actual_end}), past the global cache depth "
                f"({self.cache_seq}); construct with a larger max_seq_len (windowing happens at migration)"
            )
            assert actual_end is None or kv_actual_global <= actual_end <= kv_actual_global + chunk_global, (
                f"actual_end ({actual_end}) must lie in this chunk's window "
                f"[{kv_actual_global}, {kv_actual_global + chunk_global}]"
            )
        assert self.cache_seq % chunk_global == 0, (
            f"cache_seq ({self.cache_seq}) must be a whole number of chunk_global ({chunk_global}) blocks; "
            "update_padded_kv_cache tiles the per-user cache block-cyclically in chunk_global-sized blocks, "
            "so a depth that is not a multiple would corrupt the layout"
        )

        # Distributed hidden_norm on the [1,1,seq,H/tp] shard (stats all-gathered internally → correct
        # full-H norm), then gather back to replicated so the column-parallel k/v_proj (or MLA kv_a_proj)
        # sees full H. Use high_bw_all_gather into a persistent DRAM buffer when the tensor topology covers
        # tp_axis (allocation-free under trace), falling back to ttnn.all_gather for 1D-distributed partials.
        target_hidden = self.hidden_norm(reduced)  # [1,1,seq,H/tp] (or full H when tp==1)
        if reduced_owned:
            ttnn.deallocate(reduced)
        self._target_hidden_from_scratch = False
        if self.tp_factor > 1:
            gathered, self._target_hidden_gathered = self._gather_with_scratch(
                target_hidden, dim=3, axis=self.tp_axis, scratch=self._target_hidden_gathered
            )
            self._target_hidden_from_scratch = self._target_hidden_gathered is not None
            ttnn.deallocate(target_hidden)
            target_hidden = gathered  # [1,1,seq,H] replicated on TP

        assert (
            chunk_global == self.chunk_size
        ), f"chunk_global ({chunk_global}) != chunk_size the rope table was built for ({self.chunk_size})"
        return target_hidden

    def _release_context_feature(self, target_hidden: ttnn.Tensor) -> None:
        """Release the tensor returned by ``_context_feature`` unless it aliases persistent scratch."""
        # high_bw_all_gather returns a fresh Python wrapper around self._target_hidden_gathered, so wrapper
        # identity cannot tell them apart; freeing it would drop the persistent buffer before the next chunk.
        if not self._target_hidden_from_scratch:
            ttnn.deallocate(target_hidden)

    def _rope_indexed(self, t: ttnn.Tensor, kv_actual_global: int, metadata: Optional[tuple]) -> ttnn.Tensor:
        """Indexed (block-cyclic, whole-cache table) RoPE for this chunk; the op derives each chip's offset
        on-device from kv_actual_global (host scalar, or metadata[1] on the traced path)."""
        if metadata is not None:
            return ttnn.experimental.deepseek_prefill.rotary_embedding_indexed(
                t,
                self._rope["cos_matrix"],
                self._rope["sin_matrix"],
                self._rope["trans_matrix"],
                metadata[1],  # actual_start = kv_actual_global
                cluster_axis=self.sp_axis,
            )
        return ttnn.experimental.deepseek_prefill.rotary_embedding_indexed(
            t,
            self._rope["cos_matrix"],
            self._rope["sin_matrix"],
            self._rope["trans_matrix"],
            kv_actual_global=kv_actual_global,
            cluster_axis=self.sp_axis,
        )

    def _write_cache(
        self,
        cache: ttnn.Tensor,
        tensor: ttnn.Tensor,
        layer_idx: int,
        slot_idx: int,
        kv_actual_global: int,
        actual_end: Optional[int],
        metadata: Optional[tuple],
        tp_axis: Optional[int] = None,
    ) -> None:
        """Write this chunk into slot ``slot_idx``, draft layer ``layer_idx``. update_padded_kv_cache derives
        each chip's local write offset on-device from kv_actual_global (the same call the MLA chunked-prefill
        path makes) and is mesh-aware, unlike fill_cache_for_user_, whose program factory names out
        mesh_dispatch_coordinate and so cannot express the per-chip staircase at all. ``tp_axis`` (MLA latent
        only): KV dedup, each chip keeps its 1/tp window of the TP-replicated input, as the verifier's KVPE.
        ALWAYS keyword args: the two nanobind overloads order the scalars differently."""
        num_layers = self.config.num_hidden_layers
        if metadata is not None:
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                cache,
                tensor,
                metadata[0],  # slot_idx
                metadata[1],  # kv_actual_global
                layer_idx=layer_idx,
                num_layers=num_layers,
                cluster_axis=self.sp_axis,
                valid_global=metadata[2],  # actual_end
                tp_axis=tp_axis,
            )
        else:
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                cache,
                tensor,
                slot_idx=slot_idx,
                layer_idx=layer_idx,
                num_layers=num_layers,
                kv_actual_global=kv_actual_global,
                cluster_axis=self.sp_axis,
                valid_global=actual_end,
                tp_axis=tp_axis,
            )

    def _ack_layer(
        self, layer_idx: int, d2h_service, metadata_msg, on_layer_complete, layer_ack_base: int, trace_controller
    ) -> None:
        """Per-draft-layer migration ack, fired after that layer's cache writes. Ordering carries the meaning on
        the device path: the record is enqueued on the same CQ behind this layer's writes, and LayerAckService
        numbers records positionally, so these land as global layers layer_ack_base..layer_ack_base +
        num_hidden_layers - 1 behind the verifier's own acks."""
        if d2h_service is not None:
            ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(d2h_service, metadata=metadata_msg)
        elif on_layer_complete is not None:
            # The controller splits the capture at the ack, like kv_ack.zero_pad_and_ack.
            if trace_controller is not None and trace_controller.has_layer_ack():
                trace_controller.layer_ack(layer_ack_base + layer_idx)
            else:
                ttnn.synchronize_device(self.mesh_device)
                on_layer_complete(layer_ack_base + layer_idx)
