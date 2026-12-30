# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""DFlash2 (MLA) drafter prefill module: Kimi-K3 ``lightseekorg/kimi-k3-dflash2`` (and Inferact's MLA DSpark).

Builds the MLA drafter's *context* latent cache during the verifier prefill, the cache tt-blaze's MLA
drafter decoder reads (blaze commit f9ac6439eb, ``ops/dflash_mla_kv_injection``). The context path is

    target_hidden = hidden_norm(fc(concat(tapped hiddens)))                       (shared with GQA)
    [c_kv | k_pe] = target_hidden @ kv_a_proj_with_mqa                            (512 + 64 = 576)
    latent_row    = [ kv_a_layernorm(c_kv) | rope(k_pe) ]                          (one 576-wide row)

which is blaze ``tests/blaze/dflash/mla_golden.latent_kv`` (a port of TorchSpec's ``K3DSparkMLAAttention``).
Everything else the drafter runs -- the grouped dynamic causal conv, q_a/q_b, SDPA, o_proj, the MLP -- wraps
only the draft BLOCK's rows and is decode-only, so prefill skips it exactly as the GQA drafter skips q_proj.

Compared to :class:`TtDFlashDrafter` (GQA), only the per-draft-layer tail differs:

  * for K3.1 sliding attention, gather the rows across SP, then write the last window to a replicated
    ring on every chip. Migration reads one replica. The full-context path below stays sharded.
  * no K/V split and no head axis: one latent row per token serves as K and V (absorbed MLA), so there is
    ONE cache, ``[users * layers, 1, seq/(sp[*tp]), 576]``, laid out exactly like the verifier's KVPE cache;
  * RoPE rotates only k_pe (64 dims) in the Meta-interleaved pairing TorchSpec uses -- the same pairing the
    device op implements -- so unlike GQA no weight permutation is needed;
  * kv_a_proj_with_mqa is replicated over TP: the context feature is all-gathered to full H (as for GQA), so
    every TP chip computes the full 576-wide row and, under KV dedup (``tp_shard_kv``), keeps only its 1/tp
    window of the sequence -- the verifier KVPE's own write (``update_padded_kv_cache(tp_axis=...)``).

Taps, FC accumulation, pipeline partial export/import and the distributed hidden_norm are inherited unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Tuple, Union

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_drafter_config import DFlashDrafterConfig
from models.demos.deepseek_v3_d_p.tt.dflash_prefill.tt_dflash_drafter import NORM_WEIGHT_DTYPE, TtDFlashDrafter
from models.demos.deepseek_v3_d_p.utils.weight_cache_dump import weight_cache_dump_mode

# Match the verifier's own kv_a_proj_with_mqa (mla.py:312): bfloat8_b halves R7's weight DRAM (41 -> 21 MB/chip)
# and per-layer weight read traffic (8.3 -> 4.1 MB), paired with the verifier's HiFi3 + fp32-dest matmul config.
KV_A_WEIGHT_DTYPE = ttnn.bfloat8_b

# Verifier's tuned K3/K3.1 kv_a_proj_with_mqa geometry at seq_local == 640 (mla_config.py:310-327).
_KV_A_COMPUTE_GRID = ttnn.CoreCoord(11, 10)
_KV_A_IN0_BLOCK_W = 14
_KV_A_PER_CORE_M = 2
_KV_A_PER_CORE_N = 2


class TtDFlashMlaDrafter(TtDFlashDrafter):
    # safetensors key templates for the MLA prefill subset (TorchSpec / HF names, no ``model.`` prefix).
    _KV_A_PROJ = "layers.{i}.self_attn.kv_a_proj_with_mqa.weight"
    _KV_A_NORM = "layers.{i}.self_attn.kv_a_layernorm.weight"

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
        tp_shard_kv: bool = False,
        sliding_window: Optional[int] = None,
        weight_cache_path: Optional[Path] = None,
    ):
        """``tp_shard_kv``: write the latent cache TP-deduped (each chip holds seq/(sp*tp) rows), matching a
        cache allocated by ``allocate_dflash_mla_kv_cache(..., tp_shard_kv=True)``. Follows the verifier's
        KVPE setting in the runtime so both caches share one migration-table layout.
        Set ``sliding_window`` for a replicated ring. A linear shard can have the same height as a ring."""
        if sliding_window is not None and sliding_window != config.uniform_sliding_window:
            raise ValueError("The ring size must match the uniform drafter sliding window")
        self.sliding_window = sliding_window
        # Reuse one full chunk across all draft layers and trace replays.
        self._latent_gathered = None
        tp_factor = mesh_device.shape[tp_axis]
        self.kv_tp_axis = tp_axis if (tp_shard_kv and tp_factor > 1) else None
        super().__init__(
            mesh_device,
            config,
            state_dict,
            sp_axis=sp_axis,
            tp_axis=tp_axis,
            max_seq_len=max_seq_len,
            chunk_size=chunk_size,
            num_links=num_links,
            topology=topology,
            owned_target_layer_ids=owned_target_layer_ids,
            build_kv_tail=build_kv_tail,
            weight_cache_path=weight_cache_path,
        )
        # Match the verifier's K3/K3.1 kv_a_proj_with_mqa precision (mla_config.py:310): HiFi3 + fp32 dest accum.
        self.kv_a_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi3,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

    # ------------------------------------------------------------------ setup
    def _validate_tail_geometry(self) -> None:
        cfg = self.config
        assert cfg.is_mla, "TtDFlashMlaDrafter needs an MLA drafter config (attention_mode='mla')"
        assert not cfg.is_dspark, "is_dspark is the GQA DSpark gain fold; MLA folds rope_yarn_amplitude instead"
        for name, width in (("kv_lora_rank", cfg.kv_lora_rank), ("qk_rope_head_dim", cfg.qk_rope_head_dim)):
            # Both halves are sliced out of one TILE matmul output and the cache row is bf8/TILE.
            assert width % ttnn.TILE_SIZE == 0, f"{name} ({width}) must be a multiple of {ttnn.TILE_SIZE}"

    def _clear_tail_weights(self) -> None:
        self.kv_a_proj, self.kv_a_norm = [], []

    @classmethod
    def _kv_a_cache_key(cls, layer_idx: int, config: DFlashDrafterConfig) -> str:
        amp = config.rope_yarn_amplitude
        suffix = "" if amp == 1.0 else f".amp{amp:.6g}"
        return f"layer_{layer_idx}.kv_a_proj_with_mqa{suffix}"

    @classmethod
    def _tail_cache_files(cls, cache_path: Path, config: DFlashDrafterConfig) -> list[Path]:
        files: list[Path] = []
        for i in range(config.num_hidden_layers):
            files.append(
                cls._cache_file(cache_path, cls._kv_a_cache_key(i, config), KV_A_WEIGHT_DTYPE, ttnn.TILE_LAYOUT)
            )
            files.append(
                cls._cache_file(cache_path, f"layer_{i}.kv_a_layernorm", NORM_WEIGHT_DTYPE, ttnn.ROW_MAJOR_LAYOUT)
            )
        return files

    def _kv_a_program_config(self, seq: int) -> Optional[ttnn.MatmulMultiCoreReuseMultiCastProgramConfig]:
        """Verifier's tuned K3/K3.1 kv_a_proj_with_mqa program config (mla_config.py:310) when geometry matches:
        seq == 640 (20 tiles = 10x2), K divisible by 14 tiles (224 = 16x14), N <= 22 tiles (576 = 18 <= 11x2)."""
        tile = ttnn.TILE_SIZE
        cfg = self.config
        if (
            seq != _KV_A_COMPUTE_GRID.y * _KV_A_PER_CORE_M * tile
            or cfg.hidden_size % (_KV_A_IN0_BLOCK_W * tile) != 0
            or cfg.latent_dim > _KV_A_COMPUTE_GRID.x * _KV_A_PER_CORE_N * tile
        ):
            return None
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=_KV_A_COMPUTE_GRID,
            in0_block_w=_KV_A_IN0_BLOCK_W,
            out_subblock_h=2,
            out_subblock_w=2,
            per_core_M=_KV_A_PER_CORE_M,
            per_core_N=_KV_A_PER_CORE_N,
            transpose_mcast=False,
            fuse_batch=False,
            fused_activation=None,
        )

    def _load_tail_weights(self, state_dict: Optional[dict]) -> None:
        """Per draft layer: kv_a_proj_with_mqa [576, H] (replicated) and kv_a_layernorm [512] (replicated).

        Raw checkpoint weights. blaze folds input_layernorm into kv_a for DECODE (the block rows pass through
        it), but the context rows do not, which is why its KV-injection arm divides that gamma back out
        (``InjectNormGammaForCache``); prefill never folds it in the first place."""
        cfg = self.config
        r, rope = cfg.kv_lora_rank, cfg.qk_rope_head_dim
        replicate = ttnn.ReplicateTensorToMesh(self.mesh_device)
        amplitude = cfg.rope_yarn_amplitude
        self.kv_a_proj, self.kv_a_norm = [], []
        for i in range(cfg.num_hidden_layers):
            proj_key = self._KV_A_PROJ.format(i=i)
            if state_dict is not None:
                kv_a = state_dict[proj_key]  # [576, H]: rows 0..511 c_kv, 512..575 k_pe
                assert tuple(kv_a.shape) == (
                    r + rope,
                    cfg.hidden_size,
                ), f"{proj_key} shape {tuple(kv_a.shape)} != ({r + rope}, {cfg.hidden_size})"
                if amplitude != 1.0:
                    # TorchSpec's YaRN scales cos/sin by m(mscale)/m(mscale_all_dim); mla/rope.py's tables are
                    # pure rotations. RoPE is linear, so the amplitude folds exactly into k_pe's projection rows.
                    kv_a = kv_a.float().clone()
                    kv_a[r:] *= amplitude
                kv_a_t = kv_a.transpose(-2, -1).contiguous()  # [H, 576]
            else:
                kv_a_t = torch.empty(cfg.hidden_size, r + rope, device="meta")
            self.kv_a_proj.append(
                ttnn.as_tensor(
                    kv_a_t,
                    device=self.mesh_device,
                    dtype=KV_A_WEIGHT_DTYPE,
                    layout=ttnn.TILE_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=replicate,
                    cache_file_name=self._cache_name(self._kv_a_cache_key(i, cfg)),
                    cache_dump_mode=weight_cache_dump_mode(),
                )
            )
            norm_key = self._KV_A_NORM.format(i=i)
            if state_dict is not None:
                kn = state_dict[norm_key]
                assert kn.numel() == r, f"{norm_key} has {kn.numel()} elements, expected {r}"
            else:
                kn = torch.empty(r, device="meta")
            self.kv_a_norm.append(self._norm_w(kn, cache_name=self._cache_name(f"layer_{i}.kv_a_layernorm")))

    # ------------------------------------------------------------------ forward
    def forward_packed(self, latent_cache, metadata, *, active_chunks=None, d2h_service=None, ack_records=None):
        """Project the packed FC result one chunk at a time with that chunk's RoPE and ring bounds."""
        n = len(metadata)
        active = n if active_chunks is None else active_chunks
        if not 1 <= active <= n or (d2h_service is not None and (ack_records is None or len(ack_records) != n)):
            raise ValueError("Expected one metadata and acknowledgement record per packed position")
        packed = self.export_partial(in_place=True)
        rows = self.chunk_size // self.sp_factor
        if packed.shape[2] != n * rows:
            raise ValueError(f"Expected {n * rows} packed FC rows per chip, got {packed.shape[2]}")
        for i in range(active):
            partial = ttnn.slice(packed, [0, 0, i * rows, 0], [1, 1, (i + 1) * rows, packed.shape[3]])
            self.forward(
                latent_cache,
                metadata=metadata[i],
                d2h_service=d2h_service,
                metadata_msg=ack_records[i] if d2h_service is not None else None,
                partial=partial,
            )

    def forward(
        self,
        latent_cache: ttnn.Tensor,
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
        partial: Optional[ttnn.Tensor] = None,
    ) -> None:
        """Finalize into the caller-owned ``latent_cache`` (``allocate_dflash_mla_kv_cache``): consume the FC
        accumulator, hidden_norm it, then per draft layer write ``[kv_a_layernorm(c_kv) | rope(k_pe)]`` into
        the slot. Every argument means what it means for :meth:`TtDFlashDrafter.forward`; the only change is
        one latent cache instead of a K and a V cache, so one ack per draft layer covers one write."""
        self._check_forward_args(d2h_service, metadata_msg)
        cfg = self.config
        L, r, rope = cfg.num_hidden_layers, cfg.kv_lora_rank, cfg.qk_rope_head_dim
        assert latent_cache.shape[0] % L == 0, (
            f"latent cache batch dim {latent_cache.shape[0]} is not a multiple of num_hidden_layers {L} "
            "(allocate with allocate_dflash_mla_kv_cache)"
        )
        num_slots = latent_cache.shape[0] // L
        assert metadata is not None or 0 <= slot_idx < num_slots, f"slot_idx {slot_idx} out of range [0, {num_slots})"
        assert (
            latent_cache.shape[-1] == cfg.latent_dim
        ), f"latent cache row width {latent_cache.shape[-1]} != kv_lora_rank + qk_rope_head_dim = {cfg.latent_dim}"
        if self.sliding_window is None:
            self._check_cache_dedup(latent_cache)
        elif latent_cache.shape[2] != self.sliding_window:
            raise ValueError(f"Expected a {self.sliding_window}-row ring, got {latent_cache.shape[2]} rows")

        target_hidden = self._context_feature(
            kv_actual_global, actual_end=actual_end, metadata=metadata, partial=partial
        )
        seq = target_hidden.shape[2]
        kv_a_prog_cfg = self._kv_a_program_config(seq)
        kv_a_mem_cfg = ttnn.L1_MEMORY_CONFIG if kv_a_prog_cfg is not None else ttnn.DRAM_MEMORY_CONFIG
        target_hidden_in = (
            ttnn.to_memory_config(target_hidden, ttnn.L1_MEMORY_CONFIG)
            if kv_a_prog_cfg is not None and target_hidden.memory_config() != ttnn.L1_MEMORY_CONFIG
            else target_hidden
        )

        for i in range(L):
            kv = ttnn.linear(
                target_hidden_in,
                self.kv_a_proj[i],
                program_config=kv_a_prog_cfg,
                compute_kernel_config=self.kv_a_compute_kernel_config,
                memory_config=kv_a_mem_cfg,
            )  # [1, 1, seq, 576]
            c_kv = ttnn.slice(kv, [0, 0, 0, 0], [1, 1, seq, r])
            k_pe = ttnn.slice(kv, [0, 0, 0, r], [1, 1, seq, r + rope])
            ttnn.deallocate(kv)
            # 512 wide: a plain (non-distributed) rms_norm fits, as the verifier's kv_a_layernorm.
            c_kv_normed = ttnn.rms_norm(
                c_kv,
                weight=self.kv_a_norm[i],
                epsilon=cfg.rms_norm_eps,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=self.default_compute_kernel_config,
            )
            ttnn.deallocate(c_kv)
            # k_pe is ONE rope head [1, 1, seq, 64], exactly the verifier MLA's tt_kv_rope operand.
            k_pe_roped = self._rope_indexed(k_pe, kv_actual_global, metadata)
            ttnn.deallocate(k_pe)
            row = ttnn.concat(
                [c_kv_normed, k_pe_roped], dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )  # [1, 1, seq, 576]
            ttnn.deallocate(c_kv_normed)
            ttnn.deallocate(k_pe_roped)
            # update_padded_kv_cache / write_sliding_window_kv_cache require matching bfloat8_b dtype.
            if row.dtype != latent_cache.dtype:
                cast = ttnn.typecast(row, latent_cache.dtype)
                ttnn.deallocate(row)
                row = cast
            if self.sliding_window is not None:
                gathered = row
                if self.sp_factor > 1:
                    gathered, self._latent_gathered = self._gather_with_scratch(
                        row, dim=2, axis=self.sp_axis, scratch=self._latent_gathered
                    )
                if metadata is not None:
                    ttnn.experimental.deepseek_prefill.write_sliding_window_kv_cache(
                        latent_cache,
                        gathered,
                        metadata[0],  # slot_idx
                        metadata[1],  # kv_actual_global
                        metadata[2],  # valid_global
                        layer_idx=i,
                        num_layers=L,
                        sp_factor=self.sp_factor,
                    )
                else:
                    valid_end = actual_end if actual_end is not None else kv_actual_global + self.chunk_size
                    ttnn.experimental.deepseek_prefill.write_sliding_window_kv_cache(
                        latent_cache,
                        gathered,
                        slot_idx=slot_idx,
                        layer_idx=i,
                        num_layers=L,
                        sp_factor=self.sp_factor,
                        kv_actual_global=kv_actual_global,
                        valid_global=valid_end,
                    )
                if gathered is not row and self._latent_gathered is None:
                    ttnn.deallocate(gathered)
            else:
                self._write_cache(
                    latent_cache, row, i, slot_idx, kv_actual_global, actual_end, metadata, tp_axis=self.kv_tp_axis
                )
            ttnn.deallocate(row)
            self._ack_layer(i, d2h_service, metadata_msg, on_layer_complete, layer_ack_base, trace_controller)
        if target_hidden_in is not target_hidden:
            ttnn.deallocate(target_hidden_in)
        self._release_context_feature(target_hidden)

    def _check_cache_dedup(self, latent_cache: ttnn.Tensor) -> None:
        """The write's tp_axis must match how the cache was allocated: a deduped write into a replicated cache
        leaves (tp-1)/tp of every column's rows unwritten, and the reverse writes past each chip's shard."""
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import is_tp_deduped_kv_cache

        deduped = is_tp_deduped_kv_cache(latent_cache, tuple(self.mesh_device.shape))
        assert deduped == (self.kv_tp_axis is not None), (
            f"drafter latent cache is {'' if deduped else 'not '}TP-deduped but the drafter was built with "
            f"tp_shard_kv={self.kv_tp_axis is not None}; allocate and build with the same setting"
        )
