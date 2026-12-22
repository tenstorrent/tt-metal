# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Trainer-side KVM weight sender targeting ``tt-blaze`` Llama-3.1-8B decode arenas.

Reads ``decode_weight_layout.json`` exported by
``blaze_models.llama.llama_3p1_8b.serve --weight-table-path ...``, allocates one
fixed-address DRAM ``uint32`` staging arena on the trainer mesh, exports
``trainer_decode_weights.pb`` with a 1-to-1 matching chunk table, and on each
:meth:`pack_weights` packs updated HuggingFace weights into the exact per-core
Blackhole ``bfloat8_b`` / ``bfloat16`` byte layout expected by the 13-stage
persistent reload ring.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import ttnn

from .disaggregated_weight_bridge import WeightTransferStats, wait_for_transfer_service
from .http_client import http_json
from .weight_table import DRAM_ALIGNMENT_BYTES, WeightTableSummary

logger = logging.getLogger(__name__)

_DEFAULT_TIERS: Tuple[int, ...] = (256 * 1024, 32 * 1024, 4 * 1024, 2048, 512, DRAM_ALIGNMENT_BYTES)
_PAD_TOKEN_ID = 0


def _decompose_bytes(
    bank: int,
    start_addr: int,
    nbytes: int,
    tiers: Sequence[int],
) -> List[Tuple[int, int, int]]:
    if start_addr % DRAM_ALIGNMENT_BYTES != 0 or nbytes % DRAM_ALIGNMENT_BYTES != 0:
        raise ValueError(f"DRAM span (addr=0x{start_addr:x}, nbytes={nbytes}) not {DRAM_ALIGNMENT_BYTES}B-aligned")
    out: List[Tuple[int, int, int]] = []
    remaining = int(nbytes)
    offset = int(start_addr)
    for tb in tiers:
        while remaining >= tb:
            out.append((int(tb), int(bank), offset))
            offset += int(tb)
            remaining -= int(tb)
    if remaining != 0:
        raise RuntimeError(f"non-zero remainder {remaining} after tier decomposition {tiers}")
    return out


def _hf_qk_to_meta_interleaved(weight: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    out, in_dim = weight.shape
    w = weight.reshape(num_heads, head_dim, in_dim)
    a = w[:, : head_dim // 2, :]
    b = w[:, head_dim // 2 :, :]
    return torch.stack([a, b], dim=-2).reshape(out, in_dim).contiguous()


def _pad_lm_head_columns(lm_head_t: torch.Tensor, *, vocab_size: int, padded_vocab: int) -> torch.Tensor:
    pad = padded_vocab - vocab_size
    if pad <= 0:
        return lm_head_t.contiguous()
    pad_cols = lm_head_t[:, _PAD_TOKEN_ID : _PAD_TOKEN_ID + 1].expand(-1, pad).contiguous()
    return torch.cat([lm_head_t.contiguous(), pad_cols], dim=1).contiguous()


def _bf16_raw_bytes(t: torch.Tensor) -> bytes:
    """Return raw little-endian bfloat16 bytes for ``t``."""
    return t.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes()


def _bfp8_tiled_raw_bytes(t: torch.Tensor) -> bytes:
    """Pack 2D ``(H, W)`` float tensor into exact Blackhole 32x32 ``bfloat8_b`` tile bytes."""
    arr = t.to(torch.float32).contiguous().cpu().numpy()
    H, W = int(arr.shape[0]), int(arr.shape[1])
    return bytes(ttnn._ttnn.core.tilize_and_pack_bfp8_b(arr, H, W, 32, 32))


def pack_entry_bytes(
    entry: Mapping[str, Any],
    hf_weights: Mapping[str, torch.Tensor],
    *,
    hf_rope: bool = False,
    num_attention_heads: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    lm_head_padded_vocab: int = 129280,
    prepared_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> List[bytes]:
    """Return per-bank-run raw bytes for one entry of ``decode_weight_layout.json``."""
    kind = str(entry["kind"])
    tensor_name = str(entry["tensor"])
    hf_key = str(entry["hf_key"])
    dtype_name = str(entry["dtype"])

    if kind == "embed":
        emb = hf_weights[hf_key].to(torch.bfloat16).contiguous()
        if emb.ndim == 4:
            emb = emb[0, 0]
        num_banks = int(entry["num_banks"])
        padded_shape = [int(d) for d in entry["padded_shape"]]
        num_rows, row_cols = padded_shape[-2], padded_shape[-1]
        if emb.shape != (num_rows, row_cols):
            emb = emb[:num_rows, :row_cols].contiguous()
        raw_rows = emb.view(torch.uint16).cpu().numpy()
        runs: List[bytes] = []
        for bank in range(num_banks):
            if bank >= num_rows:
                break
            runs.append(np.ascontiguousarray(raw_rows[bank::num_banks]).tobytes())
        return runs

    if dtype_name == "bfloat16_1x32":
        # 1x32 tiny-tile bf16 is byte-identical to flat contiguous bf16 elements.
        w = hf_weights[hf_key].reshape(-1).to(torch.bfloat16).contiguous()
        raw = _bf16_raw_bytes(w)
        expected = int(entry["total_nbytes"])
        if len(raw) != expected:
            raise ValueError(f"entry {hf_key} ({tensor_name}): packed {len(raw)}B != expected {expected}B")
        return [raw]

    if dtype_name != "bfloat8_b_32x32":
        raise ValueError(f"unsupported decode weight dtype {dtype_name!r} for {hf_key}")

    cache_key = f"{kind}:{entry['layer']}:{tensor_name}"
    if prepared_cache is not None and cache_key in prepared_cache:
        mat = prepared_cache[cache_key]
    else:
        raw_w = hf_weights[hf_key]
        if raw_w.ndim == 4:
            raw_w = raw_w[0, 0]
        if tensor_name == "lm_head":
            mat = raw_w.to(torch.bfloat16).transpose(0, 1).contiguous()
            vocab_size = int(mat.shape[1])
            mat = _pad_lm_head_columns(mat, vocab_size=vocab_size, padded_vocab=lm_head_padded_vocab)
        elif tensor_name == "ttnn_wq":
            q = _hf_qk_to_meta_interleaved(raw_w, num_attention_heads, head_dim) if hf_rope else raw_w
            mat = q.transpose(0, 1).contiguous()
        elif tensor_name == "ttnn_wk":
            k = _hf_qk_to_meta_interleaved(raw_w, num_kv_heads, head_dim) if hf_rope else raw_w
            mat = k.transpose(0, 1).contiguous()
        else:
            mat = raw_w.transpose(0, 1).contiguous()
        if prepared_cache is not None:
            prepared_cache[cache_key] = mat

    shard_dim = int(entry["shard_dim"])
    dev_idx = int(entry["device_idx"])
    num_devs = int(entry["num_devices"])
    core_idx = int(entry["core_idx"])
    num_cores = int(entry["num_cores"])

    if shard_dim == 1:
        dev_width = int(mat.shape[1]) // num_devs
        dev_slice = mat[:, dev_idx * dev_width : (dev_idx + 1) * dev_width]
    elif shard_dim == 0:
        dev_height = int(mat.shape[0]) // num_devs
        dev_slice = mat[dev_idx * dev_height : (dev_idx + 1) * dev_height, :]
    else:
        raise ValueError(f"unexpected shard_dim={shard_dim} for {hf_key}")

    core_width = int(dev_slice.shape[1]) // num_cores
    core_slice = dev_slice[:, core_idx * core_width : (core_idx + 1) * core_width]
    raw = _bfp8_tiled_raw_bytes(core_slice)
    expected = int(entry["total_nbytes"])
    if len(raw) != expected:
        raise ValueError(
            f"entry {hf_key} ({tensor_name} dev={dev_idx} core={core_idx}): "
            f"packed {len(raw)}B != expected {expected}B (slice shape={tuple(core_slice.shape)})"
        )
    return [raw]


class LlamaBlazeDecodeWeightSender:
    """Trainer-side disaggregated weight sender for ``tt-blaze`` Llama-3.1-8B 13-stage decode arenas."""

    requires_pause_before_migrate: bool = True

    def __init__(
        self,
        *,
        mesh_device: Any,
        layout_path: str,
        transfer_url: str,
        pb_path: str,
        host_name: str,
        receiver_id: str = "decode-0",
        mesh_id_override: Optional[int] = None,
        http_timeout_s: float = 120.0,
        hf_rope: bool = False,
        num_attention_heads: int = 32,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        lm_head_padded_vocab: int = 129280,
    ) -> None:
        self.mesh_device = mesh_device
        self.layout_path = str(layout_path)
        self.transfer_url = transfer_url.rstrip("/")
        self.host_name = str(host_name)
        self.receiver_id = str(receiver_id)
        self.http_timeout_s = float(http_timeout_s)
        self.hf_rope = bool(hf_rope)
        self.num_attention_heads = int(num_attention_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.lm_head_padded_vocab = int(lm_head_padded_vocab)

        self.layout_doc: Dict[str, Any] = json.loads(Path(layout_path).read_text(encoding="utf-8"))
        self.tiers: Tuple[int, ...] = tuple(int(t) for t in self.layout_doc.get("chunk_tiers", _DEFAULT_TIERS))
        self.entries: List[Dict[str, Any]] = list(self.layout_doc["entries"])

        rows, cols = int(mesh_device.shape[0]), int(mesh_device.shape[1])
        self._num_chips = rows * cols
        self._fabric_nodes: List[Any] = []
        for r in range(rows):
            for c in range(cols):
                node = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
                if mesh_id_override is not None:
                    node = ttnn.FabricNodeId(ttnn.MeshId(int(mesh_id_override)), int(node.chip_id))
                self._fabric_nodes.append(node)

        grid = mesh_device.dram_grid_size()
        self._num_banks = int(grid.x) * int(grid.y)

        # Pack every entry's bank runs across (chip_idx, bank) greedily (emptiest bin) in 64B-aligned word offsets.
        load_words: List[List[int]] = [[0] * self._num_banks for _ in range(self._num_chips)]
        # Per entry: list of (chip_idx, bank, word_offset, nbytes) matching entry["bank_run_nbytes"]
        self._placements: List[List[Tuple[int, int, int, int]]] = []
        align_words = DRAM_ALIGNMENT_BYTES // 4

        for entry in self.entries:
            run_placements: List[Tuple[int, int, int, int]] = []
            for nbytes in entry["bank_run_nbytes"]:
                nb = int(nbytes)
                if nb % DRAM_ALIGNMENT_BYTES != 0:
                    raise ValueError(f"entry {entry['hf_key']} run {nb}B not {DRAM_ALIGNMENT_BYTES}B-aligned")
                words = nb // 4
                # Pick the (chip, bank) with smallest current load.
                best_chip, best_bank = min(
                    ((ci, bi) for ci in range(self._num_chips) for bi in range(self._num_banks)),
                    key=lambda cb: (load_words[cb[0]][cb[1]], cb[0], cb[1]),
                )
                off_words = load_words[best_chip][best_bank]
                load_words[best_chip][best_bank] = off_words + ((words + align_words - 1) // align_words) * align_words
                run_placements.append((best_chip, best_bank, off_words, nb))
            self._placements.append(run_placements)

        max_words = max(max(banks) for banks in load_words)
        # Round up to multiple of 32 uint32 words (128B) for Tile([1, 32]) height-sharded DRAM arena.
        self._arena_words = ((max(max_words, 32) + 31) // 32) * 32

        self.send_arena: ttnn.Tensor = ttnn.allocate_tensor_on_device(
            ttnn.TensorSpec(
                ttnn.Shape([self._num_banks, self._arena_words]),
                ttnn.uint32,
                ttnn.TILE_LAYOUT,
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.ShardSpec(
                    ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self._num_banks - 1, 0))]),
                    (1, self._arena_words),
                    ttnn.ShardOrientation.ROW_MAJOR,
                ),
                ttnn.BufferType.DRAM,
                ttnn.Tile([1, 32]),
            ),
            mesh_device,
        )
        ttnn.synchronize_device(mesh_device)

        chip_arenas = ttnn.get_device_tensors(self.send_arena)
        chip_bases = [int(ct.buffer_address()) for ct in chip_arenas]

        # Build trainer_decode_weights.pb with the exact same (config_id, layer=0, position) sequence as decode_weights.pb!
        disagg = ttnn.experimental.disaggregation
        by_tier: Dict[int, List[Tuple[int, int, int]]] = {tb: [] for tb in self.tiers}
        for run_placements in self._placements:
            for chip_idx, bank, off_words, nb in run_placements:
                addr = chip_bases[chip_idx] + off_words * 4
                for tb, b, a in _decompose_bytes(bank, addr, nb, self.tiers):
                    by_tier[tb].append((b, a, chip_idx))

        active_tiers = [tb for tb in self.tiers if by_tier[tb]]
        expected_tiers = [(int(tb), int(cnt)) for tb, cnt in self.layout_doc["active_tiers"]]
        got_tiers = [(int(tb), len(by_tier[tb])) for tb in active_tiers]
        if got_tiers != expected_tiers:
            raise RuntimeError(f"Decode weight table tier mismatch: sender={got_tiers} != decode={expected_tiers}")

        configs = []
        for tb, cnt in got_tiers:
            cfg = disagg.KvChunkAddressTableConfig()
            cfg.num_layers = 1
            cfg.max_sequence_length = cnt
            cfg.num_slots = 1
            cfg.chunk_n_tokens = 1
            cfg.chunk_size_bytes = tb
            cfg.tensor_type = disagg.KvChunkTensorType.Snapshot
            configs.append(cfg)

        table = disagg.KvChunkAddressTable(configs)
        for node in self._fabric_nodes:
            table.set_fabric_node_host(node, self.host_name)
        chip_gids = [table.add_device_group([node]) for node in self._fabric_nodes]

        for cfg_idx, (tb, _) in enumerate(got_tiers):
            for pos, (bank, addr, chip_idx) in enumerate(by_tier[tb]):
                loc = disagg.KvCacheLocation()
                loc.noc_addr = (int(bank) << 32) | (int(addr) & 0xFFFFFFFF)
                loc.size_bytes = int(tb)
                loc.device_group_index = chip_gids[chip_idx]
                table.set(layer=0, position=pos, slot=0, location=loc, config_id=cfg_idx)

        Path(pb_path).parent.mkdir(parents=True, exist_ok=True)
        disagg.export_to_protobuf_file(table, str(pb_path))
        self.table = table
        self.summary = WeightTableSummary(
            num_tensors=len(self.entries),
            num_slots=1,
            num_chunks=sum(cnt for _, cnt in got_tiers),
            total_bytes=int(self.layout_doc["total_bytes"]),
            max_chunk_bytes=max(tb for tb, _ in got_tiers),
            num_dram_banks=self._num_banks,
            keys=tuple(sorted({str(e["hf_key"]) for e in self.entries})),
            pb_path=str(pb_path),
            tier_chunk_counts=tuple(got_tiers),
        )
        self._session_id: int = int(time.time_ns())
        self._seq: int = 0
        self._seq_lock = threading.Lock()
        logger.info(
            "LlamaBlazeDecodeWeightSender initialized: %d chips, arena=%.2f MiB/chip, %d entries, %d chunks (%.2f MiB) -> %s",
            self._num_chips,
            (self._num_banks * self._arena_words * 4) / (1024 * 1024),
            len(self.entries),
            self.summary.num_chunks,
            self.summary.total_bytes / (1024 * 1024),
            pb_path,
        )

    def close(self) -> None:
        if self.send_arena is not None:
            ttnn.deallocate(self.send_arena)
            self.send_arena = None

    def wait_ready(self, timeout_s: float = 120.0) -> Dict[str, Any]:
        return wait_for_transfer_service(self.transfer_url, timeout_s=timeout_s)

    def pack_weights(self, hf_weights: Mapping[str, torch.Tensor]) -> float:
        """Pack HF weights into the trainer's fixed-address DRAM decode arena and synchronize."""
        if self.send_arena is None:
            raise RuntimeError("LlamaBlazeDecodeWeightSender has been closed")
        t0 = time.perf_counter()
        host_arena = np.zeros((self._num_chips, self._num_banks, self._arena_words), dtype=np.uint32)
        prepared_cache: Dict[str, torch.Tensor] = {}

        for entry, run_placements in zip(self.entries, self._placements):
            raw_runs = pack_entry_bytes(
                entry,
                hf_weights,
                hf_rope=self.hf_rope,
                num_attention_heads=self.num_attention_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                lm_head_padded_vocab=self.lm_head_padded_vocab,
                prepared_cache=prepared_cache,
            )
            if len(raw_runs) != len(run_placements):
                raise RuntimeError(
                    f"entry {entry['hf_key']}: packed {len(raw_runs)} runs != expected {len(run_placements)}"
                )
            for raw, (chip_idx, bank, off_words, nb) in zip(raw_runs, run_placements):
                if len(raw) != nb:
                    raise RuntimeError(f"entry {entry['hf_key']}: packed {len(raw)}B != expected {nb}B")
                words = np.frombuffer(raw, dtype=np.uint32)
                host_arena[chip_idx, bank, off_words : off_words + len(words)] = words

        prepared_cache.clear()
        # Reshape to [num_chips * num_banks, arena_words] and shard dim=0 across all chips in row-major order!
        flat_host = torch.from_numpy(host_arena.reshape(self._num_chips * self._num_banks, self._arena_words))
        tmp = ttnn.from_torch(
            flat_host,
            dtype=ttnn.uint32,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh_device,
            memory_config=self.send_arena.memory_config(),
            tile=ttnn.Tile([1, 32]),
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh_device, dim=0),
        )
        try:
            ttnn.copy(tmp, self.send_arena)
        finally:
            ttnn.deallocate(tmp)
        ttnn.synchronize_device(self.mesh_device)
        return time.perf_counter() - t0

    def migrate_packed(
        self,
        *,
        dst_slot: int = 0,
        pad_copy_s: float = 0.0,
        receiver_id: Optional[str] = None,
        report_timings: bool = True,
    ) -> WeightTransferStats:
        with self._seq_lock:
            self._seq += 1
            cmd_id = self._session_id + self._seq
        payload: Dict[str, Any] = {
            "v": 1,
            "command_session_id": self._session_id,
            "command_id": cmd_id,
            "migration_id": cmd_id,
            "src_slot": 0,
            "dst_slot": int(dst_slot),
            "layer_begin": 0,
            "layer_end": 1,
            "src_position_begin": 0,
            "src_position_end": 1,
            "dst_position_begin": 0,
            "dst_position_end": 1,
            "report_timings": bool(report_timings),
        }
        target_receiver = receiver_id if receiver_id is not None else self.receiver_id
        if target_receiver:
            payload["receiver"] = target_receiver

        t_mig = time.perf_counter()
        resp_json = http_json(f"{self.transfer_url}/migrate", payload, method="POST", timeout_s=self.http_timeout_s)
        migrate_rpc_s = time.perf_counter() - t_mig
        total_s = float(pad_copy_s) + migrate_rpc_s
        if resp_json.get("status") != "SUCCESSFUL":
            raise RuntimeError(f"Decode weight migration failed: {resp_json}")
        total_bytes = self.summary.total_bytes
        rpc_gbps = (total_bytes / 1e9) / migrate_rpc_s if migrate_rpc_s > 0 else 0.0
        effective_gbps = (total_bytes / 1e9) / total_s if total_s > 0 else 0.0
        return WeightTransferStats(
            migration_id=cmd_id,
            dst_slot=int(dst_slot),
            total_bytes=total_bytes,
            num_chunks=self.summary.num_chunks,
            pad_copy_s=float(pad_copy_s),
            migrate_rpc_s=migrate_rpc_s,
            total_s=total_s,
            rpc_gbps=rpc_gbps,
            effective_gbps=effective_gbps,
            response=resp_json,
        )

    def migrate_packed_multi(
        self,
        targets: Sequence[Tuple[str, int]],
        *,
        report_timings: bool = True,
        pad_copy_s: float = 0.0,
    ) -> WeightTransferStats:
        if not targets:
            raise ValueError("migrate_packed_multi requires at least one (receiver_id, dst_slot) target")
        if len(targets) == 1:
            rid, slot = targets[0]
            return self.migrate_packed(
                dst_slot=slot, pad_copy_s=pad_copy_s, receiver_id=rid, report_timings=report_timings
            )
        t_mig = time.perf_counter()
        per_target: Dict[str, Any] = {}
        last_stats: Optional[WeightTransferStats] = None
        for rid, slot in targets:
            st = self.migrate_packed(dst_slot=slot, pad_copy_s=0.0, receiver_id=rid, report_timings=report_timings)
            per_target[rid] = {"dst_slot": slot, "migrate_rpc_s": st.migrate_rpc_s, "response": st.response}
            last_stats = st
        migrate_rpc_s = time.perf_counter() - t_mig
        total_s = float(pad_copy_s) + migrate_rpc_s
        total_bytes = self.summary.total_bytes * len(targets)
        rpc_gbps = (total_bytes / 1e9) / migrate_rpc_s if migrate_rpc_s > 0 else 0.0
        effective_gbps = (total_bytes / 1e9) / total_s if total_s > 0 else 0.0
        assert last_stats is not None
        return WeightTransferStats(
            migration_id=last_stats.migration_id,
            dst_slot=int(targets[0][1]),
            total_bytes=total_bytes,
            num_chunks=self.summary.num_chunks * len(targets),
            pad_copy_s=float(pad_copy_s),
            migrate_rpc_s=migrate_rpc_s,
            total_s=total_s,
            rpc_gbps=rpc_gbps,
            effective_gbps=effective_gbps,
            response={"status": "SUCCESSFUL", "targets": per_target},
        )

    def send_weights(
        self,
        weights: Mapping[str, torch.Tensor],
        *,
        dst_slot: int = 0,
        report_timings: bool = True,
    ) -> WeightTransferStats:
        pad_copy_s = self.pack_weights(weights)
        return self.migrate_packed(dst_slot=dst_slot, pad_copy_s=pad_copy_s, report_timings=report_timings)
