# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Chip-to-chip weight transport over the disaggregated transfer HTTP API.

Trainer side (:class:`KvmWeightSender`):
  - Allocates 1 fixed-address DRAM publish pad (``slot 0``) on a single-device
    trainer mesh and exports ``train_weights.pb`` once at startup.
  - On each ``send_weights(weights, dst_slot=...)``:
      1. On-chip copies ``weights[k]`` -> ``send_pads[k]`` (handling dynamic
         views such as fused ``kv_proj`` split into ``k_proj`` / ``v_proj``)
         and synchronizes the trainer device.
      2. Issues one HTTP ``POST /migrate`` moving ``layer [0, 1)``,
         ``positions [0, 1)`` (expanded by ``KvChunkTensorType.Snapshot`` to
         each tier's full chunk extent), ``src_slot=0 -> dst_slot``.
  - ``close()`` deallocates the staging DRAM pads.

Rollout side (:class:`KvmWeightReceiver`):
  - Allocates fixed-address DRAM staging pads on a single-device rollout mesh
    (default ``num_slots=1``; pass ``num_slots >= 2`` for multi-slot staging)
    and exports ``rollout_weights.pb`` once at startup.
  - ``commit_slot(slot, *, sampler, version)`` applies ``slot_pads[slot]``
    on-device via ``sampler.update_weights(per_submesh, version)``,
    synchronizes the device, and updates ``active_slot``.
  - ``close()`` deallocates all staging DRAM pads.
"""

from __future__ import annotations

import concurrent.futures
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import ttnn

from .http_client import http_json, wait_for_http_health
from .weight_table import (
    DEFAULT_MAX_CHUNK_BYTES,
    WeightTableSummary,
    allocate_weight_pads,
    build_weight_kv_chunk_table,
    extract_weight_manifest,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WeightTransferStats:
    """Measured timings and throughput for one ``KvmWeightSender.send_weights`` call."""

    migration_id: int
    dst_slot: int
    total_bytes: int
    num_chunks: int
    pad_copy_s: float
    migrate_rpc_s: float
    total_s: float
    rpc_gbps: float
    effective_gbps: float
    kvm_response: Dict[str, Any]


def wait_for_kvm_ready(kvm_url: str, *, timeout_s: float = 120.0, poll_interval_s: float = 0.25) -> Dict[str, Any]:
    """Poll ``GET {kvm_url}/health`` until HTTP 200."""
    return wait_for_http_health(
        kvm_url,
        service_name="Transfer service",
        timeout_s=timeout_s,
        poll_interval_s=poll_interval_s,
    )


class KvmWeightSender:
    """Trainer-side weight publisher backed by the disaggregated transfer HTTP API.

    Supports both single-device and multi-device meshes (replicated DDP, FSDP
    via host gather + pack, and TP/SP sharded publish pads via ``allow_sharded=True``).
    """

    def __init__(
        self,
        *,
        mesh_device: Any,
        template_weights: Optional[Mapping[str, "ttnn.Tensor"]] = None,
        manifest: Optional[Sequence[Mapping[str, Any]]] = None,
        kvm_url: str,
        host_name: str = "prefill-0",
        receiver_kvm_id: Optional[str] = None,
        mesh_id_override: Optional[int] = 0,
        max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
        pb_path: str,
        http_timeout_s: float = 120.0,
        allow_sharded: bool = False,
        allow_row_major: bool = False,
        pack_fn: Optional[Any] = None,
    ) -> None:
        if template_weights is None and manifest is None:
            raise ValueError("KvmWeightSender requires either template_weights or manifest")
        self.mesh_device = mesh_device
        self.kvm_url = kvm_url.rstrip("/")
        self.host_name = host_name
        self.receiver_kvm_id = receiver_kvm_id
        self.http_timeout_s = float(http_timeout_s)
        self._pack_fn = pack_fn

        if manifest is not None:
            self.manifest = list(manifest)
            inferred_sharded = any(
                entry.get("shard_dims") and any(d is not None for d in entry["shard_dims"])
                for entry in self.manifest
            )
            inferred_row_major = any(str(entry.get("layout", "TILE")) == "ROW_MAJOR" for entry in self.manifest)
            self.allow_sharded = bool(allow_sharded or inferred_sharded)
            self.allow_row_major = bool(allow_row_major or inferred_row_major)
        else:
            self.allow_sharded = bool(allow_sharded)
            self.allow_row_major = bool(allow_row_major)
            self.manifest = extract_weight_manifest(
                template_weights,
                allow_sharded=self.allow_sharded,
                allow_row_major=self.allow_row_major,
            )
        self._manifest_by_key: Dict[str, Mapping[str, Any]] = {str(e["key"]): e for e in self.manifest}
        self.send_pads: Dict[str, "ttnn.Tensor"] = allocate_weight_pads(self.manifest, mesh_device, num_slots=1)[0]
        self.table, self.summary = build_weight_kv_chunk_table(
            [self.send_pads],
            devices=mesh_device,
            host_name=host_name,
            mesh_id_override=mesh_id_override,
            max_chunk_bytes=max_chunk_bytes,
            pb_path=pb_path,
            allow_sharded=self.allow_sharded,
            allow_row_major=self.allow_row_major,
        )
        self._session_id: int = int(time.time_ns())
        self._seq: int = 0
        self._seq_lock = threading.Lock()
        logger.info(
            "KvmWeightSender initialized: %d devices, %d tensors, %d chunks (%.2f MiB) -> %s",
            int(mesh_device.get_num_devices()),
            self.summary.num_tensors,
            self.summary.num_chunks,
            self.summary.total_bytes / (1024 * 1024),
            pb_path,
        )

    def close(self) -> None:
        """Deallocate the staging DRAM pads."""
        for pad in self.send_pads.values():
            ttnn.deallocate(pad)
        self.send_pads.clear()

    def wait_ready(self, timeout_s: float = 120.0) -> Dict[str, Any]:
        return wait_for_kvm_ready(self.kvm_url, timeout_s=timeout_s)

    def _copy_host_tensor_to_pad(self, key: str, host_tensor: Any) -> None:
        import torch

        pad = self.send_pads[key]
        entry = self._manifest_by_key[key]
        shard_dims = entry.get("shard_dims")
        dtype = pad.dtype
        layout = pad.layout
        torch_t = host_tensor if isinstance(host_tensor, torch.Tensor) else torch.as_tensor(host_tensor)
        torch_dtype = torch.float32 if dtype == ttnn.DataType.FLOAT32 else torch.bfloat16
        if torch_t.dtype != torch_dtype:
            torch_t = torch_t.to(torch_dtype)
        torch_t = torch_t.contiguous()
        if shard_dims and any(d is not None for d in shard_dims) and int(self.mesh_device.get_num_devices()) > 1:
            mesh_shape = tuple(int(x) for x in self.mesh_device.shape)
            mapper = ttnn.ShardTensor2dMesh(self.mesh_device, mesh_shape=mesh_shape, dims=tuple(shard_dims))
        else:
            mapper = ttnn.replicate_tensor_to_mesh_mapper(self.mesh_device)
        tmp = ttnn.from_torch(
            torch_t,
            dtype=dtype,
            layout=layout,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
        )
        try:
            ttnn.copy(tmp, pad)
        finally:
            ttnn.deallocate(tmp)

    def _copy_to_pads(self, weights: Mapping[str, Any]) -> float:
        if not self.send_pads:
            raise RuntimeError("KvmWeightSender has been closed")
        t0 = time.perf_counter()
        source = self._pack_fn(weights) if self._pack_fn is not None else weights
        for key in self.summary.keys:
            val = source[key]
            if isinstance(val, ttnn.Tensor):
                ttnn.copy(val, self.send_pads[key])
            else:
                self._copy_host_tensor_to_pad(key, val)
        ttnn.synchronize_device(self.mesh_device)
        return time.perf_counter() - t0

    def pack_weights(self, weights: Mapping[str, "ttnn.Tensor"]) -> float:
        """Copy live ``weights`` into the fixed trainer publish pad and synchronize."""
        return self._copy_to_pads(weights)

    def migrate_packed(
        self,
        *,
        dst_slot: int = 0,
        pad_copy_s: float = 0.0,
        receiver_kvm_id: Optional[str] = None,
        report_timings: bool = True,
    ) -> WeightTransferStats:
        """Trigger ``POST /migrate`` for weights already packed into ``slot 0``.

        Pure HTTP RPC — safe to execute on a background thread while the trainer
        runs forward/backward and the rollout worker generates from its model buffers.
        """
        with self._seq_lock:
            self._seq += 1
            cmd_id = self._session_id + self._seq
        # Every tier uses KvChunkTensorType.Snapshot, so [0, 1) expands to each
        # tier's full [0, max_sequence_length) extent in one RPC.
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
        target_receiver = receiver_kvm_id if receiver_kvm_id is not None else self.receiver_kvm_id
        if target_receiver:
            payload["receiver"] = target_receiver

        t_mig = time.perf_counter()
        resp_json = http_json(f"{self.kvm_url}/migrate", payload, method="POST", timeout_s=self.http_timeout_s)
        migrate_rpc_s = time.perf_counter() - t_mig
        total_s = float(pad_copy_s) + migrate_rpc_s

        if resp_json.get("status") != "SUCCESSFUL":
            raise RuntimeError(f"Weight migration failed: {resp_json}")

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
            kvm_response=resp_json,
        )

    def migrate_packed_multi(
        self,
        targets: Sequence[Tuple[Optional[str], int]],
        *,
        pad_copy_s: float = 0.0,
        report_timings: bool = True,
    ) -> WeightTransferStats:
        """Fan out ``POST /migrate`` concurrently from the packed pad to multiple PD targets.

        Each target is ``(receiver_kvm_id, dst_slot)``. Returns aggregate
        :class:`WeightTransferStats` whose ``migrate_rpc_s`` is the wall-clock
        fan-out time across all receivers and whose ``total_bytes`` sums the
        bytes delivered across all targets.
        """
        if not targets:
            raise ValueError("migrate_packed_multi requires at least one target")
        if len(targets) == 1:
            recv_id, slot = targets[0]
            return self.migrate_packed(
                dst_slot=slot,
                pad_copy_s=pad_copy_s,
                receiver_kvm_id=recv_id,
                report_timings=report_timings,
            )

        t_all = time.perf_counter()
        per_target: List[WeightTransferStats] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(targets), thread_name_prefix="kvm-fanout") as pool:
            futs = [
                pool.submit(
                    self.migrate_packed,
                    dst_slot=int(slot),
                    pad_copy_s=0.0,
                    receiver_kvm_id=recv_id,
                    report_timings=report_timings,
                )
                for recv_id, slot in targets
            ]
            for fut in futs:
                per_target.append(fut.result())
        migrate_rpc_s = time.perf_counter() - t_all
        total_s = float(pad_copy_s) + migrate_rpc_s
        total_bytes = sum(s.total_bytes for s in per_target)
        num_chunks = sum(s.num_chunks for s in per_target)
        rpc_gbps = (total_bytes / 1e9) / migrate_rpc_s if migrate_rpc_s > 0 else 0.0
        effective_gbps = (total_bytes / 1e9) / total_s if total_s > 0 else 0.0
        return WeightTransferStats(
            migration_id=per_target[-1].migration_id,
            dst_slot=per_target[0].dst_slot,
            total_bytes=total_bytes,
            num_chunks=num_chunks,
            pad_copy_s=float(pad_copy_s),
            migrate_rpc_s=migrate_rpc_s,
            total_s=total_s,
            rpc_gbps=rpc_gbps,
            effective_gbps=effective_gbps,
            kvm_response={
                "status": "SUCCESSFUL",
                "targets": [
                    {
                        "receiver": targets[i][0],
                        "dst_slot": per_target[i].dst_slot,
                        "migrate_rpc_s": per_target[i].migrate_rpc_s,
                        "rpc_gbps": per_target[i].rpc_gbps,
                    }
                    for i in range(len(per_target))
                ],
            },
        )

    def send_weights_multi(
        self,
        weights: Mapping[str, "ttnn.Tensor"],
        targets: Sequence[Tuple[Optional[str], int]],
        *,
        report_timings: bool = True,
    ) -> WeightTransferStats:
        """Pack ``weights`` once into the trainer pad and stream to all PD targets concurrently."""
        pad_copy_s = self.pack_weights(weights)
        return self.migrate_packed_multi(targets, pad_copy_s=pad_copy_s, report_timings=report_timings)

    def send_weights(
        self,
        weights: Mapping[str, "ttnn.Tensor"],
        *,
        dst_slot: int = 0,
        report_timings: bool = True,
    ) -> WeightTransferStats:
        """Copy ``weights`` into the fixed publish pad and trigger ``POST /migrate``."""
        pad_copy_s = self.pack_weights(weights)
        return self.migrate_packed(
            dst_slot=dst_slot,
            pad_copy_s=pad_copy_s,
            report_timings=report_timings,
        )


class KvmWeightReceiver:
    """Rollout-side DRAM weight receiver backed by ``KvChunkAddressTable``.

    Supports single-device, multi-submesh DP, and multi-device TP/SP meshes
    (e.g., 4x8 SP=4/TP=8 ``models/demos/llama_3p1_8b_d_p`` prefill).
    """

    def __init__(
        self,
        *,
        submeshes: Sequence[Any],
        manifest: Optional[Sequence[Mapping[str, Any]]] = None,
        live_weights: Optional[Mapping[str, "ttnn.Tensor"]] = None,
        host_name: str = "decode-0",
        mesh_id_override: Optional[int] = 1,
        max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
        pb_path: str,
        num_slots: int = 1,
        allow_sharded: bool = False,
        allow_row_major: bool = False,
    ) -> None:
        if num_slots < 1:
            raise ValueError(f"KvmWeightReceiver requires num_slots >= 1, got {num_slots}")
        if manifest is None and live_weights is None:
            raise ValueError("KvmWeightReceiver requires either manifest or live_weights")
        self.submeshes = list(submeshes)
        if not self.submeshes:
            raise ValueError("KvmWeightReceiver requires at least one submesh")
        self.direct_dram: bool = live_weights is not None
        if self.direct_dram:
            if len(self.submeshes) != 1 or num_slots != 1:
                raise ValueError("KvmWeightReceiver live_weights direct_dram mode requires 1 submesh and num_slots=1")
            self.allow_sharded = True
            self.allow_row_major = True
            self.manifest = (
                list(manifest)
                if manifest is not None
                else extract_weight_manifest(live_weights, allow_sharded=True, allow_row_major=True)
            )
            self.slot_pads: List[Dict[str, List["ttnn.Tensor"]]] = [
                {k: [live_weights[k]] for k in sorted(live_weights.keys())}
            ]
        else:
            self.manifest = list(manifest)
            inferred_sharded = any(
                entry.get("shard_dims") and any(d is not None for d in entry["shard_dims"])
                for entry in self.manifest
            )
            inferred_row_major = any(str(entry.get("layout", "TILE")) == "ROW_MAJOR" for entry in self.manifest)
            self.allow_sharded = bool(allow_sharded or inferred_sharded)
            self.allow_row_major = bool(allow_row_major or inferred_row_major)
            self.slot_pads = allocate_weight_pads(
                self.manifest, self.submeshes, num_slots=num_slots
            )
        self.host_name = host_name
        self.num_slots = int(num_slots)
        self.active_slot: int = 0

        self.table, self.summary = build_weight_kv_chunk_table(
            self.slot_pads,
            devices=self.submeshes,
            host_name=host_name,
            mesh_id_override=mesh_id_override,
            max_chunk_bytes=max_chunk_bytes,
            pb_path=pb_path,
            allow_sharded=self.allow_sharded,
            allow_row_major=self.allow_row_major,
        )
        logger.info(
            "KvmWeightReceiver initialized (%s): %d submeshes (%d devices), %d slots, %d tensors, %d chunks (%.2f MiB) -> %s",
            "direct_dram" if self.direct_dram else "staged",
            len(self.submeshes),
            sum(int(sm.get_num_devices()) for sm in self.submeshes),
            self.num_slots,
            self.summary.num_tensors,
            self.summary.num_chunks,
            self.summary.total_bytes / (1024 * 1024),
            pb_path,
        )

    def close(self) -> None:
        """Deallocate owned staging DRAM pads (no-op for direct_dram live weights)."""
        if not self.direct_dram:
            for slot_pad in self.slot_pads:
                for tensors in slot_pad.values():
                    for pad in tensors:
                        ttnn.deallocate(pad)
        self.slot_pads.clear()

    def next_landing_slot(self) -> int:
        """Return the staging slot for the next incoming weight transfer."""
        return (self.active_slot + 1) % self.num_slots

    def slot_weight_dicts(self, slot: int) -> List[Dict[str, "ttnn.Tensor"]]:
        """Return per-submesh ``{hf_key: ttnn.Tensor}`` dicts for ``slot``."""
        if not self.slot_pads:
            raise RuntimeError("KvmWeightReceiver has been closed")
        pads = self.slot_pads[slot]
        return [{k: pads[k][i] for k in self.summary.keys} for i in range(len(self.submeshes))]

    def commit_slot(self, slot: int, *, sampler: Any, version: int) -> float:
        """Apply landed DRAM weights from ``slot`` onto ``sampler`` and update ``active_slot``."""
        t0 = time.perf_counter()
        per_submesh = self.slot_weight_dicts(slot)
        sampler.update_weights(per_submesh, version)
        for sm in self.submeshes:
            ttnn.synchronize_device(sm)
        self.active_slot = int(slot)
        return time.perf_counter() - t0


class MultiPoolKvmWeightSender:
    """Routes weight packing & KVM migration across heterogeneous P/D target pools.

    Because ``kv_manager`` enforces a single ``KvChunkAddressTable`` schema per
    sender-receiver formation, heterogeneous disaggregated P/D (e.g. ``tt-metal``
    bf16 TP=8 prefill + ``tt-blaze`` bfp8 ``StagedWeights`` arena decode) runs
    one dedicated sender per target pool and fans out ``POST /migrate`` across
    all pools concurrently.
    """

    def __init__(
        self,
        senders_by_kvm_id: Mapping[str, Any],
        *,
        extract_weights_fn: Optional[Any] = None,
        requires_pause_before_migrate: bool = True,
    ) -> None:
        if not senders_by_kvm_id:
            raise ValueError("MultiPoolKvmWeightSender requires at least one pool sender")
        self.senders: Dict[str, Any] = dict(senders_by_kvm_id)
        self._extract_weights_fn = extract_weights_fn
        self.requires_pause_before_migrate: bool = bool(requires_pause_before_migrate)
        self._unique_senders: List[Any] = []
        seen: set[int] = set()
        for snd in self.senders.values():
            if id(snd) not in seen:
                seen.add(id(snd))
                self._unique_senders.append(snd)
        self.summary = WeightTableSummary(
            num_tensors=sum(s.summary.num_tensors for s in self._unique_senders),
            num_slots=1,
            num_chunks=sum(s.summary.num_chunks for s in self._unique_senders),
            total_bytes=sum(s.summary.total_bytes for s in self._unique_senders),
            max_chunk_bytes=max(s.summary.max_chunk_bytes for s in self._unique_senders),
            num_dram_banks=self._unique_senders[0].summary.num_dram_banks,
            keys=tuple(k for s in self._unique_senders for k in s.summary.keys),
            pb_path=",".join(s.summary.pb_path for s in self._unique_senders if s.summary.pb_path) or None,
        )

    def extract_weights(self, model: Any) -> Any:
        if self._extract_weights_fn is not None:
            return self._extract_weights_fn(model)
        from ..grpo_ttml_model import weights_hf_host_dict

        return weights_hf_host_dict(model)

    def wait_ready(self, timeout_s: float = 120.0) -> Dict[str, Any]:
        results: Dict[str, Any] = {}
        for kvm_id, snd in self.senders.items():
            results[kvm_id] = snd.wait_ready(timeout_s=timeout_s)
        return {"status": "ok", "pools": results}

    def close(self) -> None:
        for snd in self._unique_senders:
            snd.close()

    def pack_weights(self, weights: Mapping[str, Any]) -> float:
        t0 = time.perf_counter()
        for snd in self._unique_senders:
            snd.pack_weights(weights)
        return time.perf_counter() - t0

    def migrate_packed(
        self,
        *,
        dst_slot: int = 0,
        pad_copy_s: float = 0.0,
        receiver_kvm_id: Optional[str] = None,
        report_timings: bool = True,
    ) -> WeightTransferStats:
        if receiver_kvm_id is None:
            if len(self.senders) != 1:
                raise ValueError("MultiPoolKvmWeightSender.migrate_packed requires receiver_kvm_id")
            receiver_kvm_id = next(iter(self.senders))
        snd = self.senders[receiver_kvm_id]
        return snd.migrate_packed(
            dst_slot=dst_slot,
            pad_copy_s=pad_copy_s,
            receiver_kvm_id=receiver_kvm_id,
            report_timings=report_timings,
        )

    def migrate_packed_multi(
        self,
        targets: Sequence[Tuple[Optional[str], int]],
        *,
        pad_copy_s: float = 0.0,
        report_timings: bool = True,
    ) -> WeightTransferStats:
        if not targets:
            raise ValueError("migrate_packed_multi requires at least one target")
        # Deduplicate (receiver_kvm_id, dst_slot) pairs: e.g. a prefill pool may register
        # both its runner control endpoint and its Dynamo worker control endpoint under the
        # same kvm_id so both pause/flush, while only one DRAM transfer is needed.
        unique_targets: List[Tuple[Optional[str], int]] = []
        seen_targets = set()
        for recv_id, slot in targets:
            key = (recv_id, int(slot))
            if key not in seen_targets:
                seen_targets.add(key)
                unique_targets.append(key)
        t_all = time.perf_counter()
        per_target: List[WeightTransferStats] = []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=len(unique_targets), thread_name_prefix="kvm-multipool"
        ) as pool:
            futs = [
                pool.submit(
                    self.migrate_packed,
                    dst_slot=int(slot),
                    pad_copy_s=0.0,
                    receiver_kvm_id=recv_id,
                    report_timings=report_timings,
                )
                for recv_id, slot in unique_targets
            ]
            for fut in futs:
                per_target.append(fut.result())
        migrate_rpc_s = time.perf_counter() - t_all
        total_s = float(pad_copy_s) + migrate_rpc_s
        total_bytes = sum(s.total_bytes for s in per_target)
        num_chunks = sum(s.num_chunks for s in per_target)
        rpc_gbps = (total_bytes / 1e9) / migrate_rpc_s if migrate_rpc_s > 0 else 0.0
        effective_gbps = (total_bytes / 1e9) / total_s if total_s > 0 else 0.0
        return WeightTransferStats(
            migration_id=per_target[-1].migration_id,
            dst_slot=per_target[0].dst_slot,
            total_bytes=total_bytes,
            num_chunks=num_chunks,
            pad_copy_s=float(pad_copy_s),
            migrate_rpc_s=migrate_rpc_s,
            total_s=total_s,
            rpc_gbps=rpc_gbps,
            effective_gbps=effective_gbps,
            kvm_response={
                "status": "SUCCESSFUL",
                "targets": [
                    {
                        "receiver": unique_targets[i][0],
                        "dst_slot": per_target[i].dst_slot,
                        "migrate_rpc_s": per_target[i].migrate_rpc_s,
                        "rpc_gbps": per_target[i].rpc_gbps,
                    }
                    for i in range(len(per_target))
                ],
            },
        )

    def send_weights_multi(
        self,
        weights: Mapping[str, Any],
        targets: Sequence[Tuple[Optional[str], int]],
        *,
        report_timings: bool = True,
    ) -> WeightTransferStats:
        pad_copy_s = self.pack_weights(weights)
        return self.migrate_packed_multi(targets, pad_copy_s=pad_copy_s, report_timings=report_timings)

    def send_weights(
        self,
        weights: Mapping[str, Any],
        *,
        dst_slot: int = 0,
        report_timings: bool = True,
    ) -> WeightTransferStats:
        pad_copy_s = self.pack_weights(weights)
        targets = [(kvm_id, dst_slot) for kvm_id in self.senders.keys()]
        return self.migrate_packed_multi(targets, pad_copy_s=pad_copy_s, report_timings=report_timings)
