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
    """Trainer-side weight publisher backed by the disaggregated transfer HTTP API."""

    def __init__(
        self,
        *,
        mesh_device: Any,
        template_weights: Mapping[str, "ttnn.Tensor"],
        kvm_url: str,
        host_name: str = "prefill-0",
        receiver_kvm_id: Optional[str] = None,
        mesh_id_override: Optional[int] = 0,
        max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
        pb_path: str,
        http_timeout_s: float = 120.0,
    ) -> None:
        if mesh_device.get_num_devices() != 1:
            raise NotImplementedError(
                f"KvmWeightSender currently supports a single-device mesh "
                f"(got {mesh_device.get_num_devices()} devices); multi-device meshes are tracked in #70992."
            )
        self.mesh_device = mesh_device
        self.kvm_url = kvm_url.rstrip("/")
        self.host_name = host_name
        self.receiver_kvm_id = receiver_kvm_id
        self.http_timeout_s = float(http_timeout_s)

        self.manifest = extract_weight_manifest(template_weights)
        self.send_pads: Dict[str, "ttnn.Tensor"] = allocate_weight_pads(self.manifest, mesh_device, num_slots=1)[0]
        self.table, self.summary = build_weight_kv_chunk_table(
            [self.send_pads],
            devices=mesh_device,
            host_name=host_name,
            mesh_id_override=mesh_id_override,
            max_chunk_bytes=max_chunk_bytes,
            pb_path=pb_path,
        )
        self._session_id: int = int(time.time_ns())
        self._seq: int = 0
        self._seq_lock = threading.Lock()
        logger.info(
            "KvmWeightSender initialized: %d tensors, %d chunks (%.2f MiB) -> %s",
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

    def _copy_to_pads(self, weights: Mapping[str, "ttnn.Tensor"]) -> float:
        if not self.send_pads:
            raise RuntimeError("KvmWeightSender has been closed")
        t0 = time.perf_counter()
        for key in self.summary.keys:
            ttnn.copy(weights[key], self.send_pads[key])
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
    """Rollout-side DRAM weight receiver backed by ``KvChunkAddressTable``."""

    def __init__(
        self,
        *,
        submeshes: Sequence[Any],
        manifest: Sequence[Mapping[str, Any]],
        host_name: str = "decode-0",
        mesh_id_override: Optional[int] = 1,
        max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
        pb_path: str,
        num_slots: int = 1,
    ) -> None:
        if num_slots < 1:
            raise ValueError(f"KvmWeightReceiver requires num_slots >= 1, got {num_slots}")
        self.submeshes = list(submeshes)
        if len(self.submeshes) != 1 or self.submeshes[0].get_num_devices() != 1:
            raise NotImplementedError(
                "KvmWeightReceiver currently supports a single single-device rollout mesh; "
                "multi-device rollout meshes are tracked in #70992."
            )
        self.manifest = list(manifest)
        self.host_name = host_name
        self.num_slots = int(num_slots)
        self.active_slot: int = 0

        self.slot_pads: List[Dict[str, List["ttnn.Tensor"]]] = allocate_weight_pads(
            self.manifest, self.submeshes, num_slots=self.num_slots
        )
        self.table, self.summary = build_weight_kv_chunk_table(
            self.slot_pads,
            devices=self.submeshes,
            host_name=host_name,
            mesh_id_override=mesh_id_override,
            max_chunk_bytes=max_chunk_bytes,
            pb_path=pb_path,
        )
        logger.info(
            "KvmWeightReceiver initialized: %d submeshes, %d slots, %d tensors, %d chunks (%.2f MiB) -> %s",
            len(self.submeshes),
            self.num_slots,
            self.summary.num_tensors,
            self.summary.num_chunks,
            self.summary.total_bytes / (1024 * 1024),
            pb_path,
        )

    def close(self) -> None:
        """Deallocate all staging DRAM pads."""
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
