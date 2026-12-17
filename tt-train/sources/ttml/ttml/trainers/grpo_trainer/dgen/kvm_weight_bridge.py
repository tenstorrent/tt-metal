# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Chip-to-chip weight transport over ``tt-d-gen``'s unmodified ``kv_manager``.

Trainer side (:class:`KvmWeightSender`):
  - Allocates 1 fixed-address DRAM publish pad (``slot 0``) on the trainer mesh
    and exports ``train_weights.pb`` once at startup.
  - On each ``send_weights(weights, dst_slot=...)``:
      1. On-chip copies ``weights[k]`` -> ``send_pads[k]`` (handles dynamic views
         such as Qwen3's fused ``kv_proj`` split into ``k_proj`` / ``v_proj``) and
         synchronizes the trainer device.
      2. Issues one HTTP ``POST /migrate`` to the trainer's ``kv_manager`` moving
         ``layer [0, 1)``, ``positions [0, num_chunks)``, ``src_slot=0 -> dst_slot``.
         ``kv_manager`` reads trainer DRAM via DRISC ``DmkDeviceIO``, transfers
         via Mooncake ``TransferEngine`` (RDMA or TCP), and writes directly into
         the rollout chip's ``recv_pads[dst_slot]`` DRAM.

Rollout side (:class:`KvmWeightReceiver`):
  - Allocates 2 fixed-address ping-pong DRAM staging pads (``slot 0`` and ``slot 1``)
    across all rollout submeshes and exports ``rollout_weights.pb`` once at startup.
  - ``commit_slot(slot, models_or_sampler, version)`` applies ``recv_pads[slot]``
    on-device via ``Transformer.update_weights(hf_state_dict, hf_rope=False)`` and
    advances the active slot.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import ttnn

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
    wire_gbps: float
    effective_gbps: float
    kvm_response: Dict[str, Any]


def wait_for_kvm_ready(kvm_url: str, *, timeout_s: float = 120.0, poll_interval_s: float = 0.25) -> Dict[str, Any]:
    """Poll ``GET {kvm_url}/health`` until HTTP 200 (formation + peer tables ready)."""
    base = kvm_url.rstrip("/")
    deadline = time.monotonic() + timeout_s
    last_err: Optional[str] = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=5.0) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                if resp.status == 200:
                    try:
                        return json.loads(body) if body.strip() else {"status": "ok"}
                    except json.JSONDecodeError:
                        return {"status": body.strip()}
                last_err = f"HTTP {resp.status}: {body}"
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
        time.sleep(poll_interval_s)
    raise TimeoutError(f"kv_manager at {base} did not become healthy within {timeout_s}s (last error: {last_err})")


class KvmWeightSender:
    """Trainer-side weight publisher backed by ``tt-d-gen`` ``kv_manager``."""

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

    def wait_ready(self, timeout_s: float = 120.0) -> Dict[str, Any]:
        return wait_for_kvm_ready(self.kvm_url, timeout_s=timeout_s)

    def _copy_to_pads(self, weights: Mapping[str, "ttnn.Tensor"]) -> float:
        t0 = time.perf_counter()
        for key in self.summary.keys:
            src = weights[key]
            dst = self.send_pads[key]
            ttnn.copy(src, dst)
        ttnn.synchronize_device(self.mesh_device)
        return time.perf_counter() - t0

    def pack_weights(self, weights: Mapping[str, "ttnn.Tensor"]) -> float:
        """Copy live ``weights`` into the fixed trainer publish pad and synchronize."""
        return self._copy_to_pads(weights)

    def migrate_packed(
        self,
        *,
        dst_slot: int,
        pad_copy_s: float = 0.0,
        receiver_kvm_id: Optional[str] = None,
        report_timings: bool = True,
    ) -> WeightTransferStats:
        """Trigger ``POST /migrate`` for weights already packed into ``slot 0``.

        Pure HTTP RPC — safe to execute on a background thread while the trainer
        runs forward/backward and the rollout worker generates from its active slot.
        """
        with self._seq_lock:
            self._seq += 1
            cmd_id = self._session_id + self._seq
        # Every tier config uses KvChunkTensorType.Snapshot, so kv_manager expands
        # [0, 1) to [0, config.max_sequence_length) for every tier in one RPC.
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

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.kvm_url}/migrate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t_mig = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.http_timeout_s) as resp:
                resp_text = resp.read().decode("utf-8", errors="replace")
                http_status = resp.status
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"kv_manager POST /migrate failed with HTTP {exc.code}: {err_body}") from exc
        migrate_rpc_s = time.perf_counter() - t_mig
        total_s = float(pad_copy_s) + migrate_rpc_s

        resp_json = json.loads(resp_text) if resp_text.strip() else {}
        if http_status != 200 or resp_json.get("status") != "SUCCESSFUL":
            raise RuntimeError(f"kv_manager migration failed (HTTP {http_status}): {resp_json}")

        total_bytes = self.summary.total_bytes
        wire_gbps = (total_bytes / 1e9) / migrate_rpc_s if migrate_rpc_s > 0 else 0.0
        effective_gbps = (total_bytes / 1e9) / total_s if total_s > 0 else 0.0
        return WeightTransferStats(
            migration_id=cmd_id,
            dst_slot=int(dst_slot),
            total_bytes=total_bytes,
            num_chunks=self.summary.num_chunks,
            pad_copy_s=float(pad_copy_s),
            migrate_rpc_s=migrate_rpc_s,
            total_s=total_s,
            wire_gbps=wire_gbps,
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
        wire_gbps = (total_bytes / 1e9) / migrate_rpc_s if migrate_rpc_s > 0 else 0.0
        effective_gbps = (total_bytes / 1e9) / total_s if total_s > 0 else 0.0
        return WeightTransferStats(
            migration_id=per_target[-1].migration_id,
            dst_slot=per_target[0].dst_slot,
            total_bytes=total_bytes,
            num_chunks=num_chunks,
            pad_copy_s=float(pad_copy_s),
            migrate_rpc_s=migrate_rpc_s,
            total_s=total_s,
            wire_gbps=wire_gbps,
            effective_gbps=effective_gbps,
            kvm_response={
                "status": "SUCCESSFUL",
                "targets": [
                    {
                        "receiver": targets[i][0],
                        "dst_slot": per_target[i].dst_slot,
                        "migrate_rpc_s": per_target[i].migrate_rpc_s,
                        "wire_gbps": per_target[i].wire_gbps,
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
        dst_slot: int,
        receiver_kvm_id: Optional[str] = None,
        report_timings: bool = True,
    ) -> WeightTransferStats:
        """Copy ``weights`` into the fixed publish pad and trigger ``POST /migrate``."""
        pad_copy_s = self.pack_weights(weights)
        return self.migrate_packed(
            dst_slot=dst_slot,
            pad_copy_s=pad_copy_s,
            receiver_kvm_id=receiver_kvm_id,
            report_timings=report_timings,
        )


class KvmWeightReceiver:
    """Rollout-side double-buffered DRAM weight receiver for ``kv_manager``."""

    def __init__(
        self,
        *,
        submeshes: Sequence[Any],
        manifest: Sequence[Mapping[str, Any]],
        host_name: str = "decode-0",
        mesh_id_override: Optional[int] = 1,
        max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
        pb_path: str,
        num_slots: int = 2,
    ) -> None:
        if num_slots < 2:
            raise ValueError(f"KvmWeightReceiver requires num_slots >= 2 for ping-pong staging, got {num_slots}")
        self.submeshes = list(submeshes)
        self.manifest = list(manifest)
        self.host_name = host_name
        self.num_slots = int(num_slots)
        self.active_slot: int = 0

        # slots[slot_idx][key] = [tensor_on_submesh_0, tensor_on_submesh_1, ...]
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

    def next_landing_slot(self) -> int:
        """Return the inactive staging slot safe for ``kv_manager`` to write into."""
        return (self.active_slot + 1) % self.num_slots

    def slot_weight_dicts(self, slot: int) -> List[Dict[str, "ttnn.Tensor"]]:
        """Return per-submesh ``{hf_key: ttnn.Tensor}`` dicts for ``slot``."""
        pads = self.slot_pads[slot]
        return [{k: pads[k][i] for k in self.summary.keys} for i in range(len(self.submeshes))]

    def commit_slot(self, slot: int, *, sampler: Any, version: int) -> float:
        """Apply landed DRAM weights from ``slot`` onto ``sampler`` and swap active slot."""
        t0 = time.perf_counter()
        per_submesh = self.slot_weight_dicts(slot)
        # TTTRolloutSampler.update_weights expects a list of per-submesh dicts.
        sampler.update_weights(per_submesh, version)
        for sm in self.submeshes:
            ttnn.synchronize_device(sm)
        self.active_slot = int(slot)
        return time.perf_counter() - t0
