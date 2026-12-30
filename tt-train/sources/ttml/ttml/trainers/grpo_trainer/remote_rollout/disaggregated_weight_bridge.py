# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Chip-to-chip weight transport over the disaggregated transfer HTTP API.

Trainer side (:class:`DisaggregatedWeightSender`):
  - Allocates 1 fixed-address DRAM publish pad (``slot 0``) on a single-device
    trainer mesh and exports ``train_weights.pb`` once at startup.
  - On each ``send_weights(weights, dst_slot=...)``:
      1. Validates keys, tensor contracts, and shapes upfront, then on-chip
         copies ``weights[k]`` -> ``send_pads[k]`` (handling dynamic views such
         as fused ``kv_proj`` split into ``k_proj`` / ``v_proj``) and
         synchronizes the trainer device.
      2. Issues one HTTP ``POST /migrate`` moving ``layer [0, 1)``,
         ``positions [0, 1)`` (expanded by ``KvChunkTensorType.Snapshot`` to
         each tier's full chunk extent), ``src_slot=0 -> dst_slot``.
  - ``close()`` deallocates the staging DRAM pads.

Rollout side (:class:`DisaggregatedWeightReceiver`):
  - Allocates fixed-address DRAM staging pads on a single-device rollout mesh
    (default ``num_slots=1``; pass ``num_slots >= 2`` for multi-slot staging)
    and exports ``rollout_weights.pb`` once at startup.
  - ``slot_weight_dicts(slot)`` exposes per-submesh ``{hf_key: ttnn.Tensor}``
    views so callers can apply weights directly or via
    ``commit_slot(slot, *, sampler, version)``.
  - ``close()`` deallocates all staging DRAM pads.
"""

from __future__ import annotations

import http.client
import logging
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import ttnn

from .http_client import http_json, wait_for_http_health
from .weight_table import (
    DEFAULT_MAX_CHUNK_BYTES,
    WeightTableSummary,
    allocate_weight_pads,
    build_weight_chunk_table,
    extract_weight_manifest,
    validate_weight_tensor,
)

logger = logging.getLogger(__name__)


def _copy_host_tensor_to_pad(src_torch: Any, dst_pad: "ttnn.Tensor", mesh_device: Any) -> None:
    """Copy a host ``torch.Tensor`` into an existing fixed-address DRAM pad tensor."""
    import torch

    if not isinstance(src_torch, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor or ttnn.Tensor, got {type(src_torch).__name__}")
    torch_dtype = torch.float32 if dst_pad.dtype == ttnn.DataType.FLOAT32 else torch.bfloat16
    t_cpu = src_torch.detach().to(dtype=torch_dtype, copy=False).contiguous()

    placements = dst_pad.tensor_topology().placements()
    shard_dims = [int(p.dim) if isinstance(p, ttnn.PlacementShard) else None for p in placements]
    has_sharding = any(d is not None for d in shard_dims)
    mesh_shape = tuple(int(x) for x in mesh_device.shape) if hasattr(mesh_device, "shape") else (1, 1)
    mapper = (
        ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=tuple(shard_dims))
        if has_sharding and int(mesh_device.get_num_devices()) > 1
        else ttnn.ReplicateTensorToMesh(mesh_device)
    )
    tmp = ttnn.from_torch(
        t_cpu,
        dtype=dst_pad.dtype,
        layout=dst_pad.layout,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=mapper,
    )
    try:
        ttnn.copy(tmp, dst_pad)
    finally:
        ttnn.deallocate(tmp)


@dataclass(frozen=True)
class WeightTransferStats:
    """Measured timings and throughput for one ``DisaggregatedWeightSender.send_weights`` call.

    Note: ``POST /migrate`` does not report transferred byte counts back in its
    response body, so ``total_bytes``, ``rpc_gbps``, and ``effective_gbps`` are
    derived from the local :class:`WeightTableSummary` rather than server-side
    byte counters.
    """

    migration_id: int
    dst_slot: int
    total_bytes: int
    num_chunks: int
    pad_copy_s: float
    migrate_rpc_s: float
    total_s: float
    rpc_gbps: float
    effective_gbps: float
    response: Dict[str, Any]


def wait_for_transfer_service(
    transfer_url: str, *, timeout_s: float = 120.0, poll_interval_s: float = 0.25
) -> Dict[str, Any]:
    """Poll ``GET {transfer_url}/health`` until HTTP 200."""
    return wait_for_http_health(
        transfer_url,
        service_name="Transfer service",
        timeout_s=timeout_s,
        poll_interval_s=poll_interval_s,
    )


class DisaggregatedWeightSender:
    """Trainer-side weight publisher backed by the disaggregated transfer HTTP API."""

    def __init__(
        self,
        *,
        mesh_device: Any,
        template_weights: Optional[Mapping[str, "ttnn.Tensor"]] = None,
        manifest: Optional[Sequence[Mapping[str, Any]]] = None,
        transfer_url: str,
        host_name: str = "trainer-0",
        receiver_id: Optional[str] = None,
        mesh_id_override: Optional[int] = 0,
        max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
        pb_path: str,
        http_timeout_s: float = 120.0,
        allow_sharded: bool = False,
        allow_row_major: bool = False,
        pack_fn: Optional[Callable[[Mapping[str, Any]], Mapping[str, Any]]] = None,
    ) -> None:
        if template_weights is None and manifest is None:
            raise ValueError("DisaggregatedWeightSender requires either template_weights or manifest")
        if float(http_timeout_s) <= 0:
            raise ValueError(f"http_timeout_s must be > 0, got {http_timeout_s!r}")

        self.mesh_device = mesh_device
        self.transfer_url = transfer_url.rstrip("/")
        self.host_name = host_name
        self.receiver_id = receiver_id
        self.http_timeout_s = float(http_timeout_s)
        self.allow_sharded = bool(allow_sharded)
        self.allow_row_major = bool(allow_row_major)
        self._pack_fn = pack_fn
        self._session_id: int = int(time.time_ns())
        self._seq: int = 0
        self._seq_lock = threading.Lock()
        self._active_migrations: set[int] = set()
        self._unsettled_migrations: set[int] = set()

        if manifest is not None:
            self.manifest = [dict(e) for e in manifest]
        else:
            assert template_weights is not None
            self.manifest = extract_weight_manifest(
                template_weights,
                allow_sharded=self.allow_sharded,
                allow_row_major=self.allow_row_major,
            )
        self.send_pads: Dict[str, "ttnn.Tensor"] = allocate_weight_pads(
            self.manifest,
            mesh_device,
            num_slots=1,
            allow_row_major=self.allow_row_major,
        )[0]
        try:
            self.table, summary = build_weight_chunk_table(
                [self.send_pads],
                devices=mesh_device,
                host_name=host_name,
                mesh_id_override=mesh_id_override,
                max_chunk_bytes=max_chunk_bytes,
                pb_path=pb_path,
                allow_sharded=self.allow_sharded,
                allow_row_major=self.allow_row_major,
            )
            self.summary: WeightTableSummary = summary
        except BaseException:
            self.close()
            raise

        logger.info(
            "DisaggregatedWeightSender initialized: %d tensors, %d chunks (%.2f MiB) -> %s",
            self.summary.num_tensors,
            self.summary.num_chunks,
            self.summary.total_bytes / (1024 * 1024),
            pb_path,
        )

    @property
    def _unsettled_migration_id(self) -> Optional[int]:
        with self._seq_lock:
            return min(self._unsettled_migrations) if self._unsettled_migrations else None

    @_unsettled_migration_id.setter
    def _unsettled_migration_id(self, value: Optional[int]) -> None:
        with self._seq_lock:
            self._unsettled_migrations.clear()
            if value is not None:
                self._unsettled_migrations.add(int(value))

    def close(self) -> None:
        """Deallocate the staging DRAM pads unless a migration may still be reading them."""
        with self._seq_lock:
            pending = self._active_migrations | self._unsettled_migrations
            pending_id = min(pending) if pending else None
        if pending_id is not None:
            logger.error(
                "DisaggregatedWeightSender.close(): migration %d has not settled; "
                "retaining staging DRAM pads so an active transfer is not freed out from under the device.",
                pending_id,
            )
            return
        for pad in self.send_pads.values():
            ttnn.deallocate(pad)
        self.send_pads.clear()

    def wait_ready(self, timeout_s: float = 120.0) -> Dict[str, Any]:
        return wait_for_transfer_service(self.transfer_url, timeout_s=timeout_s)

    def _copy_to_pads(self, weights: Mapping[str, Any]) -> float:
        if not self.send_pads:
            raise RuntimeError("DisaggregatedWeightSender has been closed")
        with self._seq_lock:
            pending = self._active_migrations | self._unsettled_migrations
            pending_id = min(pending) if pending else None
        if pending_id is not None:
            raise RuntimeError(
                f"DisaggregatedWeightSender cannot overwrite publish pad while migration "
                f"{pending_id} is unsettled"
            )

        t0 = time.perf_counter()
        if self._pack_fn is not None:
            weights = self._pack_fn(weights)

        expected_keys = set(self.summary.keys)
        actual_keys = set(weights.keys())
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            raise ValueError(f"Weight keys mismatch (missing={missing[:5]}, extra={extra[:5]})")

        # Validate every ttnn source tensor before queuing any copies so failures never leave torn pads.
        for key in self.summary.keys:
            src = weights[key]
            if isinstance(src, ttnn.Tensor):
                validate_weight_tensor(key, src, allow_sharded=self.allow_sharded, allow_row_major=self.allow_row_major)
                dst = self.send_pads[key]
                src_shape = (tuple(int(d) for d in src.shape), tuple(int(d) for d in src.padded_shape))
                dst_shape = (tuple(int(d) for d in dst.shape), tuple(int(d) for d in dst.padded_shape))
                if src_shape != dst_shape:
                    raise ValueError(
                        f"Weight '{key}' shape/padded_shape {src_shape} does not match staging pad {dst_shape}"
                    )

        for key in self.summary.keys:
            src = weights[key]
            dst = self.send_pads[key]
            if isinstance(src, ttnn.Tensor):
                ttnn.copy(src, dst)
            else:
                _copy_host_tensor_to_pad(src, dst, self.mesh_device)
        ttnn.synchronize_device(self.mesh_device)
        return time.perf_counter() - t0

    def pack_weights(self, weights: Mapping[str, Any]) -> float:
        """Copy ``weights`` into the fixed staging DRAM pad and synchronize the device."""
        return self._copy_to_pads(weights)

    def migrate_packed(
        self,
        *,
        dst_slot: int = 0,
        receiver_id: Optional[str] = None,
        report_timings: bool = True,
        pad_copy_s: float = 0.0,
    ) -> WeightTransferStats:
        """Trigger ``POST /migrate`` for weights already packed in the staging DRAM pad."""
        if not self.send_pads:
            raise RuntimeError("DisaggregatedWeightSender has been closed")
        if isinstance(dst_slot, bool) or not isinstance(dst_slot, int) or dst_slot < 0:
            raise ValueError(f"dst_slot must be a non-negative int, got {dst_slot!r}")

        with self._seq_lock:
            if self._unsettled_migrations:
                pending_id = min(self._unsettled_migrations)
                raise RuntimeError(
                    f"DisaggregatedWeightSender cannot overwrite publish pad while migration "
                    f"{pending_id} is unsettled"
                )
            self._seq += 1
            cmd_id = self._session_id + self._seq
            self._active_migrations.add(cmd_id)

        # Every tier uses KvChunkTensorType.Snapshot, so [0, 1) expands to each
        # tier's full [0, max_sequence_length) extent in one RPC.
        payload: Dict[str, Any] = {
            "v": 1,
            "command_session_id": self._session_id,
            "command_id": cmd_id,
            "migration_id": cmd_id,
            "src_slot": 0,
            "dst_slot": dst_slot,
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

        settled = False
        t_mig = time.perf_counter()
        try:
            try:
                resp_json = http_json(
                    f"{self.transfer_url}/migrate",
                    payload,
                    method="POST",
                    timeout_s=self.http_timeout_s,
                    expected_status=200,
                    strict_json=True,
                )
            except RuntimeError as exc:
                cause = exc.__cause__
                # Transport/timeout errors leave transfer settlement unknown; keep pad fenced.
                if isinstance(cause, urllib.error.HTTPError):
                    msg_compact = str(exc).replace(" ", "")
                    if '"settled":false' not in msg_compact:
                        settled = True
                elif cause is None or not isinstance(
                    cause, (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException)
                ):
                    # Unexpected HTTP status or invalid/non-object JSON came from an HTTP response.
                    settled = True
                raise
            if resp_json.get("settled") is False:
                raise RuntimeError(f"Weight migration {cmd_id} reported settled=False: {resp_json}")
            settled = True
        finally:
            with self._seq_lock:
                self._active_migrations.discard(cmd_id)
                if not settled:
                    self._unsettled_migrations.add(cmd_id)

        migrate_rpc_s = time.perf_counter() - t_mig
        total_s = pad_copy_s + migrate_rpc_s

        if resp_json.get("status") != "SUCCESSFUL":
            raise RuntimeError(f"Weight migration {cmd_id} failed at {self.transfer_url}: {resp_json}")
        for id_key in ("migrationId", "migration_id"):
            if id_key in resp_json and resp_json[id_key] is not None:
                if isinstance(resp_json[id_key], bool) or int(resp_json[id_key]) != cmd_id:
                    raise RuntimeError(
                        f"Weight migration {cmd_id} response {id_key}={resp_json[id_key]!r} mismatch: {resp_json}"
                    )

        total_bytes = self.summary.total_bytes
        rpc_gbps = (total_bytes / 1e9) / migrate_rpc_s if migrate_rpc_s > 0 else 0.0
        effective_gbps = (total_bytes / 1e9) / total_s if total_s > 0 else 0.0
        return WeightTransferStats(
            migration_id=cmd_id,
            dst_slot=dst_slot,
            total_bytes=total_bytes,
            num_chunks=self.summary.num_chunks,
            pad_copy_s=pad_copy_s,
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
        """Fan out packed staging-pad weights to multiple ``(receiver_id, dst_slot)`` targets in parallel."""
        if not targets:
            raise ValueError("migrate_packed_multi requires at least one (receiver_id, dst_slot) target")
        if len(targets) == 1:
            rid, slot = targets[0]
            return self.migrate_packed(
                dst_slot=slot, receiver_id=rid, report_timings=report_timings, pad_copy_s=pad_copy_s
            )

        t_mig = time.perf_counter()
        with ThreadPoolExecutor(max_workers=len(targets)) as pool:
            futs = [
                (
                    rid,
                    slot,
                    pool.submit(
                        self.migrate_packed,
                        dst_slot=slot,
                        receiver_id=rid,
                        report_timings=report_timings,
                        pad_copy_s=0.0,
                    ),
                )
                for rid, slot in targets
            ]
            per_target: Dict[str, Any] = {}
            last_stats: Optional[WeightTransferStats] = None
            for rid, slot, fut in futs:
                st = fut.result()
                per_target[rid] = {"dst_slot": slot, "migrate_rpc_s": st.migrate_rpc_s, "response": st.response}
                last_stats = st
        migrate_rpc_s = time.perf_counter() - t_mig
        total_s = pad_copy_s + migrate_rpc_s
        total_bytes = self.summary.total_bytes * len(targets)
        rpc_gbps = (total_bytes / 1e9) / migrate_rpc_s if migrate_rpc_s > 0 else 0.0
        effective_gbps = (total_bytes / 1e9) / total_s if total_s > 0 else 0.0
        assert last_stats is not None
        return WeightTransferStats(
            migration_id=last_stats.migration_id,
            dst_slot=targets[0][1],
            total_bytes=total_bytes,
            num_chunks=self.summary.num_chunks * len(targets),
            pad_copy_s=pad_copy_s,
            migrate_rpc_s=migrate_rpc_s,
            total_s=total_s,
            rpc_gbps=rpc_gbps,
            effective_gbps=effective_gbps,
            response={"status": "SUCCESSFUL", "targets": per_target},
        )

    def send_weights(
        self,
        weights: Mapping[str, Any],
        *,
        dst_slot: int = 0,
        receiver_id: Optional[str] = None,
        report_timings: bool = True,
    ) -> WeightTransferStats:
        """Copy ``weights`` into the fixed publish pad and trigger ``POST /migrate``."""
        if isinstance(dst_slot, bool) or not isinstance(dst_slot, int) or dst_slot < 0:
            raise ValueError(f"dst_slot must be a non-negative int, got {dst_slot!r}")
        pad_copy_s = self.pack_weights(weights)
        return self.migrate_packed(
            dst_slot=dst_slot,
            receiver_id=receiver_id,
            report_timings=report_timings,
            pad_copy_s=pad_copy_s,
        )

    def send_weights_multi(
        self,
        weights: Mapping[str, Any],
        targets: Sequence[Tuple[str, int]],
        *,
        report_timings: bool = True,
    ) -> WeightTransferStats:
        """Pack ``weights`` once and fan out ``POST /migrate`` to every ``(receiver_id, dst_slot)`` target."""
        if not targets:
            raise ValueError("send_weights_multi requires at least one (receiver_id, dst_slot) target")
        pad_copy_s = self.pack_weights(weights)
        return self.migrate_packed_multi(targets, report_timings=report_timings, pad_copy_s=pad_copy_s)


class MultiPoolDisaggregatedWeightSender:
    """Routes weight sync across heterogeneous worker pools (e.g. tt-transformers prefill + Blaze decode).

    Each pool has its own underlying sender (with its own staging layout, weight table,
    and transfer service). ``targets`` are routed by ``receiver_id`` prefix or explicit
    receiver map, deduplicating identical ``(receiver_id, dst_slot)`` pairs so multiple
    workers sharing one transfer receiver only trigger a single migration RPC.
    """

    def __init__(
        self,
        senders_by_receiver: Mapping[str, Any],
        *,
        extract_fn: Optional[Callable[[Any], Any]] = None,
        requires_pause_before_migrate: bool = False,
    ) -> None:
        if not senders_by_receiver:
            raise ValueError("MultiPoolDisaggregatedWeightSender requires at least one receiver sender")
        self._senders_by_receiver: Dict[str, Any] = dict(senders_by_receiver)
        seen_ids: set[int] = set()
        self._unique_senders: List[Any] = []
        for sender in self._senders_by_receiver.values():
            if id(sender) not in seen_ids:
                seen_ids.add(id(sender))
                self._unique_senders.append(sender)
        self._extract_fn = extract_fn
        child_needs_pause = any(
            bool(getattr(sender, "requires_pause_before_migrate", False)) for sender in self._unique_senders
        )
        self.requires_pause_before_migrate = bool(requires_pause_before_migrate) or child_needs_pause
        self.manifest: List[Dict[str, Any]] = []
        self.summary = WeightTableSummary(
            num_tensors=sum(int(s.summary.num_tensors) for s in self._unique_senders),
            num_slots=1,
            num_chunks=sum(int(s.summary.num_chunks) for s in self._unique_senders),
            total_bytes=sum(int(s.summary.total_bytes) for s in self._unique_senders),
            max_chunk_bytes=max(int(s.summary.max_chunk_bytes) for s in self._unique_senders),
            num_dram_banks=int(self._unique_senders[0].summary.num_dram_banks),
            keys=tuple(self._unique_senders[0].summary.keys),
        )

    def extract_weights(self, model: Any) -> Any:
        if self._extract_fn is None:
            from ..grpo_ttml_model import weights_ref_hf_dict

            return weights_ref_hf_dict(model)
        return self._extract_fn(model)

    def wait_ready(self, timeout_s: float = 120.0) -> Dict[str, Any]:
        results: Dict[str, Any] = {}
        for rid, sender in self._senders_by_receiver.items():
            results[rid] = sender.wait_ready(timeout_s=timeout_s)
        return results

    def close(self) -> None:
        for sender in self._unique_senders:
            sender.close()

    def pack_weights(self, weights: Mapping[str, Any]) -> float:
        t0 = time.perf_counter()
        for sender in self._unique_senders:
            sender.pack_weights(weights)
        return time.perf_counter() - t0

    def _group_targets(self, targets: Sequence[Tuple[str, int]]) -> List[Tuple[Any, List[Tuple[str, int]]]]:
        grouped: Dict[int, Tuple[Any, List[Tuple[str, int]]]] = {}
        seen_pairs: Dict[int, set[Tuple[str, int]]] = {}
        for rid, slot in targets:
            if rid not in self._senders_by_receiver:
                raise KeyError(
                    f"Unknown receiver_id {rid!r}; known receivers: {sorted(self._senders_by_receiver.keys())}"
                )
            sender = self._senders_by_receiver[rid]
            sid = id(sender)
            if sid not in grouped:
                grouped[sid] = (sender, [])
                seen_pairs[sid] = set()
            pair = (rid, int(slot))
            if pair not in seen_pairs[sid]:
                seen_pairs[sid].add(pair)
                grouped[sid][1].append(pair)
        return list(grouped.values())

    def migrate_packed_multi(
        self,
        targets: Sequence[Tuple[str, int]],
        *,
        report_timings: bool = True,
        pad_copy_s: float = 0.0,
    ) -> WeightTransferStats:
        if not targets:
            raise ValueError("migrate_packed_multi requires at least one (receiver_id, dst_slot) target")
        groups = self._group_targets(targets)
        t_mig = time.perf_counter()
        per_pool: List[WeightTransferStats] = []
        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            futs = [
                pool.submit(
                    sender.migrate_packed_multi,
                    pool_targets,
                    report_timings=report_timings,
                    pad_copy_s=0.0,
                )
                for sender, pool_targets in groups
            ]
            for fut in futs:
                per_pool.append(fut.result())
        migrate_rpc_s = time.perf_counter() - t_mig
        total_s = pad_copy_s + migrate_rpc_s
        total_bytes = sum(st.total_bytes for st in per_pool)
        num_chunks = sum(st.num_chunks for st in per_pool)
        rpc_gbps = (total_bytes / 1e9) / migrate_rpc_s if migrate_rpc_s > 0 else 0.0
        effective_gbps = (total_bytes / 1e9) / total_s if total_s > 0 else 0.0
        return WeightTransferStats(
            migration_id=per_pool[-1].migration_id,
            dst_slot=targets[0][1],
            total_bytes=total_bytes,
            num_chunks=num_chunks,
            pad_copy_s=pad_copy_s,
            migrate_rpc_s=migrate_rpc_s,
            total_s=total_s,
            rpc_gbps=rpc_gbps,
            effective_gbps=effective_gbps,
            response={"status": "SUCCESSFUL", "pools": [st.response for st in per_pool]},
        )

    def send_weights_multi(
        self,
        weights: Mapping[str, Any],
        targets: Sequence[Tuple[str, int]],
        *,
        report_timings: bool = True,
    ) -> WeightTransferStats:
        pad_copy_s = self.pack_weights(weights)
        return self.migrate_packed_multi(targets, report_timings=report_timings, pad_copy_s=pad_copy_s)

    def send_weights(
        self,
        weights: Mapping[str, Any],
        *,
        dst_slot: int = 0,
        receiver_id: Optional[str] = None,
        report_timings: bool = True,
    ) -> WeightTransferStats:
        if receiver_id is not None:
            return self.send_weights_multi(weights, [(receiver_id, dst_slot)], report_timings=report_timings)
        return self.send_weights_multi(
            weights,
            [(rid, dst_slot) for rid in self._senders_by_receiver.keys()],
            report_timings=report_timings,
        )


class DisaggregatedWeightReceiver:
    """Rollout-side DRAM weight receiver backed by ``KvChunkAddressTable``."""

    def __init__(
        self,
        *,
        submeshes: Sequence[Any],
        manifest: Optional[Sequence[Mapping[str, Any]]] = None,
        live_weights: Optional[Sequence[Mapping[str, "ttnn.Tensor"]]] = None,
        host_name: str = "rollout-0",
        mesh_id_override: Optional[int] = 1,
        max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
        pb_path: str,
        num_slots: int = 1,
        allow_sharded: bool = False,
        allow_row_major: bool = False,
    ) -> None:
        if isinstance(num_slots, bool) or not isinstance(num_slots, int) or num_slots < 1:
            raise ValueError(f"DisaggregatedWeightReceiver requires num_slots >= 1, got {num_slots!r}")
        self.submeshes = list(submeshes)
        if not self.submeshes:
            raise ValueError("DisaggregatedWeightReceiver requires at least one submesh")
        if live_weights is None and manifest is None:
            raise ValueError("DisaggregatedWeightReceiver requires either manifest or live_weights")
        self.host_name = host_name
        self.direct_dram = live_weights is not None
        self.allow_sharded = bool(allow_sharded) or self.direct_dram
        self.allow_row_major = bool(allow_row_major) or self.direct_dram
        self._owns_pads = not self.direct_dram
        self.active_slot: int = 0

        if live_weights is not None:
            if num_slots != 1:
                raise ValueError(f"live_weights direct-DRAM mode requires num_slots=1, got {num_slots}")
            live_list = [live_weights] if isinstance(live_weights, Mapping) else list(live_weights)
            if len(live_list) != len(self.submeshes):
                raise ValueError(f"live_weights has {len(live_list)} entries for {len(self.submeshes)} submeshes")
            keys = sorted(live_list[0].keys())
            self.manifest = (
                [dict(e) for e in manifest]
                if manifest is not None
                else extract_weight_manifest(
                    live_list[0], allow_sharded=self.allow_sharded, allow_row_major=self.allow_row_major
                )
            )
            self.num_slots = 1
            self.slot_pads: List[Dict[str, List["ttnn.Tensor"]]] = [{k: [lw[k] for lw in live_list] for k in keys}]
        else:
            assert manifest is not None
            self.manifest = [dict(e) for e in manifest]
            self.num_slots = num_slots
            self.slot_pads = allocate_weight_pads(
                self.manifest,
                self.submeshes,
                num_slots=self.num_slots,
                allow_row_major=self.allow_row_major,
            )

        try:
            self.table, summary = build_weight_chunk_table(
                self.slot_pads,
                devices=self.submeshes,
                host_name=host_name,
                mesh_id_override=mesh_id_override,
                max_chunk_bytes=max_chunk_bytes,
                pb_path=pb_path,
                allow_sharded=self.allow_sharded,
                allow_row_major=self.allow_row_major,
            )
            self.summary: WeightTableSummary = summary
        except BaseException:
            self.close()
            raise

        logger.info(
            "DisaggregatedWeightReceiver initialized: %d submeshes, %d slots, %d tensors, %d chunks (%.2f MiB) -> %s",
            len(self.submeshes),
            self.num_slots,
            self.summary.num_tensors,
            self.summary.num_chunks,
            self.summary.total_bytes / (1024 * 1024),
            pb_path,
        )

    def close(self) -> None:
        """Deallocate owned staging DRAM pads (no-op for ``live_weights``)."""
        if self._owns_pads:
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
            raise RuntimeError("DisaggregatedWeightReceiver has been closed")
        if isinstance(slot, bool) or not isinstance(slot, int) or not (0 <= slot < len(self.slot_pads)):
            raise ValueError(f"slot must be an int in [0, {len(self.slot_pads)}), got {slot!r}")
        pads = self.slot_pads[slot]
        return [{k: pads[k][i] for k in self.summary.keys} for i in range(len(self.submeshes))]

    def commit_slot(self, slot: int, *, sampler: Any, version: int) -> float:
        """Apply landed DRAM weights from ``slot`` onto ``sampler`` and update ``active_slot``.

        Callers that want full decoupling from the sampler interface can also
        call ``sampler.update_weights(receiver.slot_weight_dicts(slot), version)``
        directly.
        """
        t0 = time.perf_counter()
        per_submesh = self.slot_weight_dicts(slot)
        sampler.update_weights(per_submesh, version)
        for sm in self.submeshes:
            ttnn.synchronize_device(sm)
        self.active_slot = slot
        return time.perf_counter() - t0
