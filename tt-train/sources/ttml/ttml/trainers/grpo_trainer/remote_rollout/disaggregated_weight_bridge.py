# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Chip-to-chip weight transport over the disaggregated transfer HTTP API.

Trainer side (:class:`DisaggregatedWeightSender`):
  - Allocates 1 fixed-address DRAM publish pad (``slot 0``) on the trainer mesh
    (single-device or multi-device, replicated or sharded, tiled or 64B-aligned
    row-major) and exports ``train_weights.pb`` once at startup.
  - On each ``send_weights(weights, dst_slot=...)``:
      1. Validates keys, tensor contracts, layouts, shard placements, and shapes
         upfront, then copies ``weights[k]`` -> ``send_pads[k]`` (handling
         device ``ttnn.Tensor`` views as well as host ``torch.Tensor`` inputs)
         and synchronizes the trainer device.
      2. Issues one HTTP ``POST /migrate`` moving ``layer [0, 1)``,
         ``positions [0, 1)`` (expanded by ``KvChunkTensorType.Snapshot`` to
         each tier's full chunk extent), ``src_slot=0 -> dst_slot``.
  - ``close()`` deallocates the staging DRAM pads.

Rollout side (:class:`DisaggregatedWeightReceiver`):
  - Allocates fixed-address DRAM staging pads on one or more rollout submeshes
    (default ``num_slots=1``; pass ``num_slots >= 2`` for multi-slot staging),
    or binds directly to caller-owned ``live_weights`` DRAM tensors, and
    exports ``rollout_weights.pb`` once at startup.
  - ``slot_weight_dicts(slot)`` exposes per-submesh ``{hf_key: ttnn.Tensor}``
    views so callers can apply weights directly or via
    ``commit_slot(slot, *, sampler, version)``.
  - ``close()`` deallocates owned staging DRAM pads (no-op for ``live_weights``).
"""

from __future__ import annotations

import errno
import http.client
import logging
import time
import urllib.error
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

import ttnn

from .http_client import http_json, wait_for_http_health
from .weight_table import (
    DEFAULT_MAX_CHUNK_BYTES,
    WeightTableSummary,
    _global_shape_from_local,
    _mesh_mapper_for_shard_dims,
    _tensor_shard_dims,
    allocate_weight_pads,
    build_weight_chunk_table,
    extract_weight_manifest,
    validate_weight_tensor,
    verify_matching_weight_table_layout,
)

logger = logging.getLogger(__name__)


def _expected_host_shape_for_pad(dst_pad: "ttnn.Tensor", mesh_device: Any) -> Tuple[int, ...]:
    """Return the global tensor shape expected for a host ``torch.Tensor`` copied into ``dst_pad``."""
    chip_tensors = ttnn.get_device_tensors(dst_pad)
    local_shape = [int(d) for d in (chip_tensors[0].shape if chip_tensors else dst_pad.shape)]
    shard_dims = _tensor_shard_dims(dst_pad)
    if shard_dims is not None and hasattr(mesh_device, "shape") and int(mesh_device.get_num_devices()) > 1:
        mesh_shape = tuple(int(x) for x in mesh_device.shape)
        return tuple(_global_shape_from_local(local_shape, mesh_shape, shard_dims))
    return tuple(local_shape)


def _validate_host_tensor_for_pad(key: str, src_torch: Any, dst_pad: "ttnn.Tensor", mesh_device: Any) -> None:
    """Validate a host ``torch.Tensor`` before queuing any device copy."""
    import torch

    if not isinstance(src_torch, torch.Tensor):
        raise TypeError(f"Weight '{key}': expected ttnn.Tensor or torch.Tensor, got {type(src_torch).__name__}")
    if src_torch.is_complex() or src_torch.dtype == torch.bool:
        raise ValueError(f"Weight '{key}': unsupported host tensor dtype {src_torch.dtype}")
    expected_shape = _expected_host_shape_for_pad(dst_pad, mesh_device)
    actual_shape = tuple(int(d) for d in src_torch.shape)
    if actual_shape != expected_shape:
        raise ValueError(f"Weight '{key}' host shape {actual_shape} does not match staging pad {expected_shape}")


def _copy_host_tensor_to_pad(src_torch: Any, dst_pad: "ttnn.Tensor", mesh_device: Any) -> None:
    """Copy a validated host ``torch.Tensor`` into an existing fixed-address DRAM pad tensor."""
    import torch

    torch_dtype = torch.float32 if dst_pad.dtype == ttnn.DataType.FLOAT32 else torch.bfloat16
    t_cpu = src_torch.detach().to(dtype=torch_dtype, copy=False).contiguous()

    shard_dims = _tensor_shard_dims(dst_pad)
    if shard_dims is not None and hasattr(mesh_device, "shape") and int(mesh_device.get_num_devices()) > 1:
        mapper = _mesh_mapper_for_shard_dims(mesh_device, shard_dims)
    else:
        mapper = ttnn.ReplicateTensorToMesh(mesh_device)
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


def _is_connection_refused(exc: BaseException) -> bool:
    """Return True when ``exc`` proves the TCP connection was refused before reaching the server."""
    if isinstance(exc, ConnectionRefusedError) or getattr(exc, "errno", None) == errno.ECONNREFUSED:
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, ConnectionRefusedError) or getattr(reason, "errno", None) == errno.ECONNREFUSED:
            return True
    return False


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


class TransferMigrationError(RuntimeError):
    """Raised by a :class:`TransferServiceClient` when a weight migration fails.

    ``settled=True`` means the transport guarantees the staging DRAM pads are no
    longer being read (e.g. connection refused before reaching the service, or a
    synchronous error response without ``settled=False``). ``settled=False``
    instructs :class:`DisaggregatedWeightSender` to keep its unsettled migration
    fence engaged so staging pads are neither overwritten nor deallocated while
    an active device transfer may still be reading them.
    """

    def __init__(self, message: str, *, settled: bool) -> None:
        super().__init__(message)
        self.settled = bool(settled)


@runtime_checkable
class TransferServiceClient(Protocol):
    """Transport client driving chip-to-chip migrations out of staging DRAM pads."""

    def wait_ready(self, timeout_s: float = 120.0) -> Dict[str, Any]:
        """Block until the transfer backend is healthy and return status metadata."""
        ...

    def migrate(
        self,
        *,
        session_id: int,
        migration_id: int,
        src_slot: int,
        dst_slot: int,
        receiver_id: Optional[str] = None,
        report_timings: bool = True,
    ) -> Dict[str, Any]:
        """Trigger a migration from ``src_slot`` to ``dst_slot``.

        Must raise :class:`TransferMigrationError` with ``settled=False`` when
        the transfer may still be reading staging DRAM pads, or ``settled=True``
        when the staging pads are known to be idle.
        """
        ...

    def wait_settled(
        self,
        migration_id: int,
        *,
        timeout_s: float = 30.0,
        poll_interval_s: float = 0.25,
    ) -> bool:
        """Poll until ``migration_id`` has settled (returns ``True``) or ``timeout_s`` elapses."""
        ...


class HttpTransferServiceClient:
    """HTTP JSON client for the disaggregated weight transfer service.

    Wire contract:
      - ``GET {transfer_url}/health`` -> HTTP 200 when ready.
      - ``POST {transfer_url}/migrate`` with JSON body::

            {
                "v": 1,
                "command_session_id": <int>,
                "command_id": <int>,
                "migration_id": <int>,
                "src_slot": <int>,
                "dst_slot": <int>,
                "layer_begin": 0, "layer_end": 1,
                "src_position_begin": 0, "src_position_end": 1,
                "dst_position_begin": 0, "dst_position_end": 1,
                "report_timings": <bool>,
                "receiver": <optional str>
            }

        Every weight tier uses ``KvChunkTensorType.Snapshot``, so ``[0, 1)``
        expands to each tier's full ``[0, max_sequence_length)`` extent in one
        RPC. Expected success response: HTTP 200 JSON object with
        ``status == "SUCCESSFUL"``, ``settled`` not ``False``, and optional
        ``migrationId`` / ``migration_id`` matching the request ``migration_id``.
      - ``GET {transfer_url}/migrations/{migration_id}`` -> HTTP 200 JSON object
        with ``settled: true`` or ``status in ("SUCCESSFUL", "FAILED", "CANCELLED")``
        used by :meth:`wait_settled` to clear an unsettled fence after a timeout
        or ``settled: false`` response.

    Fence / settled semantics:
      - Connection-refused errors raise ``TransferMigrationError(settled=True)``
        because the request never reached the transfer service.
      - Timeouts, broken connections, and ``settled: false`` responses raise
        ``TransferMigrationError(settled=False)`` so the sender fences pad
        overwrites and deallocation until :meth:`wait_settled` confirms completion.
    """

    def __init__(self, transfer_url: str, *, http_timeout_s: float = 120.0) -> None:
        if float(http_timeout_s) <= 0:
            raise ValueError(f"http_timeout_s must be > 0, got {http_timeout_s!r}")
        self.transfer_url = transfer_url.rstrip("/")
        self.http_timeout_s = float(http_timeout_s)

    def wait_ready(self, timeout_s: float = 120.0) -> Dict[str, Any]:
        return wait_for_transfer_service(self.transfer_url, timeout_s=timeout_s)

    def migrate(
        self,
        *,
        session_id: int,
        migration_id: int,
        src_slot: int,
        dst_slot: int,
        receiver_id: Optional[str] = None,
        report_timings: bool = True,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "v": 1,
            "command_session_id": int(session_id),
            "command_id": int(migration_id),
            "migration_id": int(migration_id),
            "src_slot": int(src_slot),
            "dst_slot": int(dst_slot),
            "layer_begin": 0,
            "layer_end": 1,
            "src_position_begin": 0,
            "src_position_end": 1,
            "dst_position_begin": 0,
            "dst_position_end": 1,
            "report_timings": bool(report_timings),
        }
        if receiver_id:
            payload["receiver"] = receiver_id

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
            if isinstance(cause, urllib.error.HTTPError):
                msg_compact = str(exc).replace(" ", "")
                is_settled = '"settled":false' not in msg_compact
            elif (
                cause is None
                or _is_connection_refused(cause)
                or not isinstance(cause, (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException))
            ):
                is_settled = True
            else:
                is_settled = False
            raise TransferMigrationError(str(exc), settled=is_settled) from exc

        if resp_json.get("settled") is False:
            raise TransferMigrationError(
                f"Weight migration {migration_id} reported settled=False: {resp_json}",
                settled=False,
            )
        if resp_json.get("status") != "SUCCESSFUL":
            raise TransferMigrationError(
                f"Weight migration {migration_id} failed at {self.transfer_url}: {resp_json}",
                settled=True,
            )
        for id_key in ("migrationId", "migration_id"):
            if id_key in resp_json and resp_json[id_key] is not None:
                if isinstance(resp_json[id_key], bool) or int(resp_json[id_key]) != migration_id:
                    raise TransferMigrationError(
                        f"Weight migration {migration_id} response {id_key}={resp_json[id_key]!r} mismatch: {resp_json}",
                        settled=True,
                    )
        return resp_json

    def wait_settled(
        self,
        migration_id: int,
        *,
        timeout_s: float = 30.0,
        poll_interval_s: float = 0.25,
    ) -> bool:
        timeout_f = float(timeout_s)
        poll_f = float(poll_interval_s)
        if timeout_f < 0:
            raise ValueError(f"timeout_s must be >= 0, got {timeout_s!r}")
        if poll_f < 0:
            raise ValueError(f"poll_interval_s must be >= 0, got {poll_interval_s!r}")

        url = f"{self.transfer_url}/migrations/{migration_id}"
        deadline = time.monotonic() + timeout_f
        while True:
            remaining = deadline - time.monotonic()
            probe_timeout = min(5.0, max(0.01, remaining)) if timeout_f > 0 else 5.0
            try:
                parsed = http_json(url, method="GET", timeout_s=probe_timeout, expected_status=200, strict_json=True)
                settled = parsed.get("settled")
                status = parsed.get("status")
                if settled is True or (settled is not False and status in ("SUCCESSFUL", "FAILED", "CANCELLED")):
                    return True
            except RuntimeError as exc:
                cause = exc.__cause__
                if isinstance(cause, urllib.error.HTTPError) and cause.code in (404, 405):
                    raise RuntimeError(
                        f"Transfer service at {self.transfer_url} does not expose GET /migrations/{migration_id} "
                        f"(HTTP {cause.code}); stop the transfer service and call "
                        f"abandon_unsettled_migration(confirmed_stopped=True) to clear the fence."
                    ) from cause

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(poll_f, remaining))


class DisaggregatedWeightSender:
    """Trainer-side staging pad manager and weight publisher.

    Manages fixed-address DRAM staging pads, weight chunk table export,
    layout-digest handshakes, validated on-chip ``ttnn.copy``, and the unsettled
    migration fence. Transport RPCs are delegated to a
    :class:`TransferServiceClient` (defaulting to
    :class:`HttpTransferServiceClient` when ``transfer_url`` is given).
    """

    def __init__(
        self,
        *,
        mesh_device: Any,
        template_weights: Optional[Mapping[str, "ttnn.Tensor"]] = None,
        manifest: Optional[Sequence[Mapping[str, Any]]] = None,
        transfer_url: Optional[str] = None,
        transfer_client: Optional[TransferServiceClient] = None,
        host_name: str = "trainer-0",
        receiver_id: Optional[str] = None,
        mesh_id_override: Optional[int] = None,
        max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
        pb_path: str,
        http_timeout_s: float = 120.0,
        allow_sharded: bool = False,
        allow_row_major: bool = False,
        pack_fn: Optional[Callable[[Mapping[str, Any]], Mapping[str, Any]]] = None,
    ) -> None:
        if template_weights is None and manifest is None:
            raise ValueError("DisaggregatedWeightSender requires either template_weights or manifest")
        if transfer_client is None:
            if not transfer_url:
                raise ValueError("DisaggregatedWeightSender requires either transfer_client or transfer_url")
            transfer_client = HttpTransferServiceClient(transfer_url, http_timeout_s=http_timeout_s)
        elif float(http_timeout_s) <= 0:
            raise ValueError(f"http_timeout_s must be > 0, got {http_timeout_s!r}")

        self.mesh_device = mesh_device
        self.transfer_client: TransferServiceClient = transfer_client
        self.transfer_url: str = (
            transfer_url.rstrip("/") if transfer_url else getattr(transfer_client, "transfer_url", "")
        )
        self.host_name = host_name
        self.receiver_id = receiver_id
        self.http_timeout_s = float(http_timeout_s)
        self.allow_sharded = bool(allow_sharded)
        self.allow_row_major = bool(allow_row_major)
        self._pack_fn = pack_fn
        self._session_id: int = int(time.time_ns())
        self._seq: int = 0
        self._unsettled_migration_id: Optional[int] = None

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
    def unsettled_migration_id(self) -> Optional[int]:
        """Migration ID that may still be reading staging pads, or ``None`` if settled."""
        return self._unsettled_migration_id

    @property
    def layout_digest(self) -> str:
        """Canonical SHA-256 weight table layout digest for sender/receiver handshakes."""
        return self.summary.layout_digest

    def verify_receiver_layout(self, receiver_layout_digest: Optional[str]) -> None:
        """Verify that a receiver's weight table layout digest matches this sender."""
        verify_matching_weight_table_layout(
            self.summary.layout_digest,
            receiver_layout_digest,
            context="DisaggregatedWeightSender",
        )

    def abandon_unsettled_migration(self, *, confirmed_stopped: bool = False) -> None:
        """Clear the unsettled migration fence after confirming out-of-band that transfers stopped."""
        if confirmed_stopped is not True:
            raise ValueError(
                "abandon_unsettled_migration requires confirmed_stopped=True after verifying "
                "the transfer service is no longer reading staging DRAM pads"
            )
        if self._unsettled_migration_id is not None:
            logger.warning(
                "Clearing unsettled migration fence for migration_id=%d (caller confirmed transfer stopped).",
                self._unsettled_migration_id,
            )
            self._unsettled_migration_id = None

    def wait_settled(self, *, timeout_s: float = 30.0, poll_interval_s: float = 0.25) -> bool:
        """Poll the configured :attr:`transfer_client` until the unsettled migration settles."""
        if self._unsettled_migration_id is None:
            return True
        if self.transfer_client.wait_settled(
            self._unsettled_migration_id,
            timeout_s=timeout_s,
            poll_interval_s=poll_interval_s,
        ):
            self._unsettled_migration_id = None
            return True
        return False

    def close(self) -> None:
        """Deallocate the staging DRAM pads unless a migration may still be reading them."""
        if self._unsettled_migration_id is not None:
            logger.error(
                "DisaggregatedWeightSender.close(): migration %d has not settled; "
                "retaining staging DRAM pads so an active transfer is not freed out from under the device.",
                self._unsettled_migration_id,
            )
            return
        for pad in self.send_pads.values():
            ttnn.deallocate(pad)
        self.send_pads.clear()

    def wait_ready(self, timeout_s: float = 120.0) -> Dict[str, Any]:
        return self.transfer_client.wait_ready(timeout_s=timeout_s)

    def _copy_to_pads(self, weights: Mapping[str, Any]) -> float:
        if not self.send_pads:
            raise RuntimeError("DisaggregatedWeightSender has been closed")
        if self._unsettled_migration_id is not None:
            raise RuntimeError(
                f"DisaggregatedWeightSender cannot overwrite publish pad while migration "
                f"{self._unsettled_migration_id} is unsettled"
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

        # Validate every source tensor (ttnn or host torch) before queuing any copies so failures never leave torn pads.
        for key in self.summary.keys:
            src = weights[key]
            dst = self.send_pads[key]
            if isinstance(src, ttnn.Tensor):
                validate_weight_tensor(
                    key,
                    src,
                    allow_sharded=self.allow_sharded,
                    allow_row_major=self.allow_row_major,
                )
                if src.layout != dst.layout:
                    raise ValueError(f"Weight '{key}' layout {src.layout} does not match staging pad {dst.layout}")
                src_shape = (tuple(int(d) for d in src.shape), tuple(int(d) for d in src.padded_shape))
                dst_shape = (tuple(int(d) for d in dst.shape), tuple(int(d) for d in dst.padded_shape))
                if src_shape != dst_shape:
                    raise ValueError(
                        f"Weight '{key}' shape/padded_shape {src_shape} does not match staging pad {dst_shape}"
                    )
                if self.allow_sharded:
                    src_shards = _tensor_shard_dims(src)
                    dst_shards = _tensor_shard_dims(dst)
                    if src_shards != dst_shards:
                        raise ValueError(
                            f"Weight '{key}' shard_dims {src_shards} does not match staging pad {dst_shards}"
                        )
            else:
                _validate_host_tensor_for_pad(key, src, dst, self.mesh_device)

        for key in self.summary.keys:
            src = weights[key]
            dst = self.send_pads[key]
            if isinstance(src, ttnn.Tensor):
                ttnn.copy(src, dst)
            else:
                _copy_host_tensor_to_pad(src, dst, self.mesh_device)
        ttnn.synchronize_device(self.mesh_device)
        return time.perf_counter() - t0

    def pack_weights(self, weights: Mapping[str, "ttnn.Tensor"]) -> float:
        """Copy ``weights`` into the fixed staging DRAM pad and synchronize the device."""
        return self._copy_to_pads(weights)

    def migrate_packed(
        self,
        *,
        dst_slot: int = 0,
        report_timings: bool = True,
        pad_copy_s: float = 0.0,
    ) -> WeightTransferStats:
        """Trigger ``POST /migrate`` for weights already packed in the staging DRAM pad."""
        if not self.send_pads:
            raise RuntimeError("DisaggregatedWeightSender has been closed")
        if isinstance(dst_slot, bool) or not isinstance(dst_slot, int) or dst_slot < 0:
            raise ValueError(f"dst_slot must be a non-negative int, got {dst_slot!r}")
        if self._unsettled_migration_id is not None:
            raise RuntimeError(
                f"DisaggregatedWeightSender cannot overwrite publish pad while migration "
                f"{self._unsettled_migration_id} is unsettled"
            )

        self._seq += 1
        cmd_id = self._session_id + self._seq
        self._unsettled_migration_id = cmd_id
        t_mig = time.perf_counter()
        try:
            resp_json = self.transfer_client.migrate(
                session_id=self._session_id,
                migration_id=cmd_id,
                src_slot=0,
                dst_slot=dst_slot,
                receiver_id=self.receiver_id,
                report_timings=report_timings,
            )
        except TransferMigrationError as exc:
            if exc.settled:
                self._unsettled_migration_id = None
            raise
        except BaseException:
            # Unknown transport exception: conservatively keep fence engaged.
            raise
        self._unsettled_migration_id = None
        migrate_rpc_s = time.perf_counter() - t_mig
        total_s = float(pad_copy_s) + migrate_rpc_s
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

    def send_weights(
        self,
        weights: Mapping[str, "ttnn.Tensor"],
        *,
        dst_slot: int = 0,
        report_timings: bool = True,
    ) -> WeightTransferStats:
        """Copy ``weights`` into the fixed publish pad and trigger ``POST /migrate``."""
        if isinstance(dst_slot, bool) or not isinstance(dst_slot, int) or dst_slot < 0:
            raise ValueError(f"dst_slot must be a non-negative int, got {dst_slot!r}")
        pad_copy_s = self.pack_weights(weights)
        return self.migrate_packed(dst_slot=dst_slot, report_timings=report_timings, pad_copy_s=pad_copy_s)


class DisaggregatedWeightReceiver:
    """Rollout-side DRAM weight receiver backed by ``KvChunkAddressTable``."""

    def __init__(
        self,
        *,
        submeshes: Sequence[Any],
        manifest: Optional[Sequence[Mapping[str, Any]]] = None,
        live_weights: Optional[Sequence[Mapping[str, "ttnn.Tensor"]]] = None,
        host_name: str = "rollout-0",
        mesh_id_override: Optional[int] = None,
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
        self.allow_sharded = bool(allow_sharded)
        self.allow_row_major = bool(allow_row_major)
        self._owns_pads = not self.direct_dram
        self.active_slot: int = 0

        if live_weights is not None:
            if num_slots != 1:
                raise ValueError(f"live_weights direct-DRAM mode requires num_slots=1, got {num_slots}")
            live_list = [live_weights] if isinstance(live_weights, Mapping) else list(live_weights)
            if len(live_list) != len(self.submeshes):
                raise ValueError(f"live_weights has {len(live_list)} entries for {len(self.submeshes)} submeshes")
            keys = sorted(live_list[0].keys())
            for lw_idx, lw in enumerate(live_list[1:], start=1):
                if sorted(lw.keys()) != keys:
                    raise ValueError(f"live_weights[{lw_idx}] keys differ from live_weights[0]")
            self.manifest = (
                [dict(e) for e in manifest]
                if manifest is not None
                else extract_weight_manifest(
                    live_list[0],
                    allow_sharded=self.allow_sharded,
                    allow_row_major=self.allow_row_major,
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

    @property
    def layout_digest(self) -> str:
        """Canonical SHA-256 weight table layout digest for sender/receiver handshakes."""
        return self.summary.layout_digest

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
