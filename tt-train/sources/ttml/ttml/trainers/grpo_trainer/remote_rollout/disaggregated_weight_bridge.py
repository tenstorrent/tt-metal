# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Chip-to-chip weight transport over a pluggable disaggregated transfer client.

Trainer side (:class:`DisaggregatedWeightSender`):
  - Allocates 1 fixed-address DRAM publish pad (``slot 0``) on a single-device
    trainer mesh and exports ``train_weights.pb`` once at startup.
  - On each ``send_weights(weights, dst_slot=...)``:
      1. Validates keys, tensor contracts, device ownership, and shapes upfront,
         then on-chip copies ``weights[k]`` -> ``send_pads[k]`` (handling
         dynamic views such as fused ``kv_proj`` split into ``k_proj`` /
         ``v_proj``) and synchronizes the trainer device.
      2. Delegates the transfer RPC to the configured
         :class:`TransferServiceClient` (defaulting to
         :class:`HttpTransferServiceClient` when ``transfer_url`` is given,
         which issues one HTTP ``POST /migrate`` moving ``layer [0, 1)``,
         ``positions [0, 1)`` — expanded by ``KvChunkTensorType.Snapshot`` to
         each tier's full chunk extent — ``src_slot=0 -> dst_slot``).
      3. On any ambiguous/unsettled failure, engages a fail-closed fence so
         pads are neither overwritten nor freed until :meth:`wait_settled` or
         :meth:`abandon_unsettled_migration` clears it.
  - ``close()`` deallocates the staging DRAM pads when settled, or retains
    strong references in the process unsettled-pad registry without raising
    when a migration may still be reading them.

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

import errno
import http.client
import json
import logging
import threading
import time
import urllib.error
import urllib.request
import weakref
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

import ttnn

from .weight_table import (
    DEFAULT_MAX_CHUNK_BYTES,
    WeightTableSummary,
    allocate_weight_pads,
    build_weight_chunk_table,
    extract_weight_manifest,
    validate_weight_tensor,
    verify_matching_weight_table_layout,
)

logger = logging.getLogger(__name__)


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


_TERMINAL_MIGRATION_STATUSES: Tuple[str, ...] = ("SUCCESSFUL", "FAILED", "CANCELLED")
_TERMINAL_FAILURE_STATUSES: Tuple[str, ...] = ("FAILED", "CANCELLED")
_PRE_DISPATCH_HTTP_STATUSES: Tuple[int, ...] = (400, 404, 405, 422)

_RETAINED_UNSETTLED_PADS_LOCK = threading.Lock()
_RETAINED_UNSETTLED_PADS: Dict[Tuple[int, int], Tuple[weakref.ref, Dict[str, "ttnn.Tensor"]]] = {}


def retained_unsettled_migration_ids() -> Tuple[int, ...]:
    """Return migration IDs whose staging DRAM pads are currently retained in the process registry."""
    with _RETAINED_UNSETTLED_PADS_LOCK:
        return tuple(mid for _, mid in _RETAINED_UNSETTLED_PADS)


def release_retained_unsettled_pads(migration_id: Optional[int] = None, *, confirmed_stopped: bool = False) -> int:
    """Deallocate retained unsettled staging pads after confirming out-of-band that transfers stopped.

    Intended for process teardown (before closing TT devices) when a sender was
    closed or dropped while a migration was still unsettled. Returns the number
    of retained migrations released.
    """
    if confirmed_stopped is not True:
        raise ValueError(
            "release_retained_unsettled_pads requires confirmed_stopped=True after verifying "
            "the transfer service is no longer reading staging DRAM pads"
        )
    with _RETAINED_UNSETTLED_PADS_LOCK:
        keys = [k for k in _RETAINED_UNSETTLED_PADS if migration_id is None or k[1] == migration_id]
        entries = [_RETAINED_UNSETTLED_PADS.pop(k) for k in keys]

    for sender_ref, pads in entries:
        sender = sender_ref()
        if sender is not None:
            sender.abandon_unsettled_migration(confirmed_stopped=True)
            sender.close()
        else:
            for pad in pads.values():
                ttnn.deallocate(pad)
            pads.clear()
    return len(entries)


def _response_matches_migration_id(payload: Mapping[str, Any], migration_id: int) -> bool:
    """Return False if ``payload`` carries a ``migrationId`` / ``migration_id`` disagreeing with ``migration_id``."""
    for id_key in ("migrationId", "migration_id"):
        if id_key in payload and payload[id_key] is not None:
            raw = payload[id_key]
            if isinstance(raw, bool):
                return False
            try:
                if int(raw) != migration_id:
                    return False
            except (TypeError, ValueError):
                return False
    return True


def _is_terminal_settled_response(
    payload: Any,
    *,
    migration_id: int,
    terminal_statuses: Tuple[str, ...] = _TERMINAL_MIGRATION_STATUSES,
) -> bool:
    """Return True only when ``payload`` proves ``migration_id`` has stopped reading staging pads."""
    if not isinstance(payload, dict):
        return False
    if not _response_matches_migration_id(payload, migration_id):
        return False
    settled = payload.get("settled")
    if settled is True:
        return True
    if settled is False:
        return False
    return payload.get("status") in terminal_statuses


def _direct_opener() -> urllib.request.OpenerDirector:
    """Open URLs without ``HTTP_PROXY``. Cluster runners proxy loopback and return 403."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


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
    timeout_f = float(timeout_s)
    poll_f = float(poll_interval_s)
    if timeout_f < 0:
        raise ValueError(f"timeout_s must be >= 0, got {timeout_s!r}")
    if poll_f < 0:
        raise ValueError(f"poll_interval_s must be >= 0, got {poll_interval_s!r}")

    base = transfer_url.rstrip("/")
    deadline = time.monotonic() + timeout_f
    last_err: Optional[str] = None

    while True:
        remaining = deadline - time.monotonic()
        probe_timeout = min(5.0, max(0.01, remaining)) if timeout_f > 0 else 5.0
        try:
            req = urllib.request.Request(f"{base}/health", method="GET")
            with _direct_opener().open(req, timeout=probe_timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                if resp.status == 200:
                    if not body.strip():
                        return {"status": "ok"}
                    try:
                        parsed = json.loads(body)
                    except json.JSONDecodeError:
                        return {"status": body.strip()}
                    return parsed if isinstance(parsed, dict) else {"status": parsed}
                last_err = f"HTTP {resp.status}: {body}"
        except http.client.InvalidURL:
            raise
        except (urllib.error.URLError, OSError, http.client.BadStatusLine, http.client.IncompleteRead) as exc:
            last_err = str(exc)

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(poll_f, remaining))

    raise TimeoutError(
        f"Transfer service at {base} did not become healthy within {timeout_s}s (last error: {last_err})"
    )


class TransferMigrationError(RuntimeError):
    """Raised by a :class:`TransferServiceClient` when a weight migration fails.

    ``settled=True`` means the transport guarantees the staging DRAM pads are no
    longer being read (e.g. connection refused before reaching the service, a
    pre-dispatch 4xx rejection, explicit ``settled=True``, or a terminal
    ``"FAILED"``/``"CANCELLED"`` response without ``settled=False``).
    ``settled=False`` (the fail-closed default for ambiguous failures) instructs
    :class:`DisaggregatedWeightSender` to keep its unsettled migration fence
    engaged so staging pads are neither overwritten nor deallocated while an
    active device transfer may still be reading them.
    """

    def __init__(self, message: str, *, settled: bool = False) -> None:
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

    Fence / settled semantics (fail-closed by default):
      - Errors default to ``TransferMigrationError(settled=False)`` so the
        sender fences pad overwrites and deallocation until :meth:`wait_settled`
        or :meth:`DisaggregatedWeightSender.abandon_unsettled_migration` clears
        the fence.
      - ``settled=True`` is only set when the response proves pads are idle:
        ``ECONNREFUSED`` (or malformed URL) before dispatch, pre-dispatch 4xx
        (``400``/``404``/``405``/``422``) without ``settled: false`` or a
        mismatched ``migrationId``, explicit ``settled: true``, or terminal
        ``"FAILED"``/``"CANCELLED"`` with ``settled`` not ``False`` and a
        matching (or absent) ``migrationId``.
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

        req = urllib.request.Request(
            f"{self.transfer_url}/migrate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _direct_opener().open(req, timeout=self.http_timeout_s) as resp:
                resp_text = resp.read().decode("utf-8", errors="replace")
                http_status = resp.status
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            try:
                err_json: Any = json.loads(err_body) if err_body.strip() else None
            except json.JSONDecodeError:
                err_json = None
            is_settled = _is_terminal_settled_response(
                err_json,
                migration_id=migration_id,
                terminal_statuses=_TERMINAL_FAILURE_STATUSES,
            )
            if not is_settled and exc.code in _PRE_DISPATCH_HTTP_STATUSES:
                explicit_unsettled = isinstance(err_json, dict) and err_json.get("settled") is False
                id_mismatch = isinstance(err_json, dict) and not _response_matches_migration_id(err_json, migration_id)
                is_settled = not explicit_unsettled and not id_mismatch
            raise TransferMigrationError(
                f"POST {self.transfer_url}/migrate (migration_id={migration_id}) "
                f"failed with HTTP {exc.code}: {err_body}",
                settled=is_settled,
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            raise TransferMigrationError(
                f"POST {self.transfer_url}/migrate (migration_id={migration_id}) transport error: {exc}",
                settled=_is_connection_refused(exc) or isinstance(exc, http.client.InvalidURL),
            ) from exc

        if not resp_text.strip():
            resp_json: Any = {}
        else:
            try:
                resp_json = json.loads(resp_text)
            except json.JSONDecodeError as exc:
                raise TransferMigrationError(
                    f"POST {self.transfer_url}/migrate (migration_id={migration_id}) returned invalid JSON "
                    f"(HTTP {http_status}): {resp_text[:200]!r}",
                    settled=False,
                ) from exc

        if not isinstance(resp_json, dict):
            raise TransferMigrationError(
                f"POST {self.transfer_url}/migrate (migration_id={migration_id}) returned non-object JSON "
                f"(HTTP {http_status}): {resp_json!r}",
                settled=False,
            )
        if not _response_matches_migration_id(resp_json, migration_id):
            raise TransferMigrationError(
                f"Weight migration {migration_id} response migrationId mismatch: {resp_json}",
                settled=False,
            )
        if resp_json.get("settled") is False:
            raise TransferMigrationError(
                f"Weight migration {migration_id} reported settled=False: {resp_json}",
                settled=False,
            )
        if http_status != 200 or resp_json.get("status") != "SUCCESSFUL":
            is_settled = _is_terminal_settled_response(
                resp_json,
                migration_id=migration_id,
                terminal_statuses=_TERMINAL_FAILURE_STATUSES,
            )
            raise TransferMigrationError(
                f"Weight migration {migration_id} failed at {self.transfer_url} (HTTP {http_status}): {resp_json}",
                settled=is_settled,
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
                req = urllib.request.Request(url, method="GET")
                with _direct_opener().open(req, timeout=probe_timeout) as resp:
                    body = resp.read().decode("utf-8", errors="replace")
                    if resp.status == 200:
                        parsed = json.loads(body) if body.strip() else {}
                        if _is_terminal_settled_response(parsed, migration_id=migration_id):
                            return True
            except http.client.InvalidURL:
                raise
            except urllib.error.HTTPError as exc:
                if exc.code in (404, 405):
                    raise RuntimeError(
                        f"Transfer service at {self.transfer_url} does not expose GET /migrations/{migration_id} "
                        f"(HTTP {exc.code}); stop the transfer service and call "
                        f"abandon_unsettled_migration(confirmed_stopped=True) to clear the fence."
                    ) from exc
            except (
                urllib.error.URLError,
                TimeoutError,
                OSError,
                http.client.HTTPException,
                json.JSONDecodeError,
            ):
                pass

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
        template_weights: Mapping[str, "ttnn.Tensor"],
        transfer_url: Optional[str] = None,
        transfer_client: Optional[TransferServiceClient] = None,
        host_name: str = "trainer-0",
        receiver_id: Optional[str] = None,
        mesh_id_override: Optional[int] = None,
        max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
        pb_path: str,
        http_timeout_s: Optional[float] = None,
    ) -> None:
        if mesh_device.get_num_devices() != 1:
            raise NotImplementedError(
                f"DisaggregatedWeightSender currently supports a single-device mesh "
                f"(got {mesh_device.get_num_devices()} devices); multi-device meshes are tracked in #70992."
            )
        if transfer_client is not None:
            if transfer_url is not None:
                raise ValueError("DisaggregatedWeightSender accepts either transfer_client or transfer_url, not both")
            if http_timeout_s is not None:
                raise ValueError(
                    "DisaggregatedWeightSender does not accept http_timeout_s when transfer_client is provided; "
                    "configure timeouts on transfer_client instead"
                )
        else:
            if not transfer_url:
                raise ValueError("DisaggregatedWeightSender requires either transfer_client or transfer_url")
            resolved_timeout = 120.0 if http_timeout_s is None else float(http_timeout_s)
            transfer_client = HttpTransferServiceClient(transfer_url, http_timeout_s=resolved_timeout)

        self.mesh_device = mesh_device
        self.transfer_client: TransferServiceClient = transfer_client
        self.transfer_url: Optional[str] = getattr(transfer_client, "transfer_url", None)
        self.host_name = host_name
        self.receiver_id = receiver_id
        self.http_timeout_s: Optional[float] = getattr(transfer_client, "http_timeout_s", None)
        self._session_id: int = int(time.time_ns())
        self._seq: int = 0
        self._unsettled_migration_id: Optional[int] = None

        self.manifest = extract_weight_manifest(template_weights)
        self.send_pads: Dict[str, "ttnn.Tensor"] = allocate_weight_pads(self.manifest, mesh_device, num_slots=1)[0]
        try:
            self.table, summary = build_weight_chunk_table(
                [self.send_pads],
                devices=mesh_device,
                host_name=host_name,
                mesh_id_override=mesh_id_override,
                max_chunk_bytes=max_chunk_bytes,
                pb_path=pb_path,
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

    def _retain_unsettled_pads(self) -> None:
        if self._unsettled_migration_id is None or not self.send_pads:
            return
        key = (self._session_id, self._unsettled_migration_id)
        with _RETAINED_UNSETTLED_PADS_LOCK:
            _RETAINED_UNSETTLED_PADS[key] = (weakref.ref(self), dict(self.send_pads))

    def _release_retained_pad_refs(self, migration_id: Optional[int]) -> None:
        if migration_id is None:
            return
        key = (self._session_id, migration_id)
        with _RETAINED_UNSETTLED_PADS_LOCK:
            _RETAINED_UNSETTLED_PADS.pop(key, None)

    def abandon_unsettled_migration(self, *, confirmed_stopped: bool = False) -> None:
        """Clear the unsettled migration fence after confirming out-of-band that transfers stopped."""
        if confirmed_stopped is not True:
            raise ValueError(
                "abandon_unsettled_migration requires confirmed_stopped=True after verifying "
                "the transfer service is no longer reading staging DRAM pads"
            )
        if self._unsettled_migration_id is not None:
            mid = self._unsettled_migration_id
            logger.warning(
                "Clearing unsettled migration fence for migration_id=%d (caller confirmed transfer stopped).",
                mid,
            )
            self._release_retained_pad_refs(mid)
            self._unsettled_migration_id = None

    def wait_settled(self, *, timeout_s: float = 30.0, poll_interval_s: float = 0.25) -> bool:
        """Poll the configured :attr:`transfer_client` until the unsettled migration settles."""
        if self._unsettled_migration_id is None:
            return True
        mid = self._unsettled_migration_id
        if self.transfer_client.wait_settled(
            mid,
            timeout_s=timeout_s,
            poll_interval_s=poll_interval_s,
        ):
            self._release_retained_pad_refs(mid)
            self._unsettled_migration_id = None
            return True
        return False

    def close(self) -> None:
        """Deallocate the staging DRAM pads unless a migration may still be reading them.

        When an unsettled migration is active, strong references to the staging
        pads are retained in the module-level unsettled-pad registry so
        unwinding out of ``finally: sender.close()`` cannot destroy live DRAM
        buffers while a transfer is still reading them. Does not raise so
        ``finally:`` blocks do not mask the original error.
        """
        if self._unsettled_migration_id is not None:
            self._retain_unsettled_pads()
            logger.error(
                "DisaggregatedWeightSender.close(): migration %d has not settled; "
                "retaining strong references to staging DRAM pads so an active transfer "
                "is not freed out from under the device.",
                self._unsettled_migration_id,
            )
            return
        for pad in self.send_pads.values():
            ttnn.deallocate(pad)
        self.send_pads.clear()

    def wait_ready(self, timeout_s: float = 120.0) -> Dict[str, Any]:
        return self.transfer_client.wait_ready(timeout_s=timeout_s)

    def _copy_to_pads(self, weights: Mapping[str, "ttnn.Tensor"]) -> float:
        if not self.send_pads:
            raise RuntimeError("DisaggregatedWeightSender has been closed")

        expected_keys = set(self.summary.keys)
        actual_keys = set(weights.keys())
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            raise ValueError(f"Weight keys mismatch (missing={missing[:5]}, extra={extra[:5]})")

        # Validate every source tensor before queuing any ttnn.copy so failures never leave torn pads.
        for key in self.summary.keys:
            src = weights[key]
            validate_weight_tensor(key, src)
            src_dev = src.device()
            if src_dev is None or src_dev.id() != self.mesh_device.id():
                raise ValueError(
                    f"Weight '{key}' resides on device {None if src_dev is None else src_dev.id()}, "
                    f"expected {self.mesh_device.id()}"
                )
            dst = self.send_pads[key]
            src_shape = (tuple(int(d) for d in src.shape), tuple(int(d) for d in src.padded_shape))
            dst_shape = (tuple(int(d) for d in dst.shape), tuple(int(d) for d in dst.padded_shape))
            if src_shape != dst_shape:
                raise ValueError(
                    f"Weight '{key}' shape/padded_shape {src_shape} does not match staging pad {dst_shape}"
                )

        t0 = time.perf_counter()
        for key in self.summary.keys:
            ttnn.copy(weights[key], self.send_pads[key])
        ttnn.synchronize_device(self.mesh_device)
        return time.perf_counter() - t0

    def send_weights(
        self,
        weights: Mapping[str, "ttnn.Tensor"],
        *,
        dst_slot: int = 0,
        report_timings: bool = True,
    ) -> WeightTransferStats:
        """Copy ``weights`` into the fixed publish pad and trigger a migration via ``transfer_client``."""
        if isinstance(dst_slot, bool) or not isinstance(dst_slot, int) or dst_slot < 0:
            raise ValueError(f"dst_slot must be a non-negative int, got {dst_slot!r}")
        if self._unsettled_migration_id is not None:
            raise RuntimeError(
                f"DisaggregatedWeightSender cannot overwrite publish pad while migration "
                f"{self._unsettled_migration_id} is unsettled"
            )

        t_start = time.perf_counter()
        pad_copy_s = self._copy_to_pads(weights)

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
            else:
                self._retain_unsettled_pads()
            raise
        except BaseException:
            # Unknown transport exception: conservatively keep fence engaged and retain pad refs.
            self._retain_unsettled_pads()
            raise
        self._unsettled_migration_id = None
        migrate_rpc_s = time.perf_counter() - t_mig
        total_s = time.perf_counter() - t_start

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


class DisaggregatedWeightReceiver:
    """Rollout-side DRAM weight receiver backed by ``KvChunkAddressTable``."""

    def __init__(
        self,
        *,
        submeshes: Sequence[Any],
        manifest: Sequence[Mapping[str, Any]],
        host_name: str = "rollout-0",
        mesh_id_override: Optional[int] = None,
        max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
        pb_path: str,
        num_slots: int = 1,
    ) -> None:
        if isinstance(num_slots, bool) or not isinstance(num_slots, int) or num_slots < 1:
            raise ValueError(f"DisaggregatedWeightReceiver requires num_slots >= 1, got {num_slots!r}")
        self.submeshes = list(submeshes)
        if not self.submeshes:
            raise ValueError("DisaggregatedWeightReceiver requires at least one submesh")
        if len(self.submeshes) != 1 or self.submeshes[0].get_num_devices() != 1:
            raise NotImplementedError(
                "DisaggregatedWeightReceiver currently supports a single single-device rollout mesh; "
                "multi-device rollout meshes are tracked in #70992."
            )
        self.manifest = list(manifest)
        self.host_name = host_name
        self.num_slots = num_slots
        self.active_slot: int = 0

        self.slot_pads: List[Dict[str, List["ttnn.Tensor"]]] = allocate_weight_pads(
            self.manifest, self.submeshes, num_slots=self.num_slots
        )
        try:
            self.table, summary = build_weight_chunk_table(
                self.slot_pads,
                devices=self.submeshes,
                host_name=host_name,
                mesh_id_override=mesh_id_override,
                max_chunk_bytes=max_chunk_bytes,
                pb_path=pb_path,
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
