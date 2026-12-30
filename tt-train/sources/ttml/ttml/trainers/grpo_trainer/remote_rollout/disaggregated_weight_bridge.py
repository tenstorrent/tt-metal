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

import errno
import http.client
import json
import logging
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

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


class DisaggregatedWeightSender:
    """Trainer-side weight publisher backed by the disaggregated transfer HTTP API.

    Unsettled migration lifecycle:
      If a ``POST /migrate`` times out, drops mid-flight, or returns
      ``settled=False``, :attr:`unsettled_migration_id` records the migration
      ID and fences both ``send_weights()`` (preventing pad overwrites) and
      ``close()`` (retaining DRAM pads so an active device transfer cannot read
      freed memory). Connection-refused errors never set this fence because the
      request never reached the transfer service. To clear an unsettled fence,
      call :meth:`wait_settled` (when the transfer service exposes
      ``GET /migrations/<id>``) or confirm out-of-band that the transfer service
      has stopped and call ``abandon_unsettled_migration(confirmed_stopped=True)``.
    """

    def __init__(
        self,
        *,
        mesh_device: Any,
        template_weights: Mapping[str, "ttnn.Tensor"],
        transfer_url: str,
        host_name: str = "trainer-0",
        receiver_id: Optional[str] = None,
        mesh_id_override: Optional[int] = 0,
        max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
        pb_path: str,
        http_timeout_s: float = 120.0,
    ) -> None:
        if mesh_device.get_num_devices() != 1:
            raise NotImplementedError(
                f"DisaggregatedWeightSender currently supports a single-device mesh "
                f"(got {mesh_device.get_num_devices()} devices); multi-device meshes are tracked in #70992."
            )
        if float(http_timeout_s) <= 0:
            raise ValueError(f"http_timeout_s must be > 0, got {http_timeout_s!r}")

        self.mesh_device = mesh_device
        self.transfer_url = transfer_url.rstrip("/")
        self.host_name = host_name
        self.receiver_id = receiver_id
        self.http_timeout_s = float(http_timeout_s)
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
        """Poll ``GET {transfer_url}/migrations/{id}`` until the unsettled migration settles.

        Returns ``True`` when no migration is unsettled (clearing the fence),
        or ``False`` if ``timeout_s`` elapses while still unsettled. Raises
        ``RuntimeError`` if the transfer service does not implement the status
        endpoint (HTTP 404/405), in which case callers must stop the transfer
        service and call ``abandon_unsettled_migration(confirmed_stopped=True)``.
        """
        if self._unsettled_migration_id is None:
            return True
        timeout_f = float(timeout_s)
        poll_f = float(poll_interval_s)
        if timeout_f < 0:
            raise ValueError(f"timeout_s must be >= 0, got {timeout_s!r}")
        if poll_f < 0:
            raise ValueError(f"poll_interval_s must be >= 0, got {poll_interval_s!r}")

        mid = self._unsettled_migration_id
        url = f"{self.transfer_url}/migrations/{mid}"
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
                        if isinstance(parsed, dict):
                            settled = parsed.get("settled")
                            status = parsed.get("status")
                            if settled is True or (
                                settled is not False and status in ("SUCCESSFUL", "FAILED", "CANCELLED")
                            ):
                                self._unsettled_migration_id = None
                                return True
            except urllib.error.HTTPError as exc:
                if exc.code in (404, 405):
                    raise RuntimeError(
                        f"Transfer service at {self.transfer_url} does not expose GET /migrations/{mid} "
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
        return wait_for_transfer_service(self.transfer_url, timeout_s=timeout_s)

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
        """Copy ``weights`` into the fixed publish pad and trigger ``POST /migrate``."""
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
        if self.receiver_id:
            payload["receiver"] = self.receiver_id

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.transfer_url}/migrate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        self._unsettled_migration_id = cmd_id
        t_mig = time.perf_counter()
        try:
            with _direct_opener().open(req, timeout=self.http_timeout_s) as resp:
                resp_text = resp.read().decode("utf-8", errors="replace")
                http_status = resp.status
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            try:
                err_json = json.loads(err_body) if err_body.strip() else {}
            except json.JSONDecodeError:
                err_json = {}
            if not (isinstance(err_json, dict) and err_json.get("settled") is False):
                self._unsettled_migration_id = None
            raise RuntimeError(
                f"POST {self.transfer_url}/migrate (migration_id={cmd_id}) failed with HTTP {exc.code}: {err_body}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            if _is_connection_refused(exc):
                self._unsettled_migration_id = None
            raise RuntimeError(
                f"POST {self.transfer_url}/migrate (migration_id={cmd_id}) transport error: {exc}"
            ) from exc
        migrate_rpc_s = time.perf_counter() - t_mig
        total_s = time.perf_counter() - t_start

        if not resp_text.strip():
            resp_json: Any = {}
        else:
            try:
                resp_json = json.loads(resp_text)
            except json.JSONDecodeError as exc:
                self._unsettled_migration_id = None
                raise RuntimeError(
                    f"POST {self.transfer_url}/migrate (migration_id={cmd_id}) returned invalid JSON "
                    f"(HTTP {http_status}): {resp_text[:200]!r}"
                ) from exc

        if not isinstance(resp_json, dict):
            self._unsettled_migration_id = None
            raise RuntimeError(
                f"POST {self.transfer_url}/migrate (migration_id={cmd_id}) returned non-object JSON "
                f"(HTTP {http_status}): {resp_json!r}"
            )
        if resp_json.get("settled") is False:
            raise RuntimeError(f"Weight migration {cmd_id} reported settled=False: {resp_json}")
        self._unsettled_migration_id = None
        if http_status != 200 or resp_json.get("status") != "SUCCESSFUL":
            raise RuntimeError(
                f"Weight migration {cmd_id} failed at {self.transfer_url} (HTTP {http_status}): {resp_json}"
            )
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


class DisaggregatedWeightReceiver:
    """Rollout-side DRAM weight receiver backed by ``KvChunkAddressTable``."""

    def __init__(
        self,
        *,
        submeshes: Sequence[Any],
        manifest: Sequence[Mapping[str, Any]],
        host_name: str = "rollout-0",
        mesh_id_override: Optional[int] = 1,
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
