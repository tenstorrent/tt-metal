# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Disaggregated Prefill + Decode RL Weight Coordinator & Dual-Table KVM helper.

In a disaggregated PD serving cluster (``tt-metal`` Prefill pool + ``tt-blaze``
or ``tt-transformers`` Decode pool behind a Dynamo or SGLang frontend), RL
weight updates must obey two invariants:

1. **Multi-pool fan-out**: every Prefill worker and every Decode worker receives
   the new weights into its inactive ping-pong DRAM slot over ``kv_manager``.
2. **Atomic version barrier**: no request may ever compute prefill KV cache with
   policy version ``v_k`` and decode tokens with policy version ``v_{k+1}``
   (or vice versa). Before committing ``v_{k+1}``, all Prefill and Decode
   workers pause together, flush stale KV caches, commit ``v_{k+1}`` atomically,
   and resume together.

``PDWeightCoordinator`` exposes the exact same control HTTP surface as a single
``ttt_dgen_worker`` (``GET /health``, ``GET /landing_slot``,
``POST /pause_generation``, ``POST /commit_weights``, ``POST /flush_cache``,
``POST /resume_generation``), plus a ``targets`` field listing every member's
``(worker_id, role, kvm_id, landing_slot)`` so ``DGenRolloutBatchSource`` and
``DGenAsyncRolloutBatchSource`` drive an entire PD cluster unchanged.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import threading
import time
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Sequence, Tuple

VALID_ROLES = ("prefill", "decode")


@dataclass(frozen=True)
class PDPoolMember:
    """One rollout worker participating in a disaggregated PD weight barrier."""

    worker_id: str
    role: str
    control_url: str
    kvm_id: str

    def __post_init__(self) -> None:
        if self.role not in VALID_ROLES:
            raise ValueError(f"Unsupported PD role={self.role!r}; expected one of {VALID_ROLES}")
        if not self.control_url:
            raise ValueError(f"PD member {self.worker_id!r} requires a non-empty control_url")
        if not self.kvm_id:
            raise ValueError(f"PD member {self.worker_id!r} requires a non-empty kvm_id")

    def to_dict(self) -> Dict[str, str]:
        return {
            "worker_id": self.worker_id,
            "role": self.role,
            "control_url": self.control_url.rstrip("/"),
            "kvm_id": self.kvm_id,
        }


def build_dual_table_kvm_env(
    *,
    kvm_id: str,
    kv_table_path: str,
    weight_table_path: str,
    peers: Sequence[str],
    etcd_endpoint: str,
    device_map_path: str,
    health_port: int,
    control_port: int,
    advertise_host: str = "127.0.0.1",
    protocol: str = "tcp",
) -> Dict[str, str]:
    """Build the ``kv_manager`` environment for dual KV-cache + weight migration.

    ``kv_manager`` natively loads multiple ``KvChunkAddressTable`` protobufs from
    ``KV_MANAGER_KV_CHUNK_TABLE_PATHS`` (comma-separated). Putting both the
    normal P->D KV chunk table and the RL weight staging table in this variable
    allows a single ``kv_manager`` instance per Prefill or Decode host to serve
    P->D KV-cache transfers and Trainer->(P,D) weight updates simultaneously
    with zero changes to ``kv_manager``.
    """
    if not kv_table_path or not weight_table_path:
        raise ValueError("Both kv_table_path and weight_table_path must be non-empty")
    return {
        "KVM_ID": str(kvm_id),
        "ROLE": "leader",
        "PEERS": ",".join(str(p) for p in peers),
        "KV_MANAGER_DISCOVERY_BACKEND": "etcd",
        "KV_MANAGER_ETCD_ENDPOINT": str(etcd_endpoint),
        "KV_MANAGER_ADVERTISE_HOST": str(advertise_host),
        "HEALTH_PORT": str(int(health_port)),
        "CONTROL_PORT": str(int(control_port)),
        "DEVICE_MAP": str(device_map_path),
        "KV_MANAGER_KV_CHUNK_TABLE_PATHS": f"{kv_table_path},{weight_table_path}",
        "KV_MANAGER_TRANSFER_ENGINE_PROTOCOL": str(protocol),
        "KV_MANAGER_TRANSPORT_KIND": "http",
    }


def _http_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    *,
    method: str = "POST",
    timeout_s: float = 120.0,
) -> Dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    stripped = raw.strip()
    if not stripped:
        return {}
    try:
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {"status": "ok", "raw": stripped}


class PDWeightCoordinator:
    """Coordinates atomic weight swaps across Prefill and Decode worker pools."""

    def __init__(
        self,
        members: Sequence[PDPoolMember],
        *,
        frontend_flush_url: Optional[str] = None,
        http_timeout_s: float = 120.0,
    ) -> None:
        if not members:
            raise ValueError("PDWeightCoordinator requires at least one PDPoolMember")
        self.members: List[PDPoolMember] = list(members)
        self.frontend_flush_url = frontend_flush_url.rstrip("/") if frontend_flush_url else None
        self.http_timeout_s = float(http_timeout_s)
        self._lock = threading.Lock()
        self._paused = False
        self._active_version = -1
        self._member_landing_slots: Dict[str, int] = {}
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, len(self.members)),
            thread_name_prefix="pd-weight-coord",
        )

    def close(self) -> None:
        self._pool.shutdown(wait=False)

    def _fanout(
        self,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        method: str = "POST",
        roles: Optional[Tuple[str, ...]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        selected = [m for m in self.members if roles is None or m.role in roles]
        futures = {
            self._pool.submit(
                _http_json,
                f"{m.control_url.rstrip('/')}{path}",
                payload,
                method=method,
                timeout_s=self.http_timeout_s,
            ): m
            for m in selected
        }
        results: Dict[str, Dict[str, Any]] = {}
        errors: List[str] = []
        for fut, m in futures.items():
            try:
                results[m.worker_id] = fut.result()
            except Exception as exc:
                errors.append(f"{m.worker_id}({m.role}, {m.control_url}{path}): {exc}")
        if errors:
            raise RuntimeError(f"PDWeightCoordinator fanout failed on {path}: " + "; ".join(errors))
        return results

    def health(self) -> Dict[str, Any]:
        per_member = self._fanout("/health", method="GET")
        prefill_count = sum(1 for m in self.members if m.role == "prefill")
        decode_count = sum(1 for m in self.members if m.role == "decode")
        return {
            "status": "ok",
            "mode": "disaggregated_pd",
            "prefill_workers": prefill_count,
            "decode_workers": decode_count,
            "paused": self._paused,
            "active_version": self._active_version,
            "members": {m.worker_id: per_member[m.worker_id] for m in self.members},
        }

    def landing_slot(self) -> Dict[str, Any]:
        per_member = self._fanout("/landing_slot", method="GET")
        targets = []
        slots = set()
        versions = set()
        for m in self.members:
            info = per_member[m.worker_id]
            slot = int(info["landing_slot"])
            self._member_landing_slots[m.worker_id] = slot
            slots.add(slot)
            if "active_version" in info:
                versions.add(int(info["active_version"]))
            targets.append(
                {
                    "worker_id": m.worker_id,
                    "role": m.role,
                    "kvm_id": m.kvm_id,
                    "landing_slot": slot,
                }
            )
        # If all members are in lockstep (normal case), expose the common landing_slot
        # at top level as well as per-member targets for multi-destination migration.
        common_slot = next(iter(slots)) if len(slots) == 1 else targets[0]["landing_slot"]
        active_ver = next(iter(versions)) if len(versions) == 1 else self._active_version
        return {
            "status": "ok",
            "landing_slot": common_slot,
            "active_version": active_ver,
            "targets": targets,
        }

    def pause_generation(self) -> Dict[str, Any]:
        with self._lock:
            t0 = time.perf_counter()
            # Pause Prefill admission first so no new KV transfers start while
            # Decode drains any already-admitted requests, then pause Decode.
            prefill_res = self._fanout("/pause_generation", {}, method="POST", roles=("prefill",))
            decode_res = self._fanout("/pause_generation", {}, method="POST", roles=("decode",))
            merged = {**prefill_res, **decode_res}
            targets = []
            for m in self.members:
                info = merged[m.worker_id]
                slot = int(info["landing_slot"])
                self._member_landing_slots[m.worker_id] = slot
                targets.append(
                    {
                        "worker_id": m.worker_id,
                        "role": m.role,
                        "kvm_id": m.kvm_id,
                        "landing_slot": slot,
                    }
                )
            self._paused = True
            return {
                "status": "ok",
                "landing_slot": targets[0]["landing_slot"],
                "targets": targets,
                "pause_barrier_s": time.perf_counter() - t0,
            }

    def commit_weights(self, version: int, *, slot: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            t0 = time.perf_counter()
            futures = {}
            for m in self.members:
                member_slot = int(self._member_landing_slots.get(m.worker_id, 0 if slot is None else slot))
                payload = {"slot": member_slot, "weight_version": int(version), "version": int(version)}
                futures[
                    self._pool.submit(
                        _http_json,
                        f"{m.control_url.rstrip('/')}/commit_weights",
                        payload,
                        method="POST",
                        timeout_s=self.http_timeout_s,
                    )
                ] = m
            per_member: Dict[str, Dict[str, Any]] = {}
            errors: List[str] = []
            for fut, m in futures.items():
                try:
                    per_member[m.worker_id] = fut.result()
                except Exception as exc:
                    errors.append(f"{m.worker_id}({m.role}): {exc}")
            if errors:
                raise RuntimeError("PDWeightCoordinator commit_weights failed: " + "; ".join(errors))

            mismatched = []
            for m in self.members:
                info = per_member[m.worker_id]
                ver = info.get("weight_version", info.get("active_version"))
                if ver is not None and int(ver) != int(version):
                    mismatched.append(f"{m.worker_id}={ver}")
            if mismatched:
                raise RuntimeError(
                    f"PDWeightCoordinator version barrier mismatch after commit(version={version}): "
                    + ", ".join(mismatched)
                )
            self._active_version = int(version)
            return {
                "status": "ok",
                "active_version": int(version),
                "weight_version": int(version),
                "commit_barrier_s": time.perf_counter() - t0,
                "members": per_member,
            }

    def flush_cache(self) -> Dict[str, Any]:
        with self._lock:
            t0 = time.perf_counter()
            per_member = self._fanout("/flush_cache", {}, method="POST")
            frontend_res = None
            if self.frontend_flush_url:
                frontend_res = _http_json(self.frontend_flush_url, {}, method="POST", timeout_s=self.http_timeout_s)
            return {
                "status": "ok",
                "flush_barrier_s": time.perf_counter() - t0,
                "members": per_member,
                "frontend": frontend_res,
            }

    def resume_generation(self) -> Dict[str, Any]:
        with self._lock:
            t0 = time.perf_counter()
            # Resume Decode before Prefill so Decode is ready to accept P->D KV handoffs.
            decode_res = self._fanout("/resume_generation", {}, method="POST", roles=("decode",))
            prefill_res = self._fanout("/resume_generation", {}, method="POST", roles=("prefill",))
            self._paused = False
            return {
                "status": "ok",
                "active_version": self._active_version,
                "resume_barrier_s": time.perf_counter() - t0,
                "members": {**decode_res, **prefill_res},
            }


def _make_handler(coord: PDWeightCoordinator):
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self) -> None:
            try:
                if self.path == "/health":
                    self._send_json(200, coord.health())
                elif self.path == "/landing_slot":
                    self._send_json(200, coord.landing_slot())
                else:
                    self._send_json(404, {"error": f"unknown path: {self.path}"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                if self.path == "/pause_generation":
                    self._send_json(200, coord.pause_generation())
                elif self.path == "/commit_weights":
                    ver = body.get("weight_version", body.get("version"))
                    if ver is None:
                        self._send_json(400, {"error": "commit_weights requires 'weight_version' or 'version'"})
                        return
                    slot = body.get("slot")
                    self._send_json(
                        200,
                        coord.commit_weights(int(ver), slot=(int(slot) if slot is not None else None)),
                    )
                elif self.path == "/flush_cache":
                    self._send_json(200, coord.flush_cache())
                elif self.path == "/resume_generation":
                    self._send_json(200, coord.resume_generation())
                else:
                    self._send_json(404, {"error": f"unknown path: {self.path}"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return _Handler


def start_pd_coordinator_server(
    members: Sequence[PDPoolMember],
    *,
    frontend_flush_url: Optional[str] = None,
    host: str = "127.0.0.1",
    port: int = 30030,
) -> Tuple[ThreadingHTTPServer, PDWeightCoordinator]:
    """Create a ``ThreadingHTTPServer`` serving ``PDWeightCoordinator``."""
    coord = PDWeightCoordinator(members, frontend_flush_url=frontend_flush_url)
    srv = ThreadingHTTPServer((host, int(port)), _make_handler(coord))
    return srv, coord


def _parse_member_spec(spec: str) -> PDPoolMember:
    """Parse ``role:worker_id:kvm_id:control_url`` (e.g. ``prefill:p0:prefill-0:http://127.0.0.1:30011``)."""
    parts = spec.split(":", 3)
    if len(parts) != 4:
        raise ValueError(f"Expected member spec 'role:worker_id:kvm_id:control_url', got {spec!r}")
    role, worker_id, kvm_id, control_url = parts
    return PDPoolMember(worker_id=worker_id, role=role, control_url=control_url, kvm_id=kvm_id)


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Disaggregated PD RL weight coordinator HTTP service.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=30030)
    p.add_argument(
        "--member",
        action="append",
        required=True,
        help="Repeatable worker spec: role:worker_id:kvm_id:control_url",
    )
    p.add_argument("--frontend-flush-url", default=None)
    args = p.parse_args(argv)

    members = [_parse_member_spec(s) for s in args.member]
    srv, coord = start_pd_coordinator_server(
        members,
        frontend_flush_url=args.frontend_flush_url,
        host=args.host,
        port=args.port,
    )
    print(
        f"[pd_weight_coordinator] listening on http://{args.host}:{args.port} "
        f"members={len(members)} ({[m.worker_id + ':' + m.role for m in members]})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        coord.close()
        srv.server_close()


if __name__ == "__main__":
    main()
