# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Disaggregated Prefill + Decode RL Weight Coordinator & Dual-Table KVM helper.

Targets heterogeneous disaggregated P/D serving clusters behind a Dynamo (or
SGLang) frontend — specifically:

* **Prefill pool (`tt_metal_prefill`)**: ``tt-metal`` prefill workers
  (e.g. ``models/demos/llama_3p1_8b_d_p`` launched via
  ``models/demos/common/prefill/runners/prefill_runner.py`` on BH Galaxy ``4x8``)
* **Decode pool (`tt_blaze_decode`)**: ``tt-blaze`` reload-ring decode workers
  (e.g. ``blaze_models.llama.llama_3p1_8b.serve`` on BH Galaxy 13-stage ring)

In a disaggregated PD serving cluster, RL weight updates must obey two invariants:

1. **Multi-pool fan-out**: every Prefill worker and every Decode worker receives
   the new weights into its staging DRAM slot.
2. **Atomic version barrier**: no request may ever compute prefill KV cache with
   policy version ``v_k`` and decode tokens with policy version ``v_{k+1}``
   (or vice versa). Before committing ``v_{k+1}``, all Prefill and Decode
   workers pause together, flush stale KV caches, commit ``v_{k+1}`` atomically,
   and resume together. If a commit fails on any member or any member omits/mismatches
   ``weight_version``, the coordinator marks the barrier dirty and refuses
   ``resume_generation()`` so mixed-version weights are never served.

``PDWeightCoordinator`` exposes the same control HTTP surface as a single rollout
worker (``GET /health``, ``GET /landing_slot``, ``POST /pause_generation``,
``POST /commit_weights``, ``POST /flush_cache``, ``POST /resume_generation``),
plus a ``targets`` field listing every member's
``(worker_id, role, backend, kvm_id, landing_slot)``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .http_client import http_json

VALID_ROLES = ("prefill", "decode")
VALID_BACKENDS = ("tt_metal_prefill", "tt_blaze_decode", "generic")
_DEFAULT_BACKEND_FOR_ROLE = {
    "prefill": "tt_metal_prefill",
    "decode": "tt_blaze_decode",
}


@dataclass(frozen=True)
class KVMigrationContract:
    """KV-cache chunk-table contract shared between a prefill and decode pool.

    Workers route migrated KV chunks by integer ``config_idx``, so prefill and
    decode MUST expose identical ordered ``config_names`` (e.g.
    ``("k_h0", ..., "k_h7", "v_h0", ..., "v_h7")`` for Llama-3.1-8B) as well as
    matching layer count, block size, chunk byte size, and cache dtype.
    """

    config_names: Tuple[str, ...]
    num_layers: int
    kv_block_size: int
    chunk_size_bytes: int
    dtype: str = "bfloat8_b"
    max_seq_len: int = 8192

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config_names": list(self.config_names),
            "num_layers": int(self.num_layers),
            "kv_block_size": int(self.kv_block_size),
            "chunk_size_bytes": int(self.chunk_size_bytes),
            "dtype": str(self.dtype),
            "max_seq_len": int(self.max_seq_len),
        }


def validate_kv_migration_contract(prefill: KVMigrationContract, decode: KVMigrationContract) -> None:
    """Validate that prefill and decode KV-migration tables are wire-compatible."""
    if tuple(prefill.config_names) != tuple(decode.config_names):
        raise ValueError(
            "Prefill/decode KV config_names mismatch (KVM routes by integer config_idx): "
            f"prefill={prefill.config_names!r} != decode={decode.config_names!r}"
        )
    if prefill.num_layers != decode.num_layers:
        raise ValueError(
            f"Prefill/decode KV num_layers mismatch: prefill={prefill.num_layers} != decode={decode.num_layers}"
        )
    if prefill.kv_block_size != decode.kv_block_size:
        raise ValueError(
            f"Prefill/decode KV kv_block_size mismatch: "
            f"prefill={prefill.kv_block_size} != decode={decode.kv_block_size}"
        )
    if prefill.chunk_size_bytes != decode.chunk_size_bytes:
        raise ValueError(
            f"Prefill/decode KV chunk_size_bytes mismatch: "
            f"prefill={prefill.chunk_size_bytes} != decode={decode.chunk_size_bytes}"
        )
    if str(prefill.dtype) != str(decode.dtype):
        raise ValueError(f"Prefill/decode KV dtype mismatch: prefill={prefill.dtype!r} != decode={decode.dtype!r}")
    if decode.max_seq_len < prefill.max_seq_len:
        raise ValueError(
            f"Decode KV max_seq_len ({decode.max_seq_len}) must be >= prefill max_seq_len ({prefill.max_seq_len})"
        )


@dataclass(frozen=True)
class PDPoolMember:
    """One rollout worker participating in a disaggregated PD weight barrier."""

    worker_id: str
    role: str
    control_url: str
    kvm_id: str
    backend: str = ""

    def __post_init__(self) -> None:
        if self.role not in VALID_ROLES:
            raise ValueError(f"Unsupported PD role={self.role!r}; expected one of {VALID_ROLES}")
        resolved_backend = self.backend or _DEFAULT_BACKEND_FOR_ROLE[self.role]
        if resolved_backend not in VALID_BACKENDS:
            raise ValueError(f"Unsupported PD backend={resolved_backend!r}; expected one of {VALID_BACKENDS}")
        object.__setattr__(self, "backend", resolved_backend)
        if not self.control_url:
            raise ValueError(f"PD member {self.worker_id!r} requires a non-empty control_url")
        if not self.kvm_id:
            raise ValueError(f"PD member {self.worker_id!r} requires a non-empty kvm_id")

    def to_dict(self) -> Dict[str, str]:
        return {
            "worker_id": self.worker_id,
            "role": self.role,
            "backend": self.backend,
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
    """Build transfer-service environment variables for dual KV-cache + weight tables."""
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


class PDWeightCoordinator:
    """Coordinates atomic weight swaps across heterogeneous Prefill and Decode pools."""

    def __init__(
        self,
        members: Sequence[PDPoolMember],
        *,
        frontend_flush_url: Optional[str] = None,
        http_timeout_s: float = 120.0,
        prefill_kv_contract: Optional[KVMigrationContract] = None,
        decode_kv_contract: Optional[KVMigrationContract] = None,
    ) -> None:
        if not members:
            raise ValueError("PDWeightCoordinator requires at least one PDPoolMember")
        seen_ids = set()
        for m in members:
            if m.worker_id in seen_ids:
                raise ValueError(f"Duplicate PD member worker_id={m.worker_id!r}")
            seen_ids.add(m.worker_id)
        if prefill_kv_contract is not None and decode_kv_contract is not None:
            validate_kv_migration_contract(prefill_kv_contract, decode_kv_contract)
        self.members: List[PDPoolMember] = list(members)
        self.frontend_flush_url = frontend_flush_url.rstrip("/") if frontend_flush_url else None
        self.http_timeout_s = float(http_timeout_s)
        self.prefill_kv_contract = prefill_kv_contract
        self.decode_kv_contract = decode_kv_contract
        self._lock = threading.Lock()
        self._paused = False
        self._active_version = -1
        self._dirty_commit_reason: Optional[str] = None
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
                http_json,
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
                errors.append(f"{m.worker_id}({m.role}/{m.backend}, {m.control_url}{path}): {exc}")
        if errors:
            raise RuntimeError(f"PDWeightCoordinator fanout failed on {path}: " + "; ".join(errors))
        return results

    def health(self) -> Dict[str, Any]:
        per_member = self._fanout("/health", method="GET")
        prefill_count = sum(1 for m in self.members if m.role == "prefill")
        decode_count = sum(1 for m in self.members if m.role == "decode")
        with self._lock:
            paused = self._paused
            active_version = self._active_version
            dirty_reason = self._dirty_commit_reason
        resp: Dict[str, Any] = {
            "status": "dirty" if dirty_reason is not None else "ok",
            "mode": "disaggregated_pd",
            "prefill_workers": prefill_count,
            "decode_workers": decode_count,
            "prefill_backends": sorted({m.backend for m in self.members if m.role == "prefill"}),
            "decode_backends": sorted({m.backend for m in self.members if m.role == "decode"}),
            "paused": paused,
            "active_version": active_version,
            "dirty_commit_reason": dirty_reason,
            "members": {
                m.worker_id: {
                    "role": m.role,
                    "backend": m.backend,
                    "kvm_id": m.kvm_id,
                    **per_member[m.worker_id],
                }
                for m in self.members
            },
        }
        if self.prefill_kv_contract is not None:
            resp["prefill_kv_contract"] = self.prefill_kv_contract.to_dict()
        if self.decode_kv_contract is not None:
            resp["decode_kv_contract"] = self.decode_kv_contract.to_dict()
        return resp

    def landing_slot(self) -> Dict[str, Any]:
        per_member = self._fanout("/landing_slot", method="GET")
        targets = []
        slots = set()
        versions = set()
        with self._lock:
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
                        "backend": m.backend,
                        "receiver_id": m.kvm_id,
                        "kvm_id": m.kvm_id,
                        "landing_slot": slot,
                    }
                )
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
            prefill_res = self._fanout("/pause_generation", {}, method="POST", roles=("prefill",))
            try:
                decode_res = self._fanout("/pause_generation", {}, method="POST", roles=("decode",))
            except BaseException:
                if prefill_res:
                    try:
                        self._fanout("/resume_generation", {}, method="POST", roles=("prefill",))
                    except BaseException:  # noqa: BLE001
                        pass
                raise
            merged = {**prefill_res, **decode_res}
            targets = []
            versions = set()
            for m in self.members:
                info = merged[m.worker_id]
                slot = int(info["landing_slot"])
                self._member_landing_slots[m.worker_id] = slot
                ver = info.get("weight_version", info.get("active_version"))
                if ver is not None and not isinstance(ver, bool):
                    versions.add(int(ver))
                targets.append(
                    {
                        "worker_id": m.worker_id,
                        "role": m.role,
                        "backend": m.backend,
                        "receiver_id": m.kvm_id,
                        "kvm_id": m.kvm_id,
                        "landing_slot": slot,
                    }
                )
            self._paused = True
            resp: Dict[str, Any] = {
                "status": "ok",
                "landing_slot": targets[0]["landing_slot"],
                "targets": targets,
                "pause_barrier_s": time.perf_counter() - t0,
            }
            if len(versions) == 1:
                ver_val = next(iter(versions))
                resp["weight_version"] = ver_val
                resp["active_version"] = ver_val
            elif self._active_version >= 0:
                resp["weight_version"] = self._active_version
                resp["active_version"] = self._active_version
            return resp

    def commit_weights(self, version: int, *, slot: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            t0 = time.perf_counter()
            futures = {}
            for m in self.members:
                if slot is not None:
                    member_slot = int(slot)
                else:
                    member_slot = int(self._member_landing_slots.get(m.worker_id, 0))
                payload = {"slot": member_slot, "weight_version": int(version), "version": int(version)}
                futures[
                    self._pool.submit(
                        http_json,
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
                    errors.append(f"{m.worker_id}({m.role}/{m.backend}): {exc}")
            if errors:
                msg = "PDWeightCoordinator commit_weights failed: " + "; ".join(errors)
                self._dirty_commit_reason = msg
                raise RuntimeError(msg)

            mismatched = []
            for m in self.members:
                info = per_member[m.worker_id]
                ver = info.get("weight_version", info.get("active_version"))
                if ver is None:
                    mismatched.append(f"{m.worker_id}=<missing>")
                elif int(ver) != int(version):
                    mismatched.append(f"{m.worker_id}={ver}")
            if mismatched:
                msg = f"PDWeightCoordinator version barrier mismatch after commit(version={version}): " + ", ".join(
                    mismatched
                )
                self._dirty_commit_reason = msg
                raise RuntimeError(msg)

            self._dirty_commit_reason = None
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
                frontend_res = http_json(self.frontend_flush_url, {}, method="POST", timeout_s=self.http_timeout_s)
            return {
                "status": "ok",
                "flush_barrier_s": time.perf_counter() - t0,
                "members": per_member,
                "frontend": frontend_res,
            }

    def resume_generation(self) -> Dict[str, Any]:
        with self._lock:
            if self._dirty_commit_reason is not None:
                raise RuntimeError(
                    "PDWeightCoordinator refusing resume_generation after partial/failed commit "
                    f"(pool may hold mixed weights): {self._dirty_commit_reason}"
                )
            t0 = time.perf_counter()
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
                    info = coord.health()
                    code = 200 if info.get("status") == "ok" else 503
                    self._send_json(code, info)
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
                    if ver is None or isinstance(ver, bool) or not isinstance(ver, int):
                        self._send_json(400, {"error": "commit_weights requires integer 'weight_version' or 'version'"})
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
    prefill_kv_contract: Optional[KVMigrationContract] = None,
    decode_kv_contract: Optional[KVMigrationContract] = None,
    host: str = "127.0.0.1",
    port: int = 30030,
) -> Tuple[ThreadingHTTPServer, PDWeightCoordinator]:
    """Create a ``ThreadingHTTPServer`` serving ``PDWeightCoordinator``."""
    coord = PDWeightCoordinator(
        members,
        frontend_flush_url=frontend_flush_url,
        prefill_kv_contract=prefill_kv_contract,
        decode_kv_contract=decode_kv_contract,
    )
    srv = ThreadingHTTPServer((host, int(port)), _make_handler(coord))
    return srv, coord


def _parse_member_spec(spec: str) -> PDPoolMember:
    """Parse ``role[:backend]:worker_id:kvm_id:control_url``.

    Examples:
      * ``prefill:p0:prefill-0:http://127.0.0.1:30011``
      * ``prefill:tt_metal_prefill:p0:prefill-0:http://127.0.0.1:30011``
      * ``decode:tt_blaze_decode:d0:decode-0:http://127.0.0.1:30021``
    """
    parts = spec.split(":", 4)
    if len(parts) == 5 and parts[1] in VALID_BACKENDS:
        role, backend, worker_id, kvm_id, control_url = parts
        return PDPoolMember(
            worker_id=worker_id,
            role=role,
            backend=backend,
            control_url=control_url,
            kvm_id=kvm_id,
        )
    parts4 = spec.split(":", 3)
    if len(parts4) != 4:
        raise ValueError(
            "Expected member spec 'role:worker_id:kvm_id:control_url' or "
            f"'role:backend:worker_id:kvm_id:control_url', got {spec!r}"
        )
    role, worker_id, kvm_id, control_url = parts4
    return PDPoolMember(worker_id=worker_id, role=role, control_url=control_url, kvm_id=kvm_id)


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Disaggregated PD RL weight coordinator HTTP service.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=30030)
    p.add_argument(
        "--member",
        action="append",
        required=True,
        help="Repeatable worker spec: role[:backend]:worker_id:kvm_id:control_url",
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
        f"members={len(members)} ({[m.worker_id + ':' + m.role + '/' + m.backend for m in members]})",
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
