#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""SGLang-compatible HTTP rollout worker backed by ``TTTRolloutSampler`` + ``KvmWeightReceiver``.

Exposes the exact SGLang HTTP contract consumed by :class:`DGenRolloutBatchSource`:
  - ``GET  /health``
  - ``POST /generate`` (batched coalescing across concurrent requests; returns
    ``output_ids``, ``meta_info.output_token_logprobs``, ``meta_info.weight_version``)
  - ``POST /pause_generation`` (drains active batch and returns ``landing_slot``)
  - ``POST /commit_weights`` (applies landed DRAM pads on-device and swaps active slot)
  - ``POST /flush_cache`` (clears KV state / no-op for per-batch TTTRolloutSampler)
  - ``POST /resume_generation``

Also supports ``--ipc-socket /path/to/ipc.sock`` for Step 3, where ``tt-d-gen``'s C++
``sglang_worker`` serves ``POST /generate`` and ``POST /flush_cache`` over Drogon HTTP
and forwards token requests to this worker over a Unix domain socket (``HostIpcPipeline``).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import signal
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

import ttnn

try:
    from ..remote_rollout.ttt_presets import bf16_attn_bfp8_mlp_optimizations, stop_and_pad
except ImportError:
    from ..remote_rollout.llama_ttt_presets import (
        bf16_attn_bfp8_mlp_optimizations,
        llama_stop_and_pad as stop_and_pad,
    )
from ..remote_rollout.ttt_rollout_sampler import TTTRolloutSampler
from .kvm_weight_bridge import KvmWeightReceiver
from .weight_table import DEFAULT_MAX_CHUNK_BYTES

logger = logging.getLogger("ttt_dgen_worker")


@dataclass
class _PendingRequest:
    prompt_ids: List[int]
    max_new_tokens: int
    event: threading.Event = field(default_factory=threading.Event)
    output_ids: Optional[List[int]] = None
    logprobs: Optional[List[float]] = None
    weight_version: int = -1
    error: Optional[str] = None


class TTTDGenRuntime:
    """Thread-safe batching executor around ``TTTRolloutSampler`` + ``KvmWeightReceiver``."""

    def __init__(
        self,
        *,
        mesh_device: Any,
        model_source: str,
        manifest: List[Dict[str, Any]],
        max_batch_size: int,
        max_seq_len: int,
        max_completion_length: int,
        temperature: float = 1.0,
        top_k: int = 32,
        top_p: float = 1.0,
        host_name: str = "decode-0",
        mesh_id_override: Optional[int] = 1,
        max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
        pb_path: str,
        coalesce_ms: float = 15.0,
        dummy_weights: bool = True,
    ) -> None:
        self.mesh_device = mesh_device
        self.max_batch_size = int(max_batch_size)
        self.coalesce_s = float(coalesce_ms) / 1000.0
        self._stop_token_ids, self._pad_token_id = stop_and_pad(model_source)

        # Ensure ModelArgs.LOCAL_HF_PARAMS knows about model_source on older tt-metal checkouts
        try:
            from huggingface_hub import snapshot_download
            from models.ttt_compat.tt.model_config import ModelArgs

            model_name = model_source.strip("/").split("/")[-1]
            if model_name not in ModelArgs.LOCAL_HF_PARAMS:
                ModelArgs.LOCAL_HF_PARAMS[model_name] = snapshot_download(
                    repo_id=model_source, allow_patterns=["config.json"]
                )
        except Exception:  # noqa: BLE001
            pass

        # Allocate double-buffered DRAM weight receiver pads BEFORE building the model
        # (or alongside it) so addresses remain static for the lifetime of the worker.
        self.sampler = TTTRolloutSampler(
            mesh_device=mesh_device,
            model_source=model_source,
            max_batch_size=max_batch_size,
            max_seq_len=max_seq_len,
            instruct=True,
            optimizations=bf16_attn_bfp8_mlp_optimizations,
            stop_token_ids=self._stop_token_ids,
            pad_token_id=self._pad_token_id,
            completions_per_prompt=1,  # Each HTTP /generate carries one sequence
            max_completion_length=max_completion_length,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            dummy_weights=dummy_weights,
        )
        self.receiver = KvmWeightReceiver(
            submeshes=self.sampler.submeshes,
            manifest=manifest,
            host_name=host_name,
            mesh_id_override=mesh_id_override,
            max_chunk_bytes=max_chunk_bytes,
            pb_path=pb_path,
            num_slots=2,
        )

        self._lock = threading.Lock()
        self._paused = False
        self._batch_idle = threading.Condition(self._lock)
        self._in_batch = False
        self._queue: "queue.Queue[Optional[_PendingRequest]]" = queue.Queue()
        self._stop_flag = False
        self._req_counter = 0
        self._worker_thread = threading.Thread(target=self._run_loop, name="ttt-batch-exec", daemon=True)
        self._worker_thread.start()

    @property
    def weight_version(self) -> int:
        return int(self.sampler.weight_version)

    def next_req_id(self) -> int:
        with self._lock:
            self._req_counter += 1
            return self._req_counter

    def submit_generate(self, prompt_ids: List[int], max_new_tokens: int) -> Tuple[List[int], List[float], int]:
        with self._lock:
            while self._paused and not self._stop_flag:
                self._batch_idle.wait(timeout=0.05)
            if self._stop_flag:
                raise RuntimeError("worker shutting down")
        pending = _PendingRequest(prompt_ids=prompt_ids, max_new_tokens=max_new_tokens)
        self._queue.put(pending)
        pending.event.wait()
        if pending.error is not None:
            raise RuntimeError(pending.error)
        assert pending.output_ids is not None and pending.logprobs is not None
        return pending.output_ids, pending.logprobs, pending.weight_version

    def _run_loop(self) -> None:
        while not self._stop_flag:
            try:
                first = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if first is None:
                break

            batch: List[_PendingRequest] = [first]
            deadline = time.monotonic() + self.coalesce_s
            while len(batch) < self.max_batch_size:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                try:
                    nxt = self._queue.get(timeout=rem)
                except queue.Empty:
                    break
                if nxt is None:
                    self._stop_flag = True
                    break
                batch.append(nxt)

            with self._lock:
                self._in_batch = True
            try:
                prompts = [req.prompt_ids for req in batch]
                t0 = time.perf_counter()
                rb = self.sampler.generate(prompts)
                dt = time.perf_counter() - t0
                logger.info(
                    "[ttt_dgen_worker] generated batch=%d weight_v=%d in %.3fs",
                    len(batch),
                    rb.weight_version,
                    dt,
                )
                for idx, req in enumerate(batch):
                    comp = [int(t) for t in rb.completions[idx]]
                    if req.max_new_tokens > 0 and len(comp) > req.max_new_tokens:
                        comp = comp[: req.max_new_tokens]
                    lps = [float(x) for x in rb.logprobs[idx, : len(comp)].tolist()]
                    req.output_ids = comp
                    req.logprobs = lps
                    req.weight_version = int(rb.weight_version)
                    req.event.set()
            except Exception as exc:  # noqa: BLE001
                logger.exception("[ttt_dgen_worker] batch generation failed")
                for req in batch:
                    req.error = str(exc)
                    req.event.set()
            finally:
                with self._lock:
                    self._in_batch = False
                    self._batch_idle.notify_all()

    def pause_generation(self) -> int:
        with self._lock:
            self._paused = True
            while self._in_batch or not self._queue.empty():
                self._batch_idle.wait(timeout=0.05)
            return self.receiver.next_landing_slot()

    def commit_weights(self, slot: int, weight_version: int) -> float:
        with self._lock:
            if not self._paused:
                raise RuntimeError("commit_weights called while generation is not paused")
            return self.receiver.commit_slot(slot, sampler=self.sampler, version=weight_version)

    def flush_cache(self) -> None:
        # TTTRolloutSampler resets paged KV state on each batch; nothing persistent to flush.
        return None

    def resume_generation(self) -> None:
        with self._lock:
            self._paused = False
            self._batch_idle.notify_all()

    def close(self) -> None:
        self._stop_flag = True
        self._queue.put(None)
        self._worker_thread.join(timeout=5.0)
        self.sampler.close()


def _make_handler(runtime: TTTDGenRuntime):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002
            logger.debug("HTTP %s - " + fmt, self.address_string(), *args)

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
            body = self.rfile.read(length)
            return json.loads(body.decode("utf-8")) if body.strip() else {}

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/health", "/health_generate"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "weight_version": runtime.weight_version,
                        "active_slot": runtime.receiver.active_slot,
                    },
                )
            elif self.path == "/landing_slot":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "landing_slot": runtime.receiver.next_landing_slot(),
                        "active_slot": runtime.receiver.active_slot,
                        "weight_version": runtime.weight_version,
                    },
                )
            elif self.path in ("/get_server_info", "/server_info"):
                self._send_json(
                    200,
                    {
                        "version": "ttt-dgen-python-worker",
                        "weight_version": runtime.weight_version,
                        "active_slot": runtime.receiver.active_slot,
                    },
                )
            else:
                self._send_json(404, {"error": f"unknown path {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._read_json()
                if self.path == "/generate":
                    input_ids = body.get("input_ids")
                    if not isinstance(input_ids, list) or not input_ids:
                        self._send_json(400, {"error": "input_ids must be a non-empty list of ints"})
                        return
                    sp = body.get("sampling_params") or {}
                    max_new = int(sp.get("max_new_tokens", 128))
                    out_ids, lps, wver = runtime.submit_generate([int(t) for t in input_ids], max_new)
                    finish_type = "length" if len(out_ids) >= max_new else "stop"
                    req_id = runtime.next_req_id()
                    resp = {
                        "output_ids": out_ids,
                        "text": "",
                        "meta_info": {
                            "prompt_tokens": len(input_ids),
                            "completion_tokens": len(out_ids),
                            "id": f"tt-{req_id}",
                            "finish_reason": {"type": finish_type},
                            "weight_version": wver,
                            "output_token_logprobs": [[lp, tid] for lp, tid in zip(lps, out_ids)],
                        },
                    }
                    self._send_json(200, resp)
                elif self.path == "/pause_generation":
                    landing = runtime.pause_generation()
                    self._send_json(200, {"status": "ok", "landing_slot": landing})
                elif self.path == "/commit_weights":
                    slot = int(body["slot"])
                    version = int(body["weight_version"])
                    commit_s = runtime.commit_weights(slot, version)
                    self._send_json(
                        200,
                        {"status": "ok", "weight_version": runtime.weight_version, "commit_s": commit_s},
                    )
                elif self.path == "/flush_cache":
                    runtime.flush_cache()
                    self._send_json(200, {"status": "ok"})
                elif self.path == "/resume_generation":
                    runtime.resume_generation()
                    self._send_json(200, {"status": "ok"})
                else:
                    self._send_json(404, {"error": f"unknown path {self.path}"})
            except Exception as exc:  # noqa: BLE001
                logger.exception("HTTP POST %s failed", self.path)
                self._send_json(500, {"error": str(exc)})

    return Handler


def _start_ipc_server(runtime: TTTDGenRuntime, sock_path: str) -> threading.Thread:
    """Length-prefixed JSON Unix socket server for Step 3 C++ ``HostIpcPipeline``.

    Wire protocol per message: ``uint32_le length`` + UTF-8 JSON payload.
    Request:  ``{"request_id": int, "input_ids": [int, ...], "max_new_tokens": int}``
    Response: ``{"request_id": int, "output_ids": [int, ...], "logprobs": [float, ...], "weight_version": int}``
    """
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(64)

    def _recv_exact(conn: socket.socket, n: int) -> Optional[bytes]:
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    def _handle_conn(conn: socket.socket) -> None:
        send_lock = threading.Lock()
        try:
            while True:
                hdr = _recv_exact(conn, 4)
                if hdr is None:
                    break
                (length,) = struct.unpack("<I", hdr)
                raw = _recv_exact(conn, length)
                if raw is None:
                    break
                req = json.loads(raw.decode("utf-8"))

                def _exec_one(r: Dict[str, Any]) -> None:
                    try:
                        out_ids, lps, wver = runtime.submit_generate(
                            [int(t) for t in r["input_ids"]],
                            int(r.get("max_new_tokens", 128)),
                        )
                        resp = {
                            "request_id": int(r["request_id"]),
                            "output_ids": out_ids,
                            "logprobs": lps,
                            "weight_version": wver,
                        }
                    except Exception as exc:  # noqa: BLE001
                        resp = {"request_id": int(r["request_id"]), "error": str(exc)}
                    payload = json.dumps(resp).encode("utf-8")
                    frame = struct.pack("<I", len(payload)) + payload
                    with send_lock:
                        conn.sendall(frame)

                threading.Thread(target=_exec_one, args=(req,), daemon=True).start()
        finally:
            conn.close()

    def _accept_loop() -> None:
        logger.info("[ttt_dgen_worker] HostIpcPipeline Unix socket listening on %s", sock_path)
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            threading.Thread(target=_handle_conn, args=(conn,), daemon=True).start()

    t = threading.Thread(target=_accept_loop, name="ttt-ipc-accept", daemon=True)
    t.start()
    return t


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TT-D-Gen SGLang-compatible rollout worker for GRPO")
    p.add_argument("--model-source", required=True)
    p.add_argument("--manifest-json", required=True, help="Path to weight manifest JSON from trainer")
    p.add_argument("--pb-path", required=True, help="Output path for rollout KvChunkAddressTable protobuf")
    p.add_argument("--ready-file", default="", help="Touch this file once pb is exported and HTTP is listening")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--kvm-host-name", default="decode-0")
    p.add_argument("--mesh-id", type=int, default=1)
    p.add_argument("--mesh-shape", default="1,1")
    p.add_argument("--max-batch-size", type=int, default=16)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--max-completion-length", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=32)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-chunk-bytes", type=int, default=DEFAULT_MAX_CHUNK_BYTES)
    p.add_argument("--coalesce-ms", type=float, default=25.0)
    p.add_argument("--ipc-socket", default="", help="Optional Unix socket for C++ sglang_worker HostIpcPipeline")
    p.add_argument("--real-init-weights", action="store_true", help="Load real HF weights instead of dummy_weights")
    return p.parse_args()


def main() -> int:
    logging.basicConfig(
        level=os.environ.get("GRPO_LOGLEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    args = parse_args()
    with open(args.manifest_json, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    rows, cols = (int(x) for x in args.mesh_shape.split(","))
    mesh_device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(rows, cols), offset=ttnn.MeshCoordinate(0, 0))
    runtime = TTTDGenRuntime(
        mesh_device=mesh_device,
        model_source=args.model_source,
        manifest=manifest,
        max_batch_size=args.max_batch_size,
        max_seq_len=args.max_seq_len,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        host_name=args.kvm_host_name,
        mesh_id_override=args.mesh_id,
        max_chunk_bytes=args.max_chunk_bytes,
        pb_path=args.pb_path,
        coalesce_ms=args.coalesce_ms,
        dummy_weights=not args.real_init_weights,
    )

    if args.ipc_socket:
        _start_ipc_server(runtime, args.ipc_socket)

    server = ThreadingHTTPServer((args.host, args.port), _make_handler(runtime))

    def _shutdown(signum, _frame):
        logger.info("Received signal %d, shutting down ttt_dgen_worker", signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    if args.ready_file:
        with open(args.ready_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "host": args.host,
                    "port": args.port,
                    "pb_path": args.pb_path,
                    "num_chunks": runtime.receiver.summary.num_chunks,
                    "total_bytes": runtime.receiver.summary.total_bytes,
                },
                f,
            )

    logger.info("[ttt_dgen_worker] HTTP listening on http://%s:%d", args.host, args.port)
    try:
        server.serve_forever()
    finally:
        runtime.close()
        ttnn.close_mesh_device(mesh_device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
