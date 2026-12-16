# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Stdlib + numpy-only BaseManager client matching `ttt_rl_poc.bridge` wire protocol byte-for-byte.

Zero `trl`, `openenv`, `torch`, or `ttml` imports — safe to run in any Python environment
and compatible across NumPy 1.x / 2.x venvs because every ndarray is transported as
`(raw_bytes, shape, dtype.str)`.
"""

from __future__ import annotations

import queue
import time
from dataclasses import dataclass
from multiprocessing.managers import BaseManager
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_AUTHKEY = b"ttt-rl-poc-bridge"

ARRAY_FIELDS: tuple[str, ...] = (
    "input_ids",
    "completion_mask",
    "old_log_probs",
    "sampling_mask",
    "sampling_mask_counts",
    "sampler_ids",
    "sampler_log_probs",
)


def parse_bridge_address(addr: str) -> str | tuple[str, int]:
    """Parse either a Unix socket path (`/tmp/foo.sock`) or TCP `host:port`."""
    if addr.startswith("/") or addr.endswith(".sock"):
        return addr
    if ":" in addr:
        host, port_s = addr.rsplit(":", 1)
        return (host, int(port_s))
    return addr


def encode_ndarray(arr: np.ndarray) -> tuple[bytes, tuple[int, ...], str]:
    c_arr = np.ascontiguousarray(arr)
    return (c_arr.tobytes(), tuple(int(d) for d in c_arr.shape), str(c_arr.dtype.str))


def decode_ndarray(encoded: tuple[bytes, tuple[int, ...], str]) -> np.ndarray:
    raw, shape, dtype_str = encoded
    # .copy() produces a writable array backed by its own buffer.
    return np.frombuffer(raw, dtype=np.dtype(dtype_str)).reshape(shape).copy()


def encode_rollout_sample(sample: Any) -> dict[str, Any]:
    """Convert a rollout sample (duck-typed) into a plain stdlib wire dict."""
    wire: dict[str, Any] = {
        "__kind__": "rollout_sample",
        "advantage": float(sample.advantage),
        "model_version": int(sample.model_version),
        "group_id": int(sample.group_id),
        "metrics": {str(k): float(v) for k, v in (sample.metrics or {}).items()},
        "enqueued_at": float(sample.enqueued_at) if sample.enqueued_at is not None else time.time(),
    }
    for name in ARRAY_FIELDS:
        wire[name] = encode_ndarray(getattr(sample, name))
    return wire


@dataclass
class WireSample:
    """Decoded rollout sample on the trainer side (zero trl/openenv/torch imports)."""

    input_ids: np.ndarray
    completion_mask: np.ndarray
    old_log_probs: np.ndarray
    sampling_mask: np.ndarray
    sampling_mask_counts: np.ndarray
    sampler_ids: np.ndarray
    sampler_log_probs: np.ndarray
    advantage: float
    model_version: int
    group_id: int
    metrics: dict[str, float]
    enqueued_at: float


def decode_wire_sample(wire: dict[str, Any]) -> WireSample:
    """Reconstruct a `WireSample` with NumPy arrays from a stdlib wire dict."""
    if wire.get("__kind__") != "rollout_sample":
        raise ValueError(f"Unexpected wire payload kind: {wire.get('__kind__')!r}")
    arrays = {name: decode_ndarray(wire[name]) for name in ARRAY_FIELDS}
    return WireSample(
        input_ids=arrays["input_ids"],
        completion_mask=arrays["completion_mask"],
        old_log_probs=arrays["old_log_probs"],
        sampling_mask=arrays["sampling_mask"],
        sampling_mask_counts=arrays["sampling_mask_counts"],
        sampler_ids=arrays["sampler_ids"],
        sampler_log_probs=arrays["sampler_log_probs"],
        advantage=float(wire["advantage"]),
        model_version=int(wire["model_version"]),
        group_id=int(wire["group_id"]),
        metrics=dict(wire.get("metrics") or {}),
        enqueued_at=float(wire["enqueued_at"]),
    )


class _ClientBridgeManager(BaseManager):
    pass


_ClientBridgeManager.register("get_rollout_buffer")
_ClientBridgeManager.register("get_metrics_queue")
_ClientBridgeManager.register("get_exception_queue")
_ClientBridgeManager.register("get_control")


class RLBridgeClient:
    """Connects to RLBridgeManager and pulls decoded WireSamples + control RPCs."""

    def __init__(
        self,
        address: str | tuple[str, int],
        *,
        authkey: bytes = DEFAULT_AUTHKEY,
    ) -> None:
        self.address = parse_bridge_address(address) if isinstance(address, str) else address
        self.authkey = authkey
        self._manager = _ClientBridgeManager(address=self.address, authkey=self.authkey)
        self._rollout_buffer: Any = None
        self._metrics_queue: Any = None
        self._exception_queue: Any = None
        self._control: Any = None

    def connect(self, *, timeout_s: float = 30.0, retry_interval_s: float = 0.2) -> None:
        deadline = time.monotonic() + timeout_s
        last_exc: Exception | None = None
        while time.monotonic() < deadline:
            try:
                self._manager.connect()
                self._rollout_buffer = self._manager.get_rollout_buffer()
                self._metrics_queue = self._manager.get_metrics_queue()
                self._exception_queue = self._manager.get_exception_queue()
                self._control = self._manager.get_control()
                return
            except Exception as exc:
                last_exc = exc
                time.sleep(retry_interval_s)
        raise TimeoutError(
            f"Could not connect to RLBridgeManager at {self.address!r} within {timeout_s}s: {last_exc}"
        )

    @property
    def control(self) -> Any:
        assert self._control is not None, "Call connect() first"
        return self._control

    def get_sample(
        self,
        *,
        timeout_s: float = 2.0,
        max_staleness: int | None = None,
    ) -> WireSample | int | None:
        """Pop the next decoded `WireSample` (or `int` dropped-group sentinel).

        Returns `None` on timeout. Raises `RuntimeError` if the rollout worker failed.
        Drops samples whose `(current_version - sample.model_version) > max_staleness`.
        """
        assert self._rollout_buffer is not None, "Call connect() first"
        while True:
            try:
                raw = self._rollout_buffer.get(timeout=timeout_s)
            except queue.Empty:
                if self._control.is_failed():
                    err = self.get_exception()
                    raise RuntimeError(f"Rollout worker failed: {err}")
                return None

            if isinstance(raw, int):
                return raw

            sample = decode_wire_sample(raw)
            if max_staleness is not None:
                cur_ver = int(self._control.get_model_version())
                if cur_ver - sample.model_version > max_staleness:
                    continue
            return sample

    def drain_metrics(self) -> list[dict[str, Any]]:
        assert self._metrics_queue is not None, "Call connect() first"
        out: list[dict[str, Any]] = []
        while True:
            try:
                out.append(self._metrics_queue.get_nowait())
            except queue.Empty:
                break
        return out

    def get_exception(self) -> Any:
        assert self._exception_queue is not None, "Call connect() first"
        try:
            return self._exception_queue.get_nowait()
        except queue.Empty:
            return None

    def get_model_version(self) -> int:
        return int(self.control.get_model_version())

    def get_token_allowance(self) -> int:
        return int(self.control.get_token_allowance())

    def set_token_allowance(self, allowance: int) -> None:
        self.control.set_token_allowance(int(allowance))

    def add_token_allowance(self, delta: int) -> int:
        return int(self.control.add_token_allowance(int(delta)))

    def get_heartbeat(self) -> float:
        return float(self.control.get_heartbeat())

    def active_model_versions(self) -> dict[int, int]:
        return dict(self.control.active_model_versions())

    def publish_lora(self, version: int, adapter_dir: str) -> dict[str, Any]:
        return dict(self.control.publish_lora(int(version), str(adapter_dir)))

    def publish_lora_bytes(self, version: int, adapter_dir: str | Path) -> dict[str, Any]:
        adapter_path = Path(adapter_dir)
        files = {
            p.name: p.read_bytes()
            for p in adapter_path.iterdir()
            if p.is_file() and p.name in ("adapter_config.json", "adapter_model.safetensors")
        }
        if not files:
            raise FileNotFoundError(f"No PEFT adapter files found in {adapter_path}")
        return dict(self.control.publish_lora_bytes(int(version), files))

    def request_stop(self) -> None:
        self.control.request_stop()
