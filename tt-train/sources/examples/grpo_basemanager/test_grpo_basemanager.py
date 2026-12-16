# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python (hardware-free) unit tests for `grpo_basemanager` bridge client and GRPO helpers."""

from __future__ import annotations

import os
import queue
import sys
import tempfile
import threading
import unittest
from multiprocessing.managers import BaseManager
from pathlib import Path
from typing import Any

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bench_qwen3_lora_envelope
import bridge_client
import ttt_lora_grpo


class _FakeControl:
    def __init__(self) -> None:
        self._version = 0
        self._allowance = 100
        self._heartbeat = 1234.5
        self._stopped = False
        self._failed = False
        self.published: list[tuple[int, str]] = []

    def get_model_version(self) -> int:
        return self._version

    def set_model_version(self, v: int) -> None:
        self._version = int(v)

    def get_token_allowance(self) -> int:
        return self._allowance

    def set_token_allowance(self, a: int) -> None:
        self._allowance = int(a)

    def add_token_allowance(self, delta: int) -> int:
        self._allowance += int(delta)
        return self._allowance

    def get_heartbeat(self) -> float:
        return self._heartbeat

    def is_stopped(self) -> bool:
        return self._stopped

    def request_stop(self) -> None:
        self._stopped = True

    def is_failed(self) -> bool:
        return self._failed

    def active_model_versions(self) -> dict[int, int]:
        return {self._version: 1}

    def publish_lora(self, version: int, adapter_dir: str) -> dict[str, Any]:
        self.published.append((int(version), str(adapter_dir)))
        self._version = int(version)
        return {"version": int(version), "loaded": f"lora-v{version}", "unloaded": []}


def _make_sample(
    *,
    seq_len: int = 10,
    model_version: int = 0,
    advantage: float = 0.5,
    comp_start: int = 4,
) -> bridge_client.WireSample:
    ids = np.arange(100, 100 + seq_len, dtype=np.int64)
    comp = np.zeros(seq_len, dtype=bool)
    comp[comp_start:] = True
    old_lp = np.linspace(-2.0, -0.5, seq_len, dtype=np.float32)
    return bridge_client.WireSample(
        input_ids=ids,
        completion_mask=comp,
        old_log_probs=old_lp,
        sampling_mask=np.ones(seq_len, dtype=bool),
        sampling_mask_counts=np.ones(seq_len, dtype=np.int32),
        sampler_ids=ids.copy(),
        sampler_log_probs=old_lp.copy(),
        advantage=advantage,
        model_version=model_version,
        group_id=7,
        metrics={"reward_trained": 1.0, "ttt/win": 1.0, "ttt/win_or_draw": 1.0, "ttt/had_illegal_move": 0.0},
        enqueued_at=1000.0,
    )


class TestBridgeClient(unittest.TestCase):
    def test_no_forbidden_imports_in_bridge_client(self) -> None:
        for mod in ("torch", "trl", "openenv", "ttml", "ttnn"):
            self.assertNotIn(mod, sys.modules)

    def test_parse_bridge_address(self) -> None:
        self.assertEqual(bridge_client.parse_bridge_address("/tmp/a.sock"), "/tmp/a.sock")
        self.assertEqual(bridge_client.parse_bridge_address("foo.sock"), "foo.sock")
        self.assertEqual(bridge_client.parse_bridge_address("127.0.0.1:5055"), ("127.0.0.1", 5055))

    def test_wire_round_trip(self) -> None:
        sample = _make_sample(seq_len=15, model_version=3, advantage=-0.75)
        wire = bridge_client.encode_rollout_sample(sample)
        self.assertEqual(wire["__kind__"], "rollout_sample")
        decoded = bridge_client.decode_wire_sample(wire)
        np.testing.assert_array_equal(decoded.input_ids, sample.input_ids)
        np.testing.assert_array_equal(decoded.completion_mask, sample.completion_mask)
        np.testing.assert_array_equal(decoded.old_log_probs, sample.old_log_probs)
        self.assertEqual(decoded.advantage, sample.advantage)
        self.assertEqual(decoded.model_version, sample.model_version)
        self.assertEqual(decoded.group_id, sample.group_id)
        self.assertEqual(decoded.metrics, sample.metrics)

    def test_live_basemanager_ipc_and_staleness_filter(self) -> None:
        rollout_q: queue.Queue[Any] = queue.Queue()
        metrics_q: queue.Queue[Any] = queue.Queue()
        exc_q: queue.Queue[Any] = queue.Queue()
        control = _FakeControl()
        control.set_model_version(5)

        class _TestServer(BaseManager):
            pass

        _TestServer.register("get_rollout_buffer", callable=lambda: rollout_q)
        _TestServer.register("get_metrics_queue", callable=lambda: metrics_q)
        _TestServer.register("get_exception_queue", callable=lambda: exc_q)
        _TestServer.register("get_control", callable=lambda: control)

        with tempfile.TemporaryDirectory() as tmp:
            sock = os.path.join(tmp, "bridge.sock")
            mgr = _TestServer(address=sock, authkey=bridge_client.DEFAULT_AUTHKEY)
            server = mgr.get_server()
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                # Queue: stale sample (ver=1, staleness=4 > 2), dropped-group sentinel (int), fresh sample (ver=4).
                rollout_q.put(bridge_client.encode_rollout_sample(_make_sample(model_version=1)))
                rollout_q.put(42)
                rollout_q.put(bridge_client.encode_rollout_sample(_make_sample(model_version=4)))
                metrics_q.put({"rollout_step": 1})

                client = bridge_client.RLBridgeClient(sock)
                client.connect(timeout_s=5.0)

                sentinel = client.get_sample(timeout_s=2.0, max_staleness=2)
                self.assertEqual(sentinel, 42)

                fresh = client.get_sample(timeout_s=2.0, max_staleness=2)
                self.assertIsInstance(fresh, bridge_client.WireSample)
                assert isinstance(fresh, bridge_client.WireSample)
                self.assertEqual(fresh.model_version, 4)

                self.assertEqual(client.add_token_allowance(25), 125)
                self.assertEqual(client.drain_metrics(), [{"rollout_step": 1}])
                pub = client.publish_lora(6, "/tmp/adapter-v6")
                self.assertEqual(pub["version"], 6)
                self.assertEqual(client.get_model_version(), 6)
                client.request_stop()
                self.assertTrue(control.is_stopped())
            finally:
                server.stop_event.set()
                server.listener.close()
                t.join(timeout=2.0)


class TestGrpoHelpers(unittest.TestCase):
    def test_prepare_shifted_sample_padding_and_position_zero(self) -> None:
        sample = _make_sample(seq_len=10, comp_start=0)
        # Even though completion_mask[0] is True, position 0 has no predecessor and must be excluded.
        prepared = ttt_lora_grpo.prepare_shifted_sample(sample, pad_token_id=999)
        assert prepared is not None
        inputs, targets, comp_mask_2d, old_nlog_2d, n_comp = prepared

        self.assertEqual(inputs.shape, (1, 32))
        self.assertEqual(targets.shape, (1, 32))
        self.assertEqual(n_comp, 9)
        np.testing.assert_array_equal(inputs[0, :9], sample.input_ids[:-1].astype(np.uint32))
        np.testing.assert_array_equal(targets[0, :9], sample.input_ids[1:].astype(np.uint32))
        self.assertTrue(np.all(inputs[0, 9:] == 999))
        self.assertTrue(np.all(targets[0, 9:] == 999))
        self.assertTrue(np.all(comp_mask_2d[0, :9]))
        self.assertFalse(np.any(comp_mask_2d[0, 9:]))
        np.testing.assert_allclose(old_nlog_2d[0, :9], -sample.old_log_probs[1:])
        np.testing.assert_array_equal(old_nlog_2d[0, 9:], 0.0)

    def test_prepare_shifted_sample_returns_none_when_no_completion_tokens(self) -> None:
        sample = _make_sample(seq_len=8, comp_start=8)
        sample.completion_mask[0] = True  # only pos 0 is True -> still 0 trainable tokens
        self.assertIsNone(ttt_lora_grpo.prepare_shifted_sample(sample, pad_token_id=0))

    def test_compute_mis_mask_and_diagnostics_matches_reference(self) -> None:
        # 4 completion tokens with log ratios: 0.0 (r=1.0), ln(0.4) (r=0.4 OOB), ln(1.5) (r=1.5), ln(3.0) (r=3.0 OOB)
        log_ratios = np.array([0.0, np.log(0.4), np.log(1.5), np.log(3.0)], dtype=np.float32)
        old_lp = np.array([-1.0, -1.0, -1.0, -1.0], dtype=np.float32)
        new_lp = old_lp + log_ratios

        old_nlog_2d = np.zeros((1, 32), dtype=np.float32)
        new_nlog_2d = np.zeros((1, 32), dtype=np.float32)
        comp_mask_2d = np.zeros((1, 32), dtype=bool)
        old_nlog_2d[0, :4] = -old_lp
        new_nlog_2d[0, :4] = -new_lp
        comp_mask_2d[0, :4] = True

        pg_mask, n_in_bounds, gap_abs, is_oob_frac, ess_norm = ttt_lora_grpo.compute_mis_mask_and_diagnostics(
            new_nlog_np=new_nlog_2d,
            old_nlog_np=old_nlog_2d,
            comp_mask_2d=comp_mask_2d,
            is_clip_max=2.0,
        )

        self.assertEqual(n_in_bounds, 2)
        np.testing.assert_array_equal(pg_mask[0, :4], np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32))
        self.assertAlmostEqual(gap_abs, float(np.abs(log_ratios).mean()), places=5)
        self.assertAlmostEqual(is_oob_frac, 0.5, places=5)

        ratios = np.exp(log_ratios)
        expected_ess = float(ratios.sum() ** 2) / (float(4 * (ratios**2).sum()) + 1e-8)
        self.assertAlmostEqual(ess_norm, expected_ess, places=5)

    def test_cli_parsers(self) -> None:
        args = ttt_lora_grpo.parse_args(["--bridge-address", "127.0.0.1:9999", "--steps", "5", "--kl-beta", "0.0"])
        self.assertEqual(args.bridge_address, "127.0.0.1:9999")
        self.assertEqual(args.steps, 5)
        self.assertEqual(args.kl_beta, 0.0)

        bench_args = bench_qwen3_lora_envelope.parse_args(["--seq-lens", "2048", "4096"])
        self.assertEqual(bench_args.seq_lens, [2048, 4096])
        self.assertEqual(bench_args.lora_r, 32)


if __name__ == "__main__":
    unittest.main()
