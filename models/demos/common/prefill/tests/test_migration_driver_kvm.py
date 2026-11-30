# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device-free checks of the migration driver's tt-d-gen KV Manager mode: one POST /migrate per layer run, against a
stub HTTP server that records the request bodies."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from models.demos.common.prefill.runners.migration_driver import MigrationDriver


def _serve(replies, health=()):
    seen = []
    health = list(health)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, None))
            code = health.pop(0) if health else 200
            self.send_response(code)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            code, reply = replies.pop(0)
            data = json.dumps(reply).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


@pytest.fixture
def kvm_driver(monkeypatch):
    def make(replies, health=(), **env):
        server, seen = _serve(replies, health)
        monkeypatch.setenv("PREFILL_MIGRATION_HANDOFF_TAIL", "1")
        monkeypatch.setenv("PREFILL_MIGRATION_KVM_URL", f"http://127.0.0.1:{server.server_port}/")
        monkeypatch.setenv("PREFILL_MIGRATION_KVM_SESSION_ID", "700")
        monkeypatch.setenv("PREFILL_MIGRATION_TIMEOUT_MS", "10000")
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        driver = MigrationDriver(chunk_size=5120, num_layers=93, default_dst_slot_offset=0)
        driver.attach()
        return driver, seen, server

    yield make


def test_kvm_mode_skips_the_queue_client(kvm_driver):
    driver, _, server = kvm_driver([])
    assert driver.via_kvm and driver.client is None
    server.shutdown()


def test_kvm_migrate_posts_one_layer_run(kvm_driver):
    driver, seen, server = kvm_driver(
        [(200, {"status": "SUCCESSFUL", "duration_ms": 12})], PREFILL_MIGRATION_KVM_RECEIVER="decode-0"
    )
    driver._post_kvm_migrate(
        command_id=3, migration_id=2, src_slot=0, dst_slot=1, layer_begin=3, layer_end=4, pos_begin=0, pos_end=5120
    )
    server.shutdown()
    ((path, body),) = seen
    assert path == "/migrate"
    assert body == {
        "command_session_id": 700,
        "command_id": 3,
        "migration_id": 2,
        "src_slot": 0,
        "dst_slot": 1,
        "layer_begin": 3,
        "layer_end": 4,
        "src_position_begin": 0,
        "src_position_end": 5120,
        "dst_position_begin": 0,
        "dst_position_end": 5120,
        "mode": "full",
        "receiver": "decode-0",
    }


@pytest.mark.parametrize(
    "code, reply",
    [(200, {"status": "FAILED", "reason": "migration_timeout"}), (500, {"error": "boom"}), (200, {})],
)
def test_kvm_migrate_raises_unless_successful(kvm_driver, code, reply, expect_error):
    driver, _, server = kvm_driver([(code, reply)])
    with expect_error(RuntimeError, "KVM /migrate"):
        driver._post_kvm_migrate(
            command_id=1, migration_id=1, src_slot=0, dst_slot=1, layer_begin=0, layer_end=1, pos_begin=0, pos_end=1
        )
    server.shutdown()


def test_kvm_health_wait_retries_until_200(kvm_driver, monkeypatch):
    monkeypatch.setattr("models.demos.common.prefill.runners.migration_driver.time.sleep", lambda s: None)
    driver, seen, server = kvm_driver([], health=[503, 503, 200])
    driver._wait_kvm_healthy()
    server.shutdown()
    assert [p for p, _ in seen] == ["/health"] * 3


def test_kvm_health_wait_gives_up(kvm_driver, monkeypatch, expect_error):
    monkeypatch.setattr("models.demos.common.prefill.runners.migration_driver.time.sleep", lambda s: None)
    driver, _, server = kvm_driver([], health=[503] * 50, PREFILL_MIGRATION_KVM_HEALTH_WAIT_S="0")
    with expect_error(RuntimeError, "/health not 200"):
        driver._wait_kvm_healthy()
    server.shutdown()


def test_kvm_migrate_retries_receiver_unready(kvm_driver, monkeypatch):
    monkeypatch.setattr("models.demos.common.prefill.runners.migration_driver.time.sleep", lambda s: None)
    unready = {"status": "FAILED", "reason": "receiver_unready"}
    driver, seen, server = kvm_driver([(500, unready), (500, unready), (200, {"status": "SUCCESSFUL"})])
    driver._post_kvm_migrate(
        command_id=1, migration_id=1, src_slot=0, dst_slot=1, layer_begin=0, layer_end=3, pos_begin=0, pos_end=8
    )
    server.shutdown()
    assert [p for p, _ in seen] == ["/migrate"] * 3


def test_handoff_tail_reads_past_the_pool_from_the_trace(monkeypatch):
    from models.demos.common.prefill.runners import migration_driver as md
    from models.demos.common.prefill.runners import prefill_producer as producer

    trace = list(range(100, 120))
    monkeypatch.setattr(producer, "load_trace_token_ids", lambda t: trace)
    assert md._trace_continuation(trace[:10], "t", 11)[10] == 110
    # A trace that does not start with the pool is not used.
    assert md._trace_continuation([1, 2, 3], "t", 4) == [1, 2, 3]


# -- state windows: KV-only + state-only commands, the windows file, the round trip ------------------------------
W = 36864
#: Kimi-K3.1's shape in small: MLA layers hold KV rows (configs 0, 1), the others the KDA state (2, 3, Snapshot),
#: the drafter's latent cache sits on table layers past the model's (config 4).
MLA_LAYERS = (3, 7, 8)
NUM_LAYERS, TABLE_LAYERS = 9, 11


class _Table:
    """A prefill KV chunk table as the driver reads it: Snapshot configs of one window on the non-MLA layers."""

    names = ("00", "01", "02", "03", "dflash_latent")

    def __init__(self, drafter=True, num_slots=4):
        self._n = 5 if drafter else 4
        self._num_slots = num_slots

    def num_configs(self):
        return self._n

    def config_name(self, config_id):
        return self.names[config_id]

    def config(self, config_id=0):
        import ttnn

        kinds = ttnn.experimental.disaggregation.KvChunkTensorType
        cfg = ttnn.experimental.disaggregation.KvChunkAddressTableConfig()
        cfg.num_layers = TABLE_LAYERS if config_id == 4 else NUM_LAYERS
        cfg.num_slots = self._num_slots
        cfg.max_sequence_length = W if config_id in (2, 3) else 245760
        cfg.tensor_type = kinds.Snapshot if config_id in (2, 3) else kinds.Kv
        return cfg

    def lookup(self, layer, position, slot, config_id):
        from types import SimpleNamespace

        if config_id == 4:
            covered = layer >= NUM_LAYERS
        else:
            covered = (layer in MLA_LAYERS) == (config_id in (0, 1))
        return SimpleNamespace(size_bytes=64 if covered else 0)


def _position_range(layer, real_len):
    """Kimi-K3's: the request's tokens on an MLA layer, the drafter's last 1024 on its rows, one window else."""
    if layer >= NUM_LAYERS:
        return max(0, real_len - 1024) // 32 * 32, real_len
    return (0, real_len) if layer in MLA_LAYERS else (0, W)


def _windows(tmp_path, run_id="run-a", slots=8, prefill_len=5120, detour=32):
    """The decode ring's windows file for a prefill -> decode at P and the round trip at P + K, as
    tt-blaze's test_kimi_k31_pd_migration.open_driver_contract writes it."""

    def record(leg, position, **slot):
        window = (position - 1) % slots
        decode, prefill = [window * W, (window + 1) * W], [0, W]
        src, dst = (prefill, decode) if leg == "prefill_to_decode" else (decode, prefill)
        return {
            "leg": leg,
            **slot,
            "resume_position": position,
            "kda_src_window": src[0] // W,
            "kda_src_range": src,
            "kda_dst_window": dst[0] // W,
            "kda_dst_range": dst,
        }

    path = tmp_path / "handoff.json.kda_windows.json"
    migrations = [
        record("prefill_to_decode", prefill_len, dst_slot=1),
        record("decode_to_prefill", prefill_len + detour, src_slot=1),
        record("prefill_to_decode", prefill_len + detour, dst_slot=2),
    ]
    path.write_text(
        json.dumps(
            {"run_id": run_id, "kda_state_slots": slots, "kda_state_window_positions": W, "migrations": migrations}
        )
    )
    return path


@pytest.fixture
def window_driver(kvm_driver, monkeypatch, tmp_path):
    from models.demos.common.prefill.runners import prefill_producer as producer

    def make(replies, **env):
        from types import SimpleNamespace

        monkeypatch.setattr(producer, "ADAPTER", SimpleNamespace(layer_position_range=_position_range))
        monkeypatch.setenv("PREFILL_MIGRATION_KVM_RECEIVER", "decode-0")
        monkeypatch.setenv("PREFILL_MIGRATION_KDA_WINDOWS", str(_windows(tmp_path)))
        monkeypatch.setenv("PREFILL_MIGRATION_HANDOFF_PATH", str(tmp_path / "handoff.json"))
        monkeypatch.setenv("MIGRATION_DONE_FILE", str(tmp_path / "done"))
        ok = (200, {"status": "SUCCESSFUL", "duration_ms": 1})
        driver, seen, server = kvm_driver([ok] * replies, **env)
        driver.num_layers = NUM_LAYERS
        return driver, seen, server

    yield make


def _commands(seen):
    """``(mode, [layer_begin, layer_end), src range, dst range)`` of every /migrate posted."""
    return [
        (
            b["mode"],
            (b["layer_begin"], b["layer_end"]),
            (b["src_position_begin"], b["src_position_end"]),
            (b["dst_position_begin"], b["dst_position_end"]),
        )
        for path, b in seen
        if path == "/migrate"
    ]


def test_state_window_migration_sends_kv_only_and_state_only_commands(window_driver, tmp_path):
    """Prefill slot 0 -> decode slot 1 at P = 5120 with eight KDA state slots: the KV rows of the MLA layers and
    of the drafter's rows in KV-only commands at the same positions on both sides, the state of every KDA layer
    in state-only commands from the prefill's one window into decode window (P - 1) % 8 = 7. No FULL command."""
    driver, seen, server = window_driver(5)
    driver._wait_kda_windows()
    driver._issue([(0, 1, 5120)], kv_table=_Table())
    server.shutdown()
    assert seen[0] == ("/health", None)
    kv, state = ((0, 5120), (0, 5120)), ((0, W), (7 * W, 8 * W))
    assert _commands(seen) == [
        ("no_checkpoints", (3, 4), *kv),
        ("no_checkpoints", (7, 9), *kv),
        ("no_checkpoints", (9, 11), (4096, 5120), (4096, 5120)),
        ("checkpoints_only", (0, 3), *state),
        ("checkpoints_only", (4, 7), *state),
    ]
    assert seen[-1][1] == {
        "command_session_id": 700,
        "command_id": 5,
        "migration_id": 2,
        "src_slot": 0,
        "dst_slot": 1,
        "layer_begin": 4,
        "layer_end": 7,
        "src_position_begin": 0,
        "src_position_end": W,
        "dst_position_begin": 7 * W,
        "dst_position_end": 8 * W,
        "mode": "checkpoints_only",
        "receiver": "decode-0",
    }
    assert not any(b["mode"] == "full" for path, b in seen if path == "/migrate")


def test_state_window_handoff_carries_the_run_and_the_decode_window(window_driver, tmp_path):
    driver, _, server = window_driver(0)
    server.shutdown()
    driver._wait_kda_windows()
    prompt = list(range(100, 100 + 5121))
    driver._write_handoff([(0, 1, 5120)], {0: "t"}, {"t": prompt})
    assert json.loads((tmp_path / "handoff.json").read_text()) == {
        "run_id": "run-a",
        "slots": [
            {
                "dst_slot": 1,
                "prompt_len": 5121,
                "prefill_len": 5120,
                "tail_tokens": [5220],
                "last_prompt_token": 5220,
                "kda_dst_window": 7,
            }
        ],
    }


def test_state_window_migration_refuses_what_the_windows_file_does_not_name(window_driver, tmp_path, expect_error):
    driver, seen, server = window_driver(0)
    driver._wait_kda_windows()
    # Another prefilled length than the decode ring was launched for, and another slot.
    with expect_error(ValueError, "0 record"):
        driver._issue([(0, 1, 10240)], kv_table=_Table())
    with expect_error(ValueError, "0 record"):
        driver._issue([(0, 3, 5120)], kv_table=_Table())
    # A range that is not one aligned window would move (or refuse) the whole config.
    driver.kda_windows["migrations"][0]["kda_dst_range"] = [7 * W, 8 * W + 96]
    with expect_error(ValueError, "is not window 7"):
        driver._issue([(0, 1, 5120)], kv_table=_Table())
    server.shutdown()
    assert not _commands(seen)


def test_windows_file_of_this_run_is_the_one_older_than_the_decode_table(
    window_driver, tmp_path, monkeypatch, expect_error
):
    """Decode removes its table before its ring opens and publishes it after the windows file: a windows file
    newer than the table (or no table) is a run whose ring is not up yet."""
    import os

    monkeypatch.setattr("models.demos.common.prefill.runners.migration_driver.time.sleep", lambda s: None)
    table = tmp_path / "decode_table.pb"
    driver, _, server = window_driver(
        0, PREFILL_MIGRATION_PEER_TABLE_PATH=str(table), PREFILL_MIGRATION_KDA_WINDOWS_WAIT_S="0"
    )
    server.shutdown()
    windows = tmp_path / "handoff.json.kda_windows.json"
    with expect_error(RuntimeError, "no KDA state windows file"):
        driver._wait_kda_windows()
    table.write_text("stale")
    os.utime(table, (1000, 1000))
    os.utime(windows, (2000, 2000))
    with expect_error(RuntimeError, "no KDA state windows file"):
        driver._wait_kda_windows()
    os.utime(table, (3000, 3000))
    assert driver._wait_kda_windows()["run_id"] == "run-a"
    # The ring restarted while the migration ran: nothing is handed off.
    _windows(tmp_path, run_id="run-b")
    with expect_error(RuntimeError, "now names run 'run-b'"):
        driver._require_same_run()


def test_roundtrip_moves_decode_slot_out_and_back_through_the_named_windows(window_driver, tmp_path, monkeypatch):
    """Decode slot 1 -> prefill slot 3 -> decode slot 2 for [0, P + K): the leg out is posted to the decode
    leader with this side's leader as receiver, the leg back to this side's leader; both through decode window
    (P + K - 1) % 8 = 7 and the prefill's window 0. Then the round trip's handoff and DONE."""
    ok = (200, {"status": "SUCCESSFUL", "duration_ms": 1})
    decode_leader, decode_seen = _serve([ok] * 4)
    exported = tmp_path / "rt_exported.json"
    exported.write_text(
        json.dumps({"run_id": "run-a", "src_slot": 1, "dst_slot": 2, "positions": 5152, "resume_token": 777})
    )
    driver, seen, server = window_driver(
        4,
        PREFILL_MIGRATION_RT_EXPORTED_FILE=str(exported),
        PREFILL_MIGRATION_RT_KVM_URL=f"http://127.0.0.1:{decode_leader.server_port}",
        PREFILL_MIGRATION_RT_KVM_RECEIVER="prefill-1",
        PREFILL_MIGRATION_RT_PREFILL_SLOT="3",
        PREFILL_MIGRATION_RT_HANDOFF_PATH=str(tmp_path / "rt_handoff.json"),
        PREFILL_MIGRATION_RT_DONE_FILE=str(tmp_path / "rt_done"),
    )
    assert driver.run_roundtrip(kv_table=_Table(drafter=False)) == (3, 2)
    server.shutdown()
    decode_leader.shutdown()
    kv = ((0, 5152), (0, 5152))
    assert _commands(decode_seen) == [
        ("no_checkpoints", (3, 4), *kv),
        ("no_checkpoints", (7, 9), *kv),
        ("checkpoints_only", (0, 3), (7 * W, 8 * W), (0, W)),
        ("checkpoints_only", (4, 7), (7 * W, 8 * W), (0, W)),
    ]
    assert _commands(seen) == [
        ("no_checkpoints", (3, 4), *kv),
        ("no_checkpoints", (7, 9), *kv),
        ("checkpoints_only", (0, 3), (0, W), (7 * W, 8 * W)),
        ("checkpoints_only", (4, 7), (0, W), (7 * W, 8 * W)),
    ]
    out, back = [b for _, b in decode_seen if b], [b for _, b in seen if b]
    assert {(b["src_slot"], b["dst_slot"], b["receiver"]) for b in out} == {(1, 3, "prefill-1")}
    assert {(b["src_slot"], b["dst_slot"], b["receiver"]) for b in back} == {(3, 2, "decode-0")}
    # One command identity per command of this driver, whichever leader takes it.
    assert sorted(b["command_id"] for b in out + back) == list(range(1, 9))
    assert json.loads((tmp_path / "rt_handoff.json").read_text()) == {
        "run_id": "run-a",
        "via_prefill_slot": 3,
        "slots": [
            {
                "dst_slot": 2,
                "prompt_len": 5153,
                "prefill_len": 5152,
                "tail_tokens": [777],
                "last_prompt_token": 777,
                "kda_src_window": 7,
                "kda_dst_window": 7,
            }
        ],
    }
    assert (tmp_path / "rt_done").read_text() == "3 2\n"


def test_roundtrip_refuses_another_runs_exported_sentinel(window_driver, tmp_path, expect_error):
    exported = tmp_path / "rt_exported.json"
    exported.write_text(
        json.dumps({"run_id": "run-old", "src_slot": 1, "dst_slot": 2, "positions": 5152, "resume_token": 777})
    )
    driver, seen, server = window_driver(
        0,
        PREFILL_MIGRATION_RT_EXPORTED_FILE=str(exported),
        PREFILL_MIGRATION_RT_KVM_URL="http://127.0.0.1:9",
        PREFILL_MIGRATION_RT_KVM_RECEIVER="prefill-1",
        PREFILL_MIGRATION_RT_HANDOFF_PATH=str(tmp_path / "rt_handoff.json"),
        PREFILL_MIGRATION_RT_DONE_FILE=str(tmp_path / "rt_done"),
    )
    with expect_error(RuntimeError, "belongs to run 'run-old'"):
        driver.run_roundtrip(kv_table=_Table(drafter=False))
    server.shutdown()
    assert not _commands(seen) and not (tmp_path / "rt_done").exists()


def test_cache_plan_maps_dflash_latent_to_rows_past_model_layers(monkeypatch):
    from types import SimpleNamespace

    from models.demos.common.prefill.runners import migration_driver as md
    from models.demos.common.prefill.runners import prefill_producer as producer

    monkeypatch.setattr(producer, "NUM_LAYERS", NUM_LAYERS)
    monkeypatch.setattr(producer, "_num_model_configs", lambda table: 4)
    monkeypatch.setattr(
        producer,
        "ADAPTER",
        SimpleNamespace(
            cache_layer_rows=lambda cfg_id, n: {l: l for l in MLA_LAYERS} if cfg_id in (0, 1) else None,
            cache_head_dim=lambda cfg_id: 576 if cfg_id == 0 else (128 if cfg_id == 1 else None),
            cache_kind=lambda cfg_id: ("kvpe", "index", "kda_s", "kda_conv")[cfg_id],
            model_config=SimpleNamespace(),
        ),
    )
    plan = md._cache_plan(_Table(drafter=True), migrated_layers=None)
    assert plan[4]["config_id"] == 4
    assert plan[4]["rows"] == {9: 9, 10: 10}


def test_write_done_file_is_atomic_and_leaves_no_tmp(tmp_path):
    done = tmp_path / "migration_done.sentinel"
    assert MigrationDriver._write_done_file(str(done), [(0, 1), (2, 3)], "MIGRATION_DONE_FILE") == [(0, 1), (2, 3)]
    assert done.read_text() == "0 1\n2 3\n"
    assert [p.name for p in tmp_path.iterdir()] == ["migration_done.sentinel"]
