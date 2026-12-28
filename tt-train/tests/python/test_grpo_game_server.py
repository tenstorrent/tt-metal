# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the game server bridge in ``sources/examples/grpo/game_server``. No device needed: they talk to a small
real server over a local connection."""

import queue
import subprocess
import sys
import threading
from multiprocessing.managers import BaseManager
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sources" / "examples" / "grpo"))

from game_server import client as client_module
from game_server import lora_sync
from game_server.client import GameServerClient
from game_server.lora_sync import LoraSync
from game_server.specs import Game, GameServerSpec, LoraSyncSpec

_PASSWORD = "test-password"


class _Control:
    """The server's control object."""

    def __init__(self):
        self.version = 0
        self.lora = None
        self.token_allowance = 0
        self.failed = False
        self.stopped = False

    def get_model_version(self):
        return self.version

    def add_token_allowance(self, delta):
        self.token_allowance += delta

    def publish_lora(self, version, adapter_dir):
        self.lora = (version, adapter_dir)

    def is_failed(self):
        return self.failed

    def is_stopped(self):
        return self.stopped

    def request_stop(self):
        self.stopped = True


class _GameServer:
    """A game server without games: tests put the messages in ``games`` themselves."""

    def __init__(self):
        self.games = queue.Queue()
        self.errors = queue.Queue()
        self.control = _Control()

        class Manager(BaseManager):
            pass

        Manager.register("get_rollout_buffer", callable=lambda: self.games)
        Manager.register("get_exception_queue", callable=lambda: self.errors)
        Manager.register("get_control", callable=lambda: self.control)
        server = Manager(address=("127.0.0.1", 0), authkey=_PASSWORD.encode()).get_server()
        self.address = "{}:{}".format(*server.address)
        # A daemon that ends with the process: stopping serve_forever() would reset sys.stdout under pytest.
        threading.Thread(target=server.serve_forever, daemon=True).start()


def _encode(values, dtype):
    array = np.asarray(values, dtype=dtype)
    return array.tobytes(), array.shape, array.dtype.str


def _wire_game(**overrides):
    """Two model moves (tokens 12, 13 and 15) with the opponent's reply (14) in between."""
    return {
        "__kind__": "rollout_sample",
        "input_ids": _encode([10, 11, 12, 13, 14, 15], np.int64),
        "completion_mask": _encode([0, 0, 1, 1, 0, 1], np.int64),
        "old_log_probs": _encode([np.nan, 0, -0.5, -0.25, 0, -1], np.float32),
        "advantage": 1.5,
        "model_version": 3,
        "metrics": {"win": 1.0},
        **overrides,
    }


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("GAME_SERVER_AUTHKEY", _PASSWORD)
    monkeypatch.setattr(client_module, "_POLL_INTERVAL_S", 0.05)
    return _GameServer()


def _connect(server, **spec):
    client = GameServerClient(GameServerSpec(address=server.address, **spec))
    client.connect()
    return client


def test_client_receives_games_and_returns_tokens(server):
    client = _connect(server, stop_server_on_close=True)
    server.games.put(_wire_game())
    server.games.put(7)  # the id of a group the server could not score
    server.control.version = 4

    game = client.next_game()
    assert game.token_ids.tolist() == [10, 11, 12, 13, 14, 15]
    assert game.loss_mask.tolist() == [False, False, True, True, False, True]
    assert game.logprobs.tolist() == [0, 0, -0.5, -0.25, 0, -1]
    assert (game.advantage, game.weight_version, game.metrics) == (1.5, 3, {"win": 1.0})
    assert client.next_game() is None
    assert client.weight_version() == 4

    client.return_tokens(game.num_generated_tokens)
    assert server.control.token_allowance == 3
    client.close()
    client.close()
    assert server.control.stopped


def test_client_says_why_no_game_arrives(server, expect_error):
    client = _connect(server, game_timeout_s=0.2)
    with expect_error(TimeoutError, "sent no game for 0.2 s"):
        client.next_game()
    server.control.failed = True
    server.errors.put("out of memory")
    with expect_error(RuntimeError, "game server failed: out of memory"):
        client.next_game()


def test_client_needs_the_right_password(server, monkeypatch, expect_error):
    monkeypatch.setenv("GAME_SERVER_AUTHKEY", "wrong")
    with expect_error(RuntimeError, "refused the password in GAME_SERVER_AUTHKEY"):
        _connect(server)
    monkeypatch.delenv("GAME_SERVER_AUTHKEY")
    with expect_error(RuntimeError, "Set GAME_SERVER_AUTHKEY"):
        _connect(server)


def test_client_gives_up_when_no_server_answers(server, tmp_path, expect_error):
    client = GameServerClient(GameServerSpec(address=str(tmp_path / "no.sock"), connect_timeout_s=0.3))
    with expect_error(TimeoutError, "No game server at"):
        client.connect()


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"__kind__": "other"}, "unknown message kind"),
        ({"completion_mask": None}, "without .*completion_mask"),  # None: the field is missing
        ({"completion_mask": _encode([0, 1], np.int64)}, "arrays differ in shape"),
        ({"old_log_probs": _encode([0, 0, np.nan, 0, 0, 0], np.float32)}, "NaN or infinite"),
        ({"advantage": float("inf")}, "NaN or infinite"),
    ],
)
def test_game_rejects_bad_data(expect_error, overrides, message):
    wire = {name: value for name, value in _wire_game(**overrides).items() if value is not None}
    with expect_error(ValueError, message):
        Game.from_wire(wire)


@pytest.fixture
def commands(monkeypatch):
    """Records the commands LoraSync would run."""
    commands = []
    monkeypatch.setattr(lora_sync.subprocess, "run", lambda command, **kwargs: commands.append(command))
    monkeypatch.setattr(lora_sync, "export_peft", lambda *args, **kwargs: None)
    return commands


def _publish_lora(server, tmp_path):
    spec = LoraSyncSpec(adapter_dir=str(tmp_path), base_model="base", sync_to="user@host:/loras")
    LoraSync(spec, _connect(server), hf_spec=None).publish(model=None, version=1)


def test_lora_sync_copies_the_lora_and_loads_it(server, commands, tmp_path):
    _publish_lora(server, tmp_path)
    assert commands[0][-2:] == [f"{tmp_path}/v1/", "user@host:/loras/v1/"]
    assert server.control.lora == (1, "/loras/v1")


def test_lora_sync_does_not_load_a_lora_it_could_not_copy(server, commands, monkeypatch, tmp_path, expect_error):
    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, stderr="disk full")

    monkeypatch.setattr(lora_sync.subprocess, "run", fail)
    with expect_error(RuntimeError, "rsync to user@host:/loras failed: disk full"):
        _publish_lora(server, tmp_path)
    assert server.control.lora is None
