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
from types import SimpleNamespace

import numpy as np
import pytest
from ttml.trainers.grpo_trainer import GRPOConfig, GRPOTrainer, grpo_trainer, validate_rollout_batch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sources" / "examples" / "grpo"))

from game_server import client as client_module
from game_server import lora_sync
from game_server import trainer as trainer_module
from game_server.client import GameServerClient
from game_server.lora_sync import LoraSync
from game_server.rollout_source import GameServerRolloutSource
from game_server.specs import Game, GameServerSpec, LoraSyncSpec
from game_server.trainer import ConnectionServerGRPOTrainer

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
        "metrics": {"reward_trained": 0.5, "moves": 2},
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
    assert (game.reward, game.advantage, game.weight_version) == (0.5, 1.5, 3)
    assert game.metrics == {"reward_trained": 0.5, "moves": 2}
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
    with expect_error(RuntimeError, "refused the password. Set GAME_SERVER_AUTHKEY"):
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
        ({"metrics": {}}, "without the metric 'reward_trained'"),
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


def _source(server, lora_sync):
    return GameServerRolloutSource(
        _connect(server), lora_sync, num_batches=1, batch_size=2, max_game_length=8, max_staleness=1
    )


def _source_at_step_3(server):
    source = _source(server, SimpleNamespace(publish=lambda model, step: None))  # sends nothing
    source.update_weights(model=None, step=3)
    return source


def test_source_turns_games_into_a_batch(server):
    server.games.put(_wire_game())
    server.games.put(_wire_game(advantage=-1.5, model_version=2, metrics={"reward_trained": 0.0, "moves": 4}))
    (batch,) = _source_at_step_3(server)

    rollout = batch.rollout
    validate_rollout_batch(rollout, num_prompts=2, num_generations=1, max_completion_length=8)
    assert rollout.prompts == [[10, 11]] * 2
    assert rollout.completions == [[12, 13, 14, 15]] * 2
    assert rollout.loss_mask[0].tolist() == [1, 1, 0, 1, 0, 0, 0, 0]
    assert rollout.logprobs[0].tolist() == [-0.5, -0.25, 0, -1, 0, 0, 0, 0]
    assert rollout.advantages.tolist() == [1.5, -1.5]
    assert rollout.weight_version == 2
    assert batch.rewards.tolist() == [0.5, 0.0]
    assert batch.extra_metrics == {"game/reward_trained": 0.25, "game/moves": 3}


def test_source_skips_unusable_games_but_returns_their_tokens(server):
    too_long = {name: _encode([1] * 9, np.int64) for name in ("input_ids", "completion_mask")}
    server.games.put(_wire_game(model_version=1))  # too old
    server.games.put(_wire_game(**too_long, old_log_probs=_encode([0] * 9, np.float32)))
    server.games.put(7)  # the id of a group the server could not score
    server.games.put(_wire_game())
    server.games.put(_wire_game())
    (batch,) = _source_at_step_3(server)
    assert batch.rollouts_dropped == 3
    assert server.control.token_allowance == 3 + 9 + 3 + 3


def test_source_rejects_games_from_an_earlier_training(server, expect_error):
    server.games.put(_wire_game(model_version=50))
    with expect_error(RuntimeError, "still running from an earlier training"):
        next(iter(_source_at_step_3(server)))


def test_source_sends_the_lora_after_each_step_but_not_before_training(server, commands, tmp_path):
    spec = LoraSyncSpec(adapter_dir=str(tmp_path), base_model="base")
    source = _source(server, LoraSync(spec, _connect(server), hf_spec=None))
    source.update_weights(model=None, step=0)
    assert server.control.lora is None
    source.update_weights(model=None, step=1)
    assert server.control.lora == (1, f"{tmp_path}/v1")


def _trainer(server, monkeypatch, tmp_path, optimize=None, model_limit=8):
    """A trainer for 2 batches of 2 games. The device and the training math are faked."""
    for module in (grpo_trainer, trainer_module):
        monkeypatch.setattr(module, "resolve_batch_layout", lambda: SimpleNamespace(num_shards=1))
    monkeypatch.setattr(grpo_trainer, "init_distributed_training", lambda *args: None)
    monkeypatch.setattr(grpo_trainer, "apply_precision", lambda *args: None)
    monkeypatch.setattr(grpo_trainer, "create_optimizer", lambda *args: None)
    monkeypatch.setattr(grpo_trainer, "_build_lr_scheduler", lambda *args: None)
    monkeypatch.setattr(GRPOTrainer, "_optimize", optimize)
    monkeypatch.setattr(GRPOTrainer, "_apply_gradients", lambda self: None)
    config = GRPOConfig(
        rollout_backend="external",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        max_completion_length=8,
        epsilon=0.2,
        num_iterations=1,
        num_generations=1,
        prompts_to_train=1,
        temperature=1.0,
        warmup_steps=0,
        logging_steps=1,
        output_dir="",
        checkpointing=False,
        checkpoint_interval=1,
        disable_default_monitor=True,
    )
    for _ in range(4):
        server.games.put(_wire_game(model_version=0))
    model_spec = SimpleNamespace(lora_config="lora", config=SimpleNamespace(max_position_embeddings=model_limit))
    return ConnectionServerGRPOTrainer(
        SimpleNamespace(model=SimpleNamespace(), hf_spec=None, spec=model_spec),
        SimpleNamespace(pad_token_id=0, eos_token_id=2),
        config,
        server=GameServerSpec(address=server.address, stop_server_on_close=True),
        lora_sync=LoraSyncSpec(adapter_dir=str(tmp_path), base_model="base", sync_to="user@host:/loras"),
        num_batches=2,
        optimizer_dict={"type": "AdamW"},
    )


def test_trainer_trains_on_games_and_sends_every_lora(server, commands, monkeypatch, tmp_path):
    trained = []
    trainer = _trainer(
        server, monkeypatch, tmp_path, lambda self, batch, advantages, prox_nlogs: trained.append(advantages)
    )
    trainer.train()
    assert [advantages.tolist() for advantages in trained] == [[1.5, 1.5], [1.5, 1.5]]
    assert [command[0] for command in commands] == ["ssh", "rsync", "rsync"]  # the check, then a LoRA per batch
    assert server.control.lora == (2, "/loras/v2")
    assert server.control.stopped


def test_trainer_disconnects_when_training_fails(server, commands, monkeypatch, tmp_path, expect_error):
    def fail(self, batch, advantages, prox_nlogs):
        raise RuntimeError("out of memory")

    trainer = _trainer(server, monkeypatch, tmp_path, fail)
    with expect_error(RuntimeError, "out of memory"):
        trainer.train()
    assert server.control.lora is None
    assert server.control.stopped


def test_trainer_rejects_games_longer_than_the_model_allows(server, monkeypatch, tmp_path, expect_error):
    with expect_error(ValueError, "max_completion_length is 8, but the model was loaded for at most 4 tokens"):
        _trainer(server, monkeypatch, tmp_path, model_limit=4)
