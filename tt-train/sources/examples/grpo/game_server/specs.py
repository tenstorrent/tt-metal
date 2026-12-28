# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The settings of the game server bridge, and the games it receives."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import numpy as np


@dataclass(frozen=True)
class GameServerSpec:
    address: str  # "host:port", or the path of a Unix socket
    authkey_env: str = "GAME_SERVER_AUTHKEY"  # the environment variable with the password
    connect_timeout_s: float = 30.0
    game_timeout_s: float = 900.0
    stop_server_on_close: bool = False

    def __post_init__(self) -> None:
        self.socket_address  # a bad address stops here, before a model loads
        if not self.authkey_env:
            raise ValueError("GameServerSpec: 'authkey_env' must name an environment variable.")
        for name in ("connect_timeout_s", "game_timeout_s"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"GameServerSpec: '{name}' must be a positive number, got {value}.")

    @property
    def socket_address(self) -> Union[str, Tuple[str, int]]:
        if self.address.startswith("/"):
            return self.address
        host, _, port = self.address.rpartition(":")
        if not host or not port.isdecimal() or not 0 < int(port) < 65536:
            raise ValueError(
                f"GameServerSpec: 'address' must be host:port or an absolute socket path, got {self.address!r}."
            )
        return host, int(port)


@dataclass(frozen=True)
class LoraSyncSpec:
    adapter_dir: str
    base_model: str
    # For example "user@host:/loras". None if the server can open adapter_dir itself.
    sync_to: Optional[str] = None
    copy_timeout_s: float = 600.0

    def __post_init__(self) -> None:
        if self.sync_to is not None:
            host, _, folder = self.sync_to.partition(":")
            if not host or not folder.startswith("/"):
                raise ValueError(f"LoraSyncSpec: 'sync_to' must be <ssh host>:<absolute dir>, got {self.sync_to!r}.")
        if not (math.isfinite(self.copy_timeout_s) and self.copy_timeout_s > 0):
            raise ValueError(f"LoraSyncSpec: 'copy_timeout_s' must be a positive number, got {self.copy_timeout_s}.")


@dataclass(frozen=True)
class Game:
    """One finished and scored game. The arrays have one entry per token."""

    token_ids: np.ndarray  # the whole game: prompts, the model's moves and the replies to them
    loss_mask: np.ndarray  # True for the tokens the model generated
    logprobs: np.ndarray  # 0 for the tokens the model did not generate
    reward: float  # the server sends it as the metric "reward_trained"
    advantage: float
    weight_version: int  # the LoRA that played it; 0 is the base model
    metrics: Dict[str, float]

    @property
    def num_generated_tokens(self) -> int:
        return int(self.loss_mask.sum())

    @classmethod
    def from_wire(cls, wire: Mapping[str, Any]) -> Game:
        kind = wire.get("__kind__")
        if kind != "rollout_sample":
            raise ValueError(f"The game server sent an unknown message kind: {kind!r}.")
        fields = ("input_ids", "completion_mask", "old_log_probs", "advantage", "model_version", "metrics")
        missing = [name for name in fields if name not in wire]
        if missing:
            raise ValueError(f"The game server sent a game without {missing}.")
        metrics = {str(name): float(value) for name, value in wire["metrics"].items()}
        if "reward_trained" not in metrics:
            raise ValueError("The game server sent a game without the metric 'reward_trained'.")

        token_ids = _decode_array(wire["input_ids"]).astype(np.int64)
        loss_mask = _decode_array(wire["completion_mask"]).astype(bool)
        logprobs = _decode_array(wire["old_log_probs"]).astype(np.float32)
        if token_ids.ndim != 1 or not token_ids.shape == loss_mask.shape == logprobs.shape:
            raise ValueError(
                "The game server sent a game whose arrays differ in shape: "
                f"input_ids {token_ids.shape}, completion_mask {loss_mask.shape}, old_log_probs {logprobs.shape}."
            )
        reward, advantage = metrics["reward_trained"], float(wire["advantage"])
        if not np.isfinite([reward, advantage, *logprobs[loss_mask]]).all():
            raise ValueError("The game server sent a game with a NaN or infinite reward, advantage or log-prob.")
        return cls(
            token_ids=token_ids,
            loss_mask=loss_mask,
            logprobs=np.where(loss_mask, logprobs, np.float32(0.0)),
            reward=reward,
            advantage=advantage,
            weight_version=int(wire["model_version"]),
            metrics=metrics,
        )


def _decode_array(encoded: Tuple[bytes, Tuple[int, ...], str]) -> np.ndarray:
    """Arrays travel as (bytes, shape, dtype), so the two sides may run different NumPy versions."""
    raw, shape, dtype = encoded
    return np.frombuffer(raw, dtype=np.dtype(dtype)).reshape(shape)
