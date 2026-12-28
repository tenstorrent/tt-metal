# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The trainer's connection to the game server."""

from __future__ import annotations

import logging
import os
import queue
import time
from multiprocessing import AuthenticationError
from multiprocessing.managers import BaseManager
from typing import Any, Optional

from .specs import Game, GameServerSpec

logger = logging.getLogger(__name__)

# The game server's fixed password, used when the environment variable is not set.
# TODO: remove it once the server reads its password from the environment too.
_DEFAULT_PASSWORD = "ttt-rl-poc-bridge"

_RETRY_INTERVAL_S = 0.2
_POLL_INTERVAL_S = 5.0  # how often a wait for a game checks that the server is still playing


class _ServerObjects(BaseManager):
    """The server's shared objects, by the names it registers them under."""


for _name in ("get_rollout_buffer", "get_exception_queue", "get_control"):
    _ServerObjects.register(_name)


class GameServerClient:
    """Receives finished games, and tells the server how much more it may play and which LoRA to play with.

    The connection uses ``multiprocessing.managers``, which unpickles what it receives: whoever knows the password can
    run code on both ends. The default password is public, so never open the server's port to the network: reach
    another machine through an SSH tunnel.
    """

    def __init__(self, spec: GameServerSpec) -> None:
        self._spec = spec
        self._games: Any = None
        self._errors: Any = None
        self._control: Any = None

    def connect(self) -> None:
        """Connect, retrying until ``connect_timeout_s`` while the server is not up yet."""
        authkey = os.environ.get(self._spec.authkey_env) or _DEFAULT_PASSWORD
        manager = _ServerObjects(address=self._spec.socket_address, authkey=authkey.encode())
        deadline = time.monotonic() + self._spec.connect_timeout_s
        while True:
            try:
                manager.connect()
                break
            except AuthenticationError as e:
                raise RuntimeError(
                    f"The game server at {self._spec.address} refused the password. "
                    f"Set {self._spec.authkey_env} to the right one."
                ) from e
            except (OSError, EOFError) as e:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"No game server at {self._spec.address} after {self._spec.connect_timeout_s:g} s: {e!r}"
                    ) from e
                time.sleep(_RETRY_INTERVAL_S)
        self._games = manager.get_rollout_buffer()
        self._errors = manager.get_exception_queue()
        self._control = manager.get_control()
        logger.info("Connected to the game server at %s", self._spec.address)

    def next_game(self) -> Optional[Game]:
        """Wait for the next game. ``None`` stands for a group of games the server could not score."""
        self._require_connection()
        deadline = time.monotonic() + self._spec.game_timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                # The server also goes quiet when it has used up its token budget; see return_tokens().
                raise TimeoutError(f"The game server sent no game for {self._spec.game_timeout_s:g} s.")
            try:
                message = self._games.get(timeout=min(_POLL_INTERVAL_S, remaining))
            except queue.Empty:
                self._raise_if_server_ended()
                continue
            return None if isinstance(message, int) else Game.from_wire(message)

    def weight_version(self) -> int:
        """The LoRA version the server plays new games with."""
        self._require_connection()
        return int(self._control.get_model_version())

    def return_tokens(self, count: int) -> None:
        """Let the server generate ``count`` more tokens.

        It pauses once its budget is used up, so the tokens of every received game must come back here, including the
        games that are not trained on.
        """
        self._require_connection()
        self._control.add_token_allowance(int(count))

    def load_lora(self, version: int, adapter_dir: str) -> None:
        """Have the server play new games with the LoRA in ``adapter_dir``, a path on the server's machine."""
        self._require_connection()
        try:
            self._control.publish_lora(int(version), adapter_dir)
        except Exception as e:  # the server's own error, of any type
            raise RuntimeError(
                f"The game server could not load LoRA version {version} from {adapter_dir}: {e!r}"
            ) from e

    def close(self) -> None:
        """Disconnect. Safe to call twice, or without a connection."""
        control, self._control, self._games, self._errors = self._control, None, None, None
        if control is None or not self._spec.stop_server_on_close:
            return
        try:
            control.request_stop()
        except (OSError, EOFError) as e:
            logger.warning("Could not ask the game server to stop: %r", e)

    def _require_connection(self) -> None:
        if self._control is None:
            raise RuntimeError("GameServerClient is not connected: call connect() first.")

    def _raise_if_server_ended(self) -> None:
        if self._control.is_failed():
            try:
                reason = self._errors.get_nowait()
            except queue.Empty:
                reason = "no reason given"
            raise RuntimeError(f"The game server failed: {reason}")
        if self._control.is_stopped():
            raise RuntimeError("The game server was stopped.")
