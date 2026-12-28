# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Turns finished games into training batches."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
from ttml.trainers.grpo_trainer import RolloutBatch, RolloutBatchSource, ScoredRolloutBatch
from ttml.trainers.grpo_trainer.rollout_batch_source import pad_logprobs

from .client import GameServerClient
from .lora_sync import LoraSync
from .specs import Game

logger = logging.getLogger(__name__)


class GameServerRolloutSource(RolloutBatchSource):
    """Gives the trainer batches of games from the game server, and sends the server each new LoRA.

    It knows nothing about the game being played. It does not close the client: whoever connected it does that.
    """

    def __init__(
        self,
        client: GameServerClient,
        lora_sync: LoraSync,
        *,
        num_batches: int,
        batch_size: int,
        max_game_length: int,
        max_staleness: int,
    ) -> None:
        """
        Args:
            num_batches: How many batches to train on.
            batch_size: Games in one batch.
            max_game_length: Skip games with more tokens than this. Use the trainer's ``max_completion_length``.
            max_staleness: Skip games played with a LoRA that is more than this many training steps old.
        """
        self._client = client
        self._lora_sync = lora_sync
        self._num_batches = num_batches
        self._batch_size = batch_size
        self._max_game_length = max_game_length
        self._max_staleness = max_staleness
        self._step = 0

    def __len__(self) -> int:
        return self._num_batches

    def __iter__(self) -> Iterator[ScoredRolloutBatch]:
        for _ in range(self._num_batches):
            yield self._next_batch()

    def update_weights(self, model: Any, step: int) -> float:
        """Send the LoRA to the server. Not at step 0, where the server plays with the same untrained model."""
        self._step = step
        if step == 0:
            return 0.0
        start = time.perf_counter()
        self._lora_sync.publish(model, step)
        return time.perf_counter() - start

    def _next_batch(self) -> ScoredRolloutBatch:
        start = time.perf_counter()
        games: List[Game] = []
        dropped = 0
        while len(games) < self._batch_size:
            game = self._client.next_game()
            if game is None:
                dropped += 1
                continue
            # Also for skipped games: otherwise the server runs out of tokens and stops playing.
            self._client.return_tokens(game.num_generated_tokens)
            reason = self._reason_to_skip(game)
            if reason is None:
                games.append(game)
            else:
                logger.warning("Skipping a game: %s", reason)
                dropped += 1
        return self._to_batch(games, dropped, generation_time_s=time.perf_counter() - start)

    def _reason_to_skip(self, game: Game) -> Optional[str]:
        staleness = self._step - game.weight_version
        if staleness < 0:
            raise RuntimeError(
                f"The game server sent a game played with LoRA version {game.weight_version}, but training is at step "
                f"{self._step}. The server is probably still running from an earlier training: restart it."
            )
        if staleness > self._max_staleness:
            return f"its LoRA is {staleness} steps old, more than {self._max_staleness}"
        if len(game.token_ids) > self._max_game_length:
            return f"it has {len(game.token_ids)} tokens, more than {self._max_game_length}"
        if game.num_generated_tokens == 0:
            return "the model generated nothing"
        return None

    def _to_batch(self, games: List[Game], dropped: int, generation_time_s: float) -> ScoredRolloutBatch:
        # The prompt is everything before the model's first token. The rest, with the replies the model got in
        # between, is the completion; the loss mask leaves the replies out of the training.
        starts = [int(np.argmax(game.loss_mask)) for game in games]
        completions = [game.token_ids[start:].tolist() for game, start in zip(games, starts)]
        logprobs = [game.logprobs[start:] for game, start in zip(games, starts)]
        loss_masks = [game.loss_mask[start:] for game, start in zip(games, starts)]
        rollout = RolloutBatch(
            weight_version=min(game.weight_version for game in games),
            prompts=[game.token_ids[:start].tolist() for game, start in zip(games, starts)],
            completions=completions,
            logprobs=pad_logprobs(completions, logprobs, self._max_game_length),
            loss_mask=pad_logprobs(completions, loss_masks, self._max_game_length),
            advantages=np.array([game.advantage for game in games], dtype=np.float32),
        )
        return ScoredRolloutBatch(
            rollout=rollout,
            rewards=np.array([game.reward for game in games], dtype=np.float32),
            reward_components={},
            generation_time_s=generation_time_s,
            reward_time_s=0.0,  # the server scores the games
            rollouts_dropped=dropped,
            extra_metrics=_mean_metrics(games),
        )


def _mean_metrics(games: List[Game]) -> Dict[str, float]:
    """The average of each metric over the games that report it, under ``game/`` to not mix with the trainer's own."""
    names = sorted({name for game in games for name in game.metrics})
    return {
        f"game/{name}": float(np.mean([game.metrics[name] for game in games if name in game.metrics])) for name in names
    }
