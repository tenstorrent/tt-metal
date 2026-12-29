# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
#
# /// script
# requires-python = ">=3.12"
# dependencies = ["harbor==0.31.0", "openenv", "httpx>=0.28.1", "numpy>=1.26.0"]
#
# [tool.uv.sources]
# openenv = { git = "https://github.com/huggingface/OpenEnv.git", rev = "d217bc87" }
# ///
"""A small tic-tac-toe game server for game_server_training_example.py. It runs on the GPU machine, next to vLLM.

It plays games with the model in vLLM, sends them to the trainer, and loads each LoRA that the trainer sends back.
Every game is a Harbor trial: the model plays through opencode in its own Docker container.

    uv run server.py --vllm-url http://127.0.0.1:8000

uv installs the packages above in an environment of their own, so the tt-metal environment stays as it is.
See ../game_server/README.md for the whole setup.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import queue
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from multiprocessing.managers import BaseManager
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TaskConfig, TrialConfig
from harbor.trial.trial import Trial
from openenv.core.harness.capture.export import export_session
from openenv.core.harness.capture.runner import CaptureServer
from openenv.core.harness.capture.sessions import Upstream

logger = logging.getLogger("tic_tac_toe_server")

TASK_DIR = Path(__file__).resolve().parent / "task"
GROUP_SIZE = 4  # games with the same opponent moves; each game's advantage is relative to its group
MAX_TOKENS_AHEAD = 200_000  # stop playing when the trainer is this many generated tokens behind
SAMPLING = {"temperature": 1.0, "top_p": 1.0}  # the temperature must be the same as in the training config
MAX_OUTPUT_TOKENS = 1024  # per model call
MAX_MODEL_CALLS = 12  # per game
CAPTURE_PORT = 8100  # the proxy between the containers and vLLM, which records the tokens

SYSTEM_PROMPT = (
    "You are playing 3x3 Tic-Tac-Toe as X against O. Make moves with the bash tool: `python3 play.py <row> <col>`, "
    "rows and cols in {0, 1, 2}. One move per tool call until the status is X_WINS, O_WINS or DRAW, then stop."
)
# Only bash is left: the model plays through play.py, and the prompt stays short.
DISABLED_TOOLS = (
    "read write edit patch glob grep list webfetch websearch todowrite todoread task question skill".split()
)


class Control:
    """What the trainer can call: load a LoRA, give tokens back, stop. Also used by the game loop."""

    def __init__(self, vllm_url: str, model: str, run_name: str) -> None:
        self._url, self._model, self._run_name = vllm_url.rstrip("/"), model, run_name
        self._lock = threading.Lock()
        self._loaded: set[int] = set()
        self._version = 0  # 0 is the model without a LoRA
        self._tokens_left = MAX_TOKENS_AHEAD
        self._stopped = self._failed = False

    def get_model_version(self) -> int:
        return self._version

    def publish_lora(self, version: int, adapter_dir: str) -> None:
        body = {"lora_name": self.model_name(version), "lora_path": adapter_dir}
        httpx.post(f"{self._url}/v1/load_lora_adapter", json=body, timeout=120.0).raise_for_status()
        with self._lock:
            self._loaded.add(version)
            self._version = max(self._version, version)
        logger.info("Loaded LoRA version %d", version)

    def add_token_allowance(self, count: int) -> None:
        with self._lock:
            self._tokens_left += count

    def request_stop(self) -> None:
        self._stopped = True

    def is_stopped(self) -> bool:
        return self._stopped

    def mark_failed(self) -> None:
        self._failed = True

    def is_failed(self) -> bool:
        return self._failed

    def has_tokens_left(self) -> bool:
        return self._tokens_left > 0

    def model_name(self, version: int) -> str:
        """The name in vLLM. It has the run's name in it, because others may use the same vLLM."""
        return f"{self._run_name}-v{version}" if version else self._model

    def unload_loras(self, before: float = float("inf")) -> None:
        with self._lock:
            old = {version for version in self._loaded if version < before}
            self._loaded -= old
        for version in old:
            try:
                body = {"lora_name": self.model_name(version)}
                httpx.post(f"{self._url}/v1/unload_lora_adapter", json=body, timeout=60.0).raise_for_status()
            except httpx.HTTPError as e:
                logger.warning("Could not unload LoRA version %d: %r", version, e)


class TrainerConnection:
    """Serves the three objects that GameServerClient (../game_server/client.py) asks for, on a Unix socket."""

    def __init__(self, address: str, control: Control) -> None:
        self.games: queue.Queue = queue.Queue()
        self.errors: queue.Queue = queue.Queue()

        class Manager(BaseManager):
            pass

        Manager.register("get_rollout_buffer", callable=lambda: self.games)
        Manager.register("get_exception_queue", callable=lambda: self.errors)
        Manager.register("get_control", callable=lambda: control)
        # The same default as in client.py. Whoever knows the password can run code here: never open this to the network.
        password = os.environ.get("GAME_SERVER_AUTHKEY") or "ttt-rl-poc-bridge"
        Path(address).unlink(missing_ok=True)  # left over from a server that was killed; a normal exit removes it
        server = Manager(address=address, authkey=password.encode()).get_server()
        threading.Thread(target=server.serve_forever, daemon=True).start()


def opencode_config(proxy_key: str) -> dict[str, Any]:
    return {
        "provider": {
            "vllm": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "vllm",
                "options": {
                    "baseURL": f"http://host.docker.internal:{CAPTURE_PORT}/v1",
                    "apiKey": proxy_key,
                    "timeout": 120_000,
                },
                "models": {"policy": {"name": "policy", "limit": {"context": 16384, "output": MAX_OUTPUT_TOKENS}}},
            }
        },
        "tools": {tool: False for tool in DISABLED_TOOLS},
        "permission": {"bash": "allow"},
        "agent": {"build": {"prompt": SYSTEM_PROMPT}},
        "compaction": {"auto": False},
    }


async def play_game(
    capture: CaptureServer, vllm_url: str, model: str, name: str, seed: int, games_dir: Path
) -> tuple[dict[str, float], list[dict]] | None:
    """Play one game. Returns its scores and its token sequences, or None if it can't be used for training."""
    session = capture.registry.create(
        upstream=Upstream(llm_url=vllm_url, model=model),
        purpose="train",
        capture_level="tokens",
        max_model_calls=MAX_MODEL_CALLS,
        sampling=SAMPLING,
    )
    config = TrialConfig(
        task=TaskConfig(path=TASK_DIR),
        trial_name=name,
        trials_dir=games_dir,
        agent=AgentConfig(
            name="opencode",
            model_name="vllm/policy",
            kwargs={"opencode_config": opencode_config(session.session_id)},
        ),
        environment=EnvironmentConfig(type="docker", env={"TTT_SEED": str(seed)}),
    )
    try:
        result = await (await Trial.create(config)).run()
        scores = (result.verifier_result.rewards if result.verifier_result else None) or {}
        recorded = export_session(session, capture_level="tokens")
        sequences = [s for s in recorded["sequences"] if s["role"] == "agent" and any(s["loss_mask"])]
        if "reward" not in scores or not recorded["trainable"] or not sequences:
            reason = result.exception_info.exception_message if result.exception_info else "no score or no tokens"
            logger.warning("Game %s can't be used: %s", name, reason[:300])
            return None
        return {key: float(value) for key, value in scores.items()}, sequences
    except Exception as e:
        logger.warning("Game %s failed: %r", name, e)
        return None
    finally:
        capture.registry.delete(session.session_id)


def encode_group(games: list[tuple[dict[str, float], list[dict]]], version: int) -> list[dict[str, Any]]:
    """The messages for the trainer, in the format that Game.from_wire (../game_server/specs.py) reads."""

    def array(values: list, dtype: str) -> tuple[bytes, tuple[int, ...], str]:
        return np.asarray(values, dtype=dtype).tobytes(), (len(values),), dtype

    rewards = np.array([scores["reward"] for scores, _ in games])
    std = float(rewards.std())
    advantages = (rewards - rewards.mean()) / std if std > 1e-6 else np.zeros_like(rewards)
    return [
        {
            "__kind__": "rollout_sample",
            "input_ids": array(sequence["input_ids"], "<i8"),
            "completion_mask": array(sequence["loss_mask"], "<i8"),  # 1 for the tokens the model generated
            "old_log_probs": array(sequence["logprobs"], "<f4"),
            "advantage": float(advantage),
            "model_version": version,
            "metrics": {
                **{f"ttt/{key}": value for key, value in scores.items()},
                "reward_trained": scores["reward"],
                "reward_group_std": std,
            },
        }
        for (scores, sequences), advantage in zip(games, advantages)
        for sequence in sequences
    ]


async def play(
    args: argparse.Namespace,
    run_name: str,
    games_dir: Path,
    capture: CaptureServer,
    control: Control,
    games: queue.Queue,
) -> None:
    group = 0
    while not control.is_stopped() and group != args.max_groups:
        if not control.has_tokens_left():
            await asyncio.sleep(0.2)  # the trainer has to catch up first
            continue
        version = control.get_model_version()
        control.unload_loras(before=version)  # no game is running, so nothing plays with the older ones
        names = [f"{run_name}-g{group}-{i}" for i in range(GROUP_SIZE)]
        model = control.model_name(version)
        results = await asyncio.gather(
            *(play_game(capture, args.vllm_url, model, name, group + 1, games_dir) for name in names)
        )
        if control.is_stopped():
            break  # Ctrl+C also interrupts the games, so their scores are wrong
        played = [result for result in results if result is not None]
        for message in encode_group(played, version) if played else [group]:  # a number means: no usable game
            games.put(message)
        control.add_token_allowance(-sum(sum(s["loss_mask"]) for _, sequences in played for s in sequences))
        rewards = [scores["reward"] for scores, _ in played]
        logger.info(
            "Group %d: %d/%d games, LoRA version %d, rewards %s", group, len(played), GROUP_SIZE, version, rewards
        )
        if args.games_dir is None:
            for name in names:
                shutil.rmtree(games_dir / name, ignore_errors=True)
        group += 1


def remove_leftovers(run_name: str) -> None:
    """Ctrl+C also stops the docker commands that clean up after a game, so remove what this run left behind."""
    for list_command, remove_command in (
        (["ps", "-aq", "--filter", f"name=^{run_name}-"], ["rm", "-f"]),
        (["network", "ls", "-q", "--filter", f"name=^{run_name}-"], ["network", "rm"]),
        (["images", "--format", "{{.Repository}}", "--filter", f"reference={run_name}-*"], ["rmi"]),
    ):
        found = subprocess.run(["docker", *list_command], capture_output=True, text=True).stdout.split()
        if found:
            subprocess.run(["docker", *remove_command, *found], capture_output=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plays tic-tac-toe for game_server_training_example.py")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507", help="The model that vLLM serves.")
    parser.add_argument("--address", default="/tmp/ttt-rl-bridge.sock", help="Unix socket for the trainer.")
    parser.add_argument("--games-dir", type=Path, help="Keep the logs of all games here. By default they are deleted.")
    parser.add_argument("--max-groups", type=int, help=f"Stop after this many groups of {GROUP_SIZE} games.")
    args = parser.parse_args()

    run_name = time.strftime("ttt-%Y%m%d-%H%M%S")
    control = Control(args.vllm_url, args.model, run_name)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: control.request_stop())
    capture = CaptureServer(
        llm_url=args.vllm_url,
        model=args.model,
        port=CAPTURE_PORT,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        max_model_calls=MAX_MODEL_CALLS,
    )
    # First, because it fails if another server is running. The socket of that server must stay.
    capture.start()
    connection = TrainerConnection(args.address, control)
    logger.info("Waiting for the trainer at %s", args.address)
    try:
        with tempfile.TemporaryDirectory(prefix="ttt-games-", ignore_cleanup_errors=True) as temp_dir:
            asyncio.run(play(args, run_name, args.games_dir or Path(temp_dir), capture, control, connection.games))
    except Exception as e:
        connection.errors.put(repr(e))
        control.mark_failed()
        time.sleep(10)  # so that the trainer can still read the reason
        raise
    finally:
        control.unload_loras()
        remove_leftovers(run_name)
        capture.stop()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    main()
