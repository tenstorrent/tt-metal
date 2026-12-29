# GRPO on games from a game server

Trains a LoRA on games that are played on another machine:

1. The game server plays games with the current LoRA and sends each finished game to the trainer.
2. The trainer does one optimizer step on a batch of games.
3. The new LoRA is saved, copied to the server's machine with `rsync`, and loaded by the server.

The example game is tic-tac-toe. Its game server is one script, [`server.py`](../tic_tac_toe_server/server.py), which
runs on the GPU machine next to vLLM.

## Setup

You start vLLM, the game server and the SSH tunnel yourself. The GPU machine needs Docker,
[uv](https://docs.astral.sh/uv/) and this repository, but no build of it. Both machines need `rsync`.

**1. vLLM**, on the GPU machine:

```bash
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True vllm serve Qwen/Qwen3-4B-Instruct-2507 --host 127.0.0.1 --port 8000 \
    --max-model-len 16384 --enable-lora --max-loras 6 --max-lora-rank 32 --logprobs-mode processed_logprobs \
    --enable-auto-tool-choice --tool-call-parser hermes
```

**2. Game server**, on the GPU machine. It starts playing right away, so start it just before the training:

```bash
uv run tt-train/sources/examples/grpo/tic_tac_toe_server/server.py --vllm-url http://127.0.0.1:8000
```

uv installs its packages in a separate environment, not in the one of tt-metal. The first start is slower, because it
also builds the Docker image for the games. To try it without a trainer, add `--max-groups 1`: it plays 4 games and
stops. Stop it with one Ctrl+C.

**3. SSH access**, on the training machine. This must work without asking for a password, because the LoRAs are copied
during training. If the GPU machine is behind a jump host, set that up in `~/.ssh/config`.

```bash
ssh user@host rsync --version
```

**4. SSH tunnel**, on the training machine. Keep it open during the training:

```bash
ssh -N -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -o StreamLocalBindUnlink=yes \
    -L /tmp/ttt-rl-bridge.sock:/tmp/ttt-rl-bridge.sock user@host
```

Never open the server's port to the network: whoever knows the password can run code on both machines.

**5. Password** (optional). To use your own, set the same one on both machines before you start the server and the
training:

```bash
export GAME_SERVER_AUTHKEY=...
```

## Training

On the training machine:

```bash
python3 tt-train/sources/examples/grpo/game_server_training_example.py --sync-to user@host:/loras
```

`--sync-to` is a folder on the server's machine. Each run makes its own folder in it. Leave it out if the server runs
on the training machine; then no tunnel is needed either.

The metrics and LoRAs are saved in `output_dir`, by default `generated/tt-train/grpo_run/<time>`. The metrics from the
server start with `game/`, for example `game/ttt/win`.

- Restart the game server before each new training. Otherwise it still plays with the LoRA of the previous one.
- Old LoRAs are not deleted, on either machine. Check the free disk space before a long run.

## Another game

The code here does not know which game is played. For another game, change the game in
[`tic_tac_toe_server`](../tic_tac_toe_server), and copy
[`grpo_tic_tac_toe_qwen3_4b.yaml`](../../../../configs/training_configs/grpo_tic_tac_toe_qwen3_4b.yaml) to set the
model, the number of steps and the longest game. Then pass the new file with `--config`.

A different server must send games in the format that `Game.from_wire` in [`specs.py`](specs.py) reads, and offer the
functions that [`client.py`](client.py) calls.
