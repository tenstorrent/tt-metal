# GRPO on games from a game server

Trains a LoRA on games that are played on another machine:

1. The game server plays games with the current LoRA and sends each finished game to the trainer.
2. The trainer does one optimizer step on a batch of games.
3. The new LoRA is saved, copied to the server's machine with `rsync`, and loaded by the server.

The game server is a separate program and is not part of this repository. The example config is for tic-tac-toe.

## Setup

Run all commands on the training machine.

**1. SSH access.** This must work without asking for a password, because the LoRAs are copied during training:

```bash
ssh user@host rsync --version
```

**2. Game server.** Start it on the other machine and let it listen on a Unix socket, for example
`/tmp/ttt-rl-bridge.sock`. Its temperature must be the same as `temperature` in the config.

**3. SSH tunnel.** Keep it open during the training:

```bash
ssh -N -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -o StreamLocalBindUnlink=yes \
    -L /tmp/ttt-rl-bridge.sock:/tmp/ttt-rl-bridge.sock user@host
```

Never open the server's port to the network: whoever knows the password can run code on both machines.

**4. Password.** If the server has its own password, set the same one here:

```bash
export GAME_SERVER_AUTHKEY=...
```

## Training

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

The code here does not know which game is played. For another game, change the game on the server, and copy
[`grpo_tic_tac_toe_qwen3_4b.yaml`](../../../../configs/training_configs/grpo_tic_tac_toe_qwen3_4b.yaml) to set the
model, the number of steps and the longest game. Then pass the new file with `--config`.

A different server must send games in the format that `Game.from_wire` in [`specs.py`](specs.py) reads, and offer the
functions that [`client.py`](client.py) calls.
