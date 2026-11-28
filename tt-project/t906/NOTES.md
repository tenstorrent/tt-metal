# t906 state (written 2026-11-27 20:02 PST by run 3295, batch b903; not finished)

## Cause (cell refiner-cause, found by reading; the device job's parts clip confirms it)

- `models/tt_dit/layers/linear.py:434-435` (ring fused all-gather-matmul): `if not use_persistent_buffer:
  ttnn.synchronize_device(self.mesh_device)`. The refiner block calls `self.ff(normed, ..., use_persistent_buffer=False)`
  (`token_refiner_minimax_h3.py:123-128`), so the host waits inside the refiner for the chips. #865's "host 0.628 s"
  is chip compute, not host work.
- ref2va's prompt cap is 61,440 rows and the windows tensor was `[0, prompt_len, prompt_cap]`: the padding window
  costs (cap - len)^2 in both layers of the windowed SDPA.
- Unproven share: the ff, all-gather and norm work on 61,440 rows.

## Candidate fix (CPU-tested, not verified on a device)

Branch `ttp/t906-ref2va-refiner-setup` (worktree tt-project/worktrees/t906, from origin/ltx-rt 006e48b30d3):
- 9f942ee3dec: the token refiner's attention takes the prompt padding in 64 windows, not one
  (`PROMPT_PAD_WINDOWS = 64`, `prompt_window_bounds(prompt_len, prompt_cap)` in transformer_minimax_h3.py).
- 79c14352fe7: a prompt whose padding changes its window count gets a new windows tensor.
- Test: models/tt_dit/tests/unit/test_minimax_h3_prompt_windows.py (5 passed with the t764 build; fails on the base
  by import).

## Device check (queued)

Detached chain `chain906` (tt-project/t906/chain906.sh; rc in tt-project/state/runs/3295/chain906.rc) submits one
600 s preemptable blx04 job after tt-project/t903/chain903.done exists (or 150 minutes from 19:40 PST); up to 3
tries; state in tt-project/t906/chain906.state/.log/.results/.done. Output: /home/smarton/fasth3/data/t906/out/
P_158.json, P_243.json, complete (ledger #6502).

Read it: `python3 -I tt-project/t906/read906.py` (old against new set-up at 6 s and 10 s, sha256 of video and audio,
programs added, the sync-wrapped parts of the refiner).

Judge: set-up down 0.2 s or more with identical sha256 and 0 programs added: hand off for review and landing, on
by default. Hashes differ: drop the change. Otherwise report the numbers; nothing is closed.
If the chain is gone (a reboot): relaunch `ttp detach chain906 --idle-ok "waits on the blx04 broker" -- bash
tt-project/t906/chain906.sh`; chain_job adopts a running job from the state file.
