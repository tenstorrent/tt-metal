# Task 915 notes (resume here)

2026-11-27 20:05 PST, run 3309. Budget: about $14 of $25 spent at this hand-off; keep each wake short.

## Running
Detached job `chain915b` (started 20:01 PST 11-27, `ttp detach --resumable`): `bash tt-project/t915/chain915.sh`.
- log `tt-project/state/runs/3309/chain915b.log`, rc `tt-project/state/runs/3309/chain915b.rc`.
- Order: c14_s0_6s, c14_s1_6s, c14_s0_10s, c14_s1_10s (task 792's 10Eros-Max latents, seeds 0 and 1; the 6 s cells
  decode the first 47 latents and compare the first 153 frames, because no saved 6 s latents with our decode exist).
- Per cell: CPU decode (layer checkpoints every 3 layers, resumes), first-pass row in
  `/home/smarton/fasth3/data/t915/out/full/results.jsonl`, mp4s in `out/full/mp4/`, the sheet rebuilt at
  `/home/smarton/fasth3/private/sol-h3-vae-sheet/index.html`, a `ttp note` with the row, then VBench of the pair
  (`out/full/vb/<tag>_{ours,sol}.vb.log`, a `VB {json}` line each) beside the next decode.
- Speed: 1.5 ms a token-layer on a quiet box (2 h a 6 s cell, 3.1 h a 10 s cell); the box had load 105-125 at the
  start and a small test then ran 4x slower. Read the real figure: `grep -c "layer" chain915b.log`, `tail -2`.
- Stop it only with `ttp detach --stop chain915b`. The first launch (`chain915`, rc 137) was stopped that way to add
  the progress reports: not a failure.

## Wake 1: both 6 s cells scored (`bash tt-project/t915/probe915.sh` exits 0), or the chain ended
1. `python_env/bin/python -I tt-project/t915/row915.py /home/smarton/fasth3/data/t915/out/full/results.jsonl <tag>` per tag.
2. `grep -h '^VB ' /home/smarton/fasth3/data/t915/out/full/vb/*.vb.log` : Sol not worse than ours per dimension?
3. Look at 3-4 pictures of the sheet folder (a `_diff8.jpg`, a `difference` crop pair, the worst frame) for seams at
   window edges (every 256 px, and shifted by 128 px), flicker at block starts (frames 17, 34, ...; the row's
   block-edge step ratio, Sol against ours) and colour shift.
4. Yardsticks: card 38.2 dB on a generated 768p clip; our own overlap-32 decode against overlap-64: 45.5-52.6 dB
   (`/home/smarton/fasth3/data/t792/out/seam/o32/planes/`); crops here 35.5-36.6 dB luma.
5. Fill section 1 of PLAN.md, `tp-commit`, `ttp obligation progress o167 ...` and `o93 ...`, write result.json:
   `waiting` again on `ttp detach --check .../chain915b.rc` for the 10 s cells (wake_tier standard), or `done` if the
   chain has ended. The message carries the numbers and the sheet path.

## Wake 2: chain ended
Same reads for the 10 s cells; final message; cells first-pass, sheet, ref-decode-6s, ref-decode-10s; follow-ups
(exchange timing on a device, tiled-variant CPU check, the port) as in PLAN.md sections 6 and 8. User msg #1332
(order o172): "keep going on the Sol-H3-VAE port beside the decoder cuts ... you can pass everything without my word":
so the hand-off names next steps, it does not ask go or no-go.

## Facts worth keeping
- Driver `solref915.py`: skips a decode whose `<tag>.npy` exists: delete it after any change to the conversion.
- Our planes are ffmpeg yuv420p planar (Y, then the Cb plane, then the Cr plane), BT.601 limited range.
- Scripts never run from the download folder; Python that reads it runs with `-I`; weights load through safetensors.

## Hand-off of run 3309 (20:15 PST 11-27)
- Follow-ups already named there: (1) chip-to-chip exchange timing on a device, (2) Sol-H3-VAE's weights inside
  today's tiles, CPU check. Do not name them again at a wake. The port code task is named at the final wake, after
  the quality verdict.
- Order o172 changed step 5: no go or no-go question to the user; the numbers and the next steps instead.
