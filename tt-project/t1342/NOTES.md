# Task 1342 notes (state; re-read only this after a compaction)

Rule file (written first, never rewritten; dated additions below its last line):
/home/smarton/fasth3/private/blur-cardref/RULE-CARDREF.txt (additions of 08:52 PST 12-05: hifi4 in the all-off twin, own
measure script for 22 frames, CPU frames through the same export).

## Live jobs
- CPU card clip: `refchain1342.sh`, detached under run 4849, pid 2982007,
  rc file `tt-project/state/runs/4849/refchain1342.rc`; out `/home/smarton/fasth3/data/t1342/ref/ex4-s44-f22-card/`
  (`pieces.log` one line per piece, `run.log`; final decode writes `frames/NNNN.png`). Forward 1 of 8 took 1414 s.
  Expected whole about 14:30-15:00 PST.
- Device chains (run 4887): `chain1342-full.rc`, `chain1342-srv.rc` in `tt-project/state/runs/4887/`;
  logs `tt-project/t1342/{full,srv}.log`, results `{full,srv}.results`.
  - full (dev-card-alloff = `full-card`): job 986 ended exit 7 at 08:56 PST (600 s limit inside the first cold kernel
    build of the low-res pass; load 204 s, text encode + keyframe encode 280 s before step 1). Next job follows.
  - srv (dev-card-served = `srv-card`, dev-stream4 = `srv-stream4`): job 988, queued 08:46 PST.
  - Caps in chain1342.sh: 2 jobs a chain, 4 for the task.
- Measure: `post1342.sh` (one fasth3-cpu call with the cpu.want yield; exports to
  `/home/smarton/fasth3/private/blur-cardref/clips/`, `rows.jsonl`, `table.txt`, `crops-fur-f8-f16-f21.jpg`).
  First start (Console row alone, the check of the script against perframe's row 1.32 1.34 1.43 1.43 2.45 2.66 2.23
  at frames 0 1 2 4 8 12 16): `tt-project/state/runs/4887/post1342a.rc`.

## Done
- Submit script without the device-tag check (missing-entry note 08:45 PST, commit df2b9067156e).
- Ledger entry #7394 for /home/smarton/fasth3/data/t1342 (run 4849).
- measure1342.py, post1342.sh committed (ce16d823cf3e).

## Next
1. When a device clip exists: `ttp detach post1342b --idle-ok "..." -- bash tt-project/t1342/post1342.sh`, read
   `table.txt` (capped), write the `FIRST:` note (fur rows frames 8 / 16 / 21, as-served row under the all-off row,
   Console 2.39 / 2.45 / 2.31 at 8 / 24 / 120 of its 10 s clip beside its first-22-frames row, seconds per clip).
2. `ttp obligation progress o496 "<evidence>"` every 2 h (last: see below).
3. When the CPU clip is whole: post1342.sh again, cross-decode `full-card.lat.npy` with the reference VAE on CPU
   (name xdec-full-card under out/xdec), apply the rule, answer in result.json `message`.
