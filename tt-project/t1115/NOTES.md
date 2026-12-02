# t1115 notes (H3 ref2va: a reference picture as the clip's first or last frame)

State at 20:36 PST 12-01 (end of run 4071). The worktree's NOTES.md of the first hours is under tag `archive/t1115-pre-rebase`.

## Done
- Landed: `3159993419c835d11bfd3161d1c3a7cc22552e8c` on origin/ltx-rt, pushed 20:30 PST (62f41ece11eb + 4c054eb16579 design A +
  3159993419c8 review fix round; 121 added lines). Argument: `MiniMaxH3Reference(image=..., anchor="first"|"last")` beside the
  plain reference pictures. Notes sent: `landed:`, sulphur 1858ed438173b300, user verdict notify (queued until the run ends).
- Review (opus): block on d1dbd1ba29ba (5 findings), all fixed, re-review pass. `ttp checks --target origin/ltx-rt`: 4 passed on the
  land head (run 4071 checks1115.log). `ttp slop`: no finding. Unit tests by exact id: `bash tt-project/t1115/cputest1115.sh <tree> <ids>`;
  the 3 new ones fail on base 2c54fa19e0ee (TypeError: unexpected keyword argument 'anchor').
- Mystic (blx04 jobs 054 and 056): 22 clips, strips and rows in /home/smarton/fasth3/private/ref-anchor/ (rows.jsonl, clips/, strips/);
  all stills judged (judged.json, 18 entries); TABLE.txt: Mystic 8 and 4 steps pass on ex2 and ex6 (16 of 16 anchored clips), the
  dense-job clip and the design-B clip pass too (B equals A, C not needed).
- Obligation o399: progress 20:32 PST, milestone receipt `mystic` 20:33 PST. The full receipt is owed once Turbo and LightX2V are
  judged or named as not rendered.

## Running
- `chain1115tl` (detached, run 4071: chain1115tl.log/.rc): `bash chain1115-tl.sh` = `chain1115.sh t 2`, then `chain1115.sh lx 2`.
  Job 062 (t.1) was queued at 20:33 PST. Each job's post step exports, builds strips, appends rows.jsonl and sends
  `strips-<label>-<job>.txt` by ttp notify. Device jobs used so far: 054, 056, 062 (of 8 + 2 retries).

## Next (when chain1115tl.rc exists)
1. Read `chain1115tl.log`, `chain1115.results`, `post-t.log`, `post-lx.log`. A failed job: quote its last 20 log lines and first
   error line (`tt-device-mcp logs -j <id>`); the model is then named as not rendered, with that reason.
2. Grids for the stills: `cd $(mktemp -d) && fasth3-cpu python_env/bin/python -I tt-project/t1115/judge1115.py <outdir> <clip names>`
   (clip names from rows.jsonl, labels t- and lx-), Read each jpg, add P2, P4, background and note per clip to judged.json
   (temp file, rename), then `python_env/bin/python -I tt-project/t1115/table1115.py` (from an empty directory).
3. `ttp notify` the verdict per model (under 2000 characters), a second `ttp note --to sulphur` with the Turbo and LightX2V result,
   `ttp obligation receipt o399 "<evidence>"`.
4. Hand-off: result.json `message` with the argument, the commit, TABLE.txt, strips, pass or miss per cell, what was not done.
   No code change is expected; if one is needed for a model, it is a new commit on a fresh branch from origin/ltx-rt.
