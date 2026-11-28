# t865 notes (worker run 3212, 2026-11-27 PST)

## State at 16:15 PST 11-27
- Part 1 (AdaLN table writer) is committed on branch `ttp/t865-h3-set-up-before-the-first-forward-write`:
  2bf2a954ea5 (code and tests) and d7b4928b5ca (a docstring, from the ponytail review). Base: 98bac7b10f3, the
  `origin/ltx-rt` tip at 16:05 PST.
- CPU: the 10 tests of `models/tt_dit/tests/unit/test_minimax_h3_adaln_precompute.py` pass on d7b4928b5ca (3.65 s,
  run with `/tmp/cpu865.sh`: PYTHONPATH of the worktree plus the built tree worktrees/t764). The new test file on the
  base: 6 failed, 4 passed.
- Ponytail review (opus, fresh context): no block finding; the docstring note is fixed; the two reformatted hunks
  are black's, forced by pre-commit.
- Device: chain `chain865` (detached from run 3212; log `state/runs/3212/chain865.log`, state
  `tt-project/t865/chain865.state`) submits `run865.sh` through the blx04 broker, one job at a time, up to 4 jobs,
  until `/home/smarton/fasth3/data/t865/out/complete` exists. It writes its exit code to
  `tt-project/t865/chain865.done` when it ends (0: every phase done).

## What the job writes (/home/smarton/fasth3/data/t865/out)
- `A.json`: before any trace, both writers write the warm-up, 4-forward and 8-forward schedules with 4 roles (ref2va)
  and 3 roles (t2va, fl2va); round 1 is the timed one. `equal` must be all true (tables read back to the host).
- `B_old.json`, `B_new.json`: ref2va clips at 6 s, seed 0, switches swap4, same4, to8, same8, back4. Per clip
  `adaln.write_s`, `adaln.rows_written`, `adaln.programs_added` (must be 0), `preamble_s`, `steps` (steps[0] holds
  the set-up), `tables.sha256`, `video_sha256`, `audio_sha256`. Old and new must agree on the last three per clip.
- `C_158.json`, `C_243.json`: 3 clips each (drop the first), `parts` = [host call s, device wait s] for each part of
  the ref2va set-up; `notes` has the cap and used row counts and a hash of the condition rows; `hash_s` is my own
  hashing time inside the preamble (subtract it).
- `run.<n>.log`: one per job.

## Next step
1. `cat tt-project/t865/chain865.done`; read the files above. A failed job: quote its last 20 log lines and first
   error line before naming a cause.
2. Judge Part 1: tables equal, outputs identical, 0 programs added, write time before and after per switch.
3. Part 2: from C's parts decide: a contained identical-output cut as a second commit, or a follow-up with the saving.
   Code read so far: every ref2va request pads the condition rows to the caps (149632 video rows, 2432 audio rows,
   prompt 61440), uploads them to 32 devices and runs proj_in over all of them; nothing is reused across requests.
4. `ttp checks --target origin/ltx-rt` on the final head (rebase first if ltx-rt moved), `ttp push --own --detach`,
   `tp-commit --check`, hand off.
