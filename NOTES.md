# Task 1180 notes (v1t reference jobs at 4 forwards: Sol on the last forward against all dense)

Times are PST (the box clock is UTC; PST = UTC - 8 h).

## Done

- Step 0 (what serving sets): `H3_SOL_ATTN` is read per request (`_requested_sol_schedule()`); sulphur's
  `ltx_server/h3.py` `OFF_ENV` sets `H3_SOL_ATTN=0` for `h3-10eros-max-r2v`, so users get dddd today.
  Read from source; the live worker was not inspected.
- Step 1: `/home/smarton/fasth3/private/v1t-ref-sol/RULE.txt`, written 16:47 PST 12-02, sha256
  `667316ac244e50f20b36025f8285741a519d68bb062443c8c9dbd5bf67002f7f`, read-only. Never rewrite it.
- The entry's original basis: `tt-project/t997/NOTES.md`, commit bc83f80b9d3c (3 camera-motion seeds a length,
  VBench, background ratios; no difference videos, no still-camera case).
- Scripts in the project root, `tt-project/t1180/` (tp-commits 9bcbb784d7dc, 4f1c883f936d, e79b2bcdd4c2):
  `drive_t1180.py`, `run1180.sh`, `prep1180.sh`, `chain1180.sh`, `spec-pair.txt`, `COMMIT.pair`,
  `blx04-submit.sh`, `post1180.py`, `default-draft.patch`.
- `post1180.py` was tried end to end on made-up clips (`POST1180_SMOKE=<folder>`): all stages ran.
- The step-4(a) change is drafted as `tt-project/t1180/default-draft.patch` (applies on 9f36011a7d29; has a
  PLACEHOLDER to replace with what the pair showed). With it the three touched test files gave 360 passed;
  with only its test rows on the base 2 failed
  (`test_the_mystic_fuses_run_sol_attn_by_default_and_turbo_only_on_request[/models/v1/v1t.safetensors-ref2va-env7-None]`,
  `test_a_ref2va_pipeline_runs_sol_attn_by_default_only_for_its_listed_jobs[v1t-env33-reference-4-243-False]`).
- Ledger: #7031 (`/home/smarton/fasth3/data/t1180`), #7032 (`/home/smarton/fasth3/private/v1t-ref-sol`).

## Running

- Pair job: blx04 broker job 304 (submitted 16:56 PST 12-02 by the detached chain `chain1180-pair`), log
  `/var/log/tt-device-broker/2026-12-03_005639_304.log`; chain rc
  `tt-project/state/runs/4310/chain1180-pair.rc`, `tt-project/t1180/pair.done` holds the chain's exit code.
  Output: `/home/smarton/fasth3/data/t1180/out-pair/` (4 records, lossless frames, `run.log`).
  Device job 1 of at most 3.

## Next

1. Job over: `pair.done` is 0 and four `v1t-ex2-f4-*.json` records exist. If it failed, quote the log's last 20
   lines and its first error line.
2. `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1180/post1180.py export proof grid`
   (export removes the lossless frames). Check proof.json: arm a ddds, arm b dddd, same noise hash per seed.
   `ttp notify --severity low` with the paths as soon as the clips exist.
3. Read ONLY arm B's grid stills, write `static-windows.json` (with the time), then arm A's stills; then
   `measure eye firstpass`, read the difference stills, maps and crops, write `reads.json`, then `page`.
4. bgstab (`tt-project/t990/bgstab.py --pairs`), VBench (`fasth3-score --list`, detached).
5. Judge by RULE.txt. Not clean or undecided: apply the draft patch, commit, tests by id, ponytail lane,
   default-path job (`COMMIT.default`, `prep1180.sh default`, `spec-default.txt`, `chain1180.sh default`),
   `ttp checks --target origin/ltx-rt`, `ttp push`, landed note, note to sulphur. Clean: no diff.
6. `ttp obligation receipt o423`, result.json.

Test command (from `/home/smarton/fasth3/data/t1180/tmp`):
`L=<this worktree>; W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1140-land;
LD_LIBRARY_PATH=$W/build_Release/lib TT_METAL_HOME=$W PYTHONPATH=$L:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1
TMPDIR=/home/smarton/fasth3/data/t1180/tmp ttp clip -- /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest
-c $L/pytest.ini --rootdir=$L -q -p no:cacheprovider <ids>`
