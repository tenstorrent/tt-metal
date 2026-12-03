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

## Result of the pair (job 304, tree 9f36011a7d29, rendered about 17:56 PST 12-02)

- Verdict by RULE.txt: NOT CLEAN. Seed 42 "Sol adds flicker" (median r 1.216, 5 still windows); seed 44
  "undecided" (3 still windows, the rule needs 4; median r 1.198), counted as not clean (coordinator, 16:25 PST 12-02).
- Page: `/home/smarton/fasth3/private/v1t-ref-sol/index.html`; its text comes from
  `tt-project/t1180/reads1180.py "<landing line>" "<default-path job line>"`, then `post1180.py page`.
- Forward seconds (job 304, warm): dense 2.27-2.30 s; the Sol last forward 1.50 s (about 0.8 s a clip).
- bgstab: still camera (0.025 / 0.028 px a frame), not applicable; ratios 1.02 / 1.02 (`data/t1180/tmp/bgstab-rows.jsonl`).
- VBench: `data/t1180/vb/*.log` (detached list `vb1180` of run 4330; fast rows done 18:30 PST, 4 motion_smoothness rows
  after them). `reads1180.py` applies the rule's "worse" test and prints it.

## The change (path a)

- Landing branch `ttp/t1180-erosmax-low-step-file-v1t-reference-jobs-land` = origin/ltx-rt e3b106246098 + one commit
  b6a77fd244e658b1e9f53b40cd31b5b95cfa887f (policy.py entry out, 2 test rows, one comment in pipeline_minimax_h3.py:860
  that the ponytail lane noted). This task branch holds the same change as fa17e83d53fc on top of the notes.
- Commits need `SKIP=check-models-do-not-import-tests`: that hook fails on the untouched
  `models/tt_dit/tools/diffvae_bench.py:756`, on origin/ltx-rt too.
- On b6a77fd244e6: the three test files 360 passed (`state/runs/4330/out/clip-4.log`); the 2 changed tests fail on the
  base e3b106246098 (`out/clip-5.log`: `[False, False, False, True] == [False, False, False, False]`);
  `ttp checks --target origin/ltx-rt` passed (4 checks, `state/runs/4330/checks.log`); ponytail lane: pass, one note
  (the comment, fixed).

## Running

- Default-path job: blx04 broker job 317 (submitted 18:18 PST 12-02 by the detached chain `chain1180-default` of run
  4330; rc `tt-project/state/runs/4330/chain1180-default.rc`, `tt-project/t1180/default.done`). It reads
  `COMMIT.default` (b6a77fd244e6) when it starts; tree copy `data/t1180/tree-b6a77fd244e6`. Output:
  `/home/smarton/fasth3/data/t1180/out-default/`. Device job 2 of at most 3.

## Next

1. Job 317 over: `out-default/v1t-ex2-f4-a-s42.json` and `run.log`: no switch, "attention: dense ring", the
   `T1180 kept` line says `pattern dddd`, crc32 against job 304's arm B seed 42 (b3c52f3d), tree b6a77fd244e6.
   Failed: quote the log's last 20 lines and its first error line.
2. From the `-land` branch: `git fetch origin ltx-rt`; tip still e3b106246098: `ttp push --detach`. Tip moved: rebase,
   tests, checks again, and the default-path job again if the head's MiniMax H3 files changed (job 3 of 3).
3. `ttp note "landed: <sha> ..."`, `ttp note --to sulphur` (commit link, dddd now, 2.27-2.30 s against 1.50 s,
   `H3_SOL_ATTN=1` brings ddds back, the page's path).
4. `reads1180.py` with the landing and job lines, `post1180.py page`; remove `data/t1180/out-default/*.yuv`,
   `tree-*`; `ttp obligation receipt o423`; result.json.

Test command (from `/home/smarton/fasth3/data/t1180/tmp`):
`L=<this worktree>; W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1140-land;
LD_LIBRARY_PATH=$W/build_Release/lib TT_METAL_HOME=$W PYTHONPATH=$L:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1
TMPDIR=/home/smarton/fasth3/data/t1180/tmp ttp clip -- /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest
-c $L/pytest.ini --rootdir=$L -q -p no:cacheprovider <ids>`
