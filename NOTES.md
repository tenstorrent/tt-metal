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

## Landed (run 4341)

- Default-path job 317 (blx04 broker, 18:18-18:38 PST 12-02, tree b6a77fd244e6, no switch): load_switches hold no
  `H3_SOL_ATTN`, requested Sol None, Sol schedule None, `T1180 kept` line says `pattern dddd`, steps
  [6.565, 2.281, 2.285, 2.285], crc32 b3c52f3d = job 304's arm B seed 42. 1 passed. Device jobs used: 2 of 3 (304, 317).
- Pushed: `ttp push --detach` from the `-land` branch, origin/ltx-rt = b6a77fd244e658b1e9f53b40cd31b5b95cfa887f
  (about 18:44 PST 12-02; `git ls-remote origin refs/heads/ltx-rt` checked). `ttp note "landed: ..."` done.
- Note to sulphur: 99f0ba16505759cb (commit link, dddd now, 2.27-2.30 s against 1.50 s, `H3_SOL_ATTN=1`, the page).
- Page regenerated with the landing and job-317 lines; the two job logs and job 317's record are copied to
  `/home/smarton/fasth3/private/v1t-ref-sol/logs/`.
- Cleanup: `data/t1180/out-default/*.yuv` and both `tree-*` copies removed (69 MB of logs and records left; ledger
  #7031 ends 2026-12-09, #7032 stays for the user).
- Obligation o423: receipt filed.

## Closed (run 4365, 20:11-20:25 PST 12-02)

- VBench list `vb1180` ended rc 0 at 19:25 PST 12-02: all 4 dimensions scored on all 4 clips (`data/t1180/vb/*.log`).
  Two-seed means, Sol arm / all dense: subject consistency 0.9704 / 0.9704, background consistency 0.9610 / 0.9619,
  imaging quality 0.6816 / 0.6792, motion smoothness 0.9953 / 0.9954 (per seed 0.9952, 0.9955 / 0.9951, 0.9957).
  The Sol arm is worse on none; the page and `reads.json` carry the rows.
- `finish1180.sh` did not hang: the daemon started it 26 times between 19:25:04 and 20:10:29 PST 12-02 (daemon.log,
  "running its on_pass_cmd model-free"); each start ended in under a second and wrote a valid `done` hand-off to
  `state/runs/4341/on_pass/result.json`, but the daemon never recorded it. In the same window its tick step
  `probe_waiting` was stopped 25 times at its 30 s budget, held 35-36 s in `slop.py` `review_block`. No copy was
  running at 20:13 PST (process list, `ttp detach --list`). Run 4365 wrote the final hand-off itself and filed the
  upstream follow-up; nothing was changed in the harness.
- The task branch is not published on origin (notes only; the code is on ltx-rt as b6a77fd244e6).
- Nothing is open.

Test command (from `/home/smarton/fasth3/data/t1180/tmp`):
`L=<this worktree>; W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1140-land;
LD_LIBRARY_PATH=$W/build_Release/lib TT_METAL_HOME=$W PYTHONPATH=$L:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1
TMPDIR=/home/smarton/fasth3/data/t1180/tmp ttp clip -- /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest
-c $L/pytest.ini --rootdir=$L -q -p no:cacheprovider <ids>`
