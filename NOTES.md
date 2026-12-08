# Task 1489 notes (run 5674, 2026-12-08)

## Done
- Host check (coordinator item 1): `tt-project/harness/checks/h3-host-tests.sh` collects
  `test_flash_minimax_h3.py` (harness repo commit 3c04a040; tp-commit refuses harness/ paths, the harness is its
  own repo). Check host copy re-staged (`fasth3-checks-stage yyz2-d26u02 --checks`, ledger #8214).
  `ttp checks --target origin/ltx-rt --fresh` on 74111facfc6f: 4/4 passed on yyz2-d26u02, h3-host-tests
  771 passed, 3 skipped (750 before the Flash file). Log: tt-project/state/runs/5674/checks.log.
- Step 1, read from logs (tree ddc859a8060c, JIT cache /home/smarton/fasth3/data/t1444/jit, each job ended by its
  limit inside the construction warm-up, `MINIMAX_H3_DYNAMIC_LENGTH=0`): job 777 stopped at "Warming audio 4/12"
  (44 s/it), job 992 at "Warming audio 11/12" (52 s/it), job 997 at "Warming prompt layouts 250/355" (audio done
  in 79 s; the prompt items ran at 1.23 it/s). Each job got further only because the ones before had filled the
  kernel cache, so NO job has run fully warm yet. Estimate for a warm run: 129 s (load) + 79 s (audio) + about
  289 s (355 prompt items) = about 497 s before the warm-up clip and the timed clip: no room, or none to spare.
- Rig (project root, tp-commit 662265483f41): `tt-project/t1489/{run1489.sh,prep1489.sh,chain1489.sh,blx04-submit.sh}`.
  `run1489.sh <commit> <label> 570` = one broker job; verdict in
  `/home/smarton/fasth3/data/t1489/out/<label>/e2e.json` (with the clip's sha256), log `run.last.log` beside it.
  CPU proofs on 74111facfc6f: `check` mode ok, collect ok (`test_flash_end_to_end[NOTSET-4x8-fl2va-6fwd-10s]`).
- Step 1's one as-is job: chain `a1`, label `asis1`, tree 74111facfc6f, broker job 155 (submitted 10:52 EST),
  detached as `chain1489a` (`$TTP_RUN_DIR/chain1489a.rc`; `tt-project/t1489/a1.done`, `a1.log`).

- Step 2 (commit 57a512c81788, task branch): `test_pipeline_flash_minimax_h3.py` builds with `warmup=False` and warms
  its own request with two `warm_quietly(..., warmup_steps=None)` calls (1st compiles, 2nd captures the denoise trace)
  before the timed call. Committed with `SKIP=check-models-do-not-import-tests`: that hook fails on
  models/tt_dit/tools/diffvae_bench.py:756, which is the same on origin/ltx-rt (not mine, LTX tool: left alone).
- As-is job 155 started 10:57:33 EST; at 11:02:34 it was at prompt layout 40/355 (1.0 s/it): cannot end in time.
- Rig: `run1489.sh` 4th arg = test key (default `4x8-fl2va-6fwd-10s`), `chain1489.sh <name> <commit> <label> [<key>]`,
  `drive1489.sh <wait file> <chain args>` (waits for an earlier chain's .done, then runs the chain).
- Step-3 job: detached `chain1489b` = drive1489.sh a1.done b1 57a512c81788 fit1 (tree copy and CPU collect done).
  Verdict: /home/smarton/fasth3/data/t1489/out/fit1/e2e.json; `tt-project/t1489/b1.done`.
- 11:00 EST: task 1488's floor cells ARE on origin/ltx-rt (5bcd3f6c3bd6 tip; TABLE_FLOOR_FLAG in the Flash test
  file): the lean cuts of review 1515 are in scope for Goal B.

- 11:05 EST: origin/ltx-rt had moved (task 1488's Flash floor commits), so the first driver (`chain1489b`, 57a512c81788)
  was stopped by its pid before it submitted anything (ignore `chain1489b.rc`). Land branch
  `ttp/t1489-after-the-flash-push-make-test-flash-end-land` = origin/ltx-rt 5bcd3f6c3bd6 + **282bc9b73bfc** (the step-2
  change, cherry-picked). Tree copy, `check` and CPU collect done for 282bc9b73bfc.
- Step 1 verdict (out/asis1/e2e.json): as-is job 155 on the warm cache "not ended in 565 s" (rc 124), cut at prompt
  layout 317/355 of the construction warm-up, before any clip. The case does not fit as it is.
- Step-3 job: detached `chain1489b2` = drive1489.sh a1.done b1 282bc9b73bfc fit1; broker job 160 (b1.state).
  Verdict: /home/smarton/fasth3/data/t1489/out/fit1/e2e.json; `tt-project/t1489/b1.done`.
  retry_when: `ttp detach --check $TTP_RUN_DIR/chain1489b2.rc` (run 5674).
- `ttp checks --target origin/ltx-rt --detach` runs on 282bc9b73bfc (`ttp checks --result <run dir 5674>`).
- Goal B reading: cut (a) is safe on a cache hit (module cache load reads per parameter, extra time_embedder files
  are ignored) and a convert needs `time_embedder.*` dropped in `flash_state_to_base` (strict load);
  `_timestep_rows` reads both embedders from the checkpoint itself. Nothing written yet at 11:10 EST.

- Goal B written (11:20 EST): commit df018028bd8f on branch `ttp/t1489-cuts`, parent 282bc9b73bfc (+67/-75). Cuts:
  (a) no device time embedder under `adaln_curve or temb_from_host`, `flash_state_to_base` drops `time_embedder.*`,
  `pad_time_embed_dim` lost its linear_2 branch; (b) Flash imports `_TIME_EMBEDDER_KEYS, HYPERFLOW_HOST_PREFIXES`
  from the Turbo module; (c) `_load_flash` sets its fields together at the end + CPU test (second adopt onto a bad
  folder; fails on the base code, passes on the new); (d) decided: `_timestep_rows` hook STAYS (an override of
  `_timestep_inputs` would send the legacy precompute site, pipeline_minimax_h3.py:5007, through the
  `_adaln_t_table` curve branch: not a pure cut, saves about 6 lines, would need a device check of a served pruned
  model); (e) device test lost ref2va code and one-value parametrizes: id is now `test_flash_end_to_end[blackhole-4x8]`
  (rig key `4x8`), mp4 name unchanged; review 1515: floor test without MagicMock/stubbed constructor, one assertion
  `rung // sp_factor <= {9728}`, two docstrings rewrapped.
  CPU: 65 passed ($TTP_RUN_DIR 5674 cpu-cuts.log); slop clean; build key unchanged (1544d8031e07, build t1442-build).
  Commits staging models/ use `SKIP=check-models-do-not-import-tests` (hook fails on untouched diffvae_bench.py:756).
- Rig files committed in the root: tp-commit e8915fb369de. Harness: h3-host-tests.sh collects the Flash test file
  (harness repo commit 3c04a040; tp-commit refuses harness/ paths).
- Device (11:25 EST): job 160 (chain b1 = detach chain1489b2, label fit1, tree 282bc9b73bfc) RUNNING. Chain c1
  (detach chain1489c, run 5674) waits for b1.done, then submits the Goal-B job (label cuts1, tree df018028bd8f, key 4x8).

## Next
1. Read /home/smarton/fasth3/data/t1489/out/fit1/e2e.json (Goal A). Not passed: new chain name b2, label fit2, on the
   warmer cache (never a longer timeout). Passed with the summary line: on branch `...-land` (282bc9b73bfc; checks
   4/4 passed on it): `ttp slop --diff origin/ltx-rt..HEAD`, ponytail lane (fresh opus subagent ->
   `$TTP_RUN_DIR/ponytail.json` on the exact head), `ttp push --detach`, `ttp note "landed: <sha> ..."`.
2. Read out/cuts1/e2e.json: summary line passed and clip_sha256 equal to fit1's. Then rebase df018028bd8f onto
   origin/ltx-rt (after Goal A landed; same tree if only the parent moved, say so), numstat under 400,
   `ttp checks --target origin/ltx-rt`, slop, ponytail, `ttp push --detach` (`--land` if refused), landed note.
3. tp-commit the new tt-project/t1489 files (b1.*, c1.*, specs), `tp-commit --check`; `ttp obligation receipt o569`;
   remove /home/smarton/fasth3/data/t1489/tree-* copies; result.json with `message` in EST and links.
