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

## State at 12:00 EST 12-08 (run 5711)
- Results on the previous parent: fit1 (job 160, Goal A code) "1 passed, 4 warnings in 137.39s", job 146 s, clip sha256
  a995df8917310813ace676948fbdec45285e58ed2f5561995da253b93018698b; cuts1 (job 163, cuts) "1 passed ... 141.16s", 151 s,
  same clip sha256; asis1 (job 155) not ended in 565 s (layout 317/355). All under /home/smarton/fasth3/data/t1489/out/.
- ltx-rt moved to bb3645e89ac9: both commits rebased.
  - Commit A = 70d44a336312, branch `...-land` (t1489 worktree, must stay checked out there while checks/push run).
    Ponytail found a block (comment/message named a denoise trace; on 4x8 the denoise is untraced, the trace is the audio
    decode trace of the first call): fixed in this head; a second fresh opus review: no block. Notes left: no
    assert_warm on the timed call; run_warm_generation's docstring. `ttp checks --target origin/ltx-rt --detach` runs
    on it (probe: `ttp checks --result <run dir>`).
  - Commit B = ff0107c6dbff, branch `ttp/t1489-cuts`, worktree /home/smarton/fasth3/data/t1489/wt-cuts, parent A.
    Ponytail block (the rows assertion did arithmetic on the test's own numbers): fixed with `_table_floor_rows()` in
    pipeline_minimax_h3.py, used by `_build_transformer`, asserted in the floor test. Second fresh opus review on
    731b7b3b0882: no block; its notes applied in ff0107c6dbff: one assertion (norm_out padded to (24, 32) in
    test_flash_state_to_base_end_to_end) and one message line. Left: the ladder test's flag "1" rows for base and Turbo.
    84 added lines against origin/ltx-rt for A + B.
- Device: job 168 (old head) was cancelled in the queue for sulphur's hold on blx04 (blx04-chat.test-hold, until 12:44 EST
  at the latest). Chain c4 (detach chain1489f, run 5711; label cuts4, head ff0107c6dbff, key 4x8) is alive and its
  submits are refused while `tt-project/harness/bin/fasth3-blx04-users-first` exits 75 (40 tries about 67 s apart;
  if it gave up: relaunch as c5/cuts5 once users-first exits 0).
- CPU tests on ff0107c6dbff: detach cpucuts4 (`$TTP_RUN_DIR/cpu-cuts4.sh`), 55 passed expected (55 passed on 731b7b3b0882).

## Next
1. A: when checks show 4 passed on 70d44a336312, write `$TTP_RUN_DIR/ponytail.json` (verdict pass, full sha), then in the
   t1489 worktree `ttp push --detach` (`--land` if refused for no landing step); `ttp note "landed: <sha> ..."`.
2. B: read /home/smarton/fasth3/data/t1489/out/cuts4/e2e.json: passed and clip_sha256 a995df89... (else a base job on
   70d44a336312, key 4x8-fl2va-6fwd-10s, label fit2, to tell apart). After A landed: rebase `ttp/t1489-cuts` onto
   origin/ltx-rt (a no-op if A landed unchanged), slop, `ttp checks --target origin/ltx-rt --detach` on B's head (the
   checked worktree must be on that head), ponytail.json for B's exact head, `ttp push --detach`, landed note.
3. run1489.sh default TESTK -> 4x8 (rename a temp file over it); tp-commit new tt-project/t1489 files (b1.*, c1.* ... c4.*,
   spec-*.txt); `tp-commit --check`; `git worktree remove` wt-cuts and wt-notes; remove tree-ff0107c6dbff;
   `ttp obligation receipt o569`; result.json with `message` in EST and links.

## State at 12:10 EST 12-08 (run 5711): the landing route, and the split into two landings

- `ttp push --detach` in the worktree: refused ("spec does not ask it to land on origin/ltx-rt"). `ttp push --land --detach`:
  refused ("`--land` needs a passed review of this exact commit ... Commit, run `ttp checks` and hand off; the review
  lands the change"). My own ponytail.json is not that review. Not gone around.
- The daemon reviews the tip of the task's recorded branch (`ttp/t1489-after-the-flash-push-make-test-flash-end`), read by
  name. So that branch now points at commit A alone (70d44a336312, parent origin/ltx-rt bb3645e89ac9) and is checked out in
  `tt-project/worktrees/t1489`. The notes history that was on it (up to this commit) is kept as branch `ttp/t1489-notes`
  (worktree `/home/smarton/fasth3/data/t1489/wt-notes`), and NOTES.md is also copied to the root as
  `tt-project/t1489/NOTES.md` (tp-commit).
- A `done` hand-off with a `continue:` code follow-up is a split with no review until the last hop. A follow-up with
  `start_when: landed:#1489` is not: A is reviewed and landed now, B starts after it.
- Commit A: checks 4/4 on 70d44a336312 (run 5711 checks.json), slop clean, second ponytail review no block. Device pass
  of the same test code: job 160 (146 s) on the previous parent; no device run on 70d44a336312 itself.
- Commit B: `ttp/t1489-cuts` = ff0107c6dbff (parent 70d44a336312), worktree `/home/smarton/fasth3/data/t1489/wt-cuts`.
  CPU tests 55 passed. No `ttp checks` yet, no device result yet on this head.
- Chain c4 (`ttp detach` name chain1489f, run dir 5711): head ff0107c6dbff, label cuts4, key `4x8`; refused by the
  users-first gate since 11:53 EST (sulphur's hold on blx04, gone 12:44 EST at the latest); it gives up after 40 tries
  (about 12:38 EST). Result, if it ran: `/home/smarton/fasth3/data/t1489/out/cuts4/e2e.json`, want passed and clip sha256
  a995df8917310813ace676948fbdec45285e58ed2f5561995da253b93018698b.

Next (the follow-up task, after A is on ltx-rt):
1. `git fetch origin ltx-rt`; rebase `ttp/t1489-cuts` onto origin/ltx-rt (a no-op when A landed as 70d44a336312).
2. Device proof on that exact head: read `out/cuts4/e2e.json` if it is there and the head is still ff0107c6dbff; else,
   once `tt-project/harness/bin/fasth3-blx04-users-first` exits 0, from the project root
   `ttp detach chain1489g --idle-ok "waits on the blx04 broker" -- bash tt-project/t1489/chain1489.sh c5 <head> cuts5 4x8`.
   A different clip sha256: one base job on origin/ltx-rt's head (label fit2, key `4x8-fl2va-6fwd-10s`) to tell apart.
3. `ttp slop --diff origin/ltx-rt..HEAD`, `ttp checks --target origin/ltx-rt --detach`, ponytail.json for the exact head
   (first round's block fixed with `_table_floor_rows()`; second review of 731b7b3b0882 no block, its two notes applied in
   ff0107c6dbff; left: the ladder test's flag "1" rows for base and Turbo, `test_flash_minimax_h3.py:416-417`).
4. Hand off; the review lands it. Then `ttp note "landed: ..."`, `ttp obligation receipt o569`.
5. Clean up: `/home/smarton/fasth3/data/t1489/tree-ff0107c6dbff`, worktrees wt-cuts and wt-notes.

Update 12:05 EST 12-08: origin/ltx-rt moved to f2edeb8e48a6 (chroma trims; touches `pipeline_minimax_h3.py`, not the Flash
files). A stays 70d44a336312 (the push rebases it). B must be rebased after A lands, so a job on ff0107c6dbff is no
exact-head proof: chain c4 stopped (`ttp detach --stop chain1489f`), nothing was ever submitted by it. The task branch
now is A alone; the `-land` branch name is gone (same commit). `run1489.sh`'s default test key is `4x8` (matches the id
before and after B).
