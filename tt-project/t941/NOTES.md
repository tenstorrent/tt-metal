# t941 state at 05:30 PST 11-28 (run 3440) — LANDED; this section replaces everything below

- On origin/ltx-rt since 05:27 PST 11-28 (`ttp push`, over c33580b7301):
  9c3d746b93a = LightX2V Sol attention on by default, 6 s cell (text and image jobs up to 158 frames);
  f978620f6b3 = the 10 s cell (limit 243 frames). Off switch `H3_SOL_ATTN=0`. Longer clips and ref2va jobs stay dense.
- Device proof: blx04 job 074 (plan c, one model load, preemptable 600 s, 05:03-05:18 PST) on 3b9a0b5b883 (the same
  two commits on 372c0cd84cd). Rows: `/home/smarton/fasth3/data/t941/out/c/results.jsonl`; gate941.py passed.
  Clip s: 6 s text 5.20, 6 s image 6.21, 10 s text 9.2-9.4, 10 s image 10.92; `H3_SOL_ATTN=0` 6 s text 5.98.
  The rebased head was not rerun on a device (coordinator rule (5) of 05:00 PST: only the step cache and HyperFlow's
  preset entry landed under it; conflicts only on the preset tables and the test list).
- Job 065 (the first try) ran out of its 600 s on a cold kernel cache; no product fault.
- Host tests on the landed head: test_sol_schedule_minimax_h3.py 41 passed; `ttp checks --target origin/ltx-rt` passed.
- Notes sent 05:28 PST by notes941.sh: two `landed:` notes and the reply to sulphur's f47e6425cc89b203 (filed as
  35bfc06dbe747b95). Live only once sulphur deploys.
- Not done, handed on as a `continue:` follow-up: the h3-fast-r2v reference cells (6 s and 10 s, 2 seeds, dense
  against Sol d2). ref2va gets no preset today (`_requested_sol_schedule` drops it), so those cells are dense.
  Drivers to start from: tt-project/t960/drive_t960.py and t933/drive_t933.py (ref2va with `H3_SOL_ATTN=1`).
- The margin commit c06cffa259e (tag `t941-l1-margin`) was not needed: 372c0cd84cd fixed the L1 clash.

# t941 state at 04:40 PST 11-28 (run 3430) — this section replaces the "Next step" list below

- Branch `ttp/t941-lightx2v-sol-on-by-default-one-cell-at-a`: a7bb2f56e5d (6 s cell), 3b9a0b5b883 (10 s cell) on ltx-rt tip
  372c0cd84cd (the Sol L1 fix). The margin commit c06cffa259e is left out (tag `t941-l1-margin`).
- CPU: `tmp/cpu941.sh models/tt_dit/tests/models/minimax_h3/test_sol_schedule_minimax_h3.py`: 36 passed on 3b9a0b5b883.
- Build: worktrees/t941 built at 3b9a0b5b883 (build941.sh, rc 0, 04:25 PST). `ttp slop --diff origin/ltx-rt..HEAD`: no finding.
- Running, detached from run 3430 as `chain941k`: `land941.sh 3b9a0b5b8839c7123cca31332b6da4f2cfdf80e8` = chain941.sh k c:<head>
  (plan c through the blx04 broker, preemptable, 600 s), then gate941.py, then `ttp push --land` and the notes.
  Its record: `/home/smarton/fasth3/data/t941/land941.out`; the run's log `state/runs/3430/chain941k.log`.
- `ttp checks --target origin/ltx-rt` runs detached as `checks941` (state/runs/3430/checks941.log/.rc).

## Next step
1. `tail -20 /home/smarton/fasth3/data/t941/land941.out`.
2. Last line "notes sent": both commits are on ltx-rt and the notes went out. Run `bin/fasth3-gap-row` for the rows,
   commit chain941k.* and spec-c.txt with tp-commit, hand off done with the `continue:` follow-up for the reference cells.
3. "STOP: not landed" or a push refusal: in the worktree run `ttp push --land --detach` inside the run, wait on
   `ttp push --result <marker> --pushed`, then send the three notes (texts in land941.sh).
4. "STOP: the gate refused" or "the proof did not pass": judge `/home/smarton/fasth3/data/t941/out/c/results.jsonl` and the
   broker log (last 20 lines, first error line). Still the L1 clash: `ttp note` at once, then `git cherry-pick
   t941-l1-margin` under the two defaults, build941.sh, rerun land941.sh.
5. "STOP: ltx-rt changed a file of these commits": rebase (keep both entries on `SOL_DEFAULT_ON`), CPU test, rerun the proof.
6. Not started: the h3-fast-r2v reference cells (6 s and 10 s, 2 seeds, dense against Sol d2).

# t941 notes (LightX2V Sol on by default, 6 s and 10 s) — state at 02:40 PST 2026-11-28

## Where it stands
Nothing of #941 is on ltx-rt. Both default commits are written and pass their CPU tests, but the device proof
fails on an L1 clash of the Sol op, so they are not handed to review yet.

## Next step (the wake after `get_sol_gather_semaphores` is on origin/ltx-rt; coordinator update 02:28 PST)
1. `ttp steer`; check the budget; `ttp detach --check state/runs/3391/build941.rc` (if the build still runs,
   `ttp detach --stop build941` before touching the worktree).
2. In worktrees/t941: `git fetch origin ltx-rt`, then
   `git rebase --onto origin/ltx-rt c06cffa259e ttp/t941-lightx2v-sol-on-by-default-one-cell-at-a`
   (replays the two default commits a7606be505a and 9bd3ad3e75b on the tip WITHOUT the margin commit; a conflict on
   the `SOL_DEFAULT_ON` line or `_sol_preset` in policy.py: keep both entries). Commit hooks: `SKIP=check-models-do-not-import-tests`
   (a pre-existing LTX file fails that hook; LTX work is stopped).
3. `tmp/cpu941.sh models/tt_dit/tests/models/minimax_h3/test_sol_schedule_minimax_h3.py` (48 passed on 7b1a6023041).
4. `bash tt-project/t941/prep941.sh <new head>`: passes when the head's ttnn and tt_metal equal #772's build
   (true for 7b1a6023041). If not: `bash prep941.sh <head> $P/worktrees/t941` after an incremental build of the
   worktree (`ttp detach build941 --cores 16 -- bash tt-project/t941/build941.sh`), and launch the chain with
   `T941_BUILD=$P/worktrees/t941` (cold kernel cache: the chain tries again by itself when a job runs out of time).
5. `ttp detach chain941k --idle-ok "waits on the blx04 broker" -- bash tt-project/t941/chain941.sh k c:<full 40-char sha>`;
   hand off `waiting` on its rc, standard-tier wake.
6. Judge `/home/smarton/fasth3/data/t941/out/c/results.jsonl`: `verdict` row with no problems and the `done` file;
   timed walls per cell against job 033 (6 s text 5.33-5.54 s, 6 s image 6.31-6.32 s) and #821 (10 s text 9.90 s,
   10 s image 11.22 s); sparse step times against 839 / 1057 / 1579 / 1894 ms; the `probe` row (two audio traces);
   `l1` rows: free L1 per stage, and whether the floor still drops 12,288 B per new Sol shape (send with `ttp note`).
7. Pass: `ttp checks --target origin/ltx-rt`, `ttp slop`, `ttp push --own --detach`, hand off `done` (the review
   lands the 6 s commit, then the 10 s commit). After each landing: `ttp note "landed: <sha> <cell>"`, reply to
   sulphur (thread f47e6425cc89b203, my note 69dda151bb200860), `bin/fasth3-gap-row`.
   Still clashing: put the margin commit back first (`git cherry-pick t941-l1-margin` under the two defaults), build
   the worktree, rerun plan c with `T941_BUILD`, and judge its speed too (S may drop a slot).

## The clash
`TT_THROW: Statically allocated circular buffers in program N clash with L1 buffers` at the first sparse step:
- job 035 (plan a, old head A, 01:50-01:53 PST): 7,296 B over, on the 6 s text clip after the 6 s image clip and
  both audio traces. Log /var/log/tt-device-broker/2026-11-28_095043_035.log line 407.
- job 041 (plan c, old head B, 02:11-02:15 PST): 128 B over, on the 10 s image clip after an 11 s dense clip and
  the 10 s text clip, no audio trace live. Log /var/log/tt-device-broker/2026-11-28_100957_041.log line 702.
Mechanism (code): ttnn/cpp/ttnn/operations/transformer/sdpa/device/sparse_ring_sdpa_program_factory.cpp:1136 sizes
the op's CBs to end 4,096 B under the lowest live L1 buffer when the program is built; the cached program is then
relaunched under whatever L1 was allocated since. Source of the growth (task 933): every SolPrepass makes 4 global
L1 semaphores per layer for each padded length, 12,288 B per Sol shape, never freed. 035 fits: 12,288 - 4,096 - 896.
933 writes the fix (one shared pool, `get_sol_gather_semaphores()` in models/tt_dit/parallel/manager.py).
My reserve fix: commit c06cffa259e (tag t941-l1-margin), the op keeps the tree's usual 5% of L1 free
(`usable_program_l1_capacity`); not built into a tested job, not for review unless 933's fix does not end the clash.

## Heads
- Branch ttp/t941-lightx2v-sol-on-by-default-one-cell-at-a on 7b1a6023041 (ltx-rt at 02:20 PST):
  c06cffa259e0136904b924f3476f31ed4b5774a9 margin (reserve), a7606be505a62642a7f53feb42b5b7e459418423 6 s default,
  9bd3ad3e75be93b61cf966a33489c7a6aedfa295 10 s default. CPU: 48 passed at the head.
- Older: A 6507e1c5a524, B 26121cf25773 (tag t941-prebase-B, the published remote head; device jobs 033-041 ran
  these); A' bff2301ff92e, B' 8953c208566c (on 720e9718b0d).
- Build of the worktree at 9bd3ad3e75b (with the margin commit): detached 02:28 PST, log state/runs/3391/build941.log,
  rc state/runs/3391/build941.rc, done marker tt-project/t941/build941.done, built commit in COMMIT.t941.
  The worktree must not change while it runs.

## Device jobs so far (blx04 broker)
- 033 plan a: timed 6 s text 5.537 / 5.334 s, 6 s image 6.324 / 6.305 s (Sol by default); failed on my driver.
- 035 plan a: 10 s over-limit clip dense as it should; then the clash above.
- 037: cancelled while queued. 041 plan c: 11 s clip dense, 10 s text Sol 22.6 s untimed, then the clash above.
- Not yet shown on the device: the `H3_SOL_ATTN=0` clip, timed 10 s clips, the two-trace probe.

## Left for a follow-up
The reference cells (`h3-fast-r2v`, 6 s and 10 s) of the 21:05 PST update: not started.
