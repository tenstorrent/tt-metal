# task 1443: old Eros with the card's two-pass recipe on blx04

Times are PST. Nothing lands on ltx-rt (`no_push`), nothing changes on a serving box, nothing goes to sulphur.

## Wind-down, 11:30 PST 2026-12-07 (run 5276): the task is closed

The user dropped old Eros at about 10:45 PST 12-07 (message id 3805, verbatim: "we can forget about old eros. it's
blurry and shimmery."). No old Eros render, read or job starts from here. Everything below this section is history.

- Jobs: blx04 job 612 (Job 1, label P) was already in line at the drop; it ran 10:59-11:04 PST and ended on its own
  (completed, exit 0, "3 clips kept under P"). Nothing was left to withdraw: no job of this task was running or
  queued at 11:20 PST (broker status), chain `c1443a` and the rows step `r1443a` had both ended (rc 0, 11:04 and
  11:11 PST), no process of this task was alive. Job 2, Job 3 and Job L (the latent split) are cancelled: never
  submitted.
- Not read or judged in this run: the job's clips, `renders.jsonl`, the 2pL `.error`, the sheets, pairs and rows.
  `judge1443.py` ended on `KeyError: 'name'` (tools/luma.jsonl) at 11:11 PST; it is left as it is.
- Data: `/home/smarton/fasth3/data/t1443` (12 G by `du`: the reflink copy of tree 74d30a3909cd, kernel and weight
  caches, raw frames) removed by its literal path; ledger entry 7845 on blx04 closed. Task 1424's and task 1431's own
  copies of tree 74d30a3909cd and task 1140's build (e73131f2687c, `worktrees/t1140-land`) were not touched.
- Stays on record: `/home/smarton/fasth3/private/blur-olderos/twopass/` (`RULE.txt`, the addendum, and `t1443/`
  with `table.txt`, `rows.jsonl`, `head.jsonl`, sheets, pairs and the exported clips of Job 1). No verdict was
  drawn from them.

## State at 10:15 PST 2026-12-07 (run 5247)

- Rule: `/home/smarton/fasth3/private/blur-olderos/twopass/RULE.txt` (09:35 PST, read-only, sha256 beside it) and the
  dated addendum `RULE-addendum-2026-12-07.txt` (10:15 PST, before any two-pass device frame). Lines T1-T7 unchanged.
- Rig: commit 5b737ee5311c (`blx04-submit.sh`, `drive_t1443.py`, `run1443.sh`, `chain1443.sh`, `post1443.sh`).
  Tree 74d30a3909cd at `/home/smarton/fasth3/data/t1443/tree-74d30a3909cd`, build e73131f2687c (the tree and build of
  task 1424's S clips, blx04 job 461, so S is not rendered again at 4 s).
- Job 1: chain `j1` (detached as `c1443a`, pid in `j1.pid`; log `tt-project/state/runs/5247/c1443a.log`, rc file
  `tt-project/state/runs/5247/c1443a.rc`; the chain's own files `j1.log`, `j1.state`, `j1.results`, `j1.ran`,
  `j1.done`). blx04 job 612, submitted 10:01 PST, 8th in line at 10:12 PST. Label P (one model load, upscaler loaded),
  plan `ex4-4-2pE-s44, ex4-4-2pE-s42, ex4-4-2pE-s43, ex4-4-2pL-s44`. Output: `/home/smarton/fasth3/data/t1443/out/P/`.
- Data: `/home/smarton/fasth3/data/t1443` (ledger entry 7845 on blx04, undo `rm -rf`, expires 3 d).

- After the chain: `after-j1.sh`, detached as `r1443a` (log `tt-project/state/runs/5247/r1443a.log`, rc file
  `tt-project/state/runs/5247/r1443a.rc`): waits for `j1.done`, then runs `rows1443.sh` through fasth3-cpu. The wake
  reads its log, then the sheets and pairs, then `judge.txt` (step 2 below is then already done).

## What the job's result means

- `out/P/done`: the plan ran to its end (failed arms listed in it). `out/P/stopped`: SIGTERM or the job's time ran
  out; the chain submits one more job that resumes (clips with a `.json` are skipped).
- Arm 2pL (LCM) is expected to be refused by the tree: `pipeline_minimax_h3.py` raises "the LCM step has no form for
  a model that takes step endpoints or has PDD heads: use the Euler sampler" on a PDD file such as q7a. The driver
  writes `P-ex4-4-2pL-s44.error` and a record with `error` in `renders.jsonl`. That is cell `2pL-4s`'s finding.
- Arm 2pE: each record carries `lowres_forwards`, `lowres_latent`, `upscale_log`, `refine_pdd_nodes_ran`, `warnings`,
  `render_s`, `step_s`. If the tree cannot run the recipe on this shape it logs
  `low-res first stage does not run for ... ; one pass at full size`: a finding, not an error.
- Same seed, not the same noise: the two-pass recipe draws its start noise at the small size. Say so beside every row.

## Seen while testing the tools (clips that existed before this task)

- Head measure (task 1324's, window 240,328,224,208): S seed 44 rises 24 px or more by frame 2 (the 24 px search
  stops at its edge), D 0. The authors' CPU card two-pass clip of task 1417 ducks its head in frames 2-5: D 24 px
  (edge), 37 px at the 48 px search, then rises. So the head dip is in the card's recipe on the authors' code.
- Frame-difference sheet: S's background (sign text, shelf edge, camera, leaves, poster) lights up in every frame;
  the CPU card clip's background stays dark, only the hedgehog and the rabbit move.
- `judge1443.py` keys: bgkept.py, swim.py and first.py name a clip by its file name (checked on task 1424's files).

## Changed for order o569 / message id 3774 (coordinator's update, 09:57 PST)

- `chain1443.sh` submits nothing while a job whose command names `flash` waits in blx04's line (rc 75, retried by
  chainlib every 60 s).
- At most one job of this task in line: one chain, one job at a time; Job 2 is queued only after Job 1's read.
- Background rows (sign and leaves on still pixels, difference videos) count as much as sharpness in the read;
  first.py's "static text / leaves" row is given beside T2 (addendum, point 1).

## Next steps (the wake)

1. `tail -c 1500 tt-project/t1443/j1.log; cat tt-project/t1443/j1.done`; read `out/P/renders.jsonl` (cut the lines),
   the 2pL `.error`, and the job log's low-res / upscale / refine lines. A failed job: its last 20 log lines and its
   first error line before any cause is named.
2. `tt-project/harness/bin/fasth3-cpu bash tt-project/t1443/rows1443.sh` (detached if it takes over 5 min): exports,
   pairs with difference videos, fur sheets (S | arm | authors' CPU card | TT Console), head sheets, diff sheets,
   then rows, `table.txt`, `judge.txt` in `/home/smarton/fasth3/private/blur-olderos/twopass/t1443/`.
3. Looks first (sheets and pairs), then the rows; judge T1-T6; post `ROWS olderos twopass <arm>` notes.
4. Job 2 (10 s, one model load): `tt-project/t1443/chain1443.sh j2 P <plan> <optional plan> 1` detached as in Job 1,
   plan `ex4-10-srv-s43,ex4-10-srv-s44,ex4-10-2pE-s43,ex4-10-2pE-s44` (the first clip of each arm is the warm-up),
   optional `ex4-10-2pEh-s44` if T5 missed. Check that the driver knows the `srv` arm and the 10 s shape first
   (`run1443.sh P check`). Seconds from the job's own log: per-step x steps + stages = whole clip, residue named,
   beside 9.54 s as served.
5. Job 3 only if an arm holds T1-T6. At most 3 jobs in all (the chain's CAP).
