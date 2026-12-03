# Task #1187 notes (Sulphur 3 at 50 steps: which speed defaults move the hedgehog cut)

Written 19:55 PST 2026-12-02 at the first hand-off (run 4344). Times are PST.

## Where things are

- Rule: `/home/smarton/fasth3/private/sulphur3/full-default/RULE.txt` (sha256 `027d3b83...`, in `RULE.sha256`; written
  before any job, never rewritten; copy in `tt-project/t1187/`).
- Task folder `tt-project/t1187/` (root commits 7862be51f2bf, 11bf618a4be1, 74809e610e9a, de96e9df89bb, e06f744128b5,
  743b6c5ee364): `prep1187.sh`, `run1187.sh`, `drive_t1187.py`, `chain1187.sh`, `post1187.py`, `blx04-submit.sh`,
  `measure1187.py`, `after1187.sh`, `probe1187.sh`, `default-change.patch`, `LEAVES.txt`, `COMMIT.build`.
- Data `/home/smarton/fasth3/data/t1187/` (ledger #7072), results `/home/smarton/fasth3/private/sulphur3/full-default/`
  (ledger #7073): `clips/` + `clips/index.jsonl`, `strips/`, `measure/s<seed>.json`, `TABLE-s<seed>.txt`, `stills/`,
  `tcrop/`, `pairs/`, `bg/`.
- Every arm, the seven-off reference too, is rendered on today's tip `b6a77fd244e6` (= the worktree's head). The tree
  moved since jobs 142/156 (`b6a097564b9a`): float32 start-frame encoder by default (07d96d4d2f21), a main merge
  (0a817e50a13a), dead tables removed (8b988449e157). Say so in CONCLUSION and `context_gaps`.

## Running (detached from run 4344; rc files in `tt-project/state/runs/4344/`)

| chain | label | plan | job | max jobs |
|---|---|---|---|---|
| `c1187b` | `s3.b` (the four off: AGMM accurate, QKV/FF up/SDPA hifi2) | b-s44, b-s42 | 330 | 3 |
| `c1187d` | `s3.d` (the seven off, as job 142) | d-s44, d-s42 | 331 | 2 |
| `c1187a` | `s3` (tree defaults) | a-s44, a-s42 | 332 | 2 |

Each chain: state `tt-project/t1187/<name>.state`, log `.log`, results `.results`, job ids `.ran`, final rc `.done`.
The first job that runs converts and writes the one new leaf (LEAVES.txt); it likely ends 7 and the chain resubmits.
Job cap of the task: 8 (the chains count `*.ran` together). Worst case 7 used, 1 left for arm t.

- `after1187m` = `after1187.sh measure c1187b c1187d c1187a`: once the three `.done` files exist, runs
  `measure1187.py` for seeds 44 and 42 (numbers, TABLE, stills, crops, pairs).
- `after1187s` = `after1187.sh score ...`: VBench's three quick dimensions on every new clip (`fasth3-score --local
  --list /home/smarton/fasth3/data/t1187/vb/list.txt`, logs there) and background stability
  (`/home/smarton/fasth3/data/t1187/bg/rows.jsonl`, sheets in the result folder's `bg/`). About 25-30 min after the chains.
- Wait probe: `tt-project/t1187/probe1187.sh` (0 once `after1187m` ended or a chain died without `.done`).
- Run 4362 (20:11 PST 12-02): runs 4360 and 4362 were woken minutes after their hand-offs with the probe still at 1
  (daemon.log: `wake gate: wake (fallback: Haiku gave no answer within a minute)`; the gate's model-free rule reads
  only `ttp detach --check <rc>`, lock and checks/push probes, not a script). The wait is now a detached job,
  `wait1187` (`tt-project/t1187/wait1187.sh`, root commit 693d8d6a6a54; log and rc in `tt-project/state/runs/4362/`):
  it runs the probe once a minute, prints its line and ends 0 when the probe does. The hand-off's `retry_when` is
  `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/4362/wait1187.rc`.
  Line at 20:11 PST: job 329 (task #1123) running; 330 (b), 331 (d), 332 (a) next; nothing rendered yet.

`measure1187.py 44 numbers` was checked on the three earlier clips: it gives task #1177's numbers (cuts 114/114/104;
windows 0.131/0.12, 0.126/0.115, 0.165/0.161; lowest sharpness share 0.912/0.891/0.791; fit of frame 8 0.858 x + 14.4
and 0.859 x + 14.9).

## Next steps, in order

1. `cat tt-project/t1187/c1187?.results`; check each clip's row in `clips/index.jsonl`: `noise_sha256` video/audio must
   be `3cf73970d8b8d41b`/`2661cf4b2d127018` (seed 44) and `8373e3a61427c5c3`/`349daab088c9b032` (seed 42), else the arm
   is void; `applied` must show the arm's build (b: ACCURATE pins, HiFi2; a: BALANCED pins / LoFi; d: HiFi4).
   A chain that failed: quote its job log's last 20 lines and first error line before naming a cause.
2. Read `TABLE-s44.txt`, then `stills/s44-content.jpg`, `stills/s44-d-vs-b.jpg`, `stills/s44-cut.jpg`,
   `tcrop/read/s44-*-native.jpg` and `-zoom.jpg`. Judge by RULE.txt: A = b the same as d (seed 44); C = d the same as
   main (job 163 clip). Lines 1 (content) and 5 (crops) are read; lines 1 (cut) to 4 are in the table.
   - b not the same as d: chains for `s3.bs`, `s3.bp`, `s3.bv` (plan `ex4s-10-f49-<arm>-s44`), one more switch off at a
     time, only as far as the job cap of 8 allows (keep 1 for arm t); rerun `after1187.sh measure <chains>`.
3. Seed 42: `TABLE-s42.txt`, same sheets: B = candidate the same as d. a against d is reported only.
4. Rule says change (A, B, C, D all hold): in the worktree `git apply tt-project/t1187/default-change.patch` (root
   path), re-read the policy.py comment against the results, commit (message in the way of 4e1ea29b1714: what was
   rendered, jobs, numbers, what the stem key catches, the flags that give the old defaults back
   `MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_QKV_MM_FIDELITY=lofi MINIMAX_H3_FF_UP_MM_FIDELITY=lofi
   MINIMAX_H3_SDPA_MM_FIDELITY=lofi`, seconds a forward copied from the jobs, "no timing run was made").
   The patch is now the smaller one (run 4360, root commit e3f0af790e4b): the policy.py line and comment plus two
   rows in the list's existing test, `test_sol_schedule_minimax_h3.py`
   `test_the_turbo_file_and_the_50_step_builds_are_built_without_the_pruned_speed_defaults` (where 4e1ea29b1714 put
   its rows; a new test in test_policy_minimax_h3.py would repeat it). Evidence: `/home/smarton/fasth3/data/t1187/tmp/
   cpu_test.sh $PWD models/tt_dit/tests/models/minimax_h3/test_sol_schedule_minimax_h3.py -k
   test_the_turbo_file_and_the_50_step_builds`: head 9 passed; base policy.py with the new rows 1 failed, 8 passed
   (`[/models/sulphur-3/s3.safetensors-False]`, `assert True is False`).
   Order after a change verdict: commit, ponytail lane (opus subagent), `ttp checks --target origin/ltx-rt`, and only
   then arm t: a block finding or a check fix moves the landing head, and the job cap leaves one job for arm t.
   Then `ttp checks --target origin/ltx-rt`; `prep1187.sh <landing sha>`;
   `T1187_SHA=<sha> T1187_TREE=<branch> ttp detach c1187t --idle-ok "waits on the blx04 broker" -- bash
   tt-project/t1187/chain1187.sh c1187t s3.t ex4s-10-f49-t-s44 - 2`; `after1187.sh measure c1187t`; arm t's `applied`
   must show the defaults off with no switch set, and t the same as d by the rule. Then
   land from a `-land` branch off origin/ltx-rt with only the code commit: `ttp push --detach`;
   `ttp note "landed: <sha> ..."`; one `ttp note --to sulphur`.
   Rule says no change: no landing; proposal with the pairs and the table line that missed.
5. `CONCLUSION.txt`, `TABLE.txt` (both seeds), receipts (`ttp obligation receipt o425 --milestone s3-cut-seeds ...`,
   progress or receipt for o426), cleanup: remove the new leaf
   `/home/smarton/fasth3/data/t1187/dit_cache/minimax-h3/comfy_pruned_s3_40225724328_resident_adaln` and raw frames
   (literal paths, after looking), `tp-commit --check`, result.json with `message` (it is posted to the user's chat).

## Not to forget

- Scope: plain Sulphur 3 at 50 steps only; no ErosMax/Mystic clip; no timing run (seconds a forward are copied from
  the job records); blx04 only, 600 s jobs, never 1200.
- An AI reads numbers, stills and crops; nobody watches motion unless the user plays the pairs. Say so.
- Not checked so far: no tt-metal main clip for seed 42; a LightX2V merge over `s3.safetensors` (the stem key catches
  it) is not rendered; whether sulphur serves a Sulphur 3 build was not established.
- Arm t is rendered only if the rule says change (RULE.txt): never ahead of the verdict.
- Run 4360 (12-02 19:55 to 20:10 PST) was an early wake: jobs 330 (b), 331 (d), 332 (a) were still pending behind
  other tenants' jobs 324 and 329; nothing had rendered. It read the Sulphur 3 card (page and raw README): no
  steps, sampler, shift, guidance, resolution or prompt format; only "run it like any regular MiniMax H3 model";
  no low-step file. So the base H3 full-steps recipe we run has no card setting to differ from.
