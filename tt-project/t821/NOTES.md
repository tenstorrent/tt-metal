# t821 state at 23:00 PST 11-27 (run 3352). This block replaces everything below.

- Handed off `done` for the independent review at head 68f6f0cb4f26 (pushed; contains origin/ltx-rt 006e48b30d37 and
  901b3b059a6a, the 3-dense-step 10Eros-Max preset of user msg #1392). Ponytail lane, 220 CPU tests and
  `ttp checks --target origin/ltx-rt` passed on this head in run 3335 (`state/runs/3335/`; ponytail.json copied to
  `state/runs/3352/`).
- blx04 job 973 (`run821.sh unit2`) failed at collection: `python_env` has no
  `diffusers.models.transformers.transformer_minimax_h3`, which `test_transformer_minimax_h3.py` imports. No test ran.
- Rerun beside the review: detached chain `chain821d` (run 3352; `tt-project/t821/chain821d.sh`, key `unit3`, mode
  `unit` = the Sol pre-pass device tests only). Result row: `tt-project/t821/chain821d.results`; log
  /home/smarton/fasth3/data/t821/out/unit3/run.last.log; pass marker /home/smarton/fasth3/data/t821/out/unit3/ok.
  A `failed` row there is a finding against c22cd30b852: fix on the branch, new ponytail lane, rerun the chain.
  Relaunch after a reboot, unchanged (chainlib adopts the job):
  `ttp detach chain821d --idle-ok "waits on the blx04 broker" -- bash tt-project/t821/chain821d.sh`.
- Not this task's: the LightX2V default-on and the sulphur note (#941); `lightx2v-default-6s.patch` is its head start.
- Verdict, rows, sheet: unchanged from the block below.

# t821 state at 21:50 PST 11-27 (run 3335). This block replaces everything below.

- Scope (coordinator update 20:35 PST): this task finishes only the review hand-off of the switch branch. The
  LightX2V default-on is task #941's; nothing here builds or lands a default, scores, or runs a device job for it.
- Branch `ttp/t821-lightx2v-sol-d2-10-s-rows-and-vbench-ver`, head 68f6f0cb4f26 = #929's head 2ddd6135864 + three
  review-fix commits (7babc36576b, c22cd30b852, 68f6f0cb4f26); pushed. Ponytail lane passes there
  (`state/runs/3335/ponytail.json`), 220 CPU tests pass, `ttp checks --target origin/ltx-rt` passes.
- Verdict: all 8 VBench rows at 10 s are within spread (rows file
  /home/smarton/fasth3/data/t772/vb/vbench_lightx2v_f243.d2.txt, written 21:45 PST); with the 6 s rows, the look and
  audio, LightX2V `d2` passes at both lengths. Rows and text: tt-project/t772/RESULTS.md "Task 821", last subsection;
  the chat answer: tt-project/t821/message-draft.md.
- Device check of c22cd30b852's device code: chain `chain821c2` (run 3335, `chain821c.sh` with
  `t821/blx04-submit.sh`), blx04 job 973, `run821.sh unit2`, log /home/smarton/fasth3/data/t821/out/unit2/run.log,
  chain results tt-project/t821/chain821c.results. Pass = `/home/smarton/fasth3/data/t821/out/unit2/ok` exists.
  Next step, model-free: `tt-project/t821/handoff973.sh` (the waiting hand-off's on_pass_cmd) records the job's
  result in RESULTS.md, fills tt-project/t821/message-draft.md from message-draft.tmpl.md and writes the done
  hand-off with /home/smarton/fasth3/data/t821/mkresult3335.py. It exits 1 with the first error line and the last
  20 log lines if the job did not pass: then fix on the branch, new ponytail lane, rerun the chain.
- Head start for #941: tt-project/t821/lightx2v-default-6s.patch (applies on 68f6f0cb4f26; not on a branch).

# t821 state at 20:00 PST 11-27 (run 3320, the task's last run: budget used up). This block replaces "Next" below.

- Handed to the independent review: branch head 421b7614fb9 (no default-on). `ttp checks --target origin/ltx-rt`
  passed (recorded, run 3213).
- Held: default-on commit 125ca19e051, local tag `t821-default-on-held` (model-wide for LightX2V, no length key).
- Scoring: drivers vb243loc (run 3213), vb243m2, vb243m3 (run 3274); 12 of 20 motion logs at 19:56 PST. Resume if
  they were stopped: `ttp detach <name> --cores 2 -- /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-score
  --local --list /home/smarton/fasth3/data/t821/vb/list.motion` (scored clips are skipped).
- Left for the `continue:` follow-up: when all 20 logs in `/home/smarton/fasth3/data/t821/vb/motion/` have a `VB `
  line, run `tt-project/t821/finish821.sh`, read the two motion rows of
  `/home/smarton/fasth3/data/t772/vb/vbench_lightx2v_f243.d2.txt`; pass: cherry-pick 125ca19e051 on a branch from
  origin/ltx-rt, tests by exact id, review; RESULTS, the chat answer, the sulphur reply (f47e6425cc89b203).
- Not built: a 6 s-only default (see RESULTS "20:00 PST 11-27").

# Task 821 notes: state at 18:10 PST 11-27 (run 3274)

## Where it stands
- Branch `ttp/t821-lightx2v-sol-d2-10-s-rows-and-vbench-ver`, head 421b7614fb9 (passed `ttp checks --target
  origin/ltx-rt` in run 3213, about 2 min). `ttp/t772-sol-land`'s four commits are in it and are reviewed with it.
- Default-on commit 125ca19e051 (LightX2V only, keyed by the LoRA file stem; `H3_SOL_ATTN=0` off) is host-tested and
  held in the scratch worktree /home/smarton/fasth3/data/t821/head0 (its parent is 421b7614fb9).
- Verdict parts in and passing: 6 s VBench (8 rows within spread), the look (20 pairs), audio by itself, and at 10 s
  the three fast VBench dimensions (6 rows within spread, 5 seeds). Missing: motion_smoothness at 10 s (2 rows).
- The exabox scoring was given up (coordinator update 17:57 PST): driver vb243x821 stopped, jobs 242262 and 242130
  cancelled at 18:02 PST before they started. Do not use exabox for this.
- motion_smoothness of the 20 ten-second clips runs on blx04 on 3 scoring places: detached drivers `vb243loc`
  (run 3213), `vb243m2` and `vb243m3` (run 3274), all `fasth3-score --local --list`; logs in
  /home/smarton/fasth3/data/t821/vb/motion/. Never start, stop or time out a scoring process by hand. A clip missing
  after the drivers ended: `ttp detach <name> --cores 2 -- /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-score --local --list /home/smarton/fasth3/data/t821/vb/list.motion` (it resumes).
- Wait: `tt-project/t821/wait821b.sh` (all 20 motion scores, or the three drivers ended, or 21:00 PST). On pass
  `tt-project/t821/finish821.sh` writes /home/smarton/fasth3/data/t772/vb/vbench_lightx2v_f243.d2.txt and rebuilds the
  sheet page (log /home/smarton/fasth3/data/t821/finish821.log). The wake runs it by hand first: it is not an
  on_pass_cmd (run 3288: the daemon takes an on_pass_cmd only if it writes the done hand-off itself, and this wake judges).
- Device rows are all read and written into tt-project/t772/RESULTS.md "Task 821" (#822 before/after, the two preset
  clips bit-identical to the #828 sheet clips, unit job 908 passed, traced job 902 refused by the pipeline).
- User order o167 (msg #1281): each cut lands as soon as it passes, no ask to the user. Its first item (the
  4-forward quality verdict at 10 s) is 10Eros-Max at 4 forwards: another task's, not this one.

## Next (one wake, standard)
1. `cat /home/smarton/fasth3/data/t772/vb/vbench_lightx2v_f243.d2.txt`: 8 rows, n=5 each. Rule: VBench not worse than
   dense (a row "within spread" or better passes; a row marked lower is read against its seed spread and reported,
   never called a drop), plus the look and audio (both passed).
2. Pass: in the worktree `git merge --ff-only 125ca19e051` (same sha, no hook), then `ttp checks --target
   origin/ltx-rt`. Not passed: no code change; report the rows that decide it; the default stays open or dense by
   the rule, with the rows.
3. Add the two motion rows and the verdict to tt-project/t772/RESULTS.md "Task 821" and to the message
   (tt-project/t821/message-draft.md is the chat answer; fill the lines marked TODO-MOTION); tp-commit.
4. `ttp note --reply f47e6425cc89b203 "<LightX2V outcome only> [Authored by AI]"` to sulphur.
5. `git worktree remove /home/smarton/fasth3/data/t821/head0` and `git worktree remove --force
   /home/smarton/fasth3/data/t821/base`; `ttp push --own --detach`; `ttp obligation receipt o100 "..."` and
   `ttp obligation progress o93 "..."`; result.json for the independent review (it lands on ltx-rt after one standard
   e2e through the blx04 broker on the exact landing head).
6. Hand-off must name: the four non-blocking review items (Sol state stays allocated after switch-off or adapter
   swap: follow-up with a device test; `SolPrepass.prepare` private-constants mode only device tests use; dense_steps=0
   warm-up runs two sparse forwards; the route program's unused compile arg 6); `ttp slop` did not finish 3 times;
   the default-on change as a followups entry (cells, settings, off switch); the after-denoise swing follow-up; how to
   read the device rows (job 893 "failed" on two wrong driver checks, rows whole; job 902 refused by the pipeline).
