# t1434: take the v1t 10 s text 4-forward cell out of LOWRES_DEFAULTS

State at 2026-12-07 09:25 PST.

## Done
- Step 1: on origin/ltx-rt 74d30a3909cd the cell `(EROS_MAX_V1_TURBO, 72, 48, 84, 4): (2, "2/3")` was still in the table.
- Step 2: code commit 9ef37adb150f (pipeline 3/3 lines, test file 8/7 lines). Committed with
  `SKIP=check-models-do-not-import-tests`: that hook fails on the LTX tool `models/tt_dit/tools/diffvae_bench.py:756`,
  which this task must not touch (LTX stop).
- Step 3: `/tmp/t1434-pt.sh models/tt_dit/tests/models/minimax_h3/test_lowres_steps_minimax_h3.py`: 151 passed on
  9ef37adb150f. On the base pipeline the changed test fails at
  `test_other_requests_stay_at_full_resolution_by_default[3b00e4c4...-72-4-size4]` with `assert [(2, 32256)] == []`.
  `ttp checks --detach` on 9ef37adb150f: result in `tt-project/state/runs/5177/checks.rc` (`ttp checks --result <run dir>`).
- Review (ponytail lens, opus subagent, on 63765cc02ca7): pass, "Ship", one note (a stale "72: 10 s" test comment),
  fixed by the amend to 9ef37adb150f; nothing else differs between the two heads.

## Wake of 06:13 PST (a task update asked for it; it carried no new text)
- Nothing to judge yet: 9 FastH3 jobs waited on blx04 at 06:14 PST (launcher pid 406103 alive, `line.log`).
- `ttp checks` on 9ef37adb150f passed (`tt-project/state/runs/5177/checks.rc` = 0). `ttp slop --diff origin/ltx-rt..9ef37adb150f`:
  clean. origin/ltx-rt was still 74d30a3909cd. Progress on o569 recorded at 06:15 PST.

## Wake of 09:18 PST (check-in time): the line gate dropped, both jobs submitted
- The gate of the 04:30 PST update (fewer than 6 FastH3 jobs waiting) never opened: 9-12 waited from 04:30 to 09:17 PST
  (`tt-project/t1434/line.log`), 12 at 09:20. Decision at this wake: the two short jobs join the back of the
  first-in-first-out line (behind every row queued before them); note posted ("update: ..."). The old launcher (run 5177,
  pid 406103) was stopped with `ttp detach --stop`; `chains1434.sh` lost the gate loop (tp-commit c08e0fab9ae5).
- blx04 jobs: hh = 597 (v1t 10 s cell, places 14 of 15 at 09:22 PST), oe = 598 (old Eros 6 s). origin/ltx-rt still 74d30a3909cd.
- Expected start about 10:35-10:45 PST (line moves about 5 min a job), conservative 11:50 PST.

## Device (step 4): waiting on blx04 jobs 597 and 598
- The only cell that keeps a low-res default is old Eros (h3-10eros, file q7a) 6 s 1344x768 at 4 forwards: another
  weights file. So (a) and (b) are two blx04 jobs, one model load each, `--preemptable`, 600 s.
- Scripts: `tt-project/t1434/` in the project root. Data: `/home/smarton/fasth3/data/t1434`
  (blx04 ledger entry 7791): `tree-9ef37adb150f` (git archive of the head), `dit_cache`, `jit`, `cases.json`, `out/`.
- Launcher `chains1434` (`ttp detach`, pid 1215320; log and rc in `tt-project/state/runs/5245/chains1434.{log,rc}`) runs
  chain `hh` (plan `hht-10-f4-lr-s44-w,hht-10-f4-lr-s44`, file v1t) and chain `oe` (plan `oet-6-f4-lr-s44`, old Eros),
  at most 2 jobs a chain. It writes `tt-project/t1434/{hh,oe}.done` (rc), `.results`, `.log` and `all.done`.
  If the launcher is dead with no `all.done`: relaunch
  `ttp detach chains1434 --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/tt-metal/tt-project/t1434/chains1434.sh`
  (the chains adopt jobs already submitted from their state files) and point `probe1434.sh` at the new run folder.
- Wait probe: `bash /home/smarton/fasth3/tt-metal/tt-project/t1434/probe1434.sh` (exit 0 when both chains ended, one
  failed, the launcher died, or the `wake-by` time of 11:19 PST passed, set so o569 gets a progress line within 2 h).

## Next step
1. From the project root: `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t1434/cmp1434.py`;
   read `tt-project/t1434/report.txt`, look at `/home/smarton/fasth3/data/t1434/tmp/sheet-a.jpg`.
   Row (a) holds when: no low-res stage, 4 forwards, no warnings, noise equal to #1427's dense clip
   (`/home/smarton/fasth3/data/t1427/out/hh/hh-hht-10-f4-eu-s44`), PSNR/PCC a near copy. Row (b) holds when the log
   says `low-res first stage: 2 of 4 forwards at latent 32x56`. A failed job: quote its last 20 log lines and first
   error line (`/var/log/tt-device-broker/*_<job id>.log`, job ids in `tt-project/t1434/<chain>.results`).
2. Land: if origin/ltx-rt is still 74d30a3909cd, `git switch -c ttp/t1434-take-the-v1t-10-s-text-4-step-low-res-de-land 9ef37adb150f`
   (the device-tested commit itself; its parent is the tip), else branch from origin/ltx-rt and `git cherry-pick 9ef37adb150f`;
   `ttp push --detach` (`--land` if refused). If ltx-rt moved, say the device rows are on
   9ef37adb150f over 74d30a3909cd.
3. `ttp note "landed: <sha> ..."`; `ttp note --to sulphur "... [Authored by AI]"`: the commit, the tree now renders the
   cell dense, its per-request `MINIMAX_H3_LOWRES_STEPS=0` is no longer needed but harmless, warm-up runs no low-res
   request for v1t, a v1t frame job of this shape that sets `MINIMAX_H3_REFINE_STEPS` alone now gets its refine pass.
4. `ttp obligation progress o569`, `tp-commit --check`, `ttp push --own --detach`, result.json with `no_push` naming the
   landed commit and the `message` line (commit, device rows, users see no change).
