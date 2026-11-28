# t889 NOTES: review #889 of #871, land main's #66705 ALONE on ltx-rt (express; user msg 1254, decision on 1320)

State at 21:05 PST 2026-11-27 (run 3339). All times for the user in PST.
- Code review verdict: PASS, no blocking finding. Reviewed head b3470869ad54bf12b5d3ecfd0b132bae3f1c61f8 = main's
  72f1222b6c4 cherry-picked unchanged (same stable patch id 59ef4b0d0346e1b5a6fa524549b658c16cade328). Output-unchanged
  speed change, so no test fails without it (not blocking). Ponytail lane: pass (t889/ponytail.json).
- Landing head: worktree tt-project/worktrees/t889, branch ttp/t889-land-66705, 637749d9365e50e6d6606036abca19e6577b39b5
  = that commit on origin/ltx-rt 006e48b30d3. go889.sh rebases it if ltx-rt moved inside models/tt_dit only; then the
  head differs: `git -C tt-project/worktrees/t889 rev-parse HEAD`.
- Detached (run 3339): build889 (pid 773313), then chain889 = go889.sh -> chain889.sh -> blx04 broker jobs of
  run889.sh (preemptable, 600 s). Job 1: 10Eros-Max 10 s clips, one model load: dense default seeds 0, 1, 2 and Sol
  (H3_SOL_ATTN=1, tau 1.13: the op the change touches) seeds 0, 1. Job 2: the op's 13 CI device tests (ids889.txt).
- End marker tt-project/t889/chain889.done: 0 = e2e passed (out folder has `complete`); 1 = failed or no progress;
  99 = device fault stop; go:3 build failed; go:4 rebase conflict; go:5 ltx-rt moved outside models/tt_dit (rebase in
  worktrees/t889, rebuild with `ttp detach build889 --cores 16 -- bash t889/build889.sh`, relaunch go889.sh).
- Logs: state/runs/3339/chain889.log (go + chain), t889/chain889.results (job ids), t889/lint.out,
  /home/smarton/fasth3/data/t889/out_<first 11 of head>/{run.log,unit.log,gen_*.json,summary.json,*.failed}.
- The run has TTP_NO_DEVICE=1; t889/blx04-submit.sh carries no refusal for it because the spec orders this broker job
  and the device is opened only through the broker (ttp lock blx04-device + fasth3-blx04-locked-run).

## Next steps (mechanical; light tier is enough while they pass)
1. chain889.done is 0: run `bash tt-project/t889/push889.sh` in the worker run (it gates on the e2e pass, the dense
   steady step, a clean one-commit worktree and an unmoved ltx-rt, then starts `ttp push --detach`; marker in
   t889/push.marker). Exit 0: hand off `waiting`, wake_tier light, retry_when
   `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp push --result <marker>`.
   Any other exit, or chain889.done not 0: hand off `waiting` with wake_tier standard and retry_after_s 0, saying which
   exit. A failed device job: quote the last 20 lines and first error line of /var/log/tt-device-broker/*_<id>.log.
   Never a raw git push; never edit the change; no 1200 s setting; timeouts stay at 600 s or less.
2. Push landed (`ttp push --result <marker> --pushed` exits 0): run `bash tt-project/t889/report889.sh`, commit the
   run files (`tt-project/harness/bin/tp-commit "tt-project: t889 results" <tracked or new files under tt-project/t889>`;
   `tp-commit --check` lists none of t889), `ttp note` the landing with its PST time, write the final result.json.

## The final hand-off says
- status done, outcome landed, verdict pass, `pushed <sha> to ltx-rt` (the landed commit; it is #66705 alone),
  metrics.reviewed_head b3470869ad54bf12b5d3ecfd0b132bae3f1c61f8.
- The e2e numbers from report889.sh beside job 927 (#857, 006e48b30d3: steady step 1725.5 ms, wall 15.95 s). No
  speed A/B: job 927's clips are dense and the change touches only the sparse op, so gap row `pooled-cut` stays
  estimated (0.57 s a 10 s clip); fasth3-gap-row was not run. The Sol clips' times are this head only, no before.
  #871's own op timing on blx04 (its data, not a clip measurement): 13.17 -> 11.88 ms a sparse call.
- NOT part of this landing: the row-max cut 5911b3c5ec6 (ref ttp/t871-rowmax-cut); `ttp task FastH3 superseded 840`
  was not recorded (it applies when the row-max cut lands).
- Follow-up to list (for the row-max cut's own device test and review): its new test
  `test_row_max_growth[pooled]` FAILED on blx04 in #871's run (job 949): "output is 0.98924 x the reference; assert
  0.010758534963588917 < 0.01"; the output md5 3976024cd2cf27288f1961b35a970859 is the same with and without the cut
  (/home/smarton/fasth3/data/t871/ab/ids/status.txt), so the cut changes no bit there, but the test's 1% tolerance
  fails on blx04 either way; run the same scenario on the tree before #66705 or decide the tolerance.
- context_gaps: the review run was started with TTP_NO_DEVICE=1 although its spec orders a broker job.
