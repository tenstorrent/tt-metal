# t428 — LTX-2.3 8+3 e2e A/B on blx01 (standard test, unmodified)

Pinned commits:
- main  = 3ba039aee20b946489dd863e5f04f808d072f8a9 (origin/main, 2026-10-11)
- t48   = 1c5a2127400ecf94c95c5dcf5f35e9307efa9ebf (origin/ttp/t48-ltx25-integrated)
- PR 60209 head = 2981ef5d2a9a41394689f68197d90e6ddea711c4 (ttp/ltx23-main-pr, draft; not touched)

Test: models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py::test_pipeline_distilled.
- main and PR have the same file (md5 0ee93e51893115bf7d2c8ad53c0abe10), id 4x8sp1tp0nl2_ring_is_fsdp0;
  warm table = gen #2 (third PERFORMANCE box, pure replay).
- t48 has its own file (md5 d9a26aaf32952f1190b8be9ab97939c6), id bh_4x8sp1tp0_ring; warm table = gen #1 (replay).
  So each arm runs its own copy, unmodified.

Why one arm per broker job: warm main arm took ~311 s process wall in #305; two arms ~620 s > 600 s cap.
So A then B run as back-to-back jobs (-t 480 each, step limit 400 s), at blx01's current clock (900 MHz clamp).

No existing blx01 build matches any arm (>=47 host files differ), so all three are fresh lean builds under
/var/tmp/fasth3/t428/{main,t48,pr}, each with its own JIT cache jit-<arm>. Disk: /var/tmp/fasth3 was 429G of the
450G cap, so the PR tree is built only after pair 1, after deleting the t48 tree and jit-t48 (setup428.sh pair2).

Files: setup428.sh (blx01 builds, ionice/nice), run428.sh (job script, lint-clean, stall watchdog 240 s),
env428.yaml, specs/*.txt, chain428.sh (g15blx02 driver: builds, then submits each spec via t288/blx01-submit.sh).

## Progress
- 2026-10-12 06:38 UTC: setup pair1 started on blx01 (log /var/tmp/fasth3/t428/setup-pair1.log).
- chain428.sh started detached on g15blx02 (run 1587, name t428-chain-pair1b):
  setup:pair1 fill-main fill-t48 A1-main B1-t48. Log: tt-project/t428/chain.log; run logs: t428/logs/<spec>_job<N>.log.
- First chain attempt (06:38-06:39 UTC) was stopped by me: its ssh launch line held the session open. Fixed with
  `ssh -n` and `cd; ...&`; the build it started kept running (no duplicate).

- Chain pair1b (run 1587) died with the host reboot (2026-10-12 ~08:06 UTC). Setup pair1 had finished 06:51 UTC (rc 0);
  no device job was ever submitted: every submit was refused by device-lint (setsid re-exec in run428.sh, and
  /var/tmp/fasth3 at 453 GB > 450 cap) or waited behind another smarton job. Its log: t428/chain-pair1b.log.
- 2026-10-12 08:1x UTC (run 1614): removed the setsid _INNER block from run428.sh (pytest runs in the background
  under timeout --foreground -k 10; the 240 s stall watchdog TERMs that timeout pid). Deleted t428/{main,t48}/.cpmcache
  (build-only, 6.8 GB; t420/b, t421/b run without one): /var/tmp/fasth3 447 GB. setup428.sh now drops .cpmcache after
  each build, and pair2 checks the cap at 446 GB after removing the t48 tree. Lint passes for all four pair-1 specs.
- Chain pair1c (run 1614, `ttp detach t428-chain-pair1c`): fill-main fill-t48 A1-main B1-t48.
  fill-main = blx01 job 884, submitted 08:11:55 UTC.
- Pair 2 caveat: PR 60209 head 2981ef5d2a9 is based on main 14565689d1e (merge-base), not on 3ba039aee20, so pair 2's
  B also lacks/has main changes between those commits. Say so in the report.
- fill-main job 884 (08:13:27-08:19:01 UTC): broker status 'hung' (exit 130, "no output for 300s"). Not a device hang:
  run428.sh sent pytest output only to run.log, so the broker saw no stdout during the JIT compile (log shows kernels
  compiling until 08:18:42). Broker's post-job fabric check 885 then failed (08:18:45 UTC) and the device went HELD
  (degraded), job 888 hold; the live LTX worker's jobs 881-883 ran fine just before. Fix (run 1620): pytest output goes
  to stdout via tee as well; du stderr silenced (it printed a vanishing file in another task's cache). Lint passes.
- Chain pair1d (run 1620, `ttp detach t428-chain-pair1d`): fill-main fill-t48 A1-main B1-t48, queued behind smarton
  jobs 886/887 (other FastH3 tasks) and the broker's recovery.

## Next step
When chain.log ends with T428_CHAIN_DONE: if 0, write the pair-1 report (tables verbatim, B/A ratios), then start
`ttp detach t428-chain-pair2 -- bash t428/chain428.sh setup:pair2 fill-pr A2-main B2-pr`.
If non-zero: read the failing job's log in t428/logs (last 20 lines, first error line) before deciding.
- fill-main job 892 (08:31:55-08:41:12 UTC, 559 s): pytest-timeout 540 s hit right after the warmup finished (s1, upsample,
  s2, VAE decode 32 s, eager audio decode 178 s of first-time program builds; warm audio decode is 0.37 s per t305).
  Weights load from the state dict (TT_DIT_CACHE_DIR unset, ~150 s). No drop, no hang. The chain should have retried once
  but exited 1 (old set +e/if form); fixed to `run $N || rc=$?` and retry only on rc 124 or 'from pytest-timeout'.
  Judgment: no second main fill. The warmup covered every stage, so main's JIT cache is filled; the timed gen #2 table is a
  pure replay either way.
- Chain pair1e (run 1635, `ttp detach t428-chain-pair1e`): fill-t48 A1-main B1-t48, behind #435's job 894.
- Pair 1 DONE (chain pair1e, rc 0): A1-main job 903 (319 s), B1-t48 job 905 (304 s), both 900 MHz clamp.
  Warm totals 8.12 s (main) vs 7.18 s (t48), B/A 0.884. Report: t428/report/pair1.md (tables verbatim, ratios, notes).
  fill-t48 took jobs 897 and 899. Chain log copy: t428/chain-pair1e.log.
- PR 60209 head still 2981ef5d2a9 and draft (checked 09:48 UTC).
- Chain pair2 (run 1648, `ttp detach t428-chain-pair2`, started 09:49 UTC): setup:pair2 (removes t48 tree + jit-t48,
  builds pr) fill-pr A2-main B2-pr. Same chain.log (appended).

## Next step (pair 2)
When chain.log ends with a second T428_CHAIN_DONE: if 0, write report/pair2.md like pair1.md (pr test id is
4x8sp1tp0nl2_ring_is_fsdp0, warm table = gen #2, third box), commit logs, then delete /var/tmp/fasth3/t428/{main,pr}
trees and jit caches on blx01 (keep out_* and logs). If non-zero: read the failing job log first.
- Pair 2 DONE (chain pair2, rc 0): fill-pr jobs 910 (pytest-timeout 540 s in warmup, expected) and 925; A2-main job 930
  (319.6 s), B2-pr job 933 (319.7 s), both 900 MHz clamp, same test file (md5 0ee93e51) and prompts.
  Warm totals 8.08 s (main) vs 7.86 s (PR 60209), B/A 0.973; stage 2 0.95, others within noise (main 903 vs 930: 8.12/8.08).
  Report: t428/report/pair2.md. PR 60209 still draft at 2981ef5d2a9.
- Cleanup (run 1650): removed /var/tmp/fasth3/t428/{main,pr,jit-main,jit-pr,tmp} on blx01 and pruned their worktree entries
  in /var/tmp/fasth3/t48. Kept out_* dirs, scripts and setup logs (417 MB). Task complete.
