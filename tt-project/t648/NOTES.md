# t648 notes (resident AdaLN tables, MINIMAX_H3_ADALN_PRECOMPUTE)

Branch ttp/t648-redesign-fasth3-s-h3-adaln-table-speed-u, worktree tt-project/worktrees/t648, head d88df9bc4f2
(design commit) on c06bef22682 (#647's commit, for the release/recapture repro). Not pushed.

Running (detached, run 2528): build648 (release build, ionice -c3), then chain648.sh:
gate on build648.rc == 0 and cpu648.sh (host tests by exact id, log t648/cpu648.log), then broker jobs one at a time:
repro-on, turbo-on, turbo-off, eros-on, eros-off (3 seeds 0,1,2 per arm in one pipeline, test_t648_drive.py),
then compare648.py -> t648/compare648.txt. Results per unit: t648/chain648.results; data /home/smarton/fasth3/data/t648/out_<cell>_<arm>.
Wake: ttp detach --check state/runs/2528/chain648.rc.

Next: read compare648.txt (verdicts + denoise breakdown lines; speed = turbo seed 0 gen after the warm gen, on vs off).
Decide the default (adaln_precompute_enabled in adaln_schedule_minimax_h3.py, currently "1").
Then rebase onto newest origin/ltx-rt (should hold #645 and #647; drop c06bef22682 if #647 landed), incremental build
if C++ changed, cpu648.sh, CHAIN_MODES=e2e-on CHAIN_ROUND=final chain648.sh (unmodified test_turbo_end_to_end), ttp checks,
ttp push --own-branch --detach. result.json needs `message` for chat c3897f6 and o54 receipt.

## Job sizing redo (run 2550, 2026-11-13 14:55 PST; coordinator update 14:40 PST)
- blx04's broker kills any job at MAX_TIMEOUT_SEC 1500 s. turbo-on job 637 (and #647's 649) ran ~1566 s and were killed
  busy; after 649 chip 13 was lost, the broker power-cycled and blx04 rebooted 14:15 PST. chain648 (run 2545) stopped.
- Where 637's time went (log timestamps): model load+convert ~9.5 min (no TT_DIT_CACHE_DIR), denoise warm ~2.5 min,
  VAE decode canvas warm 3:49 (93 canvases), audio decode length warm ~11 min (12 x ~61 s), then still warming at the kill.
- Now: run648.sh sets TT_DIT_CACHE_DIR=data/t648/dit_cache/<turbo|eros> (shared by both arms: the AdaLN tables are
  runtime buffers, not Parameters), MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 (decode warms only compile programs; same in
  both arms), budget 1380 s; cells split by seed (part a: seed 0, part b: seeds 1,2). Submits are normal jobs, -t 1500.
- chain648.sh stops the whole chain, no retry, if our job's broker log or a later broker row shows a chip off the bus,
  a failed post-job verify/reset or a power-cycle (marker chain648.safety_stop). Relaunched as CHAIN_ROUND=r2.
- Applies to #647 too: its e2e job needs the same cache + decode-warm skip (job 649 was still on the audio warm at 1500 s).

## Round r3 (run 2564, 2026-11-13 16:30 PST; coordinator update 16:06/16:10 PST)
- origin/ltx-rt moved to 34e6943a5b7 (sulphur's H3 4x8 audio trace fix). Rebased d88df9bc4f2 alone onto it, without #647's
  c06bef22682: new head d37966fe021 (clean rebase; tag archive/t648-pre-rebase-d88df9b keeps the old one). Tree gains
  #645's conv3d C++ (7e3e32abbc7), so build648 reruns (incremental, ccache).
- Stopped chain648r2 (run 2554) with `ttp detach --stop`; cancelled its queued job 689 (old head, never started) with
  `tt-device-mcp kill 689`: its only use would have been filling dit_cache, and turbo's was already written by 683.
- Job 683 (turbo-off-a, old head) self-timed-out at the 1380 s budget (rc 124), no chip fault. Where its time went
  (log timestamps): queue wait 23:30-23:36; DiT/text/audio/VAE convert + cache write 23:37-23:54 (cold
  dit_cache/turbo, now written); denoise warm 1.5 min; then 'Warming prompt encoder keyframe layouts' (28, cold JIT)
  still compiling at the kill. With the turbo cache and the JIT from 683, the next turbo job skips ~15 min.
- DiT code is unchanged by the rebase, so dit_cache/turbo (and JIT data/t648/jit) are reused as is.
- 10Eros: the drive now warms at 9 steps (was 3): beta7_fix1's PDD heads go striped after a step-count change inside
  one process (sulphur note 04d324b7c7dfacee); sulphur serves 9 steps, one count per process.
- h3-release-trace is now `release-on` (test_t648_release): eros pipeline, tables on, gen seed 0, release_traces(),
  same gen again; must match. #647's audio repro test left with c06bef22682.
- cpu648.sh drops #647's four audio-capture tests (not on this head).
- chain648.sh: retries once when the first try self-timed-out (cold cache fill), else as before. Units: turbo-off-a
  turbo-on-a turbo-off-b turbo-on-b eros-off-a eros-on-a eros-off-b eros-on-b release-on e2e-on.
- Driver: chain648r3 (t648/r3.sh); done marker t648/chain648.done; results t648/chain648.results; compare t648/compare648.txt.
- CPU tests at d37966fe021: 2 of test_trace_release_minimax_h3.py failed with AttributeError
  '_prepared_audio_ccl': 34e6943a5b7 added that Vocoder attribute and our #636 test's object.__new__ fake lacked it
  (an ltx-rt regression, not the AdaLN change). Fixed in a separate test commit 47b6cd287ae (the fake carries one prepared
  entry; asserts re-capture keeps it, full release drops it). cpu648: 14 passed. Chain relaunched as chain648r3b
  (run 2564, BUILD_RC=t648/build648.r3.rc, CHAIN_ROUND=r3); device head 47b6cd287ae.

## r4 (2026-11-13 19:35-19:50 PST)
- chain648r3c stopped (eros moot on 47b6cd287ae: test traces audio with warmup off; 48aa8e0d444 fixes it).
- Rebased onto origin/ltx-rt 48aa8e0d444 as d5fb872bf6e; 17 CPU tests pass. chain648r4 (run 2588) launched.
- eros-off-a: blx04 job 723 on d5fb872bf6e, rc 0, seed 0 mp4 md5 5c59595653df001607288383ba3cdb08.
- Coordinator 19:45: base on #650's e5ee8fa1625 (review #656, lands first). Rebased in place between units as
  649f52ce79a (T648_COMMIT updated); diff vs d5fb872bf6e is only pipeline_ltx.py, pipeline_ltx_distilled.py and
  test_ltx_dit_trace_reload.py, none imported by H3 code, so job 723 pairs with the later eros-on-a. 17 CPU tests pass
  on 649f52ce79a (cpu648.r4b.log). Remaining units run on 649f52ce79a.

## r4 result (2026-11-13 20:30 PST) — chain648r4 rc 0, head 649f52ce79a on ltx-rt e5ee8fa1625
- eros-on-a 725, eros-off-b 726, eros-on-b 727, release-on 729, e2e-on 731: all rc 0 on blx04.
- compare648.txt: turbo s0/s1/s2 and eros s0/s1/s2 bit-identical on vs off; release video+audio bit-identical; e2e pass.
  (compare648.py fix: the release block sat after sys.exit and never ran; e2e verdict added.)
- e2e-on mp4 (tables on by default, seed 0): out_e2e_on/home/h3_turbo_artifacts/fl2va_turbo_1344x768_5s_4fwd.mp4,
  md5 1a2d1a3fbea8389cce37bb9e5ac9f9b1 (= turbo s0 on/off); still ..._t3s.png.
- Speed (#636's one check, turbo seed 0 warm gen): steady 1032 ms/step on vs 1058 off (3.1 s vs 3.2 s over 3 steps).
- ttp checks: 4 passed on 649f52ce79a (run 2598 checks.log). Default on: adaln_schedule_minimax_h3.py:56.
