# t647 notes (H3 traced audio decode after release_traces, ltx-rt)
- Fix: worktree t647 commit c06bef22682 on origin/ltx-rt 151ed6936f7 (vocoder_ltx.py forward_device_BTC eager prep pass; manager.py ping_pong_frees).
- Driver: tt-project/t647/drive647.sh (submodules, build, collect, chain647.sh: blx04 jobs repro then e2e, compare647.py).
- Launched as `ttp detach drive647 --cores 32 -- bash tt-project/t647/drive647.sh` (run 2519); done marker t647/drive647.done.
- Next: read t647/chain647.results + compare647.txt, view data/t647/out_e2e/home/h3_turbo_artifacts/*_t3s.png, hand off.
## Run 2525 (2026-11-13 11:00 PST)
- Build rc 0; ttp checks 4/4 passed on c06bef22682 (state/runs/2519/checks.log).
- Chain submits were refused by device-lint (no du footprint check in run647.sh); fixed in afc602795a9, lint passes; chain retries every 5 min (40 tries).
## Run 2551 (2026-11-13 14:55 PST): job sizing after the 1500 s broker limit (for #648 too)
- blx04's broker has a hard job limit, MAX_TIMEOUT_SEC 1500 (/opt/tt-device-broker/autoupdate.sh:600). Preemptable jobs past it get SIGTERM
  with the device busy. That happened to 637 (#648) and 649 (#647); after 649 the reset lost chip 13 and blx04 rebooted at 14:15 PST.
- Where job 649's 1566 s went (from log timestamps only, no profiling): queue-to-start ~7 min is not in it; model load and convert about
  8 min (transformer read 169 s + convert 116 s, text encoder 59 s, audio decoder 73 s, vision 10 s); then 'Warming audio decode lengths'
  took about 61 s per length, 11 of 12 done when killed, with 5018 kernel compiles. The JIT cache (data/t647/jit) was cold for this
  build tree. The same e2e on a warm cache (#636 job 537, 0 compiles) warmed the 12 lengths in 69 s and ran 984 s in total.
- The cause is a cold JIT cache, not the test. Job 649's compiles are kept in data/t647/jit: JIT writes are atomic renames with
  .fulldephash sidecars, so a killed job leaves no half-built kernel that looks valid.
- Changes: blx04-submit.sh submits normal jobs (no --preemptable) and refuses -t over 1500; spec TIMEOUT=1500. run647.sh ends the
  job itself by T647_BUDGET=1200 s (pytest-timeout at budget-15 s, so fixture teardown closes the mesh). A self-timeout on a cold
  cache is retried by the chain (up to 3 tries); each try adds its compiles to the cache. After every job, chain647.sh waits 420 s (649's chip loss was logged 3m14s after it ended)
  and reads the broker's job log. A chip off the bus, a failed reset or a power-cycle stops the chain, with no retry.
- For #648: give each cell's run script a self-ending budget of 1200 s, drop --preemptable, -t 1500, keep one TT_METAL_CACHE per
  tree across jobs, and run a cold tree's first cell knowing it may self-time-out once while it fills the cache.
- Relaunch: `ttp detach chain647r2 -- env CHAIN_MODES=e2e CHAIN_ROUND=r2 bash tt-project/t647/chain647.sh` (repro job 618 passed
  already). Done marker t647/chain647.done.
## Run 2565 (2026-11-13 16:05-16:45 PST): ltx-rt moved to 34e6943a5b7 (sulphur's H3 4x8 audio trace fix)
- Stopped chain647r2 (run 2556) with `ttp detach --stop`. Its job 677 (on c06bef22682) had self-ended at 1200 s, exit 124, with no chip fault.
- Overlap check, from the code and CPU tests rather than a device job: on 34e6943a5b7 the failure is a Python raise, not a device effect.
  release_trace() clears Vocoder._prepared_audio_ccl, and a traced forward_device_BTC with no preparation raises 'audio CCL is not
  prepared ... warm before capture'. Sulphur's own test_release_invalidates_preparation asserts exactly that. ltx-server's
  _h3_guard_audio_trace still calls release_traces() and then decodes traced, so sulphur's case still fails, now cleanly.
  c06bef22682 (archived as tag archive/t647-c06bef2-on-151ed69) no longer applies; the fix is rewritten for the new design.
- New head 48aa8e0d444 on e3c042599ed (#648's 47b6cd287ae test-fake fix, taken as is so the two branches don't conflict):
  - Vocoder.forward_device_BTC: a traced call with no preparation and no live audio trace runs the eager warm itself first, on a
    copy of its input. With another trace live it still raises, since no eager decode may run under a live trace.
  - MiniMaxH3Pipeline.warmup: SKIP_DECODE_WARM=1 keeps the audio length warm when audio is traced. Without it, the 4x8 preset
    failed at its first capture on 34e6943a5b7. That also hits #648's cells; the coordinator was told by ttp note.
- CPU: test_h3_audio_ccl_preparation.py, test_ltx_audio_trace_control.py and test_trace_release_minimax_h3.py: 46 passed.
  3 of the new tests fail without the fix.
- Device: repro test rewritten as the guard path (untraced refs at 5 s and 4 s, release, traced capture and replay at each).
  The e2e cell reuses a hardlinked copy of #648's turbo weight cache and its JIT kernels, with SKIP_DECODE_WARM=1. -t is 1400.
- Relaunch: `ttp detach chain647r3 -- env CHAIN_MODES='repro e2e' CHAIN_ROUND=r3 bash tt-project/t647/chain647.sh`.

## Round r3 result (2026-11-13 17:45 PST)
- Head 48aa8e0d444 (on e3c042599ed = #648's 47b6cd287ae test fix, on ltx-rt 34e6943a5b7). ttp checks passed (run 2565).
- h3-release-audio-repro: blx04 job 692, exit 0, 1 passed (test_traced_audio_decode_after_release[blackhole-4x8_audio_trace]). Capture and replay after release_traces, at 5 s and a new 4 s length: all bit-identical to the untraced decode.
- h3-turbo-e2e-default: blx04 job 699, exit 0, test_turbo_end_to_end[blackhole-4x8-5s] passed. mp4 md5 1a2d1a3fbea8389cce37bb9e5ac9f9b1, bit-identical to #636's 151ed6936f7 run. Still: data/t647/out_e2e/home/h3_turbo_artifacts/fl2va_turbo_1344x768_5s_4fwd_t3s.png.
- Both post-job health gates: all 32 chips healthy, no reset needed. No device fault.
