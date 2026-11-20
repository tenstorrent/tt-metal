# t702: 10Eros H3 ring-attention QK/PV matmul fidelity flag, with a same-seed A/B

Order o80, user #796. Branch `ttp/t702-10eros-h3-ring-attention-qk-pv-matmuls-a` from origin/ltx-rt ba46fbe2627.

## State (2026-11-20 02:05 PST)

- Code: commit f54355e39aa adds `sdpa_matmul_fidelity()` (`MINIMAX_H3_SDPA_MM_FIDELITY`: lofi, hifi2, hifi3, hifi4;
  unset keeps today's HiFi2 kernels) to `attention_minimax_h3.py` and ports
  `test_sdpa_mm_fidelity_minimax_h3.py` from ttp/t473 (nothing on ltx-rt tests the flag). Default unchanged.
- Build: done, rc 0 (`build702.done`), `COMMIT` = f54355e39aa. origin/ltx-rt was still ba46fbe2627 at 01:55 PST.
- CPU tests: 9 passed (the three tests of the new file by exact id; log state/runs/2732/out/clip-2.log). Run them with
  `TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools LD_LIBRARY_PATH=$W/build_Release/lib` or the root's ttnn loads.
- `ttp checks --detach` started on f54355e39aa in run 2732 (`checks.rc`, `checks.out`); `ttp slop --diff` runs
  detached there too (`slop702.log`).
- Staged on blx06 (change ledger #5604); an import check there built an SDPAProgramConfig with LoFi.
- Device A/B: on blx06's broker, not blx04 (it serves users and reboots about 07:00 PST; update of 02:00 PST).
- Chain launched 02:01 PST: `ttp detach chain702` in run 2732 (`state/runs/2732/chain702.rc`). Its first submit met
  the broker's own post-job reset gate (after sulphur's job 737) and retries every 300 s.

## Device A/B design

- One arm per broker job (`run702.sh <job>`), `-t 600`, preemptable, the job ends itself by 540 s. Profiler off.
- Jobs: `cold` (flag unset, warm clips only: fills this tree's kernel cache), `hifi2` (flag unset), `lofi`
  (flag `lofi`), `hifi2x` (flag `hifi2`: drift check and proof that the explicit value equals unset).
- Each arm, in one process: t2v warm clip, t2v ex1/ex2 x seeds 0-2, fl2v warm clip, fl2v ex1/ex2 x seeds 0-2.
  Setup as sulphur serves 10Eros H3 (same as t697): 4x8 ring mesh, t2va, yuv420, 243 frames 1344x768, 5-point
  grid, dense ladder, the served env. Cases ex1 and ex2 come from sulphur's `ltx_cases` (prompts through
  `prompt_for(c, "h3-10eros", mode)`, first and last frames from `deploy/monitor/mode_matrix_inputs/`), staged in
  `/home/smarton/fasth3/data/t702/cases/`. The reference sheet is only for ref2v (the other worker): out of scope.
- Weights cache: t697's own on blx06 (`data/t697/dit_cache/eros`). Kernel cache: `data/t702/jit`.
- The chain (`chain702.sh`, state `chain702.state`, results `chain702.results`, marker `chain702.done`) runs
  cold, then hifi2, lofi, hifi2x on one boot of blx06 (a reboot between arms starts one more round), stops at a
  chip drop (exit 40), then runs `cmp702.sh` on blx06 (CPU only) and fetches `data/t702/cmp/` to blx04.
- `cmp702.py` writes `cmp/table.txt` and `cmp/cmp.json` (ms per step from the pipeline's denoise breakdown line,
  clip wall, PSNR and PCC against the hifi2 arm per case and seed), `cmp/stills/<clip>_{hifi2,lofi,side}.png`
  (frame 72 = t 3 s) and `cmp/videos/<arm>/<clip>.mp4`. Raw frames stay on blx06 in `data/t702/out_<arm>/`.
- The breakdown line has no per-op time, so the ring op's ms per call is not reported.

## Next step

1. When `chain702.done` exists (0 = all arms and the compare ran): read `chain702.results` and
   `/home/smarton/fasth3/data/t702/cmp/table.txt` (job ids are in `chain702.state`).
   Exit 20: cold never completed; 21/22: an arm never completed; 23: blx06 rebooted twice; 30: compare failed
   (`cmp702.log`); 40: chip drop, stop device work. If the chain died with blx04's reboot, relaunch the same
   `ttp detach chain702 --idle-ok "waits on the blx06 broker" -- bash tt-project/t702/chain702.sh`: it adopts.
2. Check the A/B is valid: the lofi log says `-> MathFidelity.LoFi`, no lofi clip is byte-identical to hifi2, and
   hifi2x equals hifi2 (else report the drift floor).
3. PSNR under 40 dB anywhere: view `cmp/stills/<clip>_side.png` and judge; say whether VBench on 5 seeds is needed.
4. `git fetch origin ltx-rt`; rebase if it moved. Read `checks.rc` and `slop702.log`. Hand off (no `ttp push`):
   verdict, per-seed table, ms per step of both arms, broker job ids, stills, video paths, follow-ups.

## 2026-11-20 03:55 PST, from #704: jobs 756 and 760 failed on driver faults, fixed
- Cause and fix: `tt-project/t704/NOTES.md`. The driver now installs sulphur's audio trace guard
  (`h3_serving_guard.py` here) right after `create_pipeline`, and the warm-clip room check asks for 150 s.
- The chain was not relaunched: its driver never ended and `hifi2.1.3` (job 764) runs the fixed driver.
- A valid arm's log has `[t702] audio trace guard installed` and `PERF|audio_trace_*` lines.

## 2026-11-20 05:15 PST: A/B finished, verdict "needs VBench" (run 2745). The 'Next step' list above is done.

- Valid arms, all on blx06 boot fa945b2e, 32 chips after each: hifi2 = job 764, lofi = job 770, hifi2x = job 782.
  The lofi log says `-> MathFidelity.LoFi`; 0 of 12 lofi clips equal hifi2 byte for byte; all 12 hifi2x clips do.
- Speed (median of 6 saved clips per mode): t2v 2258 -> 1901 ms/step (-358, -15.8%), clip 11.27 -> 9.84 s;
  fl2v 2676 -> 2256 ms/step (-421, -15.7%), clip 14.58 -> 13.08 s. hifi2x drift: +4 ms/step.
  More than #700's 0.95 s bound. No per-op time in the breakdown; 358 ms / 50 ring calls = about 7.2 ms per call.
- Quality against hifi2: PSNR 14.1-23.8 dB, PCC 0.64-0.94 on all 12 clips; audio PCC 0.14-0.70. Table:
  `/home/smarton/fasth3/data/t702/cmp/table.txt`. Stills and time sheets (`cmp/stills/`, `cmp/sheets/`) of 5 clips
  viewed: LoFi is a different sample of the same scene, with no blur, noise, blocking or colour fault seen.
  fl2v first and last frames agree between arms at 37.7-40.3 dB (`cmp/framepsnr/`), so the given frames hold.
- Verdict: needs VBench on 5 seeds (and a listen to the audio) before any default change. Not run here: the
  `vbench` package is on neither box's python_env (weights are in `~/.cache/vbench` on blx04; `t444/vb444.py`
  is the per-clip CPU script), and seeds 3-4 need two more device jobs.
- origin/ltx-rt still ba46fbe2627 at 05:00 PST: no rebase. Head f54355e39aa, default HiFi2, not pushed.
- `ttp checks` on the head fails in `ltx-unit-tests.sh`: 63 tests of `tests/unit/test_ltx_audio_trace_control.py`
  and `test_ltx_euler_tail.py` (NameError `_TRACED_WRAPPERS` / `weakref`). Same on base ba46fbe2627 and on #701:
  ltx-rt commit ae97d320939 added `_TRACED_WRAPPERS` to `utils/tracing.py`, and these tests exec slices of that
  file in a stub namespace that lacks it. Not from this change. `ltx-ref-tests.sh` alone: 127 passed
  (`state/runs/2745/ref702.log`). The 9 flag tests pass. Slop scan: nothing counted.
- The same `mesh_partition ... already shards dim 0` error-level log line appears once in every arm's log
  (hifi2 too): not from the flag.
