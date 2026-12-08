# t1511: lazy rescale in the dense ring SDPA kernel (notes)

## Step 1: when the sparse kernel skips the rescale (sparse_ring_streaming.hpp)
- S2 reduces each member's row max of the K piece. The step rescales (S3 alpha exp + S4 `salad_correct_fused`) only if some
  initialised row's max grew by more than `kLazyThrRaw = 16 ln2 / scale` raw logit units (growth compared as bf16 bits,
  signed int16 compare against `kLazyThrBits`). Otherwise the stored max stays and S5 subtracts it.
- Error it allows: the exp input (score - stored max) * scale is <= 16 ln2, so P <= 2^16. The fast exp saturates 0.72
  above its max, so S5 lowers LREG13 by 256 * kExpOctaves (28): P is scaled by exactly 2^-28 (cancelled at normalisation,
  exact in bf16/fp32), saturation moves to 28 ln2 + 0.72. A rescale rounds the Float32 slots to bf16 (16-bit DEST), so the
  threshold makes rescales rare (a row's first steps). No other error: lazy steps are mathematically exact.
- The growth value is read with `read_tile_value` after a PACK_DONE semaphore + `tensix_sync` (one pack->unpack sync a step).

## Step 2: why the dense port is not a switch inside the kernel (compute_streaming.hpp, 59c3debd2a7d)
1. Decision point. Dense Phase 1 pipelines per q_subblock: Q@KT(i) overlaps exp(i-1). The max reduce (`reduce_c_row_group`)
   and the exp are per q_subblock; the exp needs the final max. A per-step flag needs a pack->unpack sync after each
   q_subblock's max (inside the overlap), or a Q-chunk-wide max pass before any exp (loses the overlap).
2. What the rescale step is. `salad_correct_row` = `salad_correct_fused`: prev.out * alpha (bcast cols) L1-accumulated onto
   cur.out (where the V matmul packed this chunk), prev.sum * alpha onto cur.sum, then `pop_front(prev.out)`. A lazy skip
   saves only the multiply; the prev.out + cur.out pass stays unless the V matmul accumulates straight onto prev.out.
   The sparse kernel can skip the whole pass because P@V accumulates onto the running out slots; the dense kernel
   ping-pongs prev/cur CBs (`std::swap(prev, cur)` at the end of each K chunk, prev.out consumed row by row).
3. Granularity. Max/exp: qkt_subblock_h rows. Correction: qktv_h rows (V row group). Mixed lazy/non-lazy groups would leave
   out in two CBs, so the skip is only free when the decision is Q-chunk-wide (swap skipped, V matmul packs onto prev.out,
   cur.sum accumulates onto prev.sum). That changes the CB reserve/push contract of out_cb/prev.out/cur.out/sum for every
   caller (sdpa_standard_v2, sdpa_ring_v2, sdpa_inner_loop_step x2) and the first-iteration path.
4. Exp constant. Dense Phase 1 and Phase 2 both call `exp_packthread_tile_init`; the LREG13 shift must be applied after
   each init on the PACK thread, in lazy mode only (switch off = bit-equal).
5. Real-input CPU numerics need real Q/K/V dumps of the Flash forward; none is on disk (data/ has only embeddings and
   profile dirs). The op's CPU-side numerics is a bf16 emulation of the algorithm; it equals the sparse kernel's argument
   (lazy steps exact, rescale rounds to bf16) and was not run here.

## Status
Nothing built, nothing on a device, nothing landed. Estimated work for a correct port: CB-contract change in the dense
kernel (point 3), a per-Q-chunk growth sync (point 1), JIT iteration on blx04 (hangs likely), then the picture rows.
Gain bound (task 1501): 0.65 s (10 s clip), 1.4 s (15 s clip); the real gain is below it by the prev+cur combine pass
and the sync, not measurable without the kernel.

## Run 5632 (12-08): design settled, dump jobs prepared
Coordinator update 09:24 EST: go; every other caller of the dense op stays byte-for-byte (a parameter only the Flash dense
path sets); numerics first on real Q/K/V at 10 s and 15 s; timing pairs on blx04 only; no exabox job.

### Facts found
- Flash dense runs `ttnn.transformer.ring_joint_scaled_dot_product_attention` (attention_minimax_h3.py ~862, `elif self.use_ring`),
  kernel compute/ring_joint_sdpa.cpp -> `sdpa_ring_v2` -> `sdpa_inner_loop_step` (compute_streaming.hpp 905-1641).
- Kernel defines are set in ring_joint_sdpa_program_factory.cpp 2467-2508 from program_config fields (one line each, e.g.
  SDPA_MIN_BLOCKED_PACK_TILES at 2490): the switch = one program_config field + one define line, set only by Flash dense.
- Kernel text is tight: task 1501 hit "Program size (75872) too large for kernel config buffer (70688)" with profile marks;
  the small 9-tile SDPA call has 3,744 B of room. The lazy code must be compiled in only under the define.

### Design: speculate + redo (keeps the Phase 1 exp/matmul overlap)
- Lazy mode, K chunk after the first: Phase 1 exps subtract prev.max (stored max) with LREG13 lowered by 256*28 (the sparse
  kernel's shift, set after the Phase 1 `exp_packthread_tile_init<true, scale_fp32, InputClamping::None>()`); row sums go
  to cur.sum as today; `reduce_c_row_group` still writes cur.max = max(prev.max, chunk max).
- After the last q_subblock max: d = cur.max - prev.max into cb_exp_max_diff, PACK_DONE rendezvous, column-max reduce to
  one tile, PACK_DONE post + tensix_sync + poll + invalidate_l1_cache on UNPACK, `read_tile_value`, signed int16 compare
  with kLazyThrBits (code of sparse_ring_streaming.hpp S2b, 600-790, copied as is; threshold kept: task 767).
- Lazy confirmed: drain exps against prev.max; V matmul L1-accumulates onto prev.out in place; cur.sum folded onto
  prev.sum; cur.max dropped; no swap, no salad_correct_row, no sub_exp_first_col_blocks.
- Growth above the threshold: pop the speculative cb_qkt_im and cur.max tiles, rerun Phase 1 against cur.max, then
  today's Phase 2 (rescale). Loop shape `for (bool spec = lazy && !is_first_iter;; spec = false) {...}`.
- First K chunk: exps against cur.max with the shifted constant, so the whole state is scaled 2^-28 (cancels in out/sum).
- The Phase 2 init at L1472 (`exp_packthread_tile_init<EXP_APPROX_MODE>()`, alpha) stays unshifted.
- Still to verify in code before building: accumulator CB page counts in ring_joint_sdpa_program_factory.cpp (in-place
  L1 accumulation onto prev.out needs wr_ptr handling as sparse's `sdpa_pack_tile_ooo`/`cb_push_back_hold_wr_ptr`),
  cb_exp_max_diff capacity >= Sq_chunk_t, how sdpa_ring_v2 (2082-2834; step call 2665-2728, swap 2741) passes
  save_out_cb/save_max_cb, mirror_cb dual-write and reduce_trigger/overlap_first_half state on a redo.

### Dump jobs (first step of the continue order)
- Drivers here: run1511.sh, drive_flash1511.py (hook under T1511_DUMP_DIR only), prep1511.sh, blx04-submit.sh (template
  copy, names only), chain1511a.sh (one job a cell through chain_job, 600 s preemptable, at most 2 jobs),
  chain1511ab.sh (10 s cell, then 15 s cell). Tree copy /home/smarton/fasth3/data/t1511/tree-59c3debd2a7d over task
  1442's build.
- Dumps: /home/smarton/fasth3/data/t1511/dump (10 s, ex4s-n243-f6-e-s44) and dump15 (15 s, ex4s-n362-f6-e-s44):
  f{1,4}_b{00,23,46}/{q,k,v,out}_r0c{0..7}.pt (bf16, first 2 local heads, the 8 ring devices) + meta.json (program
  config, chunk sizes, logical_n, kernel config); DONE.json at the end. RESULT.txt / RESULT15.txt end with `CHAIN1511A DONE`.
- Next step once the dumps are there: CPU bf16 emulation of exact against lazy (through fasth3-cpu): max and mean error of
  the op output, share of K-chunk steps over the threshold (redo rate); stop if the error is above what the sparse rule gives.

### Results of run 5632 (12-08, to 10:30 EST)
- Dumps done: blx04 broker job 133 (10 s, ex4s-n243-f6-e-s44) and job 137 (15 s, ex4s-n362-f6-e-s44), both exit 0, 6 dump
  folders each, clip kept (chain1511a.results, chain1511b.results; RESULT.txt / RESULT15.txt in /home/smarton/fasth3/data/t1511).
- Kernel facts for the emulation: K order a device sees = own K, then ring +1, -1, +2, -2 ... (ring_id_sequencer.hpp 44-80);
  chunks past logical_n skipped, the boundary chunk masked; Q chunk 256 tokens, K chunk 512; every CB bf16 (streaming
  runs only with fp32 dest accumulation off, factory 1904).
- CPU numerics (emul1511.py through fasth3-cpu; Q devices 0 and 3, 2 of 14 local heads, forwards 1 and 4, blocks 0, 23, 46;
  tables numerics-10s.md, numerics-15s.md; error = mean abs error / mean abs reference):

  | | 10 s | 15 s |
  |---|---|---|
  | lazy against exact: error / max abs / 1-PCC | 0.85 % / 8 / 6.4e-5 | 1.0 % / 10 / 9.7e-5 |
  | exact against float64 | 2.60 % | 2.56 % |
  | lazy against float64 | 2.60 % | 2.55 % |
  | emulated exact against the device's out | 3.7 % | 3.2 % |
  | device's out against float64 | 4.2 % | 3.7 % |
  | redo steps (growth over 16 ln2 / scale) | 61 of 21744 (0.28 %) | 34 of 21408 (0.16 %) |
  | growth over 28 ln2 / scale | 0 | 1 (a redo step) |

  Read: lazy is as close to float64 as today's exact path; the lazy-exact difference is about a third of the op's own bf16
  error. Redo steps are rare and nearly all in the Q device's own K (first ring iteration, first 31 K steps), so
  speculate + redo pays: the stop check on the CPU error does not fire. Limits: the emulation is not bit-exact against
  the device (rounding assumed nearest per tile, HiFi2 multiplier and fast exp not modelled; `--exp fast` gave 1.04 % on
  one folder); 2 of 14 heads.
- Host-side switch written, NOT built yet (code commit on this branch): `lazy_rescale` (bool, default false) on
  SDPAProgramConfig (sdpa_config.hpp), nanobind argument + property + repr, `SDPA_LAZY_RESCALE=1` appended to the compute
  kernel's defines only (ring_joint_sdpa_program_factory.cpp ~3405), and attention_minimax_h3.py sets it on the dense ring
  config only under MINIMAX_H3_DENSE_LAZY_RESCALE=1 (default off). The program hash covers the whole program_config
  (ring_joint_sdpa_device_operation.cpp 1301, 1351). The kernel does not read the define yet.
- Code points verified for the kernel body (compute_streaming.hpp = CS, sdpa_streaming_common.hpp = SC, factory = PF):
  accumulator CBs are bf16 and exactly one chunk deep (PF 2599-2606: qk_im Sq x Sk, out_im_A/B Sq x vDHt, max/sum/
  exp_max_diff Sq_chunk_t), so pop + reserve returns to the same memory and prev.out can take L1-accumulating packs at
  absolute offsets without a pop; K^T is popped at CS 1224-1228 (a redo must come before it); in ring mode Q is popped by
  the caller (CS 2756-2760); the provided mask is popped per subblock (CS 1133, 1143), the lightweight mask stays fronted;
  with reduce_trigger PACK posts UNPACK_MATH_DONE (CS 1110-1112) and FPU_SFPU (CS 1191-1193): a redo reruns the reduce with
  the same trigger or passes trigger=false; cur.sum restarts by itself (global_col_base == 0 overwrites, CS 340-429); the
  caller pops prev.max / prev.sum (CS 2732-2735) and swaps (CS 2741): a lazy chunk skips these and pops only cur.max;
  with several Q per core the state goes through cb_out / cb_sum_out / cb_max_out (CS 2578-2589) and prev is the staging
  CBs after a restore (CS 2389-2397): no lazy on K0 after a restore; salad_correct_fused is SC 292-366; the sparse
  kernel's in-place pattern is SP 154-211, 954-972, 1241-1253; its growth sync is SP 752-764; LREG13 shift SP 877-887.

### Exact next step
1. Build the tree with the host-side switch: `ttp detach build1511 --cores 8 -- tt-project/harness/bin/fasth3-build --tree <code commit>`
   (check `fasth3-build --key <head>` first), then one Flash dense run with the switch off: clip byte-equal to task 1488's.
2. Kernel body in compute_streaming.hpp under `#ifdef SDPA_LAZY_RESCALE` (design above; lay the .hpp over the build as
   prep1511.sh does), check the kernel text size, unit test by exact id, then the blx04 timing pair (stop under 0.1 s a
   clip at both lengths), the picture-lines rule file with sha256 before any clip, picture rows, landing.

### The host-side switch is not committed: a pre-commit hook fails on a file this task may not touch
`git commit` of the 4 code files fails at hook `check-models-do-not-import-tests`: "models/tt_dit/tools/diffvae_bench.py:756:
from tests.scripts.common import ..." (an LTX file, the same line is in 59c3debd2a7d; the hook scans all of models/ when a
models/ file is staged). I did not skip the hook and did not edit the LTX file (LTX stop). The change is in the worktree
(4 files modified) and saved as tt-project/t1511/host-switch.patch (`git apply` on 59c3debd2a7d). Where "code commit" is
written above, read: this patch. The coordinator decides how commits under models/ pass this hook.

### State at the hand-off of run 5632 (10:32 EST) — this replaces the two sections above where they differ
- Code commit 38050129ed12: the 3 C++ files of the switch (sdpa_config.hpp, transformer_nanobind.cpp,
  ring_joint_sdpa_program_factory.cpp). The hook only runs when a models/*.py file is staged, so this commit passed.
- Not committed: the Python switch in attention_minimax_h3.py (modified in the worktree; host-switch.patch now holds
  only this file, `git apply` on 38050129ed12). Its commit hits the hook above; needed only for the landing commit
  (device runs take the worktree's Python over the build).
- Tree build of 38050129ed12 started detached at 10:31 EST: `fasth3-build --tree 38050129ed12`, 8 jobs, nice 19;
  log and rc: /home/smarton/fasth3/tt-metal/tt-project/state/runs/5632/build1511.{log,rc};
  result /home/smarton/fasth3/data/builds/38050129ed12 (last log line `BUILD <path> key=... built`).
- Next: when the build is there, (1) one Flash dense 10 s run on it with the switch off, clip hash equal to task 1488's
  (run1511.sh compares it; point its tree at the new build as prep1511.sh does); (2) the kernel body under
  `#ifdef SDPA_LAZY_RESCALE` in compute_streaming.hpp; then the steps of "Exact next step" above.

### State at run 5695, 3rd compaction (settled kernel-body design; no kernel edit yet, no device job yet)
Build of 38050129ed12 is done (rc 0, switch off by default). Kernel body, all under `#ifdef SDPA_LAZY_RESCALE` in compute_streaming.hpp:
- Global 2^-28 shift: LREG13 loaded after the init at line 997 (exp_c = 32500.818359375f - 256*28), alpha exps (sub_exp_first_col_blocks,
  init at line 1472) stay unshifted; assumed that init reloads LREG13 (NOT verified: check first on CPU reading / first device run).
- Phase 1 speculates: exps against prev.max (not cur.max). Q-chunk-wide growth test: cur.max vs prev.max compared to kLazyThrRaw
  (bf16 bits as signed int16), scratch cb_exp_max_diff (capacity Sq_chunk_t), PACK_DONE + tensix_sync + invalidate_l1_cache +
  read_tile_value so all 3 TRISCs take the same branch (copy of sparse_ring_streaming.hpp 705-769, 877-887).
- Accept: V matmul accumulates in place onto prev.out (L1 acc; CB is exactly one Q chunk so wr_ptr==rd_ptr), sum folded onto prev.sum
  (sub_exp variant with l1_acc always on to prev.sum). Reject: redo Phase 1 against cur.max, then exact Phase 2 (today's path).
- Step returns bool; caller skips the swap and pops only cur.max when lazy accepted; lazy gated by caller's `lazy_ok`
  (not first K chunk, no sink, not FIFO/staging cases); static_assert(!use_attention_sink) under the define.
- Risks: LREG13 reload; hangs on first JIT; kernel text budget (task 1501: 75872 > 70688 once); qktv_first_group_reads_inplace_row /
  PACK_DONE rendezvous vs in-place accumulate; kt_inplace_v branch.
- Hand back with this design if the body or the first device job does not hold (coordinator 10:06 EST note).
- Next: (1) queue switch-off Flash 10 s hash-equality job on build 38050129ed12 (cheap); (2) write body; (3) CPU/JIT compile + text size;
  (4) timing pair 10 s/15 s; (5) picture rule file (sha256) before any clip is opened.

### State at run 5695 (08:40 PST): kernel body written, first device test queued behind sulphur's hold
- Commit f5a25be70de7: the lazy kernel body in compute_streaming.hpp under #ifdef SDPA_LAZY_RESCALE (written by a subagent; +295/-109 lines
  incl. clang-format; agent says the token stream is identical to HEAD~ with the define absent; NOT compiled, NOT run). Subagent's report:
  step returns bool + lazy_ok arg; LREG13 shift after the approx init (ring mode only); both exp inits reload LREG13 (ckernel_sfpu_exp.h),
  so alpha exps are unshifted; decision block with the sparse kernel's threshold; reject with q_num_subblocks>1 pops cb_qkt_im and cur.max and
  `goto lazy_redo`; accept: V into prev.out via L1 acc, cur.sum folded into prev.sum, `return lazy_accept`; caller `continue`s on accept (no swap/pops);
  lazy_ok = !use_l1_state_fifo && !(restore_from_staging && KV_chunks_processed == 1). Risks: kernel text size untested, rendezvous, unused alpha init runs on accept.
- The python switch (host-switch.patch) is still uncommitted (hook).
- Device test: tt-project/t1511/test_lazy_ring_sdpa.py (lazy on/off on the same inputs; shapes flash_q320_k384 and sq1_q32_k128; data accept / reject; PCC>=0.999).
  Build copy (reflink of 38050129ed12 with the new hpp): /home/smarton/fasth3/data/t1511/lazybuild-f5a25be70de7. Job script run-lazytest.sh (writes
  <out>/rc and test.log; out dir data/t1511/out/lazytest1); spec-lazytest.txt; submit-lazytest.sh (writes submit-lazytest.job with job=<id>).
- Submit refused: sulphur's hold on blx04 (/home/smarton/sulphur/ltx-server/tt-project/state/holds/blx04-chat.test-hold, expires epoch 1796751726 = 09:42 PST).
  The wait probe: hold file gone or expired; on_pass_cmd = submit-lazytest.sh.
- Next after the test passes: Flash dense 10 s switch-off hash-equality job + timing pair on/off (needs run script pointing at a build copy; the
  python tree needs host-switch.patch applied); picture rule file with sha256 before any clip is opened.

### Run 5754 (13:14 EST 12-08): hold over, lazy device test submitted
- blx04 job 188 (lazytest-t1511), queued at position 6; out dir /home/smarton/fasth3/data/t1511/out/lazytest1 (rc, test.log).
- Next: read test.log (compile / kernel text size / hang / PCC accept+reject cases). If it passes: Flash dense 10 s switch-off hash job, timing pair, picture rule file (sha256) first, rows, landing. If compile or size fails: fix in compute_streaming.hpp or hand back with the design.

### Run 5767 (18:45 PST 12-08): job 188 passed; timing chain submitted
- Job 188 (lazy ring SDPA unit test, Blackhole 4x8): rc 0, 4 passed. Reject paths bit-equal to exact; accept paths PCC >= 0.9995. Log: data/t1511/out/lazytest1/test.log.
- Picture rule file written BEFORE any clip was opened: /home/smarton/fasth3/private/flash/RULE-add-1511.txt, sha256 a1109b3606cc0f364b364b4b7c9e327e5c3a1d2685b1af772da2fc3a0d020abf (RULE-add-1511.txt.sha256).
- Timing job script run1511t.sh (labels lzoff* / lzon*; switch env MINIMAX_H3_DENSE_LAZY_RESCALE=1 only on lzon*); driver drive_flash1511t.py (copy of t1488's);
  python tree data/t1511/tree-lazy-59c3debd2a7d (tree-59c3debd2a7d + host-switch.patch); build copy data/t1511/lazybuild-f5a25be70de7; jit dir data/t1511/jit-timing (cold first job).
- device-lint passes (`device-lint.sh g15blx04 --timeout 600 --cold 300 t1511 bash run1511t.sh ...`).
- Chain: chain1511tt.sh (-> chain1511t.sh per arm) detached as `chain1511tt`; arms lzoff10a, lzon10a, lzoff10b, lzon10b, each plan
  wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,ex4s-n243-f6-e-s42,ex4s-n243-f6-e-s43. First job: 199 (lzoff10a). Results: data/t1511/out/<label>/, RESULT-tt.txt, chain1511t-<label>.results.
- Next: (1) OFF frame hashes must equal t1488 flashon10c (s44 0b9816e08261, s42 ea6afa8780b1, s43 4c6fc2d1e94c); (2) fasth3_ab.py table with per-forward/set-up split, gain >= 0.1 s a clip
  or stop with nothing landed; (3) 15 s pair (n362) with same chains; (4) qual1511.sh picture rows (copy of qual1488.sh); (5) landing steps (host-switch.patch commit blocked by hook check-models-do-not-import-tests).

### Run 5784 (14:30 EST 12-08): switch-off arm read (job 199), switch-on arm in line (job 208), 15 s pair started (job 209)
- lzoff10a = blx04 job 199, rc 0, 5 clips kept (data/t1511/out/lzoff10a/results.jsonl). Lazy build, switch OFF, Flash dense first + last, 10 s 1344x768, 6 forwards:
  frames sha256 s44 0b9816e08261, s42 ea6afa8780b1, s43 4c6fc2d1e94c = task 1488's flashon10c cell: switch off is byte-equal to today at 10 s.
  call_s 15.384 / 15.108 / 15.035; steady forwards 2.21-2.24 s (mean 2.22); first step end 2.93 / 2.59 / 2.55 s; warm-up clip 286.6 s (cold JIT, untimed).
- lzon10a = blx04 job 208 (submitted 11:22 PST, 7th in line at 14:27 EST). FIRST run of the lazy kernel inside a real Flash forward (risks: hang, kernel text size, picture).
  chain1511tt (pid 111405, run 5767) then submits lzoff10b, lzon10b by itself.
- 15 s pair started as a second chain: `ttp detach chain1511tt15` (pid 836897; rc file state/runs/5784/chain1511tt15.rc), arms lzoff15a, lzon15a, plan
  wex4s-n362-f6-e-s44,ex4s-n362-f6-e-s44,ex4s-n362-f6-e-s42,ex4s-n362-f6-e-s43. First job 209 (lzoff15a). fasth3-blx04-locked-run allows 3 jobs of one task in line (TASK_CAP).
  lzoff15a must give task 1488's flashon15 hashes: s44 8adfa694a674, s42 102b98c86283, s43 121f169a4ec9 (1488: 4.40-4.44 s a forward, call 28.9-29.4 s).
- If lzon10a fails or hangs: stop chain1511tt15 (pid 836897) and chain1511tt (pid 111405) by pid before more switch-on jobs go in; quote the last 20 log lines
  (out/lzon10a/run.log, /var/log/tt-device-broker/*_208.log) and the first error line.
- Next on wake (chain1511t-lzon10a.done exists): (1) rc and hashes of lzon10a (on != off expected; PCC of frames against off); (2) table off vs on:
  seconds a forward, set-up, call (fasth3_ab.py table; off = 2.22 s a forward, 15.04-15.38 s a call); bucket check against task 1501 (114.7 ms a forward at 10 s);
  (3) qual1511.sh picture rows for the 10 s pair, crops and x8 difference videos first, against RULE-add-1511.txt; (4) 15 s pair the same way;
  (5) stop check: under 0.1 s a clip at both lengths -> post rows, land nothing; (6) landing steps as listed in run 5767's notes.

## Run 5799 (from 15:00 EST 12-08)

10 s pair read (Flash dense first + last, 1344x768, 6 forwards, blx04, lazy build f5a25be70de7):
- off = job 199 (lzoff10a): call 15.384 / 15.108 / 15.035 s (s44/s42/s43), forwards 2.21-2.24 s; hashes = task 1488's.
- on = job 208 (lzon10a): rc 0, call 15.244 / 14.947 / 14.955 s, forwards 2.197-2.21 s; hashes b4178295a4bb / b00f44f6f441 /
  d167de78a2b9.
- Table (`table1511.py` + `fasth3_ab.py table`, 2 steady clips an arm): off clip 15.07 s, forwards 13.37 s, 2230 ms a
  forward, set-up 0.07; on 14.95 s, 13.23 s, 2205 ms, set-up 0.09. Gain 0.12-0.13 s a clip (16-26 ms a forward clip by clip,
  warm clips included). Host load1 41-47 (off) and 34-37 (on). Forwards drift up 20-30 ms inside a job in both arms.
- Bucket check: `fasth3-reconcile bucket "rescale: salad_correct_row + sub_exp_first_col_blocks" 2.44 47 25 ...` exits 1:
  114.7 ms a forward (task 1501, with marks) against 25 ms saved, gap 89.7 ms. Not settled by a measure. By reading the
  kernel (compute_streaming.hpp 1268-1335) the accept path is not free: per K chunk and Q chunk it does a sub + pack of the
  max tiles, a PACK_DONE rendezvous, a column-max reduce + pack, a second rendezvous, tensix_sync + read_tile_value and
  the sum fold; and task 1501's marks each wait for the math unit to drain, so its rescale bucket also held the tail of the
  V matmul, which stays. Redo steps are 0.16-0.28 % in the emulation (about 2 ms a forward if the device matches).
  What settles it: task 1496's marks (patch1496.py) on the lazy kernel, one 10 s profile job.
15 s off = job 209 (lzoff15a): hashes 8adfa694a674 / 102b98c86283 / 121f169a4ec9 = task 1488's (switch off byte-equal
at 15 s too); call 29.261 / 29.039 / 29.155 s, forwards 4.40-4.44 s, load1 27-30.
In the broker line at 15:04 EST: job 215 (lzoff10b, 5th), job 217 (lzon15a, 7th); lzon10b not yet submitted (chain1511tt,
pid 111405); chain1511tt15 pid 836897.
Picture rows 10 s: `qual1511.sh lzon10a lzoff10a` detached (run 5799, qual1511-10a.rc); output
/home/smarton/fasth3/data/t1511/post/lzon10a-vs-lzoff10a/, table /home/smarton/fasth3/private/flash/timings/QUAL-lzon10a-vs-lzoff10a.txt.
The script's difference videos are frame-to-frame per arm; the rule's ON-minus-OFF x8 video is made apart (look/onoff-s44-x8.mp4).
VBench: list /home/smarton/fasth3/data/t1511/vb/list10.txt; `fasth3-score --bean --list` gave route none at 15:05 EST (rc 75:
yyz2-d26u02 does not answer, yyz2-d35u08 busy). Retry when `tt-project/harness/bin/fasth3-score-bean up` passes; never exabox
(lane withdrawn) and never blx04.

### 10 s cell judged (15:20 EST 12-08): gain 0.12 s a clip, picture lines 1 and 2 MISS, nothing lands at 10 s
Timing (jobs 199 off, 208 on; first clip of each arm dropped; seeds 44/42/43): off 15.07 s a clip, 2230 ms a forward;
on 14.95 s, 2205 ms a forward; gain 0.12-0.13 s a clip (just over the 0.1 s gain line).
Picture rows (qual1511.sh; table /home/smarton/fasth3/private/flash/timings/QUAL-lzon10a-vs-lzoff10a.txt; ON/OFF, 3-seed mean):
- first pass: luma PSNR 26.43 dB (26.72 / 26.20 / 26.38), latent PCC 0.9816, frames PCC 0.95, start noise equal.
- 1 flicker sign text 0.331 / 0.166 (per seed 0.354/0.172, 0.322/0.158, 0.316/0.167): MISS, 2.0x (line 1.03x, spread 0.001).
- 1 flicker leaves 0.323 / 0.164 (0.325/0.181, 0.310/0.131, 0.335/0.180): MISS, 2.0x (spread 0.004).
- 2 still-area pulse 0.1290 / 0.0356 (0.1299/0.0237, 0.1359/0.0386, 0.1212/0.0446): MISS, 3.6x (spread 0.0003).
- 3 held frames 5.7 / 9.7 %: hold. 4 fur 2.05/1.97, 2.05/1.91, 2.52/2.44 (frames 8, 24, 120): hold. 5 eyes 1.789/1.768: hold.
- 6 luma 123.5/123.4, 122.9/122.3, 122.3/121.8, 121.1/120.8 (frames 0, 8, 24, 120): hold. 7 last frame 34.29/34.24 dB: hold.
- no background-stability or bgkept row came out for this first + last cell (dirs bg, bgkept empty; mos/cams/ex4s -a
  requests "missing in an arm"): the background measure of the rule is not in.
Looked at before the numbers (post/lzon10a-vs-lzoff10a/look/): chest, eyes, quills crops of seed 44 are the same picture in
both arms; onoff-s44-x8.mp4 (ON minus OFF x8) and onoff/onoff-s44-x8-sheet.png: background and sign text differ faintly,
hedgehog and rabbit strongly (the motion path diverges, as with any numerics change); onoff/tdiff-off-over-on.png
(frame-to-frame x8, frames 40/41/49/57, OFF on top): ON has visible speckle over the still background where OFF is near black.
So the extra flicker is real and visible, on all three seeds.
Not the usual divergence: the sparse kernel with its own lazy rescale reads equal flicker against dense
(QUAL-flashbd1-vs-flashd1-*.txt: text 0.156/0.156, pulse 0.0431/0.0380). The CPU emulation did not predict it (lazy and
exact both 2.60 % off float64, lazy against exact 0.85 %), but the emulation is a bf16 model, not the device (emulated exact
against the device's out 3.7 %). Cause NOT found. Candidates, untested: (a) the dense port accumulates P@V and the sums in
place through bf16 / the 16-bit DEST, the sparse kernel keeps Float32 slots (its comment at sparse_ring_streaming.hpp 609-618);
(b) the device's approximate exp (exp_packthread_tile<true, ...>) has an error that depends on the input's offset from 0, and
the lazy path moves that offset by the growth (up to 16 ln2), per Q chunk and per forward, where the exact path always puts
the row max at the same input. What settles it: one device job running lazy and exact on the real Flash Q/K/V dumps
(out/flashondump, out/flashondump15), lazy against exact against float64 per K chunk.
Decisions: 10 s b blocks dropped (job 215 lzoff10b killed in the queue, chain1511tt stopped by pid; they cannot change the
outcome); 15 s on arm (job 217, lzon15a) kept: the 15 s gain and rows say whether fixing the port is worth it.
Next step: when tt-project/t1511/chain1511t-lzon15a.done exists: `python3 tt-project/t1511/table1511.py
/home/smarton/fasth3/data/t1511/out lzoff15a lzon15a && python3 /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3_ab.py
table /home/smarton/fasth3/data/t1511/out/ab-lzoff15a-lzon15a.jsonl`; read QUAL-lzon15a-vs-lzoff15a-n362.txt (waiter
qual1511-15a of run 5799); make the ON-minus-OFF x8 video for 15 s; final hand-off: nothing landed, follow-ups (device
numerics on the dumps and the fix; profile with task 1496's marks for the 25 against 114.7 ms gap; VBench once a host is up).

### Likely cause of the flicker (15:35 EST 12-08; from the code, not yet shown by a measure)
- The Phase 1 exp of the dense kernel is the fast exp (exp_packthread_tile_init<true, scale, InputClamping::None>;
  ckernel_sfpu_exp.h: bits = int16(x * 256/ln2 * scale + 32500.818) << 15): 2^floor * (1 + fraction), i.e. linear inside
  each octave. Its relative error (about +-3 %) is a function of the input's position inside the octave only.
- Exact path: every row's exp input is s - (the row's running max), so the row's peak sits at the same place in the
  octave every time; for a still token the error is the same in every frame (a fixed bias, no flicker).
- Lazy accept path: the input is s - (a stale max of an earlier, unrelated K chunk), so the peak's place in the octave is
  shifted by the row's own growth, which differs from row to row and frame to frame: the same +-3 % error, but no longer
  fixed in time. That reads as equal error against float64 and more flicker on still areas, which is what the clips show.
- Why the CPU table of step 3 did not see it: numerics-10s.md / numerics-15s.md were made with `--exp math` (their
  "options:" line), not the device's fast exp. emul1511.py has `--exp fast`; run started 15:33 EST on f1_b00, f1_b23
  (detached emul1511-fast of run 5799, out /home/smarton/fasth3/data/t1511/tmp/numerics-10s-fastexp.md).
- Why the sparse kernel does not show it (guess): its first member chunk of a row holds the row's own neighbourhood, so the
  stale max is already the peak; in the dense ring the first K chunk is rows 0-511 of the device's slice.
- Fix candidates for a follow-up (CPU emulation first, with a still-token frame-to-frame measure, then the kernel):
  (1) round the lazy reference max up to a whole octave (ln2 / scale), so every chunk of a row is computed at one fixed
  place in the octave whatever the reference; (2) feed each Q chunk its own K chunk first; (3) the exact exp in
  Phase 1 on the lazy path (costs time; may eat the gain).

### CPU run with the device's fast exp (15:27 EST 12-08): the error is not larger, so the size of the error is not the cause
- `emul1511.py <dump> --folders f1_b00,f1_b23 --exp fast` (detached emul1511-fast of run 5799, rc 0, 63 s), table
  tt-project/t1511/numerics-10s-fastexp.md. mean / mean abs ref, Q devices 0 and 3, 6 Q chunks of 38:
  | folder | lazy vs exact, fast exp | same, math exp (step 3 table) | exact vs float64, fast | lazy vs float64, fast |
  | f1_b00 | 1.10 % | 0.93 % | 2.06 % | 2.08 % |
  | f1_b23 | 1.10 % | 0.90 % | 1.68 % | 1.70 % |
- Read: with the fast exp the two paths differ by 1.1 % of the mean output (0.9 % with the math exp), and each is as far
  from float64 as the other. The step 3 stop check would have passed with `--exp fast` too. So the flicker (2.0x) and the
  pulse (3.6x) of the 10 s clips do not come from a larger per-call error. Left as candidates:
  (a) the error's coherence in time (the note above: exact computes each row against its own max, lazy against a stale
      max, so for a still token the lazy error changes from latent frame to latent frame while the exact one repeats);
      not measured: it needs the same picture position in two neighbouring latent frames, exact and lazy against float64
      (frame-to-frame difference of the error), which emul1511.py does not compute yet;
  (b) the device kernel differing from the emulation on real Flash data (the device unit test of job 188 used gaussian
      Q/K/V only): a device run of the op on the dumps against the emulation would show it.
- Not done in this run (the coordinator's line: hand back rather than widen): neither (a) nor (b).
- 10 s b blocks dropped at 15:20 EST: chain1511tt stopped with `ttp detach --stop chain1511tt`, broker job 215 cancelled.
- 15 s switch-on arm = broker job 217 (4th in the line at 15:22 EST, 3rd at 15:27). Waiter: detached qual1511-15a of run
  5799 = tt-project/t1511/wait15.sh: when chain1511t-lzon15a.done exists it writes
  /home/smarton/fasth3/data/t1511/out/table15.txt, /home/smarton/fasth3/private/flash/timings/QUAL-lzon15a-vs-lzoff15a-n362.txt
  and the look files under /home/smarton/fasth3/data/t1511/post/lzon15a-vs-lzoff15a/look/.
- NEXT STEP (next wake): cat table15.txt; check lzon15a's rc and that its start-noise hashes equal lzoff15a's; read the
  QUAL file and look/onoff/*.png; then the final hand-off: nothing landed unless the 15 s cell holds every line;
  follow-ups: (1) continue: the temporal measure (a) and the device check (b), then the fix and a fresh pair; (2) profile
  with task 1496's marks on the lazy kernel for the 25 ms against 114.7 ms gap; (3) VBench rows once a scoring host is up.

### 15 s cell judged (run 5815, 15:55 EST 12-08): gain 0.44 s a clip, lines 1 and 2 miss, nothing lands at 15 s either
- Jobs: switch off = broker job 209 (lzoff15a), switch on = broker job 217 (lzon15a, rc 0, ended 15:40 EST). Start-noise
  hashes equal per seed in both arms; switch off's clip hashes = task 1488's 15 s clips (8adfa694a674 / 102b98c86283 /
  121f169a4ec9 for seeds 44 / 42 / 43): switch off is byte-equal at 15 s too.
- Table /home/smarton/fasth3/data/t1511/out/table15.txt (records ab-lzoff15a-lzon15a.jsonl; 2 steady clips an arm, the
  first dropped):
  | arm | forwards | a forward | set-up | clip (call) | host load |
  | off | 26.56 s | 4427 ms | 0.10 s | 29.10 s | 28-30 |
  | on  | 26.08 s | 4347 ms | 0.09 s | 28.66 s | 48-48 |
  Gain 80 ms a forward, 0.44 s a clip (task 1501's upper bound 249.2 ms a forward, 1.4 s a clip). The on arm ran under
  a higher host load (48 against 28-30), so its decode joining is not comparable; the forwards are.
- Picture rows /home/smarton/fasth3/private/flash/timings/QUAL-lzon15a-vs-lzoff15a-n362.txt (on / off, mean of 3 seeds):
  | line | on | off | rule | result |
  | flicker sign text | 0.478 | 0.167 | within 1.03x | MISS (2.9x; per seed 0.485/0.199, 0.483/0.148, 0.467/0.155) |
  | flicker leaves | 0.456 | 0.155 | within 1.03x | MISS (2.9x) |
  | still pulse | 0.1415 | 0.0313 | not above dense | MISS (4.5x) |
  | held frames | 2.0 % | 3.3 % | | HOLD |
  | fur f8 / f24 / f120 | 2.04 / 1.76 / 2.46 | 1.97 / 1.71 / 2.19 | | HOLD |
  | eyes | 1.819 | 1.810 | | HOLD |
  | luma f0 | 123.6 | 123.8 | within 1.0 | HOLD |
  | luma f8 / f24 / f120 | 123.3 / 122.3 / 122.7 | 120.6 / 114.3 / 111.5 | within 1.0 | MISS by the rule's letter (see below) |
  | last frame against the last picture | 34.11 dB | 34.76 dB | | HOLD |
  | frame 0 against the start picture | 35.67 dB | 36.77 dB | | MISS (1.1 dB) |
  First pass: luma PSNR on against off 22.79 dB (17.57 / 25.43 / 25.36), latent PCC 0.9645, frames PCC 0.9172.
  The luma miss is the dense arm's own seed-44 clip going dark (99.2 at f24, 90.9 at f120; the same dark clip as in
  task 1488's 15 s tables), the switch-on clip stays at 122.6 / 123.0: the rule compares against dense, so it reads MISS,
  but it is not a harm the switch does. Lines 1 and 2 are.
- By eye (look/onoff/onoff-s44-x8-sheet.png, look/onoff/tdiff-off-over-on.png under
  /home/smarton/fasth3/data/t1511/post/lzon15a-vs-lzoff15a/): the frame-to-frame difference sheets show more speckle
  bands over the still background with the switch on; the chest crop is the same picture in both arms.
- Not measured: background-stability row (qual1511.sh has none for the first + last cell), VBench (scoring route none
  earlier; cannot change the verdict), the mos / cams / ex4s-a requests (missing in an arm).
- VERDICT: nothing lands. 10 s: 0.12 s a clip gained, flicker 2.0x, pulse 3.6x. 15 s: 0.44 s gained, flicker 2.9x,
  pulse 4.5x. Spec step 5 allows a landing only for cells that hold every line. ltx-rt is unchanged by this task.
- Bucket check, 15 s: `fasth3-reconcile bucket "rescale step (salad_correct_row + sub_exp_first_col_blocks)" 249.2 1 80
  "t1511 15 s on/off"` exits 1 (gap 169.2 ms a forward); 10 s: 114.7 against 25 (gap 89.7). Not settled by a measure.
  Reading: the accept path is not free (sub + pack of the max tiles, two PACK_DONE waits, column-max reduce,
  tensix_sync + read_tile_value, sum fold), every reject recomputes QK^T and the row max, and task 1501's marks waited
  for the math unit to drain, so its bucket also held the tail of the V matmul. The profile with task 1496's marks
  (patch1496.py) on the lazy kernel settles it: in the follow-up.
- Host switch: models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py restored to HEAD (the uncommitted
  env switch equals tt-project/t1511/host-switch.patch; `git apply` it for a device job). Not committed: the repo's
  pre-commit hook check-models-do-not-import-tests fails on an LTX file in the base, which this task may not touch.

### Review lane (tt-ponytail-review, run 5815) on 59c3debd2a7d..4a146cc3a136, ttnn/ only: verdict block
Input $TTP_RUN_DIR/ponytail-input.md. Block findings, none fixed in this run (each needs a kernel build and device jobs):
1. compute_streaming.hpp:1387 and 1791-1806: accepted chunks add P@V and the row sums in place onto bf16 prev.out /
   prev.sum (ring_joint_sdpa_program_factory.cpp:2525-2532); the sparse kernel keeps Float32 slots for this
   (sparse_ring_sdpa_program_factory.cpp:1026-1028). First candidate for the flicker.
2. compute_streaming.hpp:1322: accept / reject is one decision for a whole Q chunk per K chunk; a chunk near the
   16 ln2 growth flips between two rounding patterns from step to step.
3. :1275-1279, 1031-1043, 1268-1335 copy sparse_ring_streaming.hpp:619-627, 876-887, 714-764: one shared helper for
   threshold, exp headroom and the test.
4. No test compares lazy on / off against a float reference with accepts and rejects in one run; none covers
   q_num_subblocks > 1 (the only case that takes `goto lazy_redo` at 1331).
Notes: the sum fold repeats add_block_inplace (compute_common.hpp:687); SDPA_LAZY_MAX could be a local const; the
`#ifdef` that splits the call at 2862-2905 made clang-format rewrite about 60 lines (white space only; switch-off tokens
equal the base); the define goes to the compute kernel only (factory 3406-3407) and lazy_rescale is in the program cache
key (ring_joint_sdpa_device_operation.cpp:1301); commit titles of 38050129ed12 and f5a25be70de7 are stale ("uncompiled,
untested"): reword before a landing; the env host patch must not land as is (it changes a cached config object); not
checked: segmented_accumulation with lazy on (the accept path's `continue` at 2909 skips the swap before
last_call_k_chunks is read, ring_joint_sdpa.cpp:729). Fine: threshold bits equal the sparse kernel's, PACK_DONE waits
present, plain exp set-up restored at 1608, NaN rows always reject.

### State at the hand-off of run 5815
- Branch ttp/t1511-dense-ring-sdpa-compute-kernel-lazy-resc, base 59c3debd2a7d. Code commits 38050129ed12 (config field)
  and f5a25be70de7 (kernel body under SDPA_LAZY_RESCALE), both off by default; all else is notes and drivers here.
- No device job of this task is queued or running; no detached process is left.
- NEXT (follow-up task, not this one): (1) Float32 prev.out / prev.sum on the lazy path as the sparse kernel has;
  (2) in emul1511.py the frame-to-frame measure of the error for still tokens (exact against lazy, bf16 against Float32
  accumulators, octave-grid reference max), to pick the fix on CPU first; (3) per-row or hysteresis accept decision if
  (2) shows the flip matters; (4) shared helper with the sparse kernel, tests with accepts + rejects and
  q_num_subblocks > 1, segmented_accumulation check; (5) fresh on / off pair at 10 s and 15 s with the rule's rows;
  (6) profile with task 1496's marks for the bucket gap; (7) VBench through fasth3-score once a scoring host is up.

### Final checks could not start in run 5815 (21:10 EST 12-08): the only step left
- `ttp checks --detach` on head ef2c23ca3f0e waited over 3 min at blx04's load gate (host load 50-52 on 32 cores) after
  the spill host yyz2-d26u02 refused (its bridge forward 127.0.0.1:2254 is down, ssh rc 255); stopped by its own pid
  (2890570) as the landing rule for a sent-back check says. No test ran, so no result of the checks exists yet.
- The whole final hand-off (status done, chat message, cells, follow-up) is in tt-project/t1511/final-handoff.json.
- NEXT STEP (light wake, once the spill host answers or blx04's load is under 28): in this worktree run
  `bash tt-project/t1511/finish.sh` and stop. It starts `ttp checks --detach` and writes $TTP_RUN_DIR/result.json as
  `waiting` on `ttp checks --result <run dir>` with `on_pass` = the final hand-off (from
  tt-project/t1511/checks-wait-handoff.json; the same content as a plain `done` hand-off is in final-handoff.json).
  The first try (pid 2890570) ended `dropped` by itself when the notes commit abf7fdabdb9c replaced the head it checked.
  Nothing else is left: no device job, no push, no note to sulphur.

## Run 5834 (2026-12-08, continue hop: one fix round, coordinator update 16:38 EST)

Stop conditions of the update: (1) CPU read of each candidate fix before any device job; (2) one fresh on/off pair
at 15 s on seeds 44/42/43 judged by RULE-add-1511.txt as written; flicker rows still miss: stop, land nothing.

### Step 1, CPU: frame-to-frame measure (`temporal1511.py`, built on emul1511)
Measure: for video rows i and i + 1008 (same picture position, next latent frame) the change of the output error
against float64 between the two frames, relative to the output; also the error, the least-squares gain of the
output on float64, and the same rows under a Q chunk grid moved by 240 rows.
Trial cell f4_b23 (10 s), device 3, Q chunks 8..12 (`/home/smarton/fasth3/data/t1511/tmp/temporal-try.md`):

| variant | gain | error | frame-to-frame change | x exact (all) | x exact (still quarter) |
|---|---|---|---|---|---|
| exact | 0.9954 | 1.83 % | 2.12 % | 1.00 | 1.00 |
| lazy as built (nearest) | 0.9958 | 1.84 % | 2.09 % | 0.99 | 0.99 |
| lazy f32 acc | 0.9995 | 1.06 % | 1.22 % | 0.57 | 0.67 |
| lazy f32 slots, bf16 reads | 0.9994 | 1.11 % | 1.27 % | 0.60 | 0.70 |
| lazy, in-place add truncates | 0.8454 | 16.59 % | 12.37 % | 5.85 | 3.21 |
| lazy row accept | 0.9960 | 1.83 % | 2.08 % | 0.98 | 0.99 |
| lazy octave max | 0.9963 | 1.82 % | 2.09 % | 0.99 | 0.98 |
| exact, math exp | 0.9966 | 1.78 % | 2.05 % | 0.97 | 0.96 |

Read: in the emulation the lazy path as built is as accurate and as steady between frames as the exact path. The
whole-chunk accept decision (row accept) and the fast exp's octave (octave max, math exp) change nothing: the
hypothesis of the previous run (line "likely cause of the lazy flicker") is not supported, those candidates get no
device job. Float32 slots lower the error and its change to 0.6x of exact. Redo steps on real data: 4 of 1510.

### Truncation suspect, tested and dropped (`emul_unittest1511.py`)
A truncating packer add onto the bf16 slot would give gain 0.845 and 3-6x the frame-to-frame change on Flash data.
Replay of job 188's unit test case sq1_q32_k128/accept (same seed, same tensors) in the emulation:
- device log: pcc(exact,lazy) 0.999614, pcc(torch,exact) 0.999713, pcc(torch,lazy) 0.999739, 92.7 % elements differ
- emulation nearest: pcc(exact,lazy) 0.999632, pcc(f64,exact) 0.999769, pcc(f64,lazy) 0.999794, 90.1 % differ
- emulation truncating: pcc(exact,lazy) 0.999411, pcc(f64,lazy) 0.999549 (below exact), gain 0.961
The device fits the nearest model (lazy slightly better than exact against the reference, as on the device), not
the truncating one. So on gaussian data with accepts only the device kernel does what the emulation does.

### What is left as the cause
The device flicker (2.0-2.9x dense) is not in the emulated algorithm, so the device kernel must differ from the
emulation on real Flash data. Not covered by job 188: accepts and redo steps mixed with non-zero contributions
(the "reject" data adds exact zeros on its accepted steps, hence bit-equal), the masked pad rows of the last K
chunk (logical_n 77690 of 77824), q_num_subblocks > 1 with `goto lazy_redo`, 152 K steps per device.

### Next step (exact)
1. Device replay of the dumped Flash Q/K/V (`dump/f4_b23`) through the op, lazy off and on, on the existing build
   `/home/smarton/fasth3/data/t1511/lazybuild-f5a25be70de7` (no rebuild): save both outputs, then on CPU compare
   device lazy with emulated lazy and with float64 (temporal measure), row by row, to find where they part.
2. Fix what it shows (or Float32 slots if it is rounding), rebuild, rerun the replay and the unit test.
3. Only then the one 15 s on/off pair of stop condition 2.
Full CPU table at 10 s: detached as `temporal10` (run 5834), output `tt-project/t1511/temporal-10s.{md,json}`.

### Run 5834, device replay (after the 4th compaction)

- Files: `test_replay_flash1511.py` (the dumped Q/K/V of a Flash dense call through the op, lazy off and on, 2 dumped
  heads repeated to the model's 14 per device, model program config mirrored), `run-replay.sh`, `spec-replay1.txt`,
  `submit-spec.sh <spec>` (job id in `<spec>.job`), `devcmp1511.py` (CPU read: lazy minus exact per device and Q chunk,
  its frame-to-frame change, gain per latent frame; then device against emulation and float64 on device 3).
- blx04 job 234 (queued 17:03 EST): cases dump/f4_b23, dump15/f4_b23, dump/f1_b00 on build copy
  `lazybuild-f5a25be70de7`; out dir `/home/smarton/fasth3/data/t1511/out/replay1` (`test.log`, `rc`,
  `<case>-{exact,lazy}.pt`). Wait probe: `test -s /home/smarton/fasth3/data/t1511/out/replay1/rc`.
- Next: `fasth3-cpu python tt-project/t1511/devcmp1511.py /home/smarton/fasth3/data/t1511/dump/f4_b23 --replay
  /home/smarton/fasth3/data/t1511/out/replay1 --out tt-project/t1511/devcmp-10s-f4_b23` (one fasth3-cpu process at a
  time: `temporal10` must have ended). Read: where device lazy parts from emulated lazy (Q chunks, devices, gain per
  frame). Then the fix, a rebuild, the replay again, and only then the one 15 s pair.
- Not on device before this job: redo steps with `goto lazy_redo` (Flash has q_num_subblocks > 1), the pad rows of the
  last K chunk, 152 K steps a device.

## Run 5834, device replay read (after the 6th compaction, 2026-12-08 about 17:30 EST)

blx04 job 234 (replay of dumped Flash dense calls through the op, build copy lazybuild-f5a25be70de7, rc 0, 3 passed
in 124 s; log /home/smarton/fasth3/data/t1511/out/replay1/test.log):
- replay with lazy off is bit-equal to the model call's dumped output in all three cases: the replay is faithful.
- device lazy against device exact: 10 s f4_b23 gain 0.98767, rel rms 0.0218; 15 s f4_b23 gain 0.98317, rel rms
  0.0273; 10 s f1_b00 gain 0.96651, rel rms 0.0725. All finite, head copies equal.
- CPU read (devcmp-10s-f4_b23.md): the loss is uniform: per Q chunk rel rms of lazy minus exact median 0.0217,
  p90 0.0255, max 0.0331, per-device medians 0.0208-0.0227; gain of lazy on exact per latent frame min 0.9843,
  max 0.9896, std 0.0011. Device 3, Q chunks 8..15 against float64: emulated exact gain 0.9959, emulated lazy
  0.9963, device exact 0.9935, device lazy 0.9794 (per Q chunk 0.977-0.982).
- Read: on the device the lazy path loses 1.2-3.3 % of the output level in every Q chunk and ring device, and the
  loss changes with forward, block and length. The round-to-nearest emulation does not show it (lazy = exact
  there), so the 10 s CPU table (temporal-10s.md: lazy as built 1.00-1.01x exact; Float32 accumulators 0.77x all,
  0.11x still at f1_b00) under-reads the as-built kernel. Cause located to the in-place accumulation onto bf16
  prev.out (packer L1 accumulate) / prev.sum on the device, summed over about 150 accepted K steps.
- Code review (opus, read-only) of the lazy path: no control defect. Leads, none confirmed: bf16 rounding of the
  score difference before the exp on accepted steps (1412-1420); NaN growth accepted at 1322 when the sign bit is
  set (fix: also reject when (growth & 0x7F80) == 0x7F80).

Exact next step: kernel fix F1 = Float32 prev/cur out and sum slots when lazy_rescale is on (program factory
2525-2532 and 2599-2606, kernel pack/unpack format as the sparse kernel, sparse_ring_sdpa_program_factory.cpp
1026-1028), rebuild the build copy, replay again with a NEW spec file (spec-replay2.txt, out/replay2). Pass
condition before the one 15 s pair: lazy against exact gain back to about 1.000 and rel rms near 0.0136 (the
emulation's lazy minus exact). Then the unit test, then the one 15 s on/off pair by RULE-add-1511.txt as written.

## Run 5834, fix F1 written, build and replay in flight (2026-12-08 about 18:05 EST)

Done since the device replay read:
- Code commit 7ccb188ff397 (program factory): with `lazy_rescale` on, `cb_out_im_A/B` (prev/cur out) and
  `cb_sum_A/B` (prev/cur sum) are Float32; `segmented_accumulation` with `lazy_rescale` is refused (TT_FATAL).
  With the switch off every format is unchanged.
- Code commit 5bb37b9e52db (kernel, written by a subagent, NOT yet compiled or run): everything inside
  `#ifdef SDPA_LAZY_RESCALE`. compute_streaming.hpp: row-sum pack to cur.sum (404, 433), NaN/inf growth
  rejected (1329), the three V matmul packs (1458/1485, 1542/1554, 1684/1711), SALAD read and pack (1605-1627),
  accept path copies cur.sum and L1-accumulates it onto prev.sum (1830-1838). sdpa_streaming_common.hpp: two
  format-switch helpers (184-199), normalise copies the sum tile to bf16 scratch before the matmul (466-503,
  538-551), srcA switch around the output multiply (560, 588).
- Its own list of what to look at if the replay fails: K split with lazy on (`merge_into_prev` and the epilogue
  `copy_block` in ring_joint_sdpa.cpp have no format switch: untouched); out_df other than bf16; slot reads
  through srcA are cut to bf16 (accept increment, SALAD on the exact path); two packer switches per
  `sub_exp_block_bcast_cols` call (speed); helper attribute order and `copy_init`/`copy_tile` with runtime CB
  ids in `normalize_row_streaming` (compile); kernel text size not measured (budget was hit once: 75872 > 70688).
- Facts to keep in mind: between ring iterations the running state goes through DRAM staging CBs
  (`cb_prev_out` in out_df, `cb_sum_out`/`cb_sum_in` in bf16), so the Float32 slots help only inside one ring
  iteration (19 K chunks a device at 10 s). With fp32 dest accumulation off the FPU dest is bf16, so the running
  total must be added by the packer's L1 accumulation, never by an FPU add.

In flight:
- Tree build of 7ccb188ff397: detached `build1511f1` of run 5834 (rc file
  tt-project/state/runs/5834/build1511f1.rc, build log /home/smarton/fasth3/data/builds/7ccb188ff397.log).
  At 17:48 EST it was alive at [520/1687] after 25 min: starved (blx04 load 48, nice 19), not hung.
- Chain `replay2-1511` of run 5834 (tt-project/t1511/chain-replay2.sh; log and rc in
  tt-project/state/runs/5834/replay2-1511.{log,rc}): waits on the build lock, makes the build copy
  /home/smarton/fasth3/data/t1511/lazybuild-5bb37b9e52db (build 7ccb188ff397 + the two kernel files of
  5bb37b9e52db), lints, submits spec-replay2.txt once through chain_job (state replay2.state), prints the RESULT
  rows of /home/smarton/fasth3/data/t1511/out/replay2/test.log.

Exact next step (next wake, standard tier):
1. Read replay2-1511.log. Pass = lazy against exact gain back to about 1.000 (was 0.9877 / 0.9832 / 0.9665) and
   rel rms near 0.0136 (was 0.0218 / 0.0273 / 0.0725), exact replay still bit-equal to the model output.
   Compile error or CB/L1 failure: fix the kernel (JIT only, no tree build: write the hpp into the build copy,
   new spec file spec-replay3.txt, out/replay3).
2. Gain not restored: split test F2 on the replay (FPU `add_block_inplace(prev.out, cur.out)` instead of the
   packer L1 accumulate, kernel only). Still not restored: stop, land nothing (coordinator update of 16:38 EST).
3. Gain restored: unit test (test_lazy_ring_sdpa.py on the new build copy, accepts and rejects, q_num_subblocks
   > 1, switch off bit-equal), then the ONE fresh on/off pair at 15 s (chain1511tt.sh arms lzoff*/lzon*, plan
   n362, seeds 44/42/43; the tree for the pair needs the build copy + host-switch.patch python tree rebuilt on
   this head), judged by /home/smarton/fasth3/private/flash/RULE-add-1511.txt as written. Rows miss: stop, land
   nothing, no second fix round, hand off rows and playable pairs as a proposal. Rows hold: the 10 s pair, then
   landing (shared helper with the sparse kernel, reworded commit titles, rebase, size count, HyperFlow 8-step
   byte-equal proof, notes).
4. Before a final hand-off: ponytail lane (opus) on `git diff 59c3debd2a7d..HEAD`, `ttp slop --diff`,
   `ttp checks --target origin/ltx-rt` (code changed), `tp-commit --check`.
