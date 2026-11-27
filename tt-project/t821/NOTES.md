# t821 (lead) + t822 (batched): state at 08:40 PST 2026-11-27 (budget stop, coordinator update 08:30 PST)

Branch ttp/t821-lightx2v-sol-d2-10-s-rows-and-vbench-ver, head 08faf0b67c09 = origin/ltx-rt 89c4371ab162
+ the four ttp/t772-sol-land commits (333b1638c2b3, 27cecab027aa, ecbea86ce3d1, ed2adc7c6fd5; reviewed with this
branch, they get no review of their own) + 08faf0b67c09 (822: Sol follows the prompt length at run time).
Results so far: tt-project/t772/RESULTS.md, section "Task 821".

Live: detached vb158x821 (6 s VBench, d2 against dense, through fasth3-score). Check:
  ttp detach --check tt-project/state/runs/3122/vb158x821.rc
Output: /home/smarton/fasth3/data/t772/vb/vbench_lightx2v_f158.d2.txt (+ .json). Never kill or continue it by hand.

Steps left, in order (device jobs through the blx04 broker, each -t 600, --preemptable):
822
1. Base check of the new host tests, 0 device jobs: `git worktree add --detach /home/smarton/fasth3/data/t821/base
   ed2adc7c6fd5`, run HEAD's test_sol_schedule_minimax_h3.py there (expected: import error on SolRouteConstants).
2. Write tt-project/t821/run821.sh <unit|after|before>, the driver test_t821_len.py and a chain (chainlib.sh
   chain_job, a submit like t772/blx04-submit.sh, device-lint.sh). Build and TT_METAL_HOME: worktrees/t772
   (read-only); PYTHONPATH=<source tree>:$B/ttnn:$B/tools; TT_METAL_CACHE=/home/smarton/fasth3/data/t772/jit;
   TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t772/dit_cache/all; other exports as t772/runb772.sh.
3. 3 device jobs: U = test_sol_prepass_minimax_h3.py -k "4x8 and not bench and not tau_scan" on this tree;
   A = driver on this tree; B = the same driver on the base tree. Driver: LightX2V, d2, fl2v, 243 frames
   (rung 82688), warmup=False at create, then pipeline.warmup(...) with bucket_ladder narrowed to that rung and
   _warm_prompt_encoder stubbed (the full 26-rung walk does not fit 600 s), then gens P1, P1, P2, P2, P1 (P2 = a
   longer prompt, same bucket), then Sol off: one cold and one timed dense gen, whose output hash A and B compare.
   Per gen: wall, to step 1, step ms, after denoise, mesh_device.num_program_cache_entries(), sum of
   Tracer.capture_count over live_tracers(), the "attention: Sol-Attn (...)" log line, trace memory after warm-up.
   If the broadcast ttnn.add/multiply with output_tensor fails on device: compose const_or and valid_blocks on host
   in SolRouteConstants.set and copy them in (new commit, 1 more job each for U and A).
4. Read the results into RESULTS.md; `ttp checks --target origin/ltx-rt`; ponytail lane (opus); `ttp slop`; hand off
   for the review, which runs 1 standard H3 e2e on the landing head (1 device job) and lands on ltx-rt.
821
5. When vb158x821 is done: read the 6 s VBench verdict, 0 device jobs. Check 772's hand-over
   (state/runs/3097/result.json, followups[0].spec) for the 10 s VBench driver (vb772.sh lightx2v_f243 d2); start it
   detached only if it is named there (CPU scoring through fasth3-score, 0 device jobs).
6. Look at the d2 frames at full size on 5 seeds, 6 s (/home/smarton/fasth3/data/t772/out/stills/) and 10 s
   (/home/smarton/fasth3/data/t821/view/stills/), for artifacts and tile seams. 0 device jobs.
7. Only if VBench is not worse than dense and the look passes: LightX2V-only default-on keyed by the LoRA file stem
   (minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16), H3_SOL_ATTN=0 stays the off switch, a CPU test by exact id; it also
   needs the 794 gather fix (task 811) on ltx-rt for 10 s. Else hand off the default as open. 0 device jobs.
8. Final RESULTS, the sulphur note (--reply f47e6425cc89b203), receipts for o100 and o93.
