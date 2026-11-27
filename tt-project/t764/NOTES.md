# t764 notes (SOL gap on 10Eros, o93)

Cause under test: the Sol mask keeps the whole sink prefix (text + cond + audio) as dense rows. Those rows all sit on SP
device 0 and on one core per head, so the ring waits on that core. #65585 (sparse ring load balancing, main 338f065afb66)
measured dense-prefix masks at 10 s going from 22-33 ms to 14-17 ms. 10Eros's dense LoFi op takes 20.6 ms per call (t748).
Sol already runs LoFi on 10Eros (MINIMAX_H3_SDPA_MM_FIDELITY -> sdpa_matmul_fidelity -> _sol_program_config), so the
sol10_lofi cell is the same as sol10.

Trees:
- before = worktrees/t764b at 786ba505cc51: ltx-rt 1f6fc2948dfa + sulphur's H3_SOL_ATTN hookup
- after = worktrees/t764 (branch t764-sol-10eros): before + #66708, the kernel part of #66767, and #65585. Not pushed.

Build: state/runs/2933/build764.{log,rc} (ttp detach build764).
Chain: chain764.sh (ttp detach chain764) runs before-243, after-243, before-158 and after-158 one at a time on the
blx04 broker. Results: chain764.results; job outputs: /home/smarton/fasth3/data/t764/out_<tree>_f<frames>/
(run.log with the "denoise breakdown" lines, mp4/diag.json). Done marker: chain764.done (holds rc).

Update (user #975, 20:02 PST 11-26): Fable xhigh; the bar is a sparse op whose cost follows kept blocks.
- The driver now saves the real Sol masks of layers 0, 12, 24, 36, 48 at forwards 2 and 6 (index 1 and 5):
  /home/smarton/fasth3/data/t764/masks/f<frames>/mask_<arm>_step<S>_layer<L>.npz
  (mask: bool [8 SP shards of TP rank 0, 14 heads, nb Q blocks, nb*8 K blocks]; plus rows, logical_n, sink_tokens, tau, scale).
- chain764b.sh (ttp detach chain764b, run 2940) starts when chain764 ends: tau sweep jobs on the after tree (before tree
  if after-243 failed), eager Sol gens only (LTX_TRACED=0, no timed gens):
    243-A: sol@1.0 (+ Q/K dump), sol@100     243-B: sol@0, sol@2, sol@-100     158-A: sol@1.0 (+ Q/K), sol@100, sol@0, sol@-100
  threshold = mean + tau * std, so tau 100 keeps only the forced blocks (sink prefix, block 0 per shard, band) and
  tau -100 keeps everything. Per-call ms against density gives the op's fixed cost and its cost per kept block.
  Q/K dump (post-RoPE, as the attention op gets them): masks/f<frames>/qk_sol_tau1.0_step<S>_layer<L>.pt
  (q, k: fp16 [8, 14, rows, D]). Outputs: data/t764/out_<tree>_f<frames>_sweep_<arms>/ (run.log, mp4/diag.json with calls_ms lists).
  Results: chain764b.results; done marker chain764b.done.
- Asked sulphur who lands H3_SOL_ATTN on ltx-rt: note 30e9c7e3689f7ad6.

## Results, 10 s (243 frames), blx04, 2026-11-26 PST

10Eros-Max, 1344x768, 9 steps (8 forwards), seed 0, one Galaxy 4x8, LoFi in both arms, Sol at tau 1.0 (the default).
Per arm: one cold eager gen with per-call timing, then 2 timed traced gens. ms/step is the pipeline's own
"denoise breakdown" line and is the number to trust; eager per-call ms sits between two device syncs and overstates
Sol against dense by about 3 ms per layer.

| tree | arm | ms/step (2 gens) | gen wall s | eager ms per attention call |
|---|---|---|---|---|
| before (ltx-rt 1f6fc2948dfa + hookup), job 684 | dense LoFi | 1877, 1889 | 16.87, 17.03 | 24.08 |
| before, job 684 | Sol | 1771, 1770 | 15.94, 15.94 | sparse 23.22 + pre-pass about 1.5 |
| after (+ #66708, #66767 kernel part, #65585), job 685 | dense LoFi | 1873, 1888 | 16.80, 17.04 | 24.19 |
| after, job 685 | Sol | 1414, 1414 | 13.10, 13.20 | sparse 16.37 (p10 15.7, p90 17.7) + pre-pass about 1.2 |

- Before: Sol is 1.06x per step and e2e (16.95 -> 15.94 s). After: 1.33x per step (1880 -> 1414 ms), e2e
  16.92 -> 13.15 s (1.29x). The saving is 466 ms/step, about 9.3 ms per layer.
- The stop condition (Sol under 1.05x at 10 s because of real density) is not hit: density is 0.20-0.23.
- Mask at tau 1.0 (10 dumps: layers 0, 12, 24, 36, 48 at forwards 2 and 6): kept-block density 0.201-0.228;
  per-core load max/mean 3.24-3.78; per-SP-device max/mean 1.27-1.35 (device 0 keeps 0.28, device 7 0.14-0.15);
  14 sink blocks; row 0 is 0.956 dense. Dumps: /home/smarton/fasth3/data/t764/masks/f243/mask_sol_step{1,5}_layer{0,12,24,36,48}.npz
- Pre-pass: 335 of 400 calls at 1.2-1.5 ms; 62-64 calls spike over 3 ms (median 10 ms); 57-95 ms per forward in total.
- Cause of the old 0.99-1.07x: the dense sink-prefix rows all sit on SP device 0 and on one core per head. That core
  carries 3.2-3.8x the mean load and the whole ring waits on it. #65585's load balancing spreads those rows
  (sparse op 23.2 -> 16.4 ms per call). Fidelity was not the cause: Sol already ran LoFi.
- Distance from "density x dense": dense is about 23-24 ms per call; Sol after is about 14-15 ms per layer with the
  pre-pass, about 0.6 of dense at 0.21 density. The ideal is about 5 ms, so 9-10 ms per layer does not follow
  density yet (pre-pass 1.2-1.7 ms of it). chain764b's tau sweep splits the rest into fixed cost and cost per kept block.
- e2e stage split at 10 s (timed gens, job 685; user #990 keeps the e2e target at NVIDIA's 3.7 s for this clip):
  dense 16.9 s = preamble 0.1 + first step 1.9 + 7 steady steps 13.1-13.2 + VAE decode 1.35-1.37 + about 0.3 other;
  Sol after 13.15 s = preamble 0.1 + first step 1.4 + 7 steady steps 9.9 + VAE decode 1.34-1.37 + about 0.35 other.
  Denoise is 11.4 s (87%) of the Sol clip, VAE decode 1.35 s (10%), the rest about 0.4 s (3%).
- Output: dense md5 2f47fdc91a1ebac1f364fde362dea520 in both trees (identical). Sol before 75b0a546282b0f507f8d2b6c4a3277bf,
  Sol after 1898eee287794706edfd6407ee0ec13d: the after-tree kernel changes Sol's output. Stills at 3 s
  (out_{before,after}_f243/mp4/{dense,sol}_f243_s0_t3s.png) are all clean fox-in-snow frames; composition differs
  between arms, and Sol after looks slightly softer and darker. One still is not a quality verdict (#772: VBench, 5 seeds).
- Job 677 (before-243, first try) failed with exit 124: a cold start, not an overrun. The VAE decoder cache did not
  exist (46 s convert, 29 s write, 14 s reload), the cold dense gen compiled kernels (first step 37 s) and the cold VAE
  decode took about 2 min, so the Sol arm ran out of the 570 s budget. First error line:
  "[t764] tree before frames 243 rc=124" (run764.sh's own budget guard). The broker's post-job health gate reset the
  mesh and verified health at 20:41 PST. The retry (job 684) passed in 198 s on warm caches.
- Sulphur's "SOL" rows (its run 21002, /home/smarton/sulphur/t6767/drv/rows.jsonl) are arm "vsa":
  MINIMAX_H3_VSA_SPARSITY=0.9 (render.py:27), the VSA top-k path at HiFi2 (attention_minimax_h3.py:227), written
  2026-11-25 before the H3_SOL_ATTN hookup existed. They do not measure real Sol; plan #763's finding holds.

## Results, 6 s (158 frames)

Same setup as the 10 s rows (10Eros-Max, 1344x768, 9 steps = 8 forwards, seed 0, LoFi in both arms, Sol at tau 1.0).
Read with `python3 tt-project/t777/analyze.py rows` (task #777 continues #764).

| tree | arm | ms/step (2 gens) | gen wall s | eager ms per attention call |
|---|---|---|---|---|
| before (ltx-rt 1f6fc2948dfa + hookup), job 688 | dense LoFi | 1042, 1049 | 9.66, 9.70 | 12.19 |
| before, job 688 | Sol | 908, 910 | 8.50, 8.53 | sparse 10.42 (p10 10.0, p90 10.7) + pre-pass 1.48 |
| after (+ #66708, #66767 kernel part, #65585), job 690 | dense LoFi | 1043, 1049 | 9.62, 9.66 | 12.23 |
| after, job 690 | Sol | 762, 763 | 7.36, 7.47 | sparse 7.59 (p10 7.1, p90 8.3) + pre-pass 1.15 |

- Before: Sol is 1.15x per step (1046 -> 909 ms) and 1.14x e2e (9.68 -> 8.52 s). At 6 s the old tree already gains,
  unlike 10 s (1.06x): the op is shorter (12.2 ms dense), so the overloaded core costs less in absolute terms.
- After: Sol is 1.37x per step (1046 -> 762 ms) and 1.30x e2e (9.64 -> 7.41 s). The saving is 284 ms/step, about
  5.7 ms per layer. Load balancing takes the sparse op from 10.4 to 7.6 ms per call (dense 12.2 ms).
- Both lengths, after tree: 6 s 1.37x per step / 1.30x e2e, 10 s 1.33x / 1.29x. By the traced ms/step, Sol with its
  pre-pass costs about 6.5 ms per layer at 6 s (dense 12.2, ratio 0.53, density 0.22-0.25) and about 14.6 ms at 10 s
  (dense 24, ratio 0.61, density 0.20-0.23), so at neither length does the cost follow density yet.
- e2e stage split at 6 s, Sol after (7.41 s): preamble 0.1 + first step 0.8 + 7 steady steps 5.3 + VAE decode
  0.86-0.88 + about 0.3 other. Dense (9.64 s): 0.1 + 1.0 + 7.3 + 0.85 + about 0.35.
- Output: dense md5 a38d0b828c08289b1323836d82cedb4c in both trees (identical); Sol before cecb5889641f2228f1a7ab2ea2f76b35,
  Sol after 7412b94bab88258314c074b296001253. The Sol after still at 3 s is a clean fox-in-snow frame (no verdict: #772).
- Mask at tau 1.0, 6 s (10 dumps): density 0.216-0.248, 96 blocks per shard, 9 sink blocks, per-core max/mean 3.06-3.47,
  per-SP-device max/mean 1.24-1.30, row 0 is 0.970 dense.

## Pre-pass calls over 3 ms (`analyze.py prepass`)

- 50 of the 51-65 calls over 3 ms are the first Sol forward of the cold eager gen: each layer's first call builds and
  uploads its constants (SolPrepass.prepare: pooling matrix, band, sink row, forced blocks), 6-16 ms per layer, and the
  very first call also compiles the pre-pass kernels (92 ms on a warm JIT cache, 2.3-3.6 s cold). This is a one-time
  cost per pipeline and length; the timed gens run after it, so it is not in the ms/step rows.
- Forwards 1-7: 0-5 calls over 3 ms per forward (3-10 ms, one of 23 ms), on no fixed layer: host jitter in the eager
  path, not a pattern. Steady median 1.2-1.6 ms per call, 57-95 ms per forward.
- That bounds the pre-pass at 4-6% of a 10 s Sol step (1414 ms) and 6-9% of a 6 s step (909 ms). The eager number
  includes host dispatch of the pool, two all-gathers and the route program; the traced share is not split out here.

## Hand-off state

- Sulphur lands H3_SOL_ATTN and the follow-ups on ltx-rt (its task #7055): nothing from here is pushed.
  Branch for sulphur: t764-sol-10eros-tip at f5a3c0431f34 in /home/smarton/fasth3/tt-metal (worktree
  tt-project/worktrees/t764tip): origin/ltx-rt b6a4576a6e21 + hookup 577d5aaaa5a3 + f0a9f55546a8 (#66708) +
  1f4de08ebe8a (#66767 kernel part) + f5a3c0431f34 (#65585). It is a cherry-pick copy of the measured tree
  (t764-sol-10eros at dd353bb06b04 on 1f6fc2948dfa); the only difference is ltx-rt's cache.py commit. Not rebuilt or run.
  Sent to sulphur: note aa74ba0bb740b76c (branch + per-step numbers, reply to 9c650ac6ee841eb1) and
  note b9bc32ca8c6c773a (table paths + one-line result, reply to 4b05dc1a2155f69d), and note 4af1562a0337e4eb
  (6 s rows, jobs 688 and 690, reply to 9c650ac6ee841eb1; 21:41 PST 11-26).
- o93: the `gap` receipt is recorded (21:39 PST 11-26: 10 s and 6 s rows, jobs 684, 685, 688, 690, failed job 677, the cause).
- Tau sweep (chain764b: 243-A, 243-B, 158-A): no job has run. The first driver (run 2940) died at start with rc 2 on
  an unused `ls` under `set -eo pipefail` (fixed, f9304e10e4de). The relaunch in #777's run 2962 was refused by
  blx04-submit.sh: "TTP_NO_DEVICE=1: this task holds no device" (#777 was created without `resource:blx04`;
  missing-entry note filed 21:39 PST). chain764b.state holds only `sweep-243-A.1 refused`, which a relaunch retries.
- Left: once #777 holds blx04, relaunch chain764b unchanged, then `analyze.py sweep` -> a "Tau sweep split" section
  here (fixed cost, cost per kept block, tau -100 against dense, pre-pass share, at 243 and 158 frames), named for
  #767 (the kernel work stays there); send sulphur the per-tau numbers.

## User msg #999 (21:45 PST 11-26): per-step target 1.55x, HyperFlow recipe

New target (user, order o93): every sparse step at least 1.55x over dense, HyperFlow's recipe as the starting
point (dense_steps=2, dense_layers=(0,1), tau 1.0, diag threshold, no sinks). The e2e target stays 3.7 s (user #990).

Where the rows above stand against it (after tree, tau 1.0, 50 layers, 8 forwards):

| clip | dense ms/step | Sol ms/step | now | 1.55x needs | short by |
|---|---|---|---|---|---|
| 10 s (243 frames) | 1880 | 1414 | 1.33x | 1213 | 201 ms/step, 4.0 ms per layer |
| 6 s (158 frames) | 1046 | 762 | 1.37x | 675 | 87 ms/step, 1.7 ms per layer |

- Per layer, attention with the pre-pass must go from 14.2 to 10.2 ms at 10 s (dense 23.5; density x dense is
  about 5) and from 6.5 to 4.8 ms at 6 s (dense 12.2; density x dense is about 2.8). The rest of a layer
  (14 ms at 10 s, 8.7 ms at 6 s) is untouched by Sol. So the target is reachable from the 9-10 ms per layer that
  does not follow density, without a sparser mask. The tau sweep split says how much of that is fixed.
- At 1.55x per step the 10 s clip would take about 11.6 s e2e (now 13.15), still 3.1x over 3.7 s.
- Our hookup against HyperFlow's recipe: same tau 1.0 and diag threshold. Ours is sparse on all 8 forwards and
  all 50 layers (theirs: 2 dense steps, layers 0 and 1 dense), and ours keeps a dense sink prefix (text,
  condition and audio rows: 14 blocks at 10 s, 9 at 6 s; theirs: no sinks). The sink prefix is what overloaded
  one core before #65585. No quality number against dense exists for our rows yet (theirs: PSNR about 23 dB).
- Not measured here, named for the plan (#763) and #767: a HyperFlow-recipe arm (no sinks, 2 dense steps,
  layers 0-1 dense) needs a switch in the hookup (`_set_sol_attention` passes the sink length; steps and layers
  are not switchable today) and a PSNR check against dense.

State 21:55 PST 11-26: #777 still has no `resource:blx04` label (labels: follows:764, pin:required), so its runs
hold no device and the tau sweep has not started. The 21:41 wake fired because its probe matched the label's name
inside the task's own hand-off text; the probe now reads the labels field only.

## Preliminary split for #767 from rows already measured (estimate, 22:50 PST 11-26; the tau sweep replaces it)

No sweep job has run yet (state below). This combines the traced rows above with #767's replay of the same op
(tt-project/t767/NOTES.md, profile 2, jobs up to 694; its Sol rows replay the masks dumped here). Not a new measurement.

| | 10 s (243 frames) | 6 s (158 frames) |
|---|---|---|
| dense op (#767 replay, LoFi) | 23.27 ms | 11.41 ms |
| Sol in the pipeline, op + pre-pass (dense minus the traced saving per layer) | about 14.0 ms (saving 9.3) | about 5.7 ms (saving 5.7) |
| 1.55x per step needs, op + pre-pass | about 9.9 ms (saving 13.3) | about 4.0 ms (saving 7.4) |
| op alone on the dumped Sol masks (#767 replay, density 0.22) | 11.7-12.1 ms | not replayed (random 0.2: 4.77 ms) |
| op with nothing kept but the diagonal (#767 "kept diag") | 7.27 ms | 2.82 ms |
| op on random masks, #767's fit | 7.2 + 15 x density (5.9 + 22 x density over 0.1-0.3) | 2.0 + 13 x density |
| left for the pre-pass and the rest (pipeline minus replay) | about 2 ms (eager pre-pass median 1.3) | about 1 ms (eager 1.15) |

- 10 s: with the pre-pass share as it is, the op has to run in about 8 ms. Its cost with nothing kept is 7.27 ms, and
  the real Sol mask costs about 1.3 ms more than a random mask of the same density (the dense sink rows). So no tau
  reaches 1.55x at 10 s: even a mask of forced blocks only would sit at or over the budget. The fixed cost has to
  drop first (#767: the 7.27 ms floor, 3.9 ms of it the gather), or the pre-pass share with it.
- 6 s: the budget is about 3.0 ms for the op (4.0 less the pre-pass). The fit gives that at density about 0.08, against
  0.22-0.25 at tau 1.0 and a 2.82 ms floor. A higher tau alone would have to drop about two thirds of the kept blocks,
  which is a quality question (#772). Cutting the pre-pass (1.15 ms, over a quarter of the budget) or the floor is the
  cheaper route here too.
- What the sweep still adds: density per tau on real masks (tau 0, 1, 2, 100, -100), the density of forced blocks
  alone (tau 100), the in-pipeline cost per kept block against #767's replay, and tau -100 against dense.
- Basis: the dense op is 23.27 ms in #767's replay and 24.1-24.2 ms eager here; the per-layer numbers above move by
  up to 1 ms with that choice, the conclusion at 10 s does not.

State 22:50 PST 11-26: #777 now lists blx04, but `ttp lock --probe blx04` refuses it (exit 75): "user msg #1014
(22:23 PST) ordered task #780 on blx04, newer than task #777's spec: its steps on blx04 are superseded until the
coordinator re-specifies it or #780 ends". #780 (low-res first steps) is queued behind `landed:#737`. No driver is
live, no sweep job ran, chain764b.state still holds only `sweep-243-A.1 refused`. Next step once the probe passes:
`ttp occupancy blx04 --step test`, then
`ttp detach chain764b --idle-ok "waits on the blx04 broker" -- bash tt-project/t764/chain764b.sh`, wait on
tt-project/t764/chain764b.done, then `python3 tt-project/t777/analyze.py sweep`.
