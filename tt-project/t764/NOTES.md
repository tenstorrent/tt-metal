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

Next step: read each diag.json and run.log:
- ms/step for the dense and sol arms;
- gen walls;
- per-call ms of the dense op, the sparse op and the prepass;
- mask density and core_max_over_mean.
Then judge the stop condition (Sol < 1.05x at 10 s because of real density), and, if LB helps, design its off switch for ltx-rt.
