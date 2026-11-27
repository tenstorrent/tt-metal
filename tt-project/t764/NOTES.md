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

Next step: read each diag.json and run.log:
- ms/step for the dense and sol arms;
- gen walls;
- per-call ms of the dense op, the sparse op and the prepass;
- mask density and core_max_over_mean.
Then judge the stop condition (Sol < 1.05x at 10 s because of real density), and, if LB helps, design its off switch for ltx-rt.
