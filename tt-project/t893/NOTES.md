# t893: 10Eros-Max v1.0 at 4 forwards against 8 forwards, 6 s and 10 s, 5 seeds

Run 3258 (17:20 PST 11-27). Nothing lands (no_push: clips, scores and notes only).

## Plan stated before the first submit
blx04 broker, 3-5 jobs, each at most 600 s (they end themselves at 570 s), preemptable, one model load each:
about 30-50 box-minutes in all. Chain: `chain893.sh` (detached as `chain893`), sets in this order:
- `s158` 6 s: text job Sol (8, 4 forwards), image job Sol, image job dense. 30 kept clips.
- `s243` 10 s: text job Sol, image job Sol. 20 kept clips.
- `d243` 10 s: image job dense. 10 kept clips.
- `t243` 10 s: text job dense, only if #875's clips (/home/smarton/fasth3/data/t875/out/eros243f{8,4}/f{8,4}_k0_s{0..4}.mp4,
  same tree, model file and settings) are not on disk when the chain gets there.
A job that runs out of time exits 7 and its set is submitted again; it resumes after the clips kept.

## Settings
- Model file /home/sulphur/models/v1/v1t.safetensors (10Eros-Max v1.0 Turbo, what sulphur serves), comfy_pruned.
- Code: snapshot of origin/ltx-rt 98bac7b10f3e in /home/smarton/fasth3/data/t893/tree; binaries worktrees/t764.
- 1344x768, fox prompt of the standard sheet (#828); image job: its key_first.png and key_last.png.
- Sol arm: H3_SOL_ATTN=1 only (every block, every step, tau 1.0): GAP.md's 7.50 s row (#832, job 241550).
- Reference: the 8-forward clip of the same seed, task and attention setting.

## Reuse (not rerun)
- 6 s text dense, 8 and 4 forwards, seeds 0-4: /home/smarton/fasth3/data/t807/out/v1/eros{8,4}_f158/dense/t2v_s{0..4}.mp4
  (v1.0 file, #807 jobs 803/805/807).
- 10 s text dense: #875's clips if they land (see above).
- Not usable: #832's Sol clips (beta7 model file), #807's `d1` arm (1 dense step, 2 dense layers: another setting).

## Output
/home/smarton/fasth3/data/t893/out/<cell>/<arm>_s<seed>.mp4 (+ .audio.npy, results.jsonl, done);
cells f158_t2v_sol, f158_fl2v_sol, f158_fl2v_dense, f243_t2v_sol, f243_fl2v_sol, f243_fl2v_dense, f243_t2v_dense;
arms f8_k0_sol, f4_k0_sol, f8_k0, f4_k0. Job log: out/batch-<set>/run.log. Chain: t893/chain893.jobs, chain893.log;
end marker /home/smarton/fasth3/data/t893/chain.done (0 = every set done; fail-<set> names a failed set).

## Next steps after the chain
1. VBench through `fasth3-score --list` (detached), 2. audio after sulphur's export, 3. sheet
/home/smarton/fasth3/private/steps4-sheet/index.html, 4. timing table and reconcile, 5. verdict and hand-off.
