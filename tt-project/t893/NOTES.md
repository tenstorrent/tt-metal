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

## State at 18:20 PST 11-27 (run 3281; the update of 17:50 PST, message id 1281: the 10 s cells first)
- Job 912 (set s158, 17:47 PST) failed in 5 s, exit 2: `ModuleNotFoundError: No module named 'fasth3_ab'` at the
  driver's import (pytest.ini runs importlib mode, so the test's folder is not on sys.path). Fixed in
  test_t893_drive.py (sys.path.insert as in t875's driver), copied into the tree by prep893.sh, collects on CPU.
- Job 922 was queued as `run893.sh s158` and sat first in blx04's queue. run893.sh now reads redirect.txt
  ("<job id> <set>"), so job 922 renders set s243 (the 10 s Sol cells) without losing its place.
- Chain: chain893c (run 3281), `SETS="s243 d243 t243 s158"`; it adopted job 922 as s243.1. The state of run 3258's
  chain is kept in chain893.state.r3258. blx04-submit.sh lets one FastH3 job into the queue at a time, and 8 FastH3
  chains share it: about one job of ours per 60-80 minutes.
- Post-processing: post893b (run 3281), post893.sh rewritten: scoring on blx04's places (`fasth3-score --local
  --list`, two lines a pass, one process at a time), order from vblist893.py: 10 s Sol cells (fast, motion, dynamic
  degree), then 10 s dense, then 6 s. Audio, PSNR and look images, tables and the sheet follow each batch of new clips.
  Markers: post10fast.done, post10.done, post.done. cells893.py lists the 10 s cells first, Sol before dense.
- Exabox scoring job 242309 (15 lines of the task 807 cell, never started) was cancelled at 18:16 PST with scancel
  over the shared connection (submit.sh cancel takes only runs under runs/); a line is in exabox's alloc.log.
- watch893 (run 3258) still reports progress for o93 every 5 minutes while clips or scores land.
- Wake probe: `bash tt-project/t893/wait893.sh 10fast` (then `10`, then `end`).
- Scoring order since 18:25 PST (vblist893.py): fast and motion of the 10 s Sol cells; then fast and motion of the
  10 s dense and the 6 s cells; dynamic degree last (it alone is about 30 h for 80 clips at one process at a time).
  So post10.done now means: fast dimensions and motion of the 10 s Sol cells are in (post893.sh's log line still
  says "every dimension"). Exabox at 18:22 PST (`submit.sh nodes`): no idle node of ours (a06u08 behind 3 jobs,
  the 110-row nodes behind 1 each, a07u02 unfit, a07u08 on the keep-off list). A wake that finds a node listed
  "usable" without "(busy" may send the dynamic-degree lines there: stop post893b, change the score line in
  post893.sh to `--exabox --list` with up to 24 lines a pass, relaunch under a new detach name.
- Scoring is the long part: one process at a time; a 6 s clip takes 3 min (fast), 10 min (motion), 19 min (dynamic
  degree), a 10 s clip about 1.5 times that. The 20 clips of the 10 s Sol cells: fast about 1.5-2 h, motion about 5 h,
  dynamic degree about 10 h. When an exabox node of ours is free again, `fasth3-score --list` (no --local) sends
  the rest there: change the one line in post893.sh and relaunch it under a new detach name.

## Preset of a passing cell (for its default-on change and the note to sulphur)
- 4 forwards: `num_inference_steps=5` in the pipeline call of this branch (the driver passes forwards + 1; 8 forwards
  is 9), MiniMaxH3Pipeline, model file H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors,
  H3_TRANSFORMER_LAYOUT=comfy_pruned, 1344x768, num_frames 243 (10 s) or 158 (6 s), no low-res first steps.
- Sol cells add `H3_SOL_ATTN=1` (nothing else of H3_SOL_*); dense cells leave it unset.
- The rest of the environment is run893.sh's (MINIMAX_H3_DYNAMIC_LENGTH=0, LTX_TRACED=1). Check sulphur's own name for
  the step count (its h3.py, read-only) before the note to sulphur is written.

## Post-processing files (all under /home/smarton/fasth3/data/t893)
- vb/<cell>__f<forwards>_s<seed>.<fast|ms|dd>.log: VBench logs (a `VB {json}` line each); vbsum893.json and
  post/vbsum.txt: per cell and dimension the means, the gap, the worst seed, and WORSE where the mean gap is below
  minus the 8-forward spread over seeds.
- audio893.json and post/audio.log: per clip raw and served audio numbers; export/<key>.m4a.
- psnr893.json and post/frames.log: first-pass PSNR and PCC per cell and seed.
- time893.json and post/time.txt: clip time per cell and arm in parts that sum to the clip.
- Sheet: /home/smarton/fasth3/private/steps4-sheet/ (png/<cell>_s<seed>_strip.jpg and _full{0,1}.jpg, mp4/<key>.mp4
  with the served audio, index.html from sheet893.py; the look text comes from t893/look893.json, not yet written).

## Found so far (6 s, text job, dense; task 807's clips, tested by 17:30 PST)
- Clip time: 8 forwards 10.07 s = 0.32 + 8 x 1.049 + 1.35; 4 forwards 5.81 s = 0.31 + 4 x 1.050 + 1.31; saves 4.26 s.
- VBench fast dimensions (5 seeds): subject +0.003, background +0.012, imaging +0.001: none worse. Motion and
  dynamic degree were being scored.
- Look (strips of all 5 seeds, two full-size pairs): 4 forwards clean, no seams, no artifacts; a little softer fur
  and snow than 8 forwards. A small green lens-flare dot sits on the 8-forward clip of seed 0.
- Audio: raw level 4.3 dB lower at 4 forwards (-42.9 against -38.6 LUFS); the served lift is at its +15 dB bound on
  all 10 clips, so served loudness is -27.9 against -23.8 LUFS; no clipping on either; floor and range alike.
- First pass: PSNR 16.9 dB, PCC 0.86 (two step counts give two different videos).

## Next step
Wake 1 (probe `wait893.sh 10fast` passes): the 10 s verdict, before anything on 6 s.
1. `cat /home/smarton/fasth3/data/t893/post/vbsum.txt post/time.txt`; `tail tt-project/t893/chain893.jobs`; any
   fail-<set> file (a failed job: quote its last 20 log lines and first error line, out/batch-<set>/run.log).
2. Look at /home/smarton/fasth3/private/steps4-sheet/png/f243_{t2v,fl2v}_sol_s{0..4}_strip.jpg (8 forwards above 4)
   and two full-size pairs; write the 10 s part of t893/look893.json; run sheet893.py.
3. `ttp note` the 10 s verdict (sheet path, VBench against 8 forwards per dimension scored so far, the look), and
   `ttp obligation progress o93`. Motion and dynamic degree follow (post10.done).
4. Hand off waiting on `wait893.sh end` (or `10` when the 6 s part is far off).
Final wake (probe `wait893.sh end` passes): look at the remaining cells, look893.json, sheet893.py, verdict per
length, clip times reconciled, the gap line against 3.7 s, the model card line, the preset of each passing cell as a
follow-up (default-on change and note to sulphur), result.json with the chat-ready message,
`ttp obligation receipt o93` once the sheet and verdict are checked.
