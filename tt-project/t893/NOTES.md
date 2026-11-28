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

## State at 17:37 PST 11-27 (run 3258)
Three detached jobs of run 3258 (logs and .rc files in tt-project/state/runs/3258/):
- chain893b: the job chain (chain893.sh). Job 912 (set s158) queued on blx04 at 17:28 PST behind 910 (sulphur) and
  911 (t875); then s243, d243, and t243 only if task 875's ten dense 10 s text clips are not on disk by then.
- post893: post-processing (post893.sh). While the chain runs it scores each new clip on exabox CPUs
  (`fasth3-score --exabox --list`); after the chain's end it scores the rest, runs the audio export (audio893.py),
  the PSNR and look images (frames893.py), the VBench table (vbsum893.py) and the clip times (time893.py).
  End marker /home/smarton/fasth3/data/t893/post.done ("<rc> <score lines left>"); logs in data/t893/post/.
- watch893: reports progress for obligation o93 every 5 minutes while new clips or scores land.
All scripts resume: a rerun (new detach name, e.g. post893b) skips what is on disk.
- First scoring round: exabox job 242309 (bh-glx-120-a07u02, 24 min, 15 lines of the task 807 cell), started 17:31 PST.
- If post893 ends early with rc 1 (three scoring rounds in a row without progress, e.g. exabox out of inodes) while the
  chain still runs: wait for chain.done, then rerun post893.sh under a new detach name; it resumes.
- Hand-off of run 3258: waiting on `ttp detach --check tt-project/state/runs/3258/post893.rc`.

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

## Next step (the wake after post893 ends)
1. Read data/t893/post/{vbsum,time}.txt, audio.log, frames.log; check chain893.jobs and any fail-<set> file (a
   failed job: quote its last 20 log lines and first error line).
2. Look at the strips and full-size pairs of all 8 cells x 5 seeds; write t893/look893.json; run sheet893.py.
3. Verdict per length, clip times reconciled, the gap line against 3.7 s, the model card line; result.json with the
   chat-ready message; `ttp obligation receipt o93` once the sheet and verdict are checked.
