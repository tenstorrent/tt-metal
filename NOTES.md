# t1253 working notes (read this first after a compact; do not re-read sources)

Run dir NOW: /home/smarton/fasth3/tt-metal/tt-project/state/runs/4611 (4590 was the run before the reboot). Base 51a4e808fa4c (ltx-rt tip at spec time).
Promise: stage 1 on ltx-rt with blx04 rows by 18:00 PST 12-03; `late:` note at 15:30 PST if device job not through.
Notes at least every 2 h (D: note 12:06 PST). o479 progress every 2 h with evidence.

## Design (done, D: note sent 12:06 PST)
- Upscaler: pad low-res latent in time to next multiple of 8 frames (repeat last frame, <= 7, all on last mesh
  column), zero pad frames' normed features before each temporal conv (keep mask through the frame GroupNorm),
  crop after. chip_shapes no longer raises for frames; still raises ValueError for target rows % 4.
- Fallback (pipeline): _lowres_stage returns None + one log line
  "low-res first stage does not run for {T} latent frames at {W}x{H}: {reason}; one pass at full size";
  _denoise_and_decode drops refine when LOWRES_STEPS env > 0 and first pass did not run.
  Reasons: "{scale} of this size is not a smaller one on the patch grid" (4:3, 3:4),
  "the target's 42 latent rows do not split over the mesh's 4 rows" (21:9),
  "its reference rows have no low-res form", "its N forwards leave none of the request's M for full size" (warm-up too).
- Shapes: 16:9 48x84, 1:1 48x48, 9:16 84x48 run at every length 4-15 s; 21:9 42x96, 4:3 48x64, 3:4 64x48 fall back.

## State
- [x] code + tests committed: 68ead95632ea (5 files, +149 -36). Commit needs `SKIP=check-models-do-not-import-tests`
  (that hook fails on models/tt_dit/tools/diffvae_bench.py:756, same on base; not ours).
- [x] CPU tests on head: both files, 89 passed (state/runs/4590/out/clip-2.log). Wrapper: /tmp/t1253_cpu.sh <tree> <pytest args>
  (task 1140's build worktree t1140-land on PYTHONPATH/LD_LIBRARY_PATH, python_env, TTP_NO_DEVICE=1).
- [x] new tests on base sources (51a4e808fa4c's 3 source files under the head's tests): upscaler file: ImportError
  pad_frames (collection error); lowres file -k "recipe_runs_at_every_length or cannot_run_renders_one_pass": 8 failed
  (ValueError "37 frames and the target's 84 rows do not split over a 4x8 mesh"; old line "8 low-res first steps do not
  apply to this request: all at full resolution"). Log: state/runs/4590/out/clip-3.log and the next clip log.
- [ ] device job stage 1 (copies of t1236 scripts in tt-project/t1253/), LINE: note
- [ ] measure, TABLE-SHAPES.txt, review, land, notes

## Device jobs (stage 1), written 13:10 PST 12-03
- Landing head = 68ead95632ea991d7e87469b3d2626ac0a3eed53 (parent 51a4e808fa4c = ltx-rt tip at 12:53 PST; re-fetch before landing).
- Task folder /home/smarton/fasth3/tt-metal/tt-project/t1253/: prep1253.sh (ran), run1253.sh, drive_t1253.py, blx04-submit.sh
  (own copy, direct broker submit), chain1253.sh; committed in the root as d51ee529217b (tp-commit).
- Data: /home/smarton/fasth3/data/t1253/{tree-68ead95632ea,jit (reflink of t1230's),dit_cache,frames,out,tmp}.
- Job A = chain "a", label v1t, blx04 job 495 (submitted 13:05 PST, place 2): 5 s eu-w, eu, 2p-w, 2p; 6 s the same four;
  ex4s-5-1536x672-f8-fb-s44 (21:9 fallback); ex4s-10-1344x768-f8-2p-s44. Exit 7 = budget ran out, the chain submits one more
  job that renders the rest (max 2 jobs). Detach rc: tt-project/state/runs/4590/chain1253a.rc; marker t1253/a.done; t1253/a.results.
- Job B = chain "b", label v1tm025, blx04 job 496 (13:06 PST, place 3): 5 s eu-w, eu, 2p-w, 2p at 8 forwards.
  Detach rc: tt-project/state/runs/4590/chain1253b.rc; marker t1253/b.done.
- LINE: notes sent by hand for both (13:07, 13:08 PST). Jobs used: 2 of 8.
- Outputs per clip: /home/smarton/fasth3/data/t1253/out/<label>/<label>-<token>.{yuv,aud.npy,json}; renders.jsonl; run.log.
- Token: ex4s-<s>-<W>x<H>-f<forwards>-<eu|2p|fb>-s44[-w]. Pixel frames: 4 s 107, 5 s 124, 6 s 158, 8 s 192, 10 s 243, 15 s 362.

## Reboot 13:12 PST 12-03 (written 13:28 PST, run 4611)
- blx04 rebooted about 13:12 PST. Jobs 495 and 496 expired in the queue, never ran (0 box-minutes). /tmp/t1253_cpu.sh is gone
  (recreate only if CPU tests must run again: env of tt-project/worktrees/t1140-land on PYTHONPATH/LD_LIBRARY_PATH, python_env,
  TTP_NO_DEVICE=1).
- Chains relaunched 13:21 PST in run 4611 (same names, same plans): chain a -> job 509 (running since 13:23 PST),
  chain b -> job 510 (place 1 behind 509). LINE: note sent 13:26 PST.
- Detach rc files now: tt-project/state/runs/4611/chain1253a.rc and chain1253b.rc (not runs/4590).
- Job count, careful reading: 495, 496, 509, 510 = 4 of 8 (the chain's own count treats the two expired ones as no try).
- Review lane: no ponytail.json in runs/4590; rerun it in run 4611.
- New run dir: /home/smarton/fasth3/tt-metal/tt-project/state/runs/4611 (result.json goes there only).

## Stage 1 device results (written 13:40 PST 12-03)
- Job 509 (v1t, 272.2 s, exit 0, 10 clips) and job 510 (v1tm025, 128.8 s, exit 0, 4 clips), tree 68ead95632ea. 6.7 of 80 box-min.
- Review lane: pass, one note (stale comment pipeline_minimax_h3.py:722-724); runs/4611/ponytail.json names 68ead95632ea.
- Clip json keys that matter: upscale_log (the three lines, or the fallback line), program_cache_misses, step_s, sections_s, render_s.
- Timed render_s (second request), blx04: v1t 5 s one pass 6.521 | two-pass 7.834; v1t 6 s 7.802 | 9.067;
  Mystic 5 s (8 Euler) 7.774 | two-pass 7.312. 21:9 5 s fallback (single cold render, 8 lcm) 14.065. 10 s two-pass cold 39.333.
- All timed renders: program_cache_misses all 0 (no compile/trace on the second request). Warm-up two-pass: denoising misses 67 (5 s), 60 (6 s).
- Three lines at 5 s and 6 s (v1t and Mystic): 'low-res first stage: 8 of 8 forwards at latent 32x56',
  'learned latent upscale to 84x48: 0.219s' (6 s 0.215s, Mystic 0.194s), 'refine pass: 3 forwards from sigma 0.813'.
- Fallback line (5 s 1536x672): 'low-res first stage does not run for 37 latent frames at 96x42: the target's 42 latent rows do
  not split over the mesh's 4 rows; one pass at full size'.
- Time split, v1t 5 s two-pass: steps sum 6.494 (8 low-res 0.32-0.52, then 1.26 with the upscale, 0.82, 1.15), sections
  enc 0.012 + vae_encode 0.184 + denoise 6.5 + audio 0.393 + vae 0.696 = 7.785, render 7.834, residue 0.05.
  v1t 5 s one pass: steps 4.424, sections 6.479, render 6.521. 6 s two-pass: sections 9.007, render 9.067; one pass 7.762 / 7.802.

## Next steps
1. When a.done / b.done exist: read a.results, run.last.log tail (<= 60 lines), each <name>.json's kept log lines and render_s.
2. Measure: own copies of t1236's post1236.sh + pair1236.py (export x264 veryfast crf 17, detail/luma at 0/8/24/120-or-last,
   flicker via /home/smarton/chat-run/first.py -I, crops, last frames + bottom rows for seams, sound present/not clipped),
   through fasth3-cpu. Write TABLE-SHAPES.txt, copy clips/crops to /home/smarton/fasth3/private/two-pass-shapes/.
3. Review lane (opus subagent on git diff 51a4e808fa4c..68ead95632ea), ttp slop, ttp checks --target origin/ltx-rt.
4. Land: git switch -c <branch>-land 68ead95632ea (if ltx-rt still 51a4e808fa4c), ttp push --detach; landed: note; note to
   sulphur; ttp notify normal; ttp obligation receipt o479.
5. Stage 2 (4, 8, 15 s) and stage 3 (768x768, 768x1344, fallbacks 1024x768, 768x1024) by device jobs, <= 6 more jobs.
- Progress note + o479 progress sent ~13:42 PST; next due by 15:40 PST. Head-pulse row (task 1260's rule) to add per start-picture clip.
