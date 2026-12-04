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
- [x] device job stage 1: jobs 509 (v1t) and 510 (v1tm025), exit 0, on 68ead95632ea. LINE: notes sent.
- [x] measure, TABLE-SHAPES.txt (stage 1), review lane (pass). [ ] ttp checks, land stage 1, notes (see 'Stage 1 write-up').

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

## Stage 1 write-up (written 14:07 PST 12-03) - DONE, do not redo
- Measuring: tt-project/t1253/measure1253.py + stage1.json (root commit d58039302dad). Run from tt-project/t1253/:
  fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I measure1253.py <stageN.json> <rows.json> > <block.txt>.
  stageN.json = {"pairs": [[label, one-pass clip, two-pass clip]], "singles": [[label, clip]]}; clip = name under
  data/t1253/out/<label>/ or [record json, exported mp4]. Head window only for 1344x768 (HEAD dict).
- Outputs: data/t1253/out/{stage1-block.txt, stage1-block-noted.txt, stage1-rows.json, table-head-stage1.txt, table-foot-stage1.txt}.
- /home/smarton/fasth3/private/two-pass-shapes/TABLE-SHAPES.txt written (160 lines = head + noted block + foot). Later stages
  APPEND below; nothing above rewritten. clips/ 12 mp4, crops/ 19 png.
- RULE-SHAPES.txt 93 lines: 1-65 original; 66-85 additions (vii) head pulse, (viii) seam numbers, (ix) single renders;
  86-90 correction to (viii); 91-93 note on the stamps. All written after stage 1's result, as dated additions (say so in hand-off).
- Looked at: 5 s, 6 s ErosMax and 5 s Mystic sheets (open, head, end, bottom), 10 s end, fallback end. No seam or garbage.
- first.py run on all 9 exports (lines in the table foot). Sound: present, not clipped at 5 s/6 s; 10 s has 4 full-scale
  samples, same as task 1236's clip (bit-identical), so not from this change.
- ttp slop --diff 51a4e808fa4c..68ead95632ea: one line "models: magic +1 (longest function now 3728 lines)" (report in self_check).
- ltx-rt tip checked 13:57 PST: still 51a4e808fa4c. tp-commit --check lists none of mine.
- Key numbers (blx04, timed second render; two-pass | one pass):
  ErosMax 5 s 7.83 | 6.52 s; hair 1.03 1.17 1.18 1.31 | 0.87 0.87 0.86 0.91; edge 0.92 1.05 1.06 1.12 | 0.82 0.87 0.88 0.89;
    luma -4.7 -4.1 -4.5 -6.4 | -7.2 -5.4 -6.2 -7.5; flicker text 0.27 | 0.55, leaves 0.20 | 0.35; head pulse 0.0 | 3.1 px.
  ErosMax 6 s 9.07 | 7.80 s; hair 1.04 1.20 1.30 1.40 | 0.86 0.86 0.85 0.94; edge 0.93 1.09 1.14 1.17 | 0.81 0.88 0.85 0.91;
    luma -4.7 -3.9 -4.7 -6.4 | -7.3 -6.0 -6.7 -8.6; flicker 0.29 | 0.45, 0.24 | 0.30; head pulse -1.4 | 7.1 px.
  Mystic 5 s 7.31 | 7.77 s (8 Euler); hair 0.97 1.03 1.09 1.21 | 0.87 0.85 0.82 0.85; edge 0.90 0.99 1.02 1.06 | 0.83 0.87 0.86 0.86;
    luma -5.2 -4.4 -5.2 -6.9 | -7.5 -5.8 -6.3 -7.5; flicker 0.25 | 0.75, 0.19 | 0.43; head pulse 8.3 | 4.0 px (both dip).
  ErosMax 10 s: two-pass one cold render (39.3 s, not a timed figure) | 12.93 s (task 1236); bit-identical to task 1236's clip;
    hair 1.05 1.20 1.25 1.48 | 0.88 0.86 0.80 0.82; head pulse -8.6 | 14.1 px.
  Fallback 5 s 1536x672: exit 0, the log line, one pass, 14.07 s cold (not timed).
  Head-pulse caveat: search bound 24 px per axis, several moves saturated; weak figure there.
  Warm: first two-pass request of a shape 30.9 s (5 s), 28.8 s (6 s); second compiles nothing.
- Jobs used 4 of 8 (careful count), 6.7 of 80 box-minutes.

## Next steps (from 14:07 PST)
1. ttp checks --target origin/ltx-rt (detached), then land: git fetch origin ltx-rt (tip must be 51a4e808fa4c),
   git switch -c ttp/t1253-learned-latent-upscaler-5-s-clips-the-we-land 68ead95632ea, ttp push --detach (--land if refused), switch back.
2. landed: note; note to sulphur (< 4000 chars, [Authored by AI]); ttp notify normal with the commit link; ttp obligation receipt o479.
3. Stage 2 job (chain "c", v1t): 4 s, 8 s, 15 s at 1344x768, each eu-w, eu, 2p-w, 2p; LINE: note within 5 min. Then stage 3 (chain "d").
4. Progress note + o479 progress due by 15:40 PST.

## Stage 1 LANDED (written 14:25 PST 12-03) - DONE, do not redo
- ltx-rt tip = 68ead95632ea991d7e87469b3d2626ac0a3eed53 (ttp push finished 14:19 PST; `ttp checks --target origin/ltx-rt`
  passed: 4 checks; runs/4611/checks.rc = 0; ponytail.json names the head, pass). Land branch `...-the-we-land` points at it.
- Sent: `landed:` note; note to sulphur c47d863addf88b53 (text: /home/smarton/fasth3/data/t1253/notes/sulphur-stage1.txt);
  `ttp notify` normal (queued until the run ends); `ttp obligation progress o479` at 14:23 PST. Next progress by 16:20 PST.
- Stage 1's 14 lossless .yuv files were deleted after export (records .json and clips/*.mp4 stay; no re-export possible).
- Review note left unfixed: stale comment pipeline_minimax_h3.py lines 721-724 ("frames split over the mesh's columns" no
  longer required). Not in a landing (a comment-only commit would need its own device job); name it in the hand-off.

## Stages 2 and 3 (queued 14:14 and 14:19 PST) - no new code, shapes added by device test and note
- Stage 2 = chain c: plan /home/smarton/fasth3/data/t1253/plan-c.txt (4, 8, 15 s 1344x768: eu-w, eu, 2p-w, 2p each),
  blx04 job 520; rc file tt-project/state/runs/4611/chain1253c.rc; list tt-project/t1253/stage2.json.
- Stage 3 = chain d: plan plan-d.txt (5 s, 6 s at 768x1344; 5 s 768x768; fallbacks 5 s 1024x768 and 768x1024 (fb, single
  cold renders); 6 s 768x768), blx04 job 522; rc file runs/4611/chain1253d.rc; list tt-project/t1253/stage3.json.
- LINE notes sent for both (14:16, 14:22 PST). Job count: 495, 496 (expired at the reboot, never ran), 509, 510, 520, 522
  = 6 of 8. Box time so far 6.7 of 80 min. A job that ends with exit 7 (570 s budget) makes the chain submit one more.
- clean1253.sh (detached as clean1253, rc runs/4611/clean1253.rc) removes each warm-up render's .yuv once its timed clip's
  .json exists, so both stages stay under 5 G (all frames would be 7.1 G). Ends when c.done and d.done exist.
- Probe for both chains: `ttp detach --check <rc file>` on chain1253c.rc and chain1253d.rc.
- On the wake, per stage (from tt-project/t1253/): read <c|d>.results, .done, .state; a failed job: last 20 log lines and
  first error line. Then `fasth3-cpu python_env/bin/python -I measure1253.py stageN.json /home/smarton/fasth3/data/t1253/out/stageN-rows.json
  > .../out/stageN-block.txt`; first.py -I on the exports; sound line per shape; look at crops (open, head, end, bottom);
  three log lines and program_cache_misses of the timed clips from the records; time reconcile from the records.
  Append "=== STAGE N SUMMARY ===", "=== STAGE N ROWS ===", "=== STAGE N NOTES TO THE ROWS ===" below stage 1's in
  TABLE-SHAPES.txt (nothing above rewritten). Padding: 4 s none, 8 s 57->64, 15 s 107->112; first pass of 768x1344 is 512x896.
  Head pulse at sizes other than 1344x768: "not measured at this size". Flicker windows scale with the size and land
  on other content at other ratios: say so. Then: `ttp note` with the shapes, note to sulphur (under 4000 chars,
  `[Authored by AI]`), `ttp notify` normal with the commit link, delete the stage's .yuv files (literal paths).
- Left as a `continue:` follow-up: portrait and square at 4, 8, 15 s (two more jobs = the cap's last two) and 7, 9,
  11-14 s (CPU-tested only). Not on sulphur's list until rows exist.
- Final hand-off: result.json in runs/<current run>/ with message lines C: S: T: Q: F: W: N: X:, cells, self_check.

## Post job (launched 14:27 PST 12-03) - the wake only reads its outputs

- `tt-project/t1253/post1253.sh 1796342700` runs detached as `post1253` (rc file
  `/home/smarton/fasth3/tt-metal/tt-project/state/runs/4611/post1253.rc`, log beside it). Root commit 139bd9bc3ea9.
- When chain c has ended with rc 0 it runs measure1253.py with stage2.json once (marker
  `/home/smarton/fasth3/data/t1253/out/stage2.tried`), writing `out/stage2-rows.json`, `out/stage2-block.txt`,
  `out/stage2-measure.err`, and first.py on the six exports into `out/stage2-first.txt`. The same for chain d and
  stage 3 (`stage3-*`). It ends when both were tried, or stage 2 was and 16:05 PST has passed.
- Broker line at 14:26 PST: 516 (quad) running, then 518, 519 (FastH3 tasks 1271, 1267), 520 (ours, stage 2),
  521 (sulphur), 522 (ours, stage 3). Estimate: 520 ends about 15:08 PST, 522 about 15:40 PST.
- On the wake: `tail -n 5` of post1253.log, c.results, d.results, c.done, d.done; then the stage blocks
  (`sed -n` by range), `out/stage*-first.txt`, the records' log lines and cache misses, the crop sheets; append
  stage 2 and stage 3 to TABLE-SHAPES.txt (form of stage 1), notes (landed-style shapes note, sulphur, notify),
  delete the stages' .yuv files by literal path, `ttp obligation progress o479` (due by 16:20 PST).
- If a stage was not measured (chain rc not 0): last 20 log lines and first error line of its job before naming a cause.

## Stages 2 and 3 MEASURED AND HANDED OVER (run 4641, written 15:30 PST 12-03) - DONE, do not redo

- No new code: every row is from ltx-rt commit 68ead95632ea. Jobs 520 (stage 2, 397 s, exit 0) and 522 (stage 3,
  310 s, exit 0). Rows, summaries, notes: `/home/smarton/fasth3/private/two-pass-shapes/TABLE-SHAPES.txt` (390 lines)
  and `STAGE23.txt` (96 lines) there; RULE-SHAPES.txt has one dated addition, never rewritten.
- Verdicts: 1344x768 at 4, 8, 15 s better (15 s two-pass head-pulse dip 12.7 px, weak figure); 768x1344 5 s not
  worse, 6 s better (two-pass moves more in the second half: motion, not shimmer); 768x768 at 5 and 6 s RUN, WORSE
  THAN ONE PASS by the luma line at one frame each (off the list); 1024x768 and 768x1024 fall back with the log line.
- List handed to sulphur (each with its blx04 row): ErosMax 1344x768 at 4, 5, 6, 8, 10, 15 s; Mystic 1344x768 5 s;
  ErosMax 768x1344 at 5 and 6 s. Fallbacks: 1536x672, 1024x768, 768x1024.
- Notes: sulphur d40773550aefd254 (15:15 PST, stages 2/3); user notify queued then (it was over 2000 characters and
  was cut after a whole sentence: say so in the hand-off). Scripts: root commits fec686b550d4 (look/still/move/crop
  1253.py) and 74eafb65e7ee (post1253b.sh, stage4-7.json). Ledger: #7238 (jit kept), #7239 (frames of jobs 528/529).

## Coordinator update 15:18 PST (acked) - DONE except where the wake adds the 10 s seconds

- Six points: 'stage 1 corrections' block (task #1276's five points X1-X5), seconds on one footing (text encode left
  out of both arms), why Mystic's one pass read slower, 10 s two-pass seconds or 'not timed', 'a shape goes on the
  list only with its blx04 row'. Budget raised to $110 (the tool shows $31.26: keep to what the tool shows).
- Written at 15:27 PST as the block 'Stage 1 corrections and one footing for the seconds' at the end of
  TABLE-SHAPES.txt and STAGE23.txt; sent to sulphur as note 792e157ac587146c (15:28 PST); second user notify
  (1646 characters) queued at 15:28 PST. Obligation o479 progress sent 15:28 PST (next due by 17:25 PST).
- One-footing seconds (two-pass | one pass): 16:9 4 s 7.06 | 4.94; 5 s 7.82 | 6.17; 6 s 9.06 | 7.79; 8 s 10.50 |
  9.00; 15 s 24.65 | 25.25; Mystic 5 s 7.30 | 7.42; 9:16 5 s 8.30 | 6.05; 6 s 9.63 | 8.32; 1:1 5 s 5.65 | 3.17;
  6 s 6.08 | 3.99. For new rows: render_s minus sections_s['encoder'] of each record.

## Jobs 528 and 529 (the cap's last two; submitted 15:24 PST 12-03) and the wake's steps

- Chain e = blx04 job 528, plan `/home/smarton/fasth3/data/t1253/plan-e.txt`: 768x1344 at 4, 8, 15 s (stage4.json).
- Chain f = blx04 job 529, plan `plan-f.txt`: 768x768 at 4, 8, 10, 15 s (stage5.json); optional `opt-f.txt`:
  768x1344 at 10 s (stage6.json), then a timed 1344x768 10 s pair (stage7.json). Each chain has max jobs 1: no
  retry (jobs 495, 496, 509, 510, 520, 522, 528, 529 = 8 of 8; box time before these two about 18.5 of 80 min).
- The cold 10 s two-pass record was moved to `out/v1t/v1t-ex4s-10-1344x768-f8-2p-s44-cold.json` (and
  `-cold.aud.npy`) so the driver renders a timed one under the old name. If the optional clips are cut, the cold
  record is still there: 10 s two-pass stays 'not timed'.
- Detached in run 4641: `chain1253e.rc`, `chain1253f.rc`, `post1253b.rc` under
  `/home/smarton/fasth3/tt-metal/tt-project/state/runs/4641/`. post1253b.sh measures stage 4 after e.done and
  stages 5, 6, 7 after f.done into `/home/smarton/fasth3/data/t1253/out/stageN-block.txt`, `-rows.json`,
  `-first.txt` (marker `stageN.tried`), skips a stage whose chain did not end 0 or whose records are missing (it says
  so in post1253b.log), removes the warm-up `-w.yuv` files, and before stage 7 prints whether the timed 10 s latent
  equals the cold one and task #1236's.
- Wake steps: (1) `tail -n 12` of post1253b.log, e.results, f.results, e.done, f.done. (2) A chain not 0 (16 = plan
  not all kept in the one job): quote the job log's last 20 lines and first error line; measure the kept pairs by
  hand (`fasth3-cpu python -I measure1253.py <a stage json of the kept pairs> out/<x>-rows.json`). (3) Read the
  stage blocks by range; judge each shape by RULE-SHAPES.txt (iv); where a flicker window is not still, look at the
  pair clip or crop sheet (look1253.py, still1253.py, crop1253.py). (4) Append rows + summaries + one-footing
  seconds to TABLE-SHAPES.txt, write STAGE4.txt. (5) Final list to sulphur (`ttp note --to sulphur`, under 4000
  characters, [Authored by AI]) and the user (`ttp notify`, under 2000 characters, commit link, file path): each
  listed shape with its blx04 row; 10 s two-pass seconds if stage 7 ran. (6) Delete the timed .yuv files by literal
  absolute path, close ledger #7239. (7) result.json `done` with the C: S: T: Q: F: W: N: X: lines and follow-ups:
  stale comment at models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py lines 721-724; default-on (sulphur
  sends the keys on listed shapes); square luma and portrait motion with native-ratio start pictures or more
  seeds; removal of `/home/smarton/fasth3/data/t1253/jit` and the tree copy.

## Wake of 15:40 PST 12-03 (run 4648): spec change only, jobs not ended yet

- Woken by the coordinator's 15:27 PST update, not by the jobs: acked (`update:` note 15:43 PST). o479 left the open
  list with a receipt after stage 1; stages 2 and 3 are order entry o483. RECORD NO RECEIPT on any order entry
  (the coordinator does it from the hand-off). Progress only: `ttp obligation progress o483 "<evidence>"` (sent
  15:44 PST; next by 17:40 PST). In the wake steps above read 'o479 progress' as 'o483 progress'.
- At 15:42 PST: job 528 running since 15:38 PST, 529 first in line; chains e, f and post1253b alive in run 4641
  (rc files not written yet). Nothing else changed; the seven wake steps above stand.

## Run 4652 (15:53-16:20 PST 12-03): jobs 528 and 529 read, final list sent. TASK ENDS HERE (no blx04 job left: 8 of 8)
- Job 528 (316 s, exit 0) and job 529 (405 s, exit 0), tree 68ead95632ea; about 30.5 of 80 box-minutes in all.
- Judged by RULE-SHAPES.txt (not touched since 15:15 PST): 768x1344 4 s not worse (detail 6-9 % under, inside 10 %),
  8 s not worse, 10 s and 15 s worse (luma at one frame: off the list); 768x768 4 s, 10 s, 15 s better, 8 s picture
  better but 2 sound samples at full scale ((ii) c by its letter: off the list); 1344x768 10 s timed 14.23 | 13.28 s.
- Flicker windows at portrait and square: not on a still region (all eight sheets looked at); two seam flags looked at
  enlarged: no seam. Extra motion in two-pass at 768x1344 4 s, 8 s and 768x768 4 s, 10 s: open point.
- Written: TABLE-SHAPES.txt lines 393-625 (appended, first 390 lines unchanged), STAGE4.txt (72 lines).
- Sent: sulphur note 68fb036d8d51bd3e (16:09 PST); user notify queued (text: data/t1253/notes/notify-final.txt, 1964
  chars); `ttp note` final list; o483 progress 16:09 PST (no receipt recorded by this task).
- Housekeeping: 18 .yuv files deleted, ledger #7239 closed. Ledger #7238 (jit 10.3 G + tree-68ead95632ea 254 M under
  /home/smarton/fasth3/data/t1253) stays open until 2026-12-10: a follow-up for blx04 rows at 7, 9, 11-14 s would use
  it; if none starts, `rm -rf /home/smarton/fasth3/data/t1253/jit` and close #7238.
- Final list: S2P ErosMax 1344x768 4, 5, 6, 8, 10, 15 s; Mystic 1344x768 5 s; ErosMax 768x1344 4, 5, 6, 8 s; ErosMax
  768x768 4, 10, 15 s. S2P-CPU 7, 9, 11-14 s; Mystic elsewhere. S1P 1536x672, 1024x768, 768x1024. OPEN 7, 9, 11-14 s,
  Mystic beyond 5 s 16:9.
- result.json written in runs/4652 (status done) at 16:16 PST; five follow-ups named there. Nothing is left in this task.
- 16:13 PST: the times above and the stamps in TABLE-SHAPES.txt (lines 393, 614) and STAGE4.txt (line 1) were set to
  the files' real write times (they had been written from a guessed clock, 5 to 22 minutes ahead). No sent notice
  carried a time. Nothing else in those files changed.

- 16:19 PST 12-03: the hand-off check sent the hand-off back once for the de-slop scan (models: magic +1). Answered, not fixed: the one new number literal of 68ead95632ea is the frame axis `dim=2` in the padding line of latent_upscaler_minimax_h3.py (51 to 52 literals in that file, the other two model files unchanged). It stays (landed, reviewed, the 15:40 PST update says land nothing more) and is in the code follow-up with the stale comment. result.json rewritten with that answer in summary and self_check.
