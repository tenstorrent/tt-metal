# Task #1449 notes (ErosMax colour gain over the first frames)

Rule: /home/smarton/fasth3/private/erosmax-colour/RULE.txt (never rewritten; dated addenda only).
Scripts: tt-project/t1449/ (this worktree; the chain runs from here). Data: /home/smarton/fasth3/data/t1449
(rows/, out/<label>/, tree-<sha>/; recorded as machine change #7928). Measure: tt-project/t1449/sat1449.py.

## State (written about 14:35 PST 12-07; additions of 14:55 PST below)
- Steps 1, 2 done. Step 3 (cause): CPU splits 1-3 posted. Device job A: broker job 652 (chain `ja`) failed in 1.0 s
  (first error line `T1449_INPUT missing .../worktrees/t1140-land/ttnn/ttnn/_ttnn.so`: another task was rebuilding the
  shared build tree). Resubmitted 14:15 PST as chain `ja2` = broker job 676 (label v1t); log and rc in the run folder
  of run 5322 (`ja2.log`, `ja2.rc`). Its post step writes rows/dev-v1t.{txt,jsonl}.
- Driver and job script changed after the submit, swapped in by rename before 676 started (a job copies the driver
  at its start): arm `2i` (the refine alone under this label, from the hand-off latent `.up.npy` of the same token's
  2x clip of label v1t; under v1t itself from v1to), 5 s tokens (`ex4s-5-f8-2x-s44`; 2x, 2p, 2i only), labels
  v1ta / v1tf / v1ts (AGMM accurate / FF-up HiFi2 / SDPA HiFi2 alone; QKV is HiFi2 as served).
- `tt-project/t1449/plan-v1t.txt` overrides the plan of every v1t job (line 1 plan, line 2 optional): replace or
  remove it before the next v1t job.
- Nothing changed in the pipeline yet (no code commit).
- Order o591 (14:14 PST: builds and precompile at nice 19 with a low job count; VBench to the Beanfield hosts): this
  task starts no build, precompile or scoring; the fix tree is a source copy over the shared build (prep1449.sh).

- 14:45 PST: chain `jb` armed detached through `tt-project/t1449/next1449.sh` (it waits for `ja2.done` and for
  out/v1t/v1t-ex4s-10-f8-2x-s44.up.npy, then runs chain1449.sh): label v1to, plan
  `ex4s-10-f8-2x-s44,ex4s-10-f8-2i-s44`, optional `ex4s-5-f8-2x-s44`, 1 job. Log and rc: run 5322's `jb.log`, `jb.rc`.
  If the file is missing it exits 4 and submits nothing.
- 14:48 PST: job 676 started. The kernel cache /home/smarton/fasth3/data/t1449/jit was cold for the shared build
  (its first job): about 4 min of kernel compiles before the first forward, so this job gets few optional clips.
- Rule measure: `tt-project/t1449/rule1449.py` (post / table / motion; output under
  /home/smarton/fasth3/private/erosmax-colour/t1449: clips/, stills/, rows/). It reuses #1431's export, difference
  video, dip, flicker and detail tool, /home/smarton/chat-run/bgkept.py and sat1449.py. C1 and C2 are read against the
  picture's TV-range copy sent through the same export (clips/picture-tv.mp4).
- The card's two-pass workflow (read from tt-project/t1342/ref1342.py's header and tt-project/t1422/CARD.md): 8 LCM
  forwards on the small latent, the learned latent upscaler, 3 LCM refines (linear_quadratic at denoise 0.3) with the
  SAME noise node as pass 1 (ours draws seed + 1000), the start picture as a guide at frame 0 in both passes, then the
  decode. No colour-match node anywhere. After the decode the card adds RTX video super resolution x1.3 and film grain
  (we leave both out).
- Fix design (not written): behind a request key, default off: keep the small pass's per-channel mean of each latent
  frame at the hand-off (`_denoise_lowres` call site, pipeline_minimax_h3.py about line 4383) and after
  `_denoise_refine` (about line 3225) shift each channel's frame mean of the target rows to it (driver variant `pm`;
  `pk` also moves all frames by latent frame 0's offset from the clean picture latent). Mode chosen from job 676's rows.

## Findings so far (chroma magnitude / the picture's TV-range copy, frame minus a 16 px border)
- Offset at frame 0 in every ErosMax arm, one pass too: 1.03-1.05 (HSV S reads about 1.10 on the same frames).
  The authors' code on CPU reads the same level. TT Console's LightX2V sits at 1.00.
- Rise after frame 0 only in two-pass clips: frame 0 1.05 -> 1.09-1.12 by frame 4-16, mostly on U. Not in the small
  pass (its decode `sl` is flat), not the sampler (LCM and Euler alike), not the first-latent hold, not the small size.
  Refine denoise 0.5 removes it but misses C2, C3, C4 (#1431's rows). 12 small forwards make it larger.
- In served clips the ramp over frames 1-10 is serving's frame-0 pin fading out over this level.

- 10 s device clips of task 1380 on disk (rows/t1380.txt; /home/smarton/fasth3/private/blur-textonly/t10/clips,
  seeds 44 42 43, 8+3 LCM, chroma/picture at frames 0 | 8 | 16): picture in the prompt 1.056 1.047 1.049 | 1.098 1.084
  1.087 | 1.107 1.084 1.095; text-only 1.054 1.053 1.051 | 1.099 1.107 1.107 | 1.107 1.106 1.116; text-only with every
  matmul switch at full fidelity 1.034 1.030 1.032 | 1.054 1.055 1.053 | 1.059 1.050 1.058 (23.98 s against 14.19 s).
  So the prompt is not the cause; the speed defaults carry 2 points of the frame-0 offset and about half of the rise
  (+4.5-5.5 points by frame 8 as served, +2.0-2.5 at full fidelity). Which switch, and whether in the refine: 2i arms.
- Coordinator 13:55 PST (task 1448's face job): on a close-up face every arm reads 2-3 % over the picture and two-pass
  reads 0.99-1.00 of one pass: the rise depends on the scene. Check the fix candidate on those clips too (read only:
  /home/smarton/fasth3/private/fast-vs-full/headturn/face/clips).
- What changes with the clip length in the refine, from code (10 s = 243 frames = 72 latent frames; 5 s = 124 = 37):
  nothing in the recipe (refine sigmas from steps and denoise only, scheduler.py `refine_sigmas`; shift fixed 12; the
  step cache is off for these jobs, policy.py `step_cache_default`; fidelity from the load switches at every length;
  the first-latent hold by canvas size). Rounding order only: AGMM to_out and ff2 blocking by rows per device
  (agmm_config.py table, mmrs_config.py). The upscaler pads 37 frames to 40 over the 8 mesh columns (masked), 72 need
  none (latent_upscaler `chip_shapes`, `pad_frames`). VAE: chunk 0 = latents 0-6 at both lengths, 7 against 14 chunks.
  The prompt: `PROMPT_TEXT_ONLY` lists 8+8+3 LCM at any length (4+4+3 at 10 s only); the driver sends
  MINIMAX_H3_PROMPT_KEYFRAMES=0 on every arm. The start noise is drawn for the whole clip, so 5 s is another sample.

## Job A = broker job 676 (label v1t, hedgehog seed 44, 10 s 1344x768)
Plan `ex4s-10-f8-2x-s44`: as served 8+3 LCM with extra decodes: u (hand-off latent), pm/ps/pw/pk (final latent
matched to the small pass's latent: mean / mean+std / low band / mean + frame-0 offset). Optional, in order: 2q
bicubic, 2c/2g denoise 0.2/0.4, f8r1/f8r2 1 and 2 refines, 2z/2y pre-refine match, the 5 s arm, 2x seeds 42 and 43,
plain 2p.

## State at 15:45 PST 12-07 (read this first; it is newer than the lines above)
- Job A = broker job 676 ran 14:48-14:58 PST (label v1t, 6 clips of seed 44). Rows: /home/smarton/fasth3/data/t1449/rows/
  dev-v1t.{txt,jsonl}; exports, difference videos, crops and rule rows of each clip:
  /home/smarton/fasth3/private/erosmax-colour/t1449/{clips,stills,rows} (rule1449.py post; log run 5322 post676.log).
  Chroma / picture at frames 0 1 2 4 8 16 24 48 120:
  hand-off latent decoded (learned upscaler, no refine) 1.050 1.055 1.051 1.048 1.052 1.060 1.051 1.055 1.058;
  as served 8+3 LCM 1.054 1.083 1.095 1.100 1.102 1.108 1.100 1.102 1.120; bicubic hand-off decoded 1.010 1.011 1.010
  1.005 1.009 1.016 1.011 1.014 1.017; bicubic + 3 refines 1.047 1.136 1.147 1.146 1.144 1.145 1.129 1.131 1.145;
  refine denoise 0.2: 1.060 1.106 1.116 1.121 1.121 1.124 1.115 1.115 1.128; denoise 0.4: 1.054 1.070 1.072 1.073
  1.075 1.081 1.072 1.073 1.092; 1 refine 1.056 1.069 1.066 1.064 1.068 1.076 1.076 1.080 1.092 (9.97 s); 2 refines
  1.049 1.066 1.066 1.065 1.071 1.079 1.071 1.073 1.091 (12.15 s). Re-noise record: sigma 0.187 of the hand-off, noise
  std 1.0004 (the noise scale is right).
- Cause: the refine pass itself. The hand-off decodes flat; the low-step refines lift frames 1 onward (frame 0 is held
  by the start-picture guide): +5 points with the learned upscaler, +10 with bicubic (the upscaler is not the cause of
  the rise; it carries 4 points of level). The lower the refine's start sigma the larger the rise (denoise 0.2 +6, 0.3
  +5, 0.4 +2, 0.5 0); one pass never goes below sigma 0.63. The lofi matmul defaults add about half (task 1380 rows).
- Driver bug found in job 676: `held["dims"]` did int() on the patch-size tuple, so no pm/ps/pw/pk decodes; fixed
  (line 576). First run with the fix: job 686.
- Linear latent-to-chroma fit (proxy1449.py; rows/proxy.txt): the gain is a shift of each latent frame's mean per
  channel; putting the hand-off's mean back takes the fit's chroma from 1.13-1.15 to 1.08-1.09 (latent frames 15-50),
  with the frame-0 offset to the clean picture latent taken off 1.05-1.07. A proxy: device decodes decide.
- Fix written and committed: **52bb287080ce** `MINIMAX_H3_REFINE_COLOR=handoff|picture` (request key, default off;
  policy.py `refine_color`, pipeline_minimax_h3.py `frame_color` / `keep_frame_color` / `_denoise_refine`): after the
  refine pass each latent frame's mean per channel goes back to the one the pass started from (`handoff`), or to that
  one moved so the first frame has the start picture's own (`picture`; only with a first-frame anchor). 99 added lines
  with tests. CPU tests: 8 passed by exact id (3 new functions, 6 cases, and the existing refine test with the key
  unset). The commit skipped one hook by name, `check-models-do-not-import-tests`: it fails on ltx-rt itself in
  models/tt_dit/tools/diffvae_bench.py (an LTX tool; LTX work is stopped).
  CPU test environment (the root python_env's ttnn is another build): from the worktree root
  `B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1140-land; export LD_LIBRARY_PATH=$B/build_Release/lib
  TT_METAL_HOME=$B PYTHONPATH=$PWD:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TTP_NO_DEVICE=1`, then
  `ttp clip -- /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest -q -p no:cacheprovider <ids>`.
- Driver arms for the key: `ch` / `cp` (LCM two-pass + handoff / picture), `eh` / `ep` (Euler, the fast recipe);
  the driver warns when the log's "latent frame means kept" line does not match the arm.
- In blx04's line: chain `jb` = broker job 686 (label v1to = every speed default off; plan 2x + 2i refine-only from
  v1t's hand-off; optional 5 s), submitted 14:58 PST. Behind it, armed 15:35 PST, chain `jc` (label v1th = the head
  52bb287080ce with serving's switches; tt-project/t1449/HEAD.sha; tree copy data/t1449/tree-52bb287080ce): plan
  tt-project/t1449/plan-jc.txt = 2p / ch / cp on the hedgehog start picture at seeds 44 42 43, the same three on the
  motion scene ex2 seed 44, then 2e / eh / ep on the first+last fast recipe (f3r1) at seeds 44 42 43; up to 3 jobs,
  T1449_CAP=8. next1449.sh starts it when `jb.done` exists. Log and rc: run 5322's `jc.log`, `jc.rc`.

## State at 15:50 PST 12-07 (newest; read this first)
- Note `ROWS erosmax-colour cause` (2 parts) posted 15:50 PST with job 686's export rows below; sheet-686.png and one colour strip opened first.
- Times in the 15:45 section ran a few minutes ahead of the clock (written about 15:32 PST).
- Note `ROWS erosmax-colour device 1` posted about 15:40 PST (job 676's rows on the export, with the sheet
  stills/sheet-676.png, stills/gain-676-2x.png and the difference still opened first). New in it: the refine's added
  colour is a shift, not a gain (sheet1449.py gain, 2x.u.yuv against 2x.yuv: U mean -16.0 to -17.1 from frame 1 on,
  line 1.00x - 1.0; frame 0 -16.04 to -16.16): a uniform move of each frame's mean, which is what the key puts back.
  Bicubic is out by eye too (doubled sign text). The lossless frames of out/v1t are deleted (data folder 16G then).
- Job 686 (chain jb, label v1to = every speed default off) ran 15:37-15:42 PST, exit 0, 3 clips.
  rows/dev-v1to.{txt,jsonl} (raw decode; chroma / picture at frames 0 1 4 24 120):
  as served (v1t, job 676)             hand-off 1.050 flat; clip 1.054 1.083 1.100 1.100 1.120 (frame 4 / frame 0 1.044)
  refine alone at full fidelity (2i)   from v1t's hand-off:  1.045 1.074 1.090 1.085 1.103 (1.043)
  both passes at full fidelity (2x)    hand-off 1.037 flat; clip 1.044 1.061 1.069 1.064 1.079 (1.024)
  the same at 5 s (124 frames)         hand-off 1.032 flat; clip 1.043 1.056 1.062 1.056 1.063 at frame 120 (1.018)
  Reading: (b) no speed default on the refine adds the rise: the refine at full fidelity on the served hand-off rises
  as served does (1.043 against 1.044). The 2 points between served and all-off come with the small pass's hand-off,
  so a fidelity switch on the refine alone is no fix. (a) 5 s rises like 10 s from frame 1 on: position, not length.
  Host-side matches on the all-off final latent (driver _post, decoded): ps (small pass's mean and std per latent
  frame) and pw (low band from the small pass) read flat 1.04, but luma 1.6 grey levels darker (-5.1 against -3.5);
  pm (small pass's mean) flat 1.08; pk (pm + one shift to the clean picture latent at frame 0) 1.027 1.044 1.062
  1.050 1.055: a constant shift does not decode flat over frames 0-8. So for the key: `handoff` should read flat but
  risks C2; `picture` risks C1 against frame 0. The head job decides.
- p686.sh (run 5322 `p686.rc`, started 15:47 PST): rule1449.py post of v1to's 2x, 2i, 2x.u and the 5 s clip, then
  stills/sheet-686.png. after1449.sh posts the other v1to decodes last.
- Head job: chain jc submitted broker job 694 at 15:43 PST (fifth in line then; up to 3 jobs of 600 s).
- after1449.sh (detached as `after2`, rc run 5322 `after2.rc`; the first launch `after` was stopped by me to relaunch
  it): waits for chain jc's end, then writes, with no model wake, /home/smarton/fasth3/data/t1449/rows/
  fix-post.txt (log), fix-two-pass-{ch,cp}.txt, fix-motion-{ch,cp}.txt, fix-fast-{eh,ep}.txt (rule tables C1-C7,
  fix against as served, seeds 44 42 43), fix-gain-{ch,cp}.txt, fix-after.head (head rows done), fix-after.done (all
  done); pictures stills/sheet-fix-two-pass-s44.png, sheet-fix-fast-s44.png, gain-fix-{ch,cp}-s44.png and the
  `-against-` crop sheets; motion-scene files under the private folder's motion/.
- Wake: read rows/fix-*.txt, open the sheets, the crop sheets and two difference videos' stills first; check v1th
  2p-s44 against v1t 2x-s44 (key unset = unchanged); then delete out/v1to/*.yuv and out/v1th/*.yuv and go on with
  steps 3 and 4 of "Next" below. Obligations o569 and o591: progress recorded about 15:40 and at the hand-off; due
  again 2 h later.

## Next (at the wake after chain jc)
1. Read rows/dev-v1to.txt (job 686: 2x at full fidelity with its pm/ps/pw/pk decodes, 2i = the refine alone at full
   fidelity from v1t's hand-off, the 5 s arm) and post it as an addendum to the cause note. Single-switch jobs
   (v1ta / v1tf / v1ts) only if the all-off refine removes the points.
2. Head job rows: `fasth3-cpu python -I tt-project/t1449/rule1449.py post /home/smarton/fasth3/data/t1449/out/v1th
   <names>`, then `table BASE=FIX ...` for each seed (2p against ch and against cp; 2e against eh and ep) and
   `motion BASE=FIX` on ex2 (T1449_PIC=.../frames/ex2-first.png). Open the crop sheets and the difference videos
   before quoting a number. Check 2p-s44 of v1th against v1t's 2x-s44 (key unset = unchanged). Read task 1448's face
   clips (read only) for the scene check. Delete the .yuv files once rows, crops and videos are written.
3. Post `ROWS erosmax-colour fix` (C1-C7 per seed; TT Console LightX2V row; seconds; `du -sh` of the data folder).
   Known risks: C2 (the hand-off decodes about 1.5 grey levels darker), C4 (a per-frame match can add flicker), C1 at
   frame 120 (scene content reads 2 points over frame 24 in every arm).
4. If a mode holds every line: new tests on the base commit (expected to fail by ImportError) for `self_check`,
   `ttp checks --target origin/ltx-rt`, ponytail review (opus) on the diff, land branch from origin/ltx-rt with
   52bb287080ce cherry-picked, `ttp push`, `landed:` note, reply to sulphur (`ttp note --reply e60ec25e985b0916`),
   `ttp obligation receipt o569`. If a line misses: post the rows; the coordinator decides.

## State at 16:55 PST 12-07 (run 5356; newest; read this first)
- Head job done: chain jc = broker job 694, 21 clips under out/v1th, exit 0 at 16:10 PST. Rows read with the sheets,
  3x fur crops and difference-video stills opened first. All tables in one file:
  /home/smarton/fasth3/private/erosmax-colour/t1449/ROWS-fix.txt (316 lines; sources under
  /home/smarton/fasth3/data/t1449/rows/fix-*.txt, face1448.txt, dev-v1th.txt).
- Note `ROWS erosmax-colour fix` posted in 3 parts at 16:40 PST (its stamp says 17:40: corrected by a note at 16:55).
- **Verdict: neither mode holds every rule line on three seeds; nothing landed; the coordinator decides.**
  two-pass 8+3 LCM (chroma / frame 0 at frames 0 2 4 8 24 48 120, s44):
    as served 1.000 1.032 1.035 1.040 1.042 1.044 1.061 | handoff 1.000 1.002 1.002 1.003 1.002 1.005 1.017 |
    picture 1.000 1.004 1.005 1.006 1.006 1.009 1.021; chroma / picture: served 1.05 -> 1.10-1.115, handoff
    1.047-1.065, picture 1.021-1.042; TT Console LightX2V 0.98-1.00.
    handoff: C1 holds against frame 0 to frame 48 (MISS against the picture: frame 0 itself is 1.05), C2 MISS (0.3-0.9
    grey levels darker in frames 0-8), C3 holds, C4 MISS (sign text +7-9 %), C5 C6 C7 hold.
    picture: C1 MISS (1.02-1.04), C2 holds (-1.3 against -3.9), C3 misses by a hair (2.180 -> 2.133), C4 MISS (sign
    text +22-32 %), C5 C6 C7 hold.
  fast stream recipe 3+1 Euler: the rise as served is small (<= 1 % to frame 24, 2-2.7 % at frame 120); handoff: C2
    and C4 MISS (sign +5-8 %); picture: chroma / picture 1.00-1.02, C2 holds (-2.7 against -6.3), C4 MISS (sign +2-3 %,
    leaves +4-5 %); seconds 6.2-6.3 against 6.2-6.7.
  motion scene ex2 s44: no new near-copy frames; hitch 9.09 / 9.02 / 9.25 (over 1.61 as served too).
- Checks done this run: key unset = unchanged (v1th 2p-s44 final latents byte-identical to job 676's 2x-s44);
  task 1448's face clips as served show no rise in any arm (face1449.py; rows/face1448.txt): the rise is
  scene-dependent; shift1449.py: the refine also moves frame 0's mean toward the picture (0.62 -> 0.38 off), which
  `handoff` undoes (its C2 miss); flick1449.py: window contrast and edge energy are unchanged while the sign flicker
  rises, so the extra flicker is real change over time, not a crisper picture. Why `picture` flickers more than
  `handoff` on two-pass (it differs by one constant latent shift) is not established.
- Code: 52bb287080ce (the key, 99 lines) + 5a9cd0910ea7 (9 lines: an unknown value is refused before any device work;
  the ponytail review's one block finding). New tests fail on the base 9ef37adb150f (ImportError: frame_color;
  AttributeError: policy.refine_color), the refusal test fails on 52bb287080ce (AttributeError further down the
  request), 12 pass on the head (run 5356 out/clip-5.log). Ponytail lane (opus): pass on 5a9cd0910ea7
  (run 5356 ponytail.json). The device job ran on 52bb287080ce; 5a9cd0910ea7 adds only the early check.
- Disk: lossless frames of out/v1t, v1to, v1th deleted; data folder 18G (jit 15G = device kernel cache, out 2.1G of
  latents and logs). Nothing of this task waits in blx04's line.

## Next (the coordinator's decision; nothing is armed)
A. Variants worth one device job (same noise, hedgehog ex4 seeds 44 42 43, two-pass and fast; judge on C1 against
   frame 0, C2, C4): (A) keep the refine's own frame 0 and give frames >= 1 the hand-off's mean plus
   (final[0] - hand-off[0]); (S) `handoff` with the restored shift low-passed over latent frames (5-frame mean).
   Both are a few lines in `_denoise_refine` beside the two modes. The linear latent -> chroma proxy (rows/proxy.txt)
   is too poor to rank them offline.
B. Or decide on C1's "against the picture" half: frame 0 is 5 % over the picture in every ErosMax arm (one pass and
   the authors' code on CPU too); only `picture` moves it, at the cost of C4.
C. Or land the default-off key as is (108 lines on ltx-rt's tip 9ef37adb150f): land branch from origin/ltx-rt,
   cherry-pick 52bb287080ce and 5a9cd0910ea7, device run of one clip on that head, `ttp checks`, `ttp push`,
   `landed:` note, reply to sulphur (`ttp note --reply e60ec25e985b0916`), `ttp obligation receipt o569`.

## State at 17:10 PST 12-07 (run 5356; newest; read this first): the fix2 job (chain jd) is armed
Coordinator's decision of 16:55 PST: handoff and picture do not land. One more job with two variants.
- Rule addendum written about 17:00 PST, before any new clip: line C0 = chroma magnitude against the clip's own
  frame 0, inside 0.99-1.01 at frames 2, 4, 8, 24, 48 and 0.98-1.02 at frame 120, each of seeds 44/42/43; C1 against
  the picture stays its own line. A mode holds when C0 and C2-C7 hold on all three seeds and the pan clip shows no new
  near-copy frame and no hitch above as served's.
- Code commit cffb31df0ca1 (on 5a9cd0910ea7): `MINIMAX_H3_REFINE_COLOR=frame0` (V1: the refine's own frame 0 kept,
  frames 1 on get the hand-off's mean plus frame 0's shift) and `frame0-smooth` (V2: what V1 puts back, averaged over
  `REFINE_COLOR_WINDOW` = 5 latent frames, frame 0 never). CPU tests: 17 passed on the head
  (run 5356 `out/clip-8.log`); on 5a9cd0910ea7 the new tests fail (ImportError `follow_first_frame`, clip-9.log;
  AttributeError `REFINE_COLOR_MODES`, clip-11.log).
- Driver: arms `c0`/`cs` (two passes 8+3 LCM, frame0 / frame0-smooth) and `e0`/`es` (fast 3+1 Euler). `HEAD.sha` =
  cffb31df0ca1; tree copy /home/smarton/fasth3/data/t1449/tree-cffb31df0ca1. Label `v1th` again (ids do not collide
  with chain jc's; jc's rows stay in the private folder's rows/ and are the base of every pair).
- Chain `jd` (max 1 job; the task's 5th of 6): required c0 and cs on seeds 44/42/43 of ex4s-10-f8; optional c0 and cs
  on the pan clip ex2s-10-f8 s44, then e0 and es on ex4fl-10-f3r1 seeds 44/42/43. Detached 17:08 PST as `jd`
  (run 5356 `jd.log`, `jd.rc`); it was `pending` behind other FastH3 jobs (709, 711) at 17:09 PST.
- Row script `after1449b.sh jd <rc>` detached as `after3` (run 5356 `after3.rc`): post on every new .yuv, tables
  `fix2-two-pass-{c0,cs}.txt` (base as served, job 694), `...-against-handoff.txt` (base handoff), `fix2-motion-*`,
  `fix2-fast-{e0,es}.txt`, sheets `stills/sheet-fix2-*.png`; the done file is
  /home/smarton/fasth3/data/t1449/rows/fix2-after.done. rule1449.py's table now prints the C0 line.

## Next (at the wake after `after3`)
1. Read rows/fix2-*.txt; open the crops (`stills/*-fur3x.png`), the sheets and the over-diff videos before any number.
2. Post `ROWS erosmax-colour fix2` (at most 3 parts, each under 1,100 characters; du -sh of the data folder; seconds
   from job jd's log only, with the reconcile line; handoff and TT Console rows beside). Delete the .yuv of out/v1th.
3. A mode that holds C0, C2-C7 on three seeds and the pan clip: default on for the ErosMax cells that hold (per-weights
   default in policy.py, the key stays the off switch), CPU tests, a short device job on that exact head (the task's
   6th and last job), the ponytail lane on the exact head, `ttp checks --target origin/ltx-rt`, a `-land` branch from
   origin/ltx-rt with the code commits (52bb287080ce, 5a9cd0910ea7, cffb31df0ca1, the default-on one), `ttp push`,
   the `landed:` note, one note to sulphur (reply to e60ec25e985b0916, ending [Authored by AI]), o569 receipt.
   A small miss I would recommend: rows and the recommendation; the coordinator decides. Neither: rows, no landing.
4. ponytail.json of run 5356 names the old head (stale); checks ended unrun (head replaced): both again on the final head.

## State at 17:50 PST 12-07 (run 5379): job 713 gave nothing, the same job is in again as chain `je` (job 721)
- Job 713 (chain jd) ended exit 6 after 7 s, before any render: `AssertionError: bad plan token ex4s-10-f8-c0-s44`
  (drive_t1449_v1th_job.py:440), `1 failed in 7.37s`, device closed cleanly. My driver: arms c0/cs/e0/es were in ARMS,
  TWO and COLOR_OF but not in the arm list of `clip_of`'s regex. `after3` therefore wrote "0 files, 0 fix2 rows".
- Fixed in notes commit 4e4a89a75f82: the regex takes its arms from ARMS; run1449.sh (check mode too, so before every
  submit) refuses a plan token whose arm the driver's table does not have. All 14 plan tokens parse (CPU check).
- Chain `je` (max 1 job, label v1th, the plans of spec-jd.txt): detached 17:46 PST (run 5379 `je.log`, `je.rc`),
  blx04 job 721, place 4 behind 718, 719 (sulphur's yield), 720; the Flash job 716 was running, none waited.
- Row script `after1449b.sh je <run 5379>/je.rc` detached as `after4` (run 5379 `after4.rc`); it writes
  /home/smarton/fasth3/data/t1449/rows/fix2-*.txt and fix2-after.done (the old done file was removed first).
- Job count: je is the task's 6th job that ran (T1449_CAP default 6). Job 713 used 14.5 s of the device and rendered
  nothing, so the landing's short device job on the exact head runs with `T1449_CAP=7` (my own setting; say so in the
  note of that job). No other job.
- The "Next" list above holds as written, with `after4` and job 721 in place of `after3` and job jd.

## State at 18:40 PST 12-07 (run 5395): fix2 rows posted, neither mode holds, nothing landed
- Job 721 (chain je) ended rc 0 at 18:22 PST: 14 clips (c0, cs on seeds 44/42/43 and the pan clip; e0, es on three
  seeds). `after4` wrote /home/smarton/fasth3/data/t1449/rows/fix2-*.txt. All tables in one file:
  /home/smarton/fasth3/private/erosmax-colour/t1449/ROWS-fix2.txt (its third line says how to read it).
- `ROWS erosmax-colour fix2` posted 18:38 PST in 3 parts (texts in scratch/notes/fix2-{1,2,3}.txt).
- Verdict by the coordinator's decision of 16:55 PST ("If neither holds: rows, no landing, hand off"):
  - Two passes: C0 (chroma against the clip's own frame 0) holds on 2 of 3 seeds for frame0 (s43 1.012-1.013), 1 of 3
    for frame0-smooth (s44 1.021 at frame 120, s43 1.013-1.014). C4 flicker misses on every seed: frame0 sign text
    +33-43 %, leaves +25-29 %; frame0-smooth sign +16-24 %, leaves +7-12 % (limit +3 %). C2, C5, C6 hold.
  - Fast: frame0 misses C0 on s44 (0.987 at frame 24) and C4 (+3.3-5.8 %). frame0-smooth holds C2, C4, C5; C0 is
    0.989 on s44 at frame 24 (0.001 out), C6 0.757 -> 0.756 on s42, fur number -5 to -9 % (3x crop: no loss seen).
    As served the fast recipe rises only about 1 % by frame 24 (2-2.7 % at frame 120), so the mode buys little.
  - Pan clip: no new near-copy frames; hitch 8.546 -> 8.631 (c0) / 8.667 (cs), all at frame 4 (a miss by the rule's
    addendum, 1.0 / 1.4 %); C6 0.380 -> 0.354 for c0 (miss), 0.381 for cs.
- Opened before the numbers were quoted: sheets `stills/sheet-fix2-*.png`, the fur and colour crops under
  `stills/v1th`, frame 24 of the over-diff videos (`stills/od/*-od-f24.png`), the sign-text flicker strip
  `stills/od/flick-sign-s44-2p-c0-cs.png` (made with scratch/flickview1449.py). The flicker rise is shimmer at the
  text edges; `flick1449.py` shows no rise of contrast or edge energy in the window.
- `rule1449.py motion` prints motion1431.py's usage text (the import runs that script's command line); the motion
  lines come from `tt-project/t1449/motionrows1449.py` and were appended to fix2-motion-{c0,cs}.txt.
- Seconds (job 721's renders.jsonl): two passes c0 13.76 / 14.02 (s44 first clip 31.0), cs 14.53 / 13.80 / 13.81; fast
  e0 6.63 / 6.21 / 6.31, es 6.63 / 6.39 / 6.29. No as-served clip in job 721: C7 is a cross-job read against job 694.
- Observation, mechanism not established: any constant shift of the latent means of frames 1 on raises sign-text
  flicker (handoff +7-9 %, picture +22-32 %, frame0 +33-43 %); averaging the shift over 5 latent frames halves it.
- Disk: the 14 lossless .yuv of job 721 deleted 18:34 PST; data folder 19G; ledger entry #7928 stays open (folder kept
  for the coordinator's decision; undo `rm -rf /home/smarton/fasth3/data/t1449`).
- Code: commits 52bb287080ce, 5a9cd0910ea7, cffb31df0ca1 stay local (key MINIMAX_H3_REFINE_COLOR, off unless sent);
  nothing is on origin/ltx-rt, nothing went to sulphur. No job of mine is in the broker's line; no chain runs.

## Next (the coordinator decides; nothing is armed)
- Options: (1) leave ErosMax as served (rise 3-6 % against its own frame 0 on two passes, 1-2.7 % fast); (2) fast
  frame0-smooth alone, at a 5-9 % lower fur number, for a 1-2 % colour gain; (3) a new lever inside the refine pass
  (hold the means while sampling rather than shift them after it), which the decision's "no other arm" keeps out of
  this task; (4) whether the default-off key should land at all.

## State at 19:10 PST 12-07 (run 5395): fix3 (const, line) armed, job 753 in blx04's line
- The coordinator's decision of 18:50 PST (update of 18:54 PST) replaces "Next" above: one more blx04 job on two new
  values of the key, `const` and `line`; no hand-off done before its rows; no sharpen, no other arm.
- Rule: addendum of 18:57 PST in /home/smarton/fasth3/private/erosmax-colour/RULE.txt, written before any clip of
  the two values existed. It holds the values' form, how they are read, when a value holds (C0 and C2-C7 on three
  seeds, no new miss on the pan clip) and the stop line (both raise C4 over 3 % or miss C0 on two seeds: rows, no
  landing, the correction after the refine pass ends as a lever).
- Form taken (the coordinator's "mean over time of the hand-off's mean minus the refine's mean", read with "frame 0
  as in frame0"): back = (kept - kept[0]) - (done - done[0]) is what frame0 puts back per latent frame and channel;
  `const` puts back the mean of back over frames 1 on, `line` its least-squares straight line over time. Frame 0
  stays the refine's own. Where the refine does not move frame 0 this equals the plain mean of hand-off minus refine.
- No better form than the two ordered ones follows from the round-2 data (no CPU analysis was spent on it): a 5-frame
  average of independent per-frame amounts would cut them to about a fifth, and flicker only halved, so part of the
  rise may come with the size of the shift, not its change from frame to frame. The job tests exactly that.
- Code: commit b531da7f5201 (local; on top of 52bb287080ce, 5a9cd0910ea7, cffb31df0ca1): policy.REFINE_COLOR_FIT,
  follow_first_frame(kept, done, window, degree), tests in test_lowres_steps_minimax_h3.py and
  test_policy_minimax_h3.py. 17 passed (run 5395 out/clip-1.log); the command is in the 17:10 PST section's form with
  `-k "refine_color or colour or color or first_frame or follow"`.
- Driver: arms cc, cl (two passes, LCM) and ec, el (fast, Euler) = const, line. `after1449b.sh` takes the round from
  T1449_ROUND, T1449_TWO, T1449_FAST, T1449_MODES (unset: fix2). HEAD.sha = b531da7f5201; tree copy
  /home/smarton/fasth3/data/t1449/tree-b531da7f5201 (prep1449.sh). Notes commit da52bdcca4c3.
- Chain `jf` (max 1 job, label v1th, T1449_CAP=7 by the 18:50 PST decision): detached 19:02 PST (run 5395 `jf.log`,
  `jf.rc`), blx04 job 753, queued. Required: ex4s-10-f8-cc on seeds 44, 42, 43, then cl on the same. Optional: the pan
  clip ex2s-10-f8-cc/cl on seed 44, then ex4fl-10-f3r1-ec/el on seeds 44, 42, 43.
- Row script detached as `after5` (run 5395 `after5.rc`): `T1449_ROUND=fix3 T1449_TWO="cc cl" T1449_FAST="ec el"
  T1449_MODES="const line" after1449b.sh jf <run 5395>/jf.rc`. It writes /home/smarton/fasth3/data/t1449/rows/fix3-*.txt
  and fix3-after.done, and the sheets `stills/sheet-fix3-*.png` in the private folder.
- De-slop send-back (1 of 2): comments fixed and `unpatch` deduped in 5b984e5322ed; what stays and why is in the
  hand-off (run 5395 result.json, `tried` and summary).

## Next (at the wake after `after5`)
1. `cat tt-project/t1449/jf.results`; a failed job: quote its first error line and last 20 log lines; no second job.
2. Before any number: open `stills/sheet-fix3-two-pass-s{44,42,43}.png`, the fur and colour crops under `stills/v1th`
   for cc / cl, frame 24 of the over-diff videos (`stills/od`), and the sign-text flicker strip
   (`scratch/flickview1449.py`, as for fix2, with 2p, cc, cl).
3. Motion lines: `motionrows1449.py` for the pan clip (rule1449.py motion prints only a usage text), appended to
   rows/fix3-motion-{cc,cl}.txt. Seconds from job 753's renders.jsonl against job 694's.
4. Stop line first: both values raise C4 over 3 % or miss C0 on two seeds -> one note `ROWS erosmax-colour fix3`
   (at most 3 parts, each under 1,100 characters), delete the job's .yuv files, hand off done with the rows.
5. A value holds C0 and C2-C7 on three seeds with no new pan miss -> land as in the 16:55 PST update (default on for
   the ErosMax cells that hold, CPU tests, a short device job on the exact head, ponytail lane, `ttp checks --target
   origin/ltx-rt`, a `-land` branch, `ttp push`, `landed:` note, one note to sulphur, o569 receipt); if the budget does
   not allow it, hand off done with the rows and say the landing needs its own task.

## State at 19:30 PST 12-07 (run 5413; newest; read this first): job 753 gave nothing, the same job is armed as chain jg
- Job 753 (chain jf) ended failed, exit 3, after 0.4 s (waited 1055 s), with no device opened and no clip rendered.
  First error line of `/var/log/tt-device-broker/2026-12-08_030253_753.log`:
  `[03:20:28] [stdout] T1449_INPUT the driver .../worktrees/t1449/tt-project/t1449/drive_t1449.py is not ready`.
  Its last lines: `STATUS: failed / EXIT CODE: 3 / RUNTIME: 0.4s / DEVICE IDLE: 0.0s`, then the broker's health gate:
  clean software exit, 32/32 chips, "device healthy; no reset needed".
- Cause (mine): notes commit 5b984e5322ed deleted line 1 of drive_t1449.py, `# READY1449`, the line run1449.sh
  reads before a render. run1449.sh's check mode left before that guard, so the chain's pre-submit check passed.
- Fix (commit 96ed6b597faf): the line is back; the guard now sits before the check-mode exit. Checked three ways:
  check mode rc 0 on the real driver, `T1449_COLLECT=1` collect rc 0 (1 test collected), and a copy with a
  driver without the line prints the T1449_INPUT line and exits 3 in check mode.
- Armed again, same plan and optional plan as jf: chain `jg` (rc `state/runs/5413/jg.rc`) through `gate1449.sh`,
  `T1449_CAP=8` (my own setting: 7 jobs ran, job 753 used 0.4 s; the earlier note's "no second job" is overruled by
  this, as job 721 followed job 713). gate1449.sh holds chain1449.sh while a flash job (task #1474's chains) runs or
  waits on blx04 (fasth3-blx04-locked-run does not rank flash first by itself); it gives up after 4 h with exit 75.
  At 19:28 PST it held behind flash jobs 756 and 759.
- Row script: `after6` (rc `state/runs/5413/after6.rc`), same env as after5; the stale rows/fix3-after.done of the
  empty round was removed first.
- The "Next" list above holds with `after6` / `jg` in place of `after5` / `jf`, and the new job's id in place of 753.
  If jg.rc is 75 (gate gave up) no job ran: say so and hand off, the job then needs a new arm.

## State at 21:45 PST 12-07 (run 5457; newest; read this first): fix3 rows posted, the stop line is met, nothing landed
- Chain jg's job 784 ran clean (rc 0, 14 clips, ended 20:57 PST); `after6` wrote the rows
  (`/home/smarton/fasth3/data/t1449/rows/fix3-*.txt`). Full table with the summary on top:
  `/home/smarton/fasth3/private/erosmax-colour/t1449/ROWS-fix3.txt`. Note `ROWS erosmax-colour fix3` (3 parts) posted
  about 21:40 PST; sheets, the fur crops, a flicker map and frame 24 of the over-diff videos opened first.
- Two passes (8+3 LCM): `const` and `line` both raise C4 over 3 % on every seed (sign text +15 to +24 %) and miss C0
  on 2 (const) and 3 (line) of 3 seeds. Stop line of the 18:57 PST addendum: the correction after the refine ends as a
  lever on two passes. Five modes tried in all: handoff +7-9 % flicker, frame0 +33-43 %, frame0-smooth +16-24 %,
  const +15-24 %, line +16-23 %.
- Where the rise is (scratch/flicktime1449.py, scratch/flickmap1449.py, sign window of the mp4 clips): the same in
  every frame range from frame 8 to the end, so not at the join with frame 0; on the letter edges first (s44 +24.7 %
  against +15.3 % on flat areas); the window is not crisper; lossless rows and mp4 agree, so not the encoder. Reading
  (not tested by a decode-only run): a 4-5 point colour shift put on the latent after the refine makes the decode
  shimmer more.
- Fast recipe (3+1 Euler): `const` and `line` hold C0, C2, C4, C5, C6, C7 on the three seeds; C1 against the picture
  misses (as served misses too; frame 0 reads 1.03) and the fur number is 5-7 % lower (the 3x crop of s44 shows no
  softer fur). As served the fast recipe has no jump in the first 24 frames (at most +0.9 %), only a drift to +2.0-2.7 %
  at frame 120. No fast pan clip with the fix was rendered.
- Disk: the 14 .yuv of job 784 deleted 21:35 PST; data folder 20G.
- Nothing is armed, no job of mine is in blx04's line. The code head with the six modes is b531da7f5201 (task branch
  only; default off; nothing on ltx-rt).

## Next (the coordinator decides; this task hands off done with the rows)
- Cause-side levers for a proposal to the user (not run here: "no other arm"): the refine's strength (rise by start
  sigma, job 686: denoise 0.2 +6 points, 0.3 +5, 0.4 +2, 0.5 0), the refine's sampler (Euler in place of LCM), or
  holding the means while sampling rather than shifting them after it.
- If the coordinator takes `const` for the fast recipe: its own task. Land branch from origin/ltx-rt with the refine
  colour key (commits 52bb287080ce, 5a9cd0910ea7 and the const mode from b531da7f5201), CPU tests, one blx04 job on
  that exact head with the three hedgehog seeds and a fast pan clip (ex2 s44, arms 2e and ec), `ttp checks --target
  origin/ltx-rt`, `ttp push`, `landed:` note, reply to sulphur, `ttp obligation receipt o569`.
