# Task 1288 notes (read this file alone after a compact)

Task: LightX2V reference clip of ex4 on base H3. Part A: 1344x768 x 124 (a) and 1152x640 x 158 (b) on ltx-rt
51a4e808fa4c, level by rule 2 of task 1275. Part B: job 540's request (ltx-rt set like main) and job 514's (main
ef845e9eb28a) with per-stage saves; first stage that parts. Reads and drivers only, nothing pushed (no_push).
Limits: 3 blx04 jobs, 30 box-minutes, 600 s preemptable each. Order o413: `ttp obligation progress o413 "<evidence>"`
every 2 h, `ttp obligation receipt o413 "<evidence>"` once the deliverable is checked.

## State
- 2026-12-03 18:29 PST: RULE-SIZE.txt written (sha256 8f83ea62adcf...), copy at
  /home/smarton/fasth3/private/lx-ref-dark/size/RULE-SIZE.txt. No job submitted before it.
- 19:05 PST: chain1288 launched (ttp detach, run 4676). Job A = blx04 job 561 (ended 19:08 PST, both clips kept;
  rows below, the 'size:' note sent). Job B = blx04 job 562 (ended 19:11 PST, twin clip and 19 stage files kept;
  its final latent and frames are bit-equal to job 540's). Job C = blx04 job 563 (main), submitted 19:11 PST.
  3 of 3 jobs used: no further job in this task.
- Stage saves: the text embeddings are a device tensor in both drivers and were not saved (save error 'prompt');
  enc-audio and dev0-cond-audio are empty (no audio conditioning rows). Every other array is saved.
- 19:14 PST: job C = blx04 job 563 ended (main clip and stage files kept; bit-equal to job 514). Chain ended rc 0:
  3 jobs, 476 box seconds = 7.9 of the 30 box-minutes (for the cap only, never as a speed figure).
- 19:17 PST: the chain's post step failed on main's record layout (rows1288.py); fixed (references as text, commit
  under `tree`), rerun rc 0. 19:24 PST: table and page rebuilt after three fixes (main's commit in the stage header,
  the decode line worded 'not judged by the rule', the code-read block from STW.txt). RESULTS are in the section
  'Results' at the end. Nothing is left to run: no job, no fix here.
- cmp1288.py (stage compare), post1288.py (table + page) and post1288.sh are written; the chain's end runs
  post1288.sh. By hand: tt-project/harness/bin/fasth3-cpu bash tt-project/t1288/post1288.sh

## Plan
- Data: /home/smarton/fasth3/data/t1288 (out/, tmp/); ledger entry #7249 on blx04 (undo: rm -rf that folder).
  ltx-rt inputs read in place from /home/smarton/fasth3/data/t1275 (tree-51a4e808fa4c, dit_cache, jit, frames,
  cases.json); main's from /home/smarton/fasth3/data/t1257 (tree-main-ef845e9eb28a, jit-main, dit_cache-main).
- Job A: run1288.sh <ltx-rt> lxa 570 ap-d,mp-d  (ap-d = 1344x768 x 124, mp-d = 1152x640 x 158; lxa load line of
  job 477, shifts 12 / 3; mp-d uses case ex4's own pictures and the pipeline's 'match' resize).
- Job B: run1288.sh <ltx-rt> twin 570 fp-d      (job 540's request, with stage saves).
- Job C: runm1288.sh <main> 570                 (job 514's request, with the same stage saves).
- chain1288.sh (ttp detach chain1288) submits A, runs rowsA1288.sh (rows + `ttp note "size: ..."` + the section
  'Job A rows' below), then B, C, then post1288.sh (compare cmp1288.py, exports, page, table). One submit per job.
  State: chain1288.results (one line per event), chain1288.done (rc), chain1288.ran (job ids), chain1288.log.
- Stage saves: <out>/twin/twin-fp-d-s44.st-<k>.npy and <out>/main-fp-d/main-fp-d-s44.st-<k>.npy
  (k: noise-*, enc-*, in-*, prompt, dev0-*, fwd1..4-video/audio); record json key "stages".
- Files: make1288.py generates drive_t1288.py, drive_main1288.py, run1288.sh, runm1288.sh from 1275's/1257's.
  rows1288.py (level rows), rowsA1288.sh, cmp1288.py (stage compare), post1288.sh (end of chain).
- After the chain: read chain1288.results, 'Job A rows' here, /home/smarton/fasth3/data/t1288/out/cmp/stages.txt,
  the page /home/smarton/fasth3/private/lx-ref-dark/size/index.html and TABLE-SIZE.txt; if a stage parts read both
  trees' code for what feeds it (file:line), then the hand-off (SZ-V, SZ-R, SZ-A, ST-V, ST-W, SZ-J, SZ-P, SZ-X)
  and `ttp obligation receipt o413`.

## Job A rows (rowsA1288.sh, 2026-12-03 19:08 PST)

Measure of RULE-SIZE.txt (i) (crf 17 export decoded back). Beside them: full size x 158 (job 477) 75.7/80.4/79.1/79.2/79.1, mean of five 78.7; 896x512 x 158 (job 533) 118.8; the pictures 125.05.
- clip (a) (lxa-ap-d-s44, blx04 job 561, 1344x768 x 124): luma at frames 0/31/62/93/123 114.8/115.4/110.3/106.8/103.6, mean of the five 110.2: holds; luma at frames 0/8/24/120 114.8/115.5/115.1/103.9, clip mean 110.6, lowest 103.6 at frame 123; latent [39312, 96], decode geometry [37, 48, 84, 2016], video rows 37296 (0.787 of the full clip's 47376), picture latents [[48, 84], [48, 84]]; shifts 12.0 / 3.0, video sigmas [1.0, 0.97297, 0.92308, 0.8, 0.0]; forwards 4 (dddd); driver warnings: none
- clip (b) (lxa-mp-d-s44, blx04 job 561, 1152x640 x 158): luma at frames 0/40/79/120/157 100.3/103.1/106.4/107.7/107.7, mean of the five 105.0: holds; luma at frames 0/8/24/120 100.3/101.5/102.5/107.7, clip mean 105.3, lowest 100.3 at frame 0; latent [35240, 96], decode geometry [47, 40, 72, 1400], video rows 33840 (0.714 of the full clip's 47376), picture latents [[40, 70], [40, 70]]; shifts 12.0 / 3.0, video sigmas [1.0, 0.97297, 0.92308, 0.8, 0.0]; forwards 4 (dddd); driver warnings: none

size: (a) 1344x768 x 124 (blx04 job 561) five-frame mean 110.2 holds, frames 0/8/24/120 114.8/115.5/115.1/103.9; (b) 1152x640 x 158 (job 561) five-frame mean 105.0 holds, frames 0/8/24/120 100.3/101.5/102.5/107.7; pictures 125.05, full size x 158 was 78.7, 896x512 x 158 was 118.8; rows of the full clip: a 0.787, b 0.714; by the rule: falls with rows (both hold; the fall sits above about 0.78 of the full clip's rows); the authors' shape is not dark on our device

## Results (2026-12-03 19:24 PST; table /home/smarton/fasth3/private/lx-ref-dark/size/TABLE-SIZE.txt, page index.html beside it)

Part A (RULE-SIZE.txt (i)): (a) 1344x768 x 124 mean of five 110.2 holds; (b) 1152x640 x 158 105.0 holds. By the rule
the level falls with rows (size times length), not with width and height alone, and the authors' shape is not dark
on our device. Rows of the full clip: (a) 0.787, (b) 0.714; full size x 158 (1.0) was 78.7, 896x512 x 158 (0.444)
118.8. (a) drifts down 114.8 -> 103.6 over its 124 frames; (b) rises 100.3 -> 107.7.

Part B (RULE-SIZE.txt (ii)); a = ltx-rt set like main (job 562), b = main (job 563); stages.txt and stages.json in
/home/smarton/fasth3/data/t1288/out/cmp:
- start noise (condition, video, audio): equal bytes. Clean reference encode, conditioning rows, video and audio
  rows on the device before forward 1: bit-equal.
- forward 1: PARTED, relative L2 0.01083 (limit 0.0078), PCC 0.999941. Forward 2: 0.03137 / 0.999508. Forward 3:
  0.09686 / 0.995312. Forward 4: 0.45239 / 0.897233.
- decode: not judged (forward 4 parted); numbers only: Y RMS 23.50, PSNR-Y 20.7 dB, PCC 0.8382; lossless clip mean
  luma a 79.7 / b 80.2. Both trees' clips are dark.
- repeat checks: job 562 = job 540 and job 563 = job 514, bit for bit (final latent and frames).
- VERDICT: first stage that parts by the rule: forward 1.

What feeds forward 1 (code read; STW.txt beside this file, also in the table): on ltx-rt MINIMAX_H3_AGMM_MODE=balanced
takes bucketed AGMM pins for ff1 and to_qkv with fp32 dest accumulation off even with dynamic length off
(agmm_config.py:141-155 and :254-257, transformer_block_minimax_h3.py:205-212, attention_minimax_h3.py:272-284; the
twin's record has applied.agmm_pins True); main takes no pins on this request (attention_minimax_h3.py:250,
transformer_block_minimax_h3.py:170; its agmm_config.py:123-129 has no balanced pins for Blackhole). So the twin's
'balanced' did not mirror main. A candidate, not proven by a run. Not read: 61 op source files that differ, and
the text embeddings were not saved. Correction appended to tt-project/t1275/NOTES.md.

Stills (a model's read of the four contact sheets, no person watched): (a) and (b) are bright with the green sign
and the price card readable; twin and main are visibly darker and greyer from the first still on, the same scene.
