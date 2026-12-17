# Task 2049: pass line of the small first forward on HyperFlow-Flash (written 20:57 PST 12-16, before any clip of this task exists; never rewritten)

Order: message id 3131 (8.0 s target), 1532 ('A speed gain that makes the background swim does not ship.'), 6996 (10 at once).
The model card (https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash) describes no low-res pass: this arm is our own.

Form: HyperFlow-Flash, 6 forwards, voice + anchored picture (ref2va: the start picture as a reference anchored at the
first frame, plus the voice reference; inputs /home/smarton/fasth3/data/flash-voice-authors/in/voice), 10 s (243 frames),
1344x768, seeds 52, 42, 43, 44.
- dense  = as served: six forwards at 1344x768, no small stage.
- small1 = our own arm: forward 1 at 736x416 (latent 46x26), the learned upscaler, forwards 2-6 at 1344x768; same
  checkpoint, sigma grid and conditioning (keys: the new per-job key, MINIMAX_H3_LOWRES_STEPS=1,
  MINIMAX_H3_LOWRES_SIZE=736x416, MINIMAX_H3_LOWRES_UPSCALE=learned).
Reference = dense of the SAME job on the same box from the same start noise (noise hashes equal per seed, or the pair
does not count).

Bars, each per seed, arm small1 against dense. A bar is missed when ANY seed is over it (no single-seed allowance).
Read in this order; the read stops at the first missed bar and the lever is closed (the spec's stop rule):
1. First-frame detail against the start picture (tt-project/t2040/pic2040.py, Laplacian detail and hair band at
   frames 0, 8, 24, 120): the arm not below dense by more than dense's spread over the four seeds (SD) of that row.
2. Static background (the 11-28 swim rule): arm / dense at most x1.10 on every seed. Read twice: the static region of
   the flicker line (3), and the background-stability measure (tt-project/t990/bgstab.py, ratio_own) where that tool
   judges the cell (both cameras at least 0.5 px a frame); on a still camera the static region of (3) is this bar.
3. Flicker line of the Flash rows (tt-project/t2011/analyze2011.py: F = mean |dY|/255 inside region masks frozen
   from dense, windows 1-242, 24-242, 1-23, last 48): every region and window arm / dense under 1.10 (fail_static false,
   and no other region over 1.10).
4. Luma against the start picture at frames 0, 8, 24, 120 (pic2040.py, raw clips): the arm's offset not larger than
   dense's by more than dense's seed SD or 1.0 grey level, whichever is larger.
5. Words (tt-project/t2047/read2047.py, the reader with the unread-sound columns): words_understood not more than
   0.10 below dense; unread sound (unread_loud_s) not more than 0.5 s above dense.
6. Voice likeness (read2047.py likeness_span, ECAPA against voice.wav): not more than 0.05 below dense on any seed, and
   the mean over the seeds not more than 0.03 below dense's mean.
7. Loudness (LUFS, tt-project/t2037/metrics2037.py): within 1 LU of dense; no clipped samples that dense lacks.
8. Look: the side-by-side pair with its difference video, the worst frame (lowest frame PSNR) and 2x crops of a still
   background region and of the face: no seam, tile edge, repaint, smear, shimmer or softer texture that dense lacks.
9. VBench (subject, background, motion; through fasth3-score), run only when 1-8 hold: the arm's mean of each dimension
   not below dense's mean by more than dense's seed SD.
First pass only, a row and never a drop: PSNR / PCC against dense, audio cosine.

PASS = no bar missed on any seed. Anything else is a MISS: reported with the bar, the value and the ratio, nothing
lands, and first + last is not tried. Seconds are measured only on a pass of 1-8 (the dense 10-at-once row is given
either way if a job has room). Luma lines are read on raw clips; the serving host corrects them for users.
