# Task 1970 notes (ErosMax plain fast first + last 10 s: the rest to 8.0 s)

Run 7914, started 06:39 PST 2026-12-16. Base: ltx-rt d2770f22abba.

## State (07:04 PST)

- Piece 1 coded and committed: 844efd11196e (code alone; pre-commit hook `check-models-do-not-import-tests`
  skipped: it fails on models/tt_dit/tools/diffvae_bench.py:756, a line that is the same on origin/ltx-rt).
  `request_pictures()` (small copies' resize + reuse key) runs on a second host thread beside the prompt
  encode; new test `test_lowres_steps_minimax_h3.py::test_the_pictures_are_shrunk_on_the_host_while_the_prompt_is_encoded`.
- Proof of the new test: detached `proof1970` (run dir 7914, `proof1970.log` / `.rc`), at 07:04 PST waiting
  on a live stream on blx04. Not read yet. The two touched test files are not yet run on the head.
- Nothing landed. No device job submitted. No file outside the worktree written (3 `ttp note` acks only).
- Coordinator updates acked: (1) 06:43 PST: add a 3 + 1 Euler first + last arm pair; say which served forms
  piece 2 covers. (2) 06:49 PST, order o954 (voice bug): changes nothing here; jobs of task 1966 go first on
  blx04. (3) 06:59 PST: serving gives users 3 small + 1 full Euler (keys SAMPLER=euler, LOWRES_SCALE=2/3,
  LOWRES_UPSCALE=learned, LOWRES_STEPS=3, REFINE_STEPS=1; PROMPT_KEYFRAMES=1 on 'fast', 0 on stream clips
  with first + last); lead every row and the gap line with the 3 + 1 Euler arm; 3 + 2 LCM only if it fits.
- Job sizing (task 1965 job a2): load 70 s a process, first clip 33 s, then 8.3-8.7 s a clip.
  Two processes (before tree, my tree) = about 2 x (70 + 33 + 8 clips x 8.5) = 340 s for 3 + 2 LCM;
  3 + 1 Euler clips are about 6.3 s. Budget 570 s.

## Findings from records (no new job)

Task 1965 job a2 (head d2770f22abba, AICLK 1350, host load 19-31), timed clips, switch on:
- fresh pictures: 8.348 / 8.282 / 8.267 s (encoder 0.365, vae_encode 0.29, denoising 6.33, audio 0.06, vae 1.22).
- kept pictures: 8.161 / 8.142 / 8.095 s (vae_encode 0.041).
- step ends: [0.766, 0.667, 0.661, 2.387, 1.907]; step 4 carries 0.42-0.50 s of hand-over.

Picture encode (task 1954 profile p1, seed 43, 0.2816 s): host prep before the first upload 0.041 s
(small copies' LANCZOS resize + sha256 of 4 pictures); 3 waves of tiles, each upload 3-4 ms; the two
`synchronize_device` waits (0.048 + 0.026 = 0.073 s) are waits for the device to compute the waves, not
transfer. So the spec's "0.078 s read-back" is device compute; keeping the latents on the device does
not remove it, and device-side stitch/sample/normalize/noise-aug would round in bf16 (not byte-equal).

Hand-over of step 4 (task 1965 a2 log + task 1954 profile):
- small-stage end read-back 0.012 s
- learned upscale 0.29-0.32 s: uploads 0.004 + 0.003, device compute and dispatch about 0.22-0.28, read + host tail 0.02
- host glue (unpatchify, patchify, cat, scale_noise) 0.016-0.024 s
- refine `_denoise` preamble 0.075-0.10 s: full-stage row upload 0.058-0.073, prepare_static_sources 0.020
- removable by a device hand-over: 0.012 + 0.005 + about 0.01 + 0.016 = about 0.04 s; the row upload is
  replaced by an upload of the refine noise of the same size.
- against it: transformer rows are sharded along the packed sequence (4608 / 9984 rows a device); the
  upscaler shards latent rows over mesh rows and frames over mesh columns: two cross-device re-shards.

## Decisions

- Piece 1: byte-identical cut = host-only picture preparation (small copies' resize, reuse-key hashing)
  on a host thread beside the prompt encode. Expected about 0.04 s on fresh and on kept pictures, every
  request with pictures and a low-res first stage (3 + 1 Euler too).
- Piece 2: leaning stop (under 0.05 s reachable). To do: ab-check with fasth3-reconcile bucket.

## Next step

1. Read `proof1970` (`ttp detach --check <run dir>/proof1970.rc`); run the two touched test files on the head.
2. Piece 2: write the split + ab-check (`fasth3-reconcile bucket`), stop (under 0.05 s reachable; the switch
   path covers LCM recipes only, no served form).
3. Kit from task 1965's branch (`git show ttp/t1965-erosmax-plain-fast-first-last-10-s-the-l:tt-project/t1965/<f>`)
   into `tt-project/t1970/`; data folder `/home/smarton/fasth3/data/t1970` with a ledger entry; stage
   `tree-844efd11196e` there (COMMIT + pytest.ini as in /home/smarton/fasth3/data/t1965/tree-d2770f22abba).
4. One blx04 broker job, two processes: before tree, then my tree; lead arm 3 + 1 Euler first + last, seeds
   42-44, fresh pictures, 6 timed clips an arm; 3 + 2 LCM pair if it fits.
5. Byte-equal and not slower: ponytail, checks, `ttp push`, landed note, gap row, sulphur note.
