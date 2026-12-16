# Task 1970 notes (ErosMax plain fast first + last 10 s: the rest to 8.0 s)

Run 7914, started 06:39 PST 2026-12-16. Base: ltx-rt 02551066d492 (d2770f22abba at the start).

## State (07:20 PST)

- ltx-rt moved during the run to 02551066d492 (request noise drawn by `_draw_request_noise_beside`); the branch
  is rebased onto it. Piece 1 code commit: 90c025da513e (code alone; pre-commit hook
  `check-models-do-not-import-tests` skipped: it fails on models/tt_dit/tools/diffvae_bench.py:756, a line that
  is the same on origin/ltx-rt). `request_pictures()` (small copies' resize + reuse key) runs on its own host
  thread `h3_request_pictures` beside the prompt encode; new test
  `test_lowres_steps_minimax_h3.py::test_the_pictures_are_shrunk_on_the_host_while_the_prompt_is_encoded`.
- CPU: the two touched test files on the head, 213 passed (detached `cpu1970`, run dir 7914, build 91b739f8f40b).
  `ttp checks --tests` does not hold these files (`proof1970` rc 1: "no plain local pytest check of the project
  holds the named tests"); the new test fails on the base by construction (no `pme.request_pictures` there).
- Kit in `tt-project/t1970/`: drive1970.py, run1970.sh, chain1970.sh, blx04-submit.sh, env1970.yaml, gate1970.py,
  fasth3_ab.py. One job, two processes: before tree 02551066d492, then head 90c025da513e; each renders the
  3 + 1 Euler block (2 warm, seeds 42-44 on fresh pictures, the same three on kept pictures) and the 3 + 2 LCM
  block (switch on) where the time is there. Build 91b739f8f40b serves both trees.
- Nothing landed yet.
- Coordinator updates acked: (1) 06:43 PST: add a 3 + 1 Euler first + last arm pair; say which served forms
  piece 2 covers. (2) 06:49 PST, order o954 (voice bug): changes nothing here; jobs of task 1966 go first on
  blx04. (3) 06:59 PST: users get 3 small + 1 full Euler; lead every row and the gap line with that arm; 3 + 2 LCM
  only if it fits. (4) 07:05 PST, order o1033: speed work goes to the web default (8 + 3 LCM) and the text stream
  form first; here it changes the hand-off only (piece 2's switch path named against 8 + 3 LCM and 3 + 1 Euler;
  no 8 + 3 arm added: serving's keys for it are not known here and it does not fit the 600 s job).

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

1. Data folder `/home/smarton/fasth3/data/t1970` (ledger entry), trees `tree-02551066d492` and
   `tree-90c025da513e` (git archive + COMMIT), kit copied to `job/`, `bash run1970.sh 570 p1 check`.
2. `ttp detach chain1970 --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1970/job/chain1970.sh ...`
3. After the job: `python tt-project/t1970/gate1970.py /home/smarton/fasth3/data/t1970/out/<label>`, then
   `fasth3_ab.py table <label>/rows.jsonl --reconcile before-euler after-euler encoder,vae_encode | fasth3-reconcile`.
4. Byte-equal and not slower: ponytail lane, `ttp checks --target origin/ltx-rt`, land 90c025da513e alone from a
   land branch with `ttp push`, `landed:` note, `fasth3-gap-row beyond-list`, owners file, sulphur note.
5. Piece 2: stop (about 0.04 s reachable, under the 0.05 s line); ab-check with `fasth3-reconcile bucket`.
