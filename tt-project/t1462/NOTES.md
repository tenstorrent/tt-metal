# Task 1462: head dip, is it in the card's recipe on its authors' code or only in ours

Run 5349, 2026-12-07 (times PST). Rule: `/home/smarton/fasth3/private/head-dip/RULE.txt`, Addendum 9 (the read of the
twins) and Addendum 10 (the test job), both written before any frame was opened or the job submitted.

## What is settled

- Records: no dip row had been read on the authors' code before this task. The CPU twin is task 1342's
  (`/home/smarton/fasth3/data/t1342`): the card's two-pass request run with the authors' ComfyUI code, fp32 on blx04's
  CPU, hedgehog ex4, seed 44, 22 frames, 1344x768, small pass at our 896x512 (not the card's 0.54), learned upscaler,
  3 LCM refines from denoise 0.3. Its device twins got the same start picture, start noise and LCM step noises.
- Dip rows (`look1462.py`, task 1431's measure; rows in `/home/smarton/fasth3/private/head-dip/t1462/rows1462.json`,
  crops `look-head-f0-8.jpg` beside it):

  | clip | D (px) | dy of frames 1-8 |
  | --- | --- | --- |
  | authors' code on CPU | 0 | -1 -3 -6 -10 -14 -14 -13 -12 |
  | our device, speed switches off | 10 | 4 9 10 6 -1 -8 -11 -12 |
  | our device, as served | 2 | 2 2 1 -2 -5 -7 -9 -9 |

- Verdict by Addendum 9: (b), none on the authors' code. On this evidence the dip is ours. Not known: one seed, 22
  frames, not the card's 0.54 small size, the rate over seeds on the authors' code, 10 s clips. The as-served twin
  reads only 2 px though it shares the ducking twin's keyframe encode.
- The one difference in how the start picture conditions the small pass (code): the keyframe latent. ComfyUI's H3 VAE
  encode takes the posterior's mean (`comfy/ldm/minimax/vae.py`); ours samples the posterior with fixed seed 42
  (`models/tt_dit/pipelines/minimax_h3/conditioning.py`, `sample_posterior`). Resize, tiling, noise-aug weight 0.999,
  sigma grid, shift and sampler are the same.
- CPU pre-check (`hostkf1462.py`, `hostkf1462.json`): host mean = card latent (mean abs diff 0.00015); our seed-42
  draw differs from the card's latent by 0.0231 (full) and 0.0193 (small); device rows against our host draw 0.0085.
- `kfcmp1462.py`: pass-1 latents, head window PCC against the CPU run at latent frame 1: 0.947 (ducking twin),
  0.976 (as-served twin); other frames 0.987-0.999.

## The one test job (Addendum 10)

- Arm K (token `2x`): arm S as served with the keyframe latents (full and small copies) as the posterior's mean.
  S twins in the same job. Plan `ex4s-10-f8-2p-s44,ex4s-10-f8-2x-s44,ex4s-10-f8-2p-s43,ex4s-10-f8-2x-s43`,
  10 s 1344x768, hedgehog ex4, one 600 s preemptable job on blx04's broker.
- Chain `ka` (detached as `chain1462a` in run 5349): state and log in this folder (`ka.log`, `ka.results`, `ka.done`).
- Files: `/home/smarton/fasth3/data/t1462/out/v1tp/` (clips as `.yuv` + `.json`, `run.log`, `progress.jsonl`).
  After the job `post1462.sh` exports the clips and writes
  `/home/smarton/fasth3/private/head-dip/t1462/job/rows1462.json` and `job/look-head-f0-8.jpg`.
- Ledger on blx04: #8045 (`/home/smarton/fasth3/data/t1462`) and #8048 (`/home/smarton/fasth3/data/t1431`, reused:
  kernel cache, dit cache, cases, frames; replaces #7789, closed). Both end 2026-12-09 12:00 PST.

## Run 5366, 2026-12-07 17:00-17:40 PST: job 706 read, three CPU-only reads, the task ends here

- Job 706 (blx04 broker, one 600 s preemptable job, ended clean; rows `job/rows1462.json`, crops
  `job/look-head-f0-8.jpg` under `/home/smarton/fasth3/private/head-dip/t1462/`, opened first; record checks pass:
  `mean_taken` true for `2x` only, keyframe row hashes differ):

  | clip | D (px) | dy of frames 1-8 | seconds a clip (this job) |
  | --- | --- | --- | --- |
  | S44 as served | 15 | 4 12 14 15 13 3 -5 -14 | 30.66 (first clip, cold: not a speed row) |
  | K44 mean keyframe | 17 | 4 12 15 17 16 7 0 -9 | 13.78 |
  | S43 as served | 9 | 2 5 7 9 8 4 -1 -6 | 13.74 |
  | K43 mean keyframe | 9 | 2 4 6 8 9 8 5 -1 | 13.67 |

  By Addendum 10: arm K changes nothing (within 3 px of its twin on both seeds). The keyframe latent as mean or
  sample is not the cause.
- Addendum 11 (written before each read; its two clock times were guessed, a dated correction line gives the real
  ones, the order rule-then-read holds). Seed 44, 22 frames, task 1342's files only, CPU at nice 19:
  - Read X (`xdec/rows1462.json`, `xdec/look-head-f0-8.jpg`): the all-off twin's final latents decoded by the
    authors' VAE on CPU read D 10 with the same dy row as under our device decode. The dip is in the latents, not in
    our decode.
  - Read Y (`stagecmp1462.py`, `stagecmp1462.txt`): head window PCC to the authors' run by latent frame. The gap sits
    in latent frame 1 (frames 1-4): after the small pass 0.947 (all-off twin) and 0.976 (as-served twin), other
    frames 0.979-0.999; upscaled 0.926 and 0.966; final 0.814 and 0.923. It starts in the small pass and the three
    refines grow it. Whole-frame PCC stays at 0.990 or more.
  - Read Z (`selfcmp1462.py`, `selfcmp1462.txt`): no sign that the device's latent frame 1 stays nearer the start
    picture's frame than the CPU's (frame 1 against 0 at pass 1: CPU 0.843, all-off 0.840, as served 0.853). The
    ducking twin's latent frame 1 is less like its own latent frame 2 (0.78 against the CPU's 0.86). Not a dip measure.
- The speed switches are not the cause on this clip: the twin with every switch off ducks 10 px, the as-served one 2.
- Not known: the authors' code on other seeds, on 10 s clips and at the card's 0.54 small size; which forward of the
  small pass first leaves the authors' run (the device twins kept no per-forward latents).
- Next lever, handed back as a follow-up (the task's cap of one job is spent): one 600 s blx04 job on task 1342's
  driver (`tt-project/t1342/drive_t1342.py`, its `lcm` hook already sees `sample` and `model_output` of every
  forward): the all-off 22-frame twin, seed 44, x0 saved after each of the 8 small and 3 refine forwards, once
  free-running and once fed the authors' inputs at every forward (`p1-x-in-N-video.npy`, `p2-x-in-N-video.npy` in
  `/home/smarton/fasth3/data/t1342/ref/ex4-s44-f22-card/`), compared on CPU with the authors' `p1-x0-N-video.npy` and
  `p2-x0-N-video.npy`, head window by latent frame. A gap in latent frame 1 on the fed forwards is a difference in
  our model forward to bisect by block; none there and a gap that only grows free-running is drift, and then a
  recipe row (the hold of task 1459) is the lever.
- Disk: the four `.yuv` of job 706 are deleted (rows and mp4 kept). `du -sh`: `/home/smarton/fasth3/data/t1462` 328M,
  `/home/smarton/fasth3/data/t1431` 13G. Ledger on blx04: #8045 and #8048 kept to 2026-12-09 12:00 PST (the follow-up
  reuses the kernel cache, dit cache and tree copy); #7789 closed in run 5349.
