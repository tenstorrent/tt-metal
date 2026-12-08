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

## Next step for the wake

1. `bash tt-project/t1462/probe1462.sh ka` (exit 0: the chain and its post are over); read `ka.log`, `ka.results`.
   A failed job: quote the last 20 lines of `/home/smarton/fasth3/data/t1462/out/v1tp/run.log` and its first error line.
2. Open `job/look-head-f0-8.jpg` first, then `job/rows1462.json`.
3. Check in each clip's json: `keyframe_posterior` has `mean_taken` true for `2x` and false for `2p` (two entries a
   clip), and the `keyframe_noise` `rows_sha256` differ between `2p` and `2x` of a seed.
4. Judge by Addendum 10: K removes the dip if D <= 2 on both seeds while this job's S twins duck (D >= 3) on both;
   changes nothing if within 3 px of its S twin on both; else say it seed by seed. An S twin that does not duck
   decides nothing for its seed. Seconds per clip only from this job's records.
5. Delete the `.yuv` files under `/home/smarton/fasth3/data/t1462/out/v1tp/`, post the rows and `du -sh` of both
   folders, close or keep the ledger entries, finish result.json.
6. One job is the task's cap (`T1462_CAP=1`): a second job needs a new order.
