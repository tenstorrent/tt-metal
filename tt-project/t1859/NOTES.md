# Task 1859: Flash bf16 bisect by module group, CPU, authors' code

Run 7258, started 23:46 PST 12-13. Order o923 (message 5688), due 03:30 PST 12-14. No device job, nothing to ltx-rt.

## Host reads (step 1)
All three: EPYC 9354P, 32 cores x 2 threads, 566 GB. `ttp lock --probe` said free for each.

| box | 23:50 PST load 1/5/15, memory free | 00:00 PST | verdict |
|---|---|---|---|
| yyz2-d26u08 | 6.4 / 19.8 / 22.5, 516 GB | idle | NOT usable: no FastH3 folder or Python env; system python has no torch; other projects' venvs have torch but no diffusers. Message 5096 forbids bringing packages, so nothing installed. |
| yyz2-c21u08 | 46.6 / 41.2 / 37.0, 407 GB, /mnt/raid 52 G free | 34.9 / 36.9 / 36.6, 439 GB | task 1792's renders hold CPUs 8-31 until about 03:30 PST; 4 scoring processes; cores 0-7 free. Used. |
| yyz2-d30u08 | 57.1 / 62.0 / 63.3, 343 GB | 72.0 / 68.9 / 66.0, 329 GB | full (tasks 1843, 1841 renders). |
| yyz2-c31u02 | no ssh | ledger: held by ttproject for Quad #15957 runs 01:15-03:45 PST | not before Quad's free note and the lift of the hold. |

## Capacity
One full-size forward (10 s 1344x768) costs about 10 core-hours (1317 s bf16, 1723 s fp32 at 24 threads) and 150 GB.
7 arms x 3 forwards = about 210 core-hours; 8 cores are free until about 03:45 PST. So:
1. all arms now on a small clip of the same model and weights (own fp32 run and own full-bf16 control beside them);
2. full-size arms for the top groups on yyz2-c31u02 (task 1792's rig, usable until 08:00 PST) once its hold is lifted.

## Arm design (ref1859.py = ref1517.py + --bf16-group)
Model loaded fp32, then one group cast to bf16; block forward replaced by one with a dtype per segment
(N: norm1, norm2, adaln_proj + modulation; A: attn; F: ff; R: residual stream, gate multiply and add).
t: time_embedder, endpoint_time_embedder. i: proj_in, audio_proj_in. c: context_embedder, token_refiner (output cast
back to fp32). p: proj_out, audio_proj_out (outputs cast back). n: N of every block + norm_out. a: A. f: F.
r (extra, not a spec cell): R only, the bf16 residual stream; the control's bf16 set = n + a + f + c + r.
Check before use: all-fp32 patched forward equals the original; all-bf16 equals the natively bf16 model.
Per arm: forward 1, forward 2 on own result, forward 2 on the fp32 run's forward-2 input.

## State
- 00:02 PST: nothing staged, nothing launched, no ledger entry yet. Next: write ref1859.py, job, compare; stage
  /mnt/raid/smarton/fasth3-t1859 on yyz2-c21u08 (ledger entry); small-clip fp32 run first (it gives the noise).
