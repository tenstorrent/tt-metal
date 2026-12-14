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

## State 00:16 PST 12-14 (5th compaction)

Order 5706 (00:01 PST update: every new CPU render starts on yyz2-d26u08): d26u08 has no FastH3
python environment (system python has no torch; other projects' venvs have no diffusers), and the
spec + message 5096 say install nothing there. So I did not copy a venv on my own word. I asked the
coordinator (note, about 00:05 PST) for the word to copy our own venv (1.2 GB) and the Flash weights
into ~/fasth3-t1859 on d26u08. No answer yet. Nothing of mine runs on d35u02 or c31u02.
Order 5718 (00:12 PST update): for tasks 1843 and 1862; no change here (arms t, c, i are the bf16
sensitivity of the same block-0 input tensors in the authors' code).

Notes sent: host reads (23:50), capacity note (00:00), update ack for 5706. Not yet: DUE, FIRST, ROWS.

Plan (decided):
- Box: yyz2-c21u08, free cores only: 0, 3, 4, 5, 6, 7 (CPUs 1, 2 are root wekanode at 100 %; 8-31 are
  task 1792's renders). 3 processes x 2 threads on `0,3` / `4,5` / `6,7`, nice 19. About 57-60 GB each.
- Small clip, because 21 full-size forwards need about 210 core-hours: 192x320, 22 frames (frame rule
  17n+5), --lift-min-duration, 4 steps, seed 42, prompt st1-prompt.txt, task 1792's text state
  (seed/text/text-state.pt: the wrapper reads only prompt_embeds from it for a text request).
- Weights are a bf16 checkpoint (fl2va_bf16) upcast to fp32 at load: a group cast back to bf16 loses
  nothing in its weights, only the arithmetic changes.
- Own folder: /mnt/raid/smarton/fasth3-t1859 on yyz2-c21u08 (scripts, home, out folders; /mnt/raid
  has 52 G free, small-clip outputs are small). venv, model, weights, source, prompt, text state are
  read in place from /mnt/raid/smarton/fasth3-t1792 (nothing written there).
- Scripts (tt-project/t1859): ref1859.py = ref1517.py + --bf16-group, --stop-after, --ref-dir;
  bisect1859.py (group casts, patched block forward, hooks); job1859.sh (one arm); chain1859.sh
  (rounds); cmp1859.py (rows).
- Rounds: 0: own fp32 reference (2 forwards) + `none` check (patched, all fp32, must equal the
  reference bit for bit); 1: a, f, n; 2: ctl (native bf16), c, r; 3: t, p, i; 4: `n,a,f,c,r` check,
  nr, nm, no.
- Groups: t time_embedder+endpoint_time_embedder; n = nr (norm1/norm2 RMSNorm) + nm (adaln_proj and
  the scale/shift arithmetic) + no (norm_out); a attn; f ff; p proj_out; c context_embedder +
  token_refiner; i proj_in + audio_proj_in + audio_proj_out; r (extra) residual stream in bf16.
- Each arm: forward 1, forward 2 on its own result, and forward 2 on the fp32 reference's forward-2
  input (file onref-forward01.pt).

Next step: write the scripts, stage, ledger entry, start the chain detached, DUE note.

## State at 00:30 PST 12-14 (6th compaction)

- Written, syntax checked: `bisect1859.py` (group casts and the per-segment block forward), `ref1859.py` (ref1517.py plus
  `--bf16-group`, `--stop-after`, `--ref-dir`), `job1859.sh` (one arm), `chain1859.sh` (rounds), `cmp1859.py` (rows).
- Round 0: `ref` (fp32), `none` (patched, nothing cast: must equal `ref` bit for bit) and `ctl` (native bf16) at 2 threads
  each on cores 0,3 / 4,5 / 6,7. Rounds 1-4: a f n / c r t / p i ctl-on-ref / nr nm no. Round 5: n,a,f,c,r together.
- Python runs with `-I -B` (nothing written into task 1792's venv).
- Next: stage `/mnt/raid/smarton/fasth3-t1859/bin` on yyz2-c21u08, ledger entry, start `chain1859.sh` detached, DUE note.
