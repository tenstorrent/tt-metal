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

## State at 00:35 PST 12-14 (7th compaction)

(The section above headed "00:30 PST" was written at 00:22 PST.)

- Staged at 00:22 PST on yyz2-c21u08: /mnt/raid/smarton/fasth3-t1859 (bin/, out/, passb/, noise/, noise-b/, detach/).
  Ledger entry #10274 (expires in 3 days; undo removes that folder by the rule of message 5106).
- Chain A (small clip 192x320, 22 frames, 420 picture tokens) started 00:23:09 PST, detached, pid 582448.
  Log /mnt/raid/smarton/fasth3-t1859/detach/chain1859.log, rows /mnt/raid/smarton/fasth3-t1859/rows.txt.
  check: tt-project/harness/bin/ttp detach --check --host yyz2-c21u08 --mirror tt-project/state/runs/7258 /mnt/raid/smarton/fasth3-t1859/detach/chain1859
- Round 0 (00:23:09-00:26:56 PST; host load 24.5 / 24.1 / 27.7, 418 GB free):
  - none (patched forward, nothing cast): bit-equal to the fp32 reference at forward 1 and 2.
  - ctl (native bf16) against fp32: forward 1 video 2.493 % (PCC 0.99969), audio 1.317 %;
    forward 2 on its own latent video 7.391 % (PCC 0.99722), audio 1.271 %; forward-2 input 0.2068 % off.
    Full size on record: 2.9 % -> 21.0 %, input 0.18 % off. Small clip amplifies 3.0x, full size 7.2x.
  - fp32 forward 93-99 s at 2 threads, bf16 44-49 s. Arm times: ctl 100 s, ref 218 s, none 226 s.
- Round 1 (a, f, n) started 00:26:56 PST: f 245 s, a 258 s; rows not read yet at 00:32 PST.
- Chain B (larger clip 384x640, 39 frames, 2,640 picture tokens = 9.4 % of full size) started detached about 00:31 PST;
  it waits for chain A's end, then rounds b0 (ref, ctl, r), b1 (a, f, n), b2 (c, ctl on ref, r on ref), b3 (nafcr).
  Scripts jobx1859.sh, chainb1859.sh (commit aa36139d4572). Rows /mnt/raid/smarton/fasth3-t1859/rows-b.txt.
  check: tt-project/harness/bin/ttp detach --check --host yyz2-c21u08 --mirror tt-project/state/runs/7258 /mnt/raid/smarton/fasth3-t1859/detach/chainb1859
- Stop rule: `touch /mnt/raid/smarton/fasth3-t1859/STOP` on the box ends both chains after the running round.
- Notes sent: DUE flash bisect (00:23 PST). Not yet: FIRST, ROWS.

Next: read round 1 rows -> FIRST note; at chain A's end (about 00:55 PST) write
/home/smarton/fasth3/data/flash-authors-ref/rows/bisect-bf16-groups.md and the ROWS note; hand off `waiting` on chain B
by 01:16 PST with the small-clip table in result.json's message.

## Final state at 00:49 PST 12-14 (hand-off)

- FIRST note sent about 00:35 PST. Stop rule applied 00:38:31 PST (file `/mnt/raid/smarton/fasth3-t1859/STOP`): task 1792's
  `ROWS flash bf16 flicker` read of 00:24 PST says the authors' bf16 clip stays near their fp32 clip (1.02-1.10 x, ours
  1.06-1.30 x). The coordinator's update of 00:40 PST confirmed it.
- Chain A: rounds 0-3 ran (00:23:09-00:43:29 PST), ended rc 0 after round 3. Arms with rows: ref, none, ctl (forward 1,
  forward 2 own, forward 2 on the fp32 latent), a, f, n, c, r, t, p, i. Chain B (larger clip) began nothing, rc 0.
- Not run: norm split (nr, nm, no), all-groups check (nafcr), larger-clip pass B (384x640, 39 frames), any full-size arm.
- No process of mine is left on yyz2-c21u08 (pgrep count 0 at 00:45 PST). Folder `/mnt/raid/smarton/fasth3-t1859` stays
  (ledger entry #10274, expires in 3 days; removal by the rule of message 5106).
- Rows: `tmp/rows-a.txt` (copy of the box's rows.txt, sha256 2a6d5e70ef2e425c...).
- Table: /home/smarton/fasth3/data/flash-authors-ref/rows/bisect-bf16-groups.md. ROWS note sent 00:48 PST.
- To resume the parts not run (only on the coordinator's word): on yyz2-c21u08 remove `STOP`, then
  `bin/chain1859.sh` continues at round 4 (norm split, then nafcr) and `bin/chainb1859.sh` runs the larger clip.
- Orders: 5706: nothing of this task ran on yyz2-d35u02 or yyz2-c31u02; nothing copied to yyz2-d26u08 (no FastH3 Python
  environment there; message 5096). 5718: no change; arm t bears on task 1843's time-embedding read.
