# Task 1360: ErosMax sign-text pulse across seeds, scenes and arms

State file of the task. Times PST.

- Rule: /home/smarton/fasth3/private/erosmax-wobble-seeds/RULE-SEEDS.txt, sha256 1910f029b6b1e1ad... (RULE-SEEDS.sha256).
  Written 10:19 PST 12-05, before any clip was opened (its header says 10:30 PST: a wrong label, the file's mtime is
  10:19). Never rewritten.
- Script: tt-project/t1360/seeds1360.py (list, rows), run-rows.sh (detached job `rows1360` of run 4895:
  pass 1 reads the kept mp4s and the lossless clips, pass 2 makes and reads the x264 exports of the lossless clips).
  Data: /home/smarton/fasth3/data/t1360 (LIST.jsonl 285 clips, ROWS.jsonl, x/ exports). Ledger entry 7420 on blx04.
- Exports named in rows: lossless; kept1324 / kept1324s = task 1324's kept mp4 and .sharp.mp4 (x264 veryfast crf 17
  mbtree=0, no bframes=0); e1324 / e1324s = the same line made here from lossless frames; esrv / esrvs = serving's line
  (bframes=0) from lossless frames, raw and with unsharp=5:5:0.5:5:5:0.
- Trees of the clips: tasks 1236, 1280, 1205 on ltx-rt 51a4e808fa4c; 1315, 1317, 1324, 1328, 1334, 1352 on f08d45a1ebf1
  (old chunk join); 1320, 1321 on 1f60777b73a1 (new join). ltx-rt tip at 10:25 PST: 91179de6a19a.
- On disk, two passes 8+3 LCM (ErosMax, hedgehog start picture) is lossless at seeds 42 and 44 only.

## Next
1. `ttp detach --check .../runs/4895/rows1360.rc`, then table1360.py on ROWS.jsonl -> the FIRST: note.
2. Stop condition of the rule; the card's settings beside ours (CARD section below).
3. Only if not stopped: one blx04 job (600 s, preemptable), seeds 44, 42, 43 + one more scene.

## State at 11:02 PST 12-05 (run 4895)

Step 1 is done: `/home/smarton/fasth3/private/erosmax-wobble-seeds/TABLE.txt` (written again by `tt-project/t1360/table.sh`).
The `FIRST:` note went out at about 10:45 PST; `ttp obligation progress o497` recorded then.

Findings from the clips on disk (lossless unless named; P = pulse on the sign text, R = ratio):
- General over seeds: yes. Stream (first+last-frame) clips are still on all 10 seeds: R 2.38-2.59 on every seed
  (kept mp4s of task 1324), R 1.95 on 5 of 5 lossless seeds. Start-picture clips: the camera moves on 8 of 10 seeds
  (only 44 and 48 are still), R 1.6-2.4 on every still row.
- Scenes: 4 of 4 rows from 2 other scenes (ex1s, ex2fl) read R >= 1.3. LightX2V has it too (P 0.26, R 1.45).
- Arms, start picture, seed 44: 8+3 LCM 0.390 < 8+3 Euler 0.418 < one pass 8 0.519 < one pass 6 0.533 < bicubic
  8+3 0.573 < one pass 4 0.601. No arm has 3 shared still seeds against 8+3: no rank by the rule.
- Arms, streams, seeds 42-44: floor 0.38-0.39 on every arm that ends with a low-sigma full-size forward (gb 0.380,
  8+3 0.391, r347 0.392, 2p4 0.392), served one pass 4: 0.604-0.607. plain (0.59-0.67) moves on no arm, so the
  rule's line 2 is met by none on lossless frames.
- Kept mp4s, 10 seeds, against the served stream step: 3 small + 1 full reads better by all four lines
  (P 0.322 against 0.381, plain 0.215 against 0.265, 10 of 10 seeds; 7.10 s against 9.97 s).

Stop condition (RULE-SEEDS.txt): (a) not met, the pulse is on every seed. (b) not met by the letter: no arm on disk
beats 8+3, but the card (README line 25: "Samples LCM/simple, 8-12 steps") names 12 small steps, which no clip on
disk runs and request key MINIMAX_H3_LOWRES_STEPS=12 can run. So the one blx04 job runs.

The one blx04 job: chain `a` (`tt-project/t1360/chain1360.sh a v1t PLAN.txt OPT.txt 1`, cap 1 job), detached as
`chain1360a` (rc: `tt-project/state/runs/4895/chain1360a.rc`). Tree f08d45a1ebf1, label v1t, first+last-frame
clips (still on every seed), same job reference 8+3 at seeds 44, 42, 43, then 12+3, the ex2 scene (8+3 and 12+3,
seed 42), refine start 0.2; optional: refine start 0.4, 4 refine forwards, Euler both passes. One pass 8 on
streams is on disk already (c8 0.510, e8 0.517, task 1315) and is not rendered again.
After the job `post1360.sh` (through fasth3-cpu) lists the clips again, reads the new rows and writes TABLE.txt
again (`POST-DONE` in `tt-project/t1360/a.post.log`). Clips: `/home/smarton/fasth3/data/t1360/out/v1t`.

Next step: read TABLE.txt sections T and S for arms f12-2p, f8d20-2p (and the optional ones) against f8-2p of the
same job; seconds per clip from `out/v1t/run.log` (`T1360 kept` lines); write the answer (result.json `message`),
`ttp obligation receipt o497`.

## CARD: the card's settings beside what the reference arm runs (written 11:20 PST 12-05, run 4907)

Sources, read as data on 11-29 and 12-02 (`tt-project/t1030/card.txt`, `tt-project/t1166/SOURCES-card.md`,
`tt-project/t1037/NOTES.md`, `tt-project/t1062/RECIPE-table.txt`): the model card
https://huggingface.co/TenStrip/10Eros-Max (README at commit a1da02c5) and the workflow it links,
https://huggingface.co/LokkenJP/TenEros_Max_optimized_learned/tree/main/SampleWorkFlowTwoPassOptimized
(`H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json`). "Ours" = arm 2p as serving sends it for start-picture jobs (8+3 LCM).

| setting | card / workflow (quote) | ours | difference |
|---|---|---|---|
| file | 10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors (workflow: a quantised build of it) | the same file, unquantised (v1t) | none on the card file; the quantised build is no arm (ours is the original) |
| shift | card: "12/3 shift"; workflow node MiniMaxH3SigmaShift 12, 3 | 12 video, 3 audio | same |
| sampler | card v1.0: "Samples LCM/simple"; workflow: lcm in both passes | LCM both passes | same. Euler (card, beta7 line: "8 step Euler/Simple") = arm 2e: on disk for the start picture, in the job for streams (optional) |
| small-pass steps | card: "8-12 steps"; workflow: 8; author, discussion 47: "9 should be the maximum ever needed and thats on LCM/beta." | 8 | 12 = arm f12-2p of the job |
| small-pass grid | workflow: scheduler `simple` | the same grid to 5 digits (t1062 row 12) | same |
| small-pass size | card: "First pass MP resolution around 0.4-0.6 will produce better quality"; workflow file's default 0.3 MP (its note: try 0.4 or 0.5) | 896x512 = 0.46 MP (scale 2/3) | inside the card's range. 0.3 MP is no arm: the card's own text puts the better quality at 0.4-0.6 |
| upscaler | workflow: learned 2D latent upscaler node (sharpness 1) to 1 MP | the same learned upscaler file, to 1344x768 (1.03 MP) | same. Bicubic = arms 2b / 2q on disk: worse (P 0.573 / 0.613 against 0.390, seed 44) |
| refine pass | workflow: 3 steps, `linear_quadratic`, denoise 0.3 (sigmas 0.813, 0.618, 0.347), lcm | 3 forwards, the same grid (`scheduler.refine_sigmas`), LCM | same. Our own probes, not named by the card: denoise 0.2 (job), 0.4 and 4 forwards (job, optional) |
| guidance | workflow: BasicGuider (none); card: not stated | none | same |
| attention | card: "10% VSA sparsity or 13% SLA sparsity on all blocks with start at 0.2" | dense (H3_SOL_ATTN=0), fidelity switches as served | no arm: sparse attention is the card's speed setting and approximates dense |
| after the model | workflow: RTX Video Super Resolution x1.3, film grain 0.005, CRF 18 | none; export x264 veryfast crf 17 (web: + unsharp) | no arm: steps after the model, not model settings; the RTX step runs on NVIDIA cards only |
| frames, rate | not stated on the card | 243 frames, 24 fps | - |

## State at 11:21 PST 12-05 (run 4907)

blx04 job 024 (the one job) left the line and started at about 11:19 PST (queued 11:00:58; log
`/var/log/tt-device-broker/2026-12-05_190053_024.log`). The chain `chain1360a` (run 4895) is alive and runs
`post1360.sh` after it, then ends: wait on `ttp detach --check tt-project/state/runs/4895/chain1360a.rc`.
The CARD section above is written. No second job: the chain's cap is 1.

Next step (run after the chain ends):
1. `tail -4 tt-project/t1360/a.log`, `tail -3 tt-project/t1360/a.post.log` (POST-DONE). A failed job: its last 20 log
   lines and first error line before any cause.
2. `grep "T1360 kept" /home/smarton/fasth3/data/t1360/out/v1t/run.log` -> seconds per clip and the reconcile
   (per-step x steps + stages = whole clip, residue named).
3. TABLE.txt sections T, B, S and X: f12-2p, f8d20-2p (and f8d40-2p, f8r4-2p, f8-2e if rendered) against f8-2p of the
   same job, seeds 42-44, the rule's four lines and the softness guard.
4. ANSWER.txt in /home/smarton/fasth3/private/erosmax-wobble-seeds/, result.json `message`, `ttp obligation receipt o497`.

## State at 11:55 PST 12-05 (run 4910): the answer is written, the task is done

Job 024 (blx04, 11:19-11:27 PST): broker status failed, exit 7 = the driver's own "plan not all kept" code. Last log
lines: "T1360 v1t: the test passed but the plan is not all kept (v1t-ex4fl-10-f8d20-2p-s42: 20 s needed, 18 s left):
resumable" / "STATUS: failed" / "EXIT CODE: 7" / "RUNTIME: 516.7s". First error-level line: log line 1850, an op log
line of the warm-up clip ("mesh_partition of tensor dim 3 along mesh axis 0 ..."); the driver's error list is empty,
device healthy after it. 10 of 12 planned clips kept; refine start 0.2 at seeds 42 and 43 not rendered. The cap of
one job is used: no further device job in this task.

Rows (TABLE.txt, 465 rows, written 11:30 PST by post1360.sh; ANSWER.txt has them with the reconcile):
- General: yes. Streams one pass 4: 10 of 10 seeds (kept mp4s, R 2.38-2.60), 5 of 5 lossless (R 1.95); no counted
  ErosMax row under R 1.5 on lossless frames (lowest on any export 1.38); scenes ex1s R 1.81-2.39, ex2fl R 1.51-1.68;
  Mystic streams R 1.69; LightX2V R 1.45.
- Arms: none better than two passes 8+3 by the rule. 12+3: P 0.387 against 0.391 on 3 seeds, +2.95 s a clip
  (17.87 against 14.92 s). Refine start 0.2 (MINIMAX_H3_REFINE_DENOISE=0.2), seed 44 only: P 0.358 against 0.391
  (-8.4%, miss), plain -3.2% (miss), F -4.7% text, -8.9% leaves, detail +4%: "no lead on 1 seed".
- Seconds, seed 42: 8+3 14.70 = 5.97 small + 6.59 full (0.31 upscale in it) + 0.36 + 0.02 + 0.38 + 1.29 decode + 0.09
  not assigned; 12+3 17.76 = 9.06 + 6.56 + 0.39 + 0.02 + 0.40 + 1.28 + 0.05. Host load 94-103 during the job.
- Answer: cause known as to where (latent-frame starts, in the latents plus a decoder floor: task 1340), not why; no
  fix in hand; serving keeps 8+3 LCM on start pictures and one pass 4 on streams; proposal to rest the sampler side.

Files: /home/smarton/fasth3/private/erosmax-wobble-seeds/ANSWER.txt, TABLE.txt, RULE-SEEDS.txt, pairs/ (6 same-noise
pairs made by pairs1360.sh through fasth3-cpu). Clips: /home/smarton/fasth3/data/t1360/out/v1t/.
Nothing is left to run. Not pushed: reads, clips and notes only.
