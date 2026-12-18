# t2080 notes (run 8477, started 15:07 PST 12-17)

Order o1133. Deadlines: ROWS (A, B, A-sound) 17:15 PST; ROWS C likely 17:00, 18:00 PST latest.

## Plan
- A: HyperFlow 8 on job 432's exact request (first + last + voice, update 15:20 PST), seeds 42-44 when they fit, raw frames + raw sound; LightX2V 4 first + last, no voice, seed 42, raw frames. blx04 broker.
- B: Flash ref2va from job 432's noise: nv (voice removed), vz (voice rows zeroed), ctl optional. Twin's latents on disk (flash-fl-voice-packet/t6/dump). blx04 broker.
- C: authors' decoder on yyz2-d26u08 CPUs, chunk boundary moved by 1 and 2 latent frames, un-chunked if memory allows; folder /home/smarton/fasth3-t2080 there (change ledger).
- Kit: tt-project/t2080/ ; data /home/smarton/fasth3/data/t2080 ; crops /home/smarton/fasth3/private/t2080-phase17b

## Baseline rows (task 2075, rail | reel; peaks on 17k of 14, lag-17, 2nd diff at 17k / elsewhere)
- Flash voice form (job 432): 14, 0.949, 1.945/1.034 | 12, 0.853, 3.766/1.701
- Flash no-voice twin (t6): 14, 0.963, 1.341/0.708 | 9, 0.570, 1.725/1.019
- authors' Flash latents, lossless frames (task 1792, 107 frames): 6, 0.934, 1.438/0.792 | 6, 0.886, 2.362/1.145
- full H3 50 steps (mp4 only): 2, 0.271, 0.124/0.056 | 3, 0.170, 0.128/0.093
- served HF8 mp4: 3, 0.225, 0.158/0.137 | 4, 0.332, 0.814/0.470 ; Console LX mp4: 4, 0.065, 0.319/0.095 | 4, 0.050, 0.767/0.345
- LX4 raw (task 1460, reel): 12, 0.889, 3.164/1.495
- latent step by phase: voice 2.15 rail / 1.98 reel, twin 2.00 / 1.84, authors 2.01 / 1.77

## Status
- 15:22 PST: folders made, 2075 scripts copied. Nothing submitted yet.

## 15:44 PST state
- Kit written by helpers: drive2080.py + job2080.sh (phase b: arms nv, vz, ctl; warm clip seed 41 kept; latents at out/b/lat/<arm>/vae-latent.npy),
  driveA2080.py + jobA2080.sh (hf: Turbo pipeline task ref2va, HyperFlow adapter, shifts 12/3, fsdp on as served (serving h3.py:80-91,187-193),
  first + last + voice, seeds 42,43,44, raw frames out/hf/frames/hf8-s<seed>.yuv, raw sound out/hf/sound/hf8-s<seed>-raw.wav; lx: LightX2V 4, t2va, first + last, seed 42).
- hf needs leaf transformer_ref_resident_adaln_fsdp_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0: on no blx04 cache; first hf job builds it into
  /home/smarton/fasth3/data/t2080/dit_ours (symlinks to t2058's leaves).
- Chain: `ttp detach chain2080` runs kit/chain2080.sh hf lx b hf hf b lx hf hf (log kit/chain2080.log, per-send exits kit/chain2080.phases, done marker kit/chain2080.done).
  First job: blx04 broker job 475 (hf.1), submitted 15:43 PST.
- Step C: detach c2080 on yyz2-d26u08 (folder /home/smarton/fasth3-t2080, ledger 11577, ends 20:45 PST). Rows: scratch/pullC2080.sh -> /home/smarton/fasth3/data/t2080/c/rowsC.txt.
  Control s0 = 2.155/1.032 rail, 3.252/1.627 reel (matches task 2075). s1: peaks staying at 17/34/51 = in the latents; moving to 21/38/55 = the chunk boundary.
  Tile-overlap table: /home/smarton/fasth3/data/t2080/c/decode-settings-table.txt (ov32 reel -14.0% at marks, -10.9% elsewhere, ratio -3.4%; rail 0%).
- Next: read rows as jobs end (scratch/phase17.py --brief, export rows, lat2075.py), sound read of hf8 by task 2073's reader, notes FIRST / ROWS C / ROWS / ROWS A-sound, receipts o1133.

## State 15:57 PST
- lx.1 = blx04 job 476 done (exit 0). LightX2V 4 rows read (out/rowsA.txt), FIRST note posted.
  raw rail 13, 0.951, 1.318/0.779; reel 12, 0.917, 2.900/1.378; export default rail 6, 0.526, 0.230/0.115; reel 12, 0.818, 1.798/0.700;
  veryfast + zero latency crf 17 rail 2, 0.434, 0.268/0.117; reel 10, 0.802, 1.826/0.666. Crops looked at (step at 17-18, 34-35).
- hf.1 = job 475 exit 7: built the leaf (534 tensors), no clip yet. hf.2 comes after b.1.
- b.1 = job 477 submitted 15:53 PST.
- Step C detach c2080 on yyz2-d26u08 still running.
- Next: scratch/pullC2080.sh when c2080 ends -> ROWS C note + receipt chunk-vs-latents-rows;
  scratch/readB2080.sh flash-<arm> out/b/frames/<arm>-s42.yuv out/b/lat/<arm>/vae-latent.npy for nv, vz, ctl;
  scratch/readA2080.sh hf8-s42 out/hf/frames/hf8-s42.yuv; scratch/sound2080.sh; ROWS notes; receipts; cleanup of d26 and c31u02 folders.

## State 16:10 PST (all three device jobs done; rows read)
Rows = peaks on 17k of 14, lag-17, 2nd difference at 17k / elsewhere; rail | reel. Box blx04 for every job.
- LightX2V 4 (job 476, t2va first + last, no voice, seed 42): raw 13, 0.951, 1.318/0.779 | 12, 0.917, 2.900/1.378; export default 6, 0.526, 0.230/0.115 | 12, 0.818, 1.798/0.700; veryfast + zero latency crf 17: 2, 0.434, 0.268/0.117 | 10, 0.802, 1.826/0.666. FIRST note posted.
- HyperFlow 8 (job 478 after job 475's leaf build, ref2va first + last + voice, job 432's request, seeds 42-44 all rendered): seed 42 raw 14, 0.941, 2.246/0.972 | 13, 0.872, 3.369/1.465; export default 13, 0.878, 1.576/0.478 | 11, 0.812, 2.452/0.897; veryfast + zero latency crf 17: 10, 0.761, 1.250/0.398 | 9, 0.777, 2.316/0.821. Crops hf8-s42-{rail,reel}.png looked at: change at frames 17-18 and 34-35 on both.
- B (job 477, one job, seed 42; ctl frames byte-identical to job 432's, sha 3531904d...; vz patch proof: voice rows [510, 32] abs-max 2.0255 -> 0.0, restored):
  - flash-nv (ref2va path, voice removed): raw 14, 0.957, 1.938/1.034 | 11, 0.874, 3.387/1.589; latent 2.14 / 1.98
  - flash-vz (voice rows zeroed): raw 14, 0.966, 1.934/1.026 | 14, 0.900, 3.969/1.674; latent 2.15 / 1.99
  - pairs (luma mean abs diff whole; rail; reel): nv vs job 432 6.445; 0.734; 2.287. vz vs job 432 5.234; 0.635; 2.098. nv vs twin t6 8.042; 2.524; 3.181.
  - Reading: neither the voice rows nor the voice reference raises the step; the ref2va_bf16 path itself does (weights and how it takes the two pictures as reference rows; these arms do not separate the two). Voice adds at most about 10% on the reel.
- C (yyz2-d26u08 CPU; ROWS C note posted 16:05 PST, receipt chunk-vs-latents-rows filed, d26 folder removed, ledger 11577 closed): rows in /home/smarton/fasth3/data/t2080/c/rowsC.txt. Step stays on frames 17/34/51/68 under boundary +1, +2 and un-chunked; no variant is a valid decode.
- Sound: scratch/sound2080.sh running (2nd try after a failed hop to yyz2-c31u02), rows to /home/smarton/fasth3/data/t2080/sound/rowsA-sound.txt, log /home/smarton/fasth3/data/t2080/tmp/sound-hf8.2.log. Ledger 11593 (c31u02 folder /mnt/raid/smarton/fasth3-t1735/t2080) still open.
Next: sound rows -> note ROWS A-sound + receipt hf8-exact-request-voice; note ROWS (A and B) + receipt flicker-rawframes-rows; remove c31u02 folder, close 11593; result.json.

## Final state 16:11 PST (run 8477)

All measurements done; nothing of mine runs on any box.
- HyperFlow 8 sound (job 478, job 432's exact request with voice.wav, seeds 42-44; task 2073's reader unchanged on yyz2-c31u02):
  likeness to voice.wav whole / hedgehog / rabbit 0.04 / 0.04 / 0.04, 0.03 / 0.03 / 0.03, 0.04 / 0.00 / 0.04; hedgehog against rabbit
  0.67 / 0.66 / 0.69; pitch whole 296 / 271 / 286 Hz (voice.wav 125 Hz); both lines read whole on all three seeds, 0 words outside;
  LUFS -13.2 / -13.2 / -13.1; 0 samples at full scale; left against right 0.988 / 0.991 / 0.990.
  Rows file /home/smarton/fasth3/data/t2080/sound/rowsA-sound.txt; listening copies
  /home/smarton/fasth3/private/t2073-flash-sound/listen/hf8-j432-s4{2,3,4}-raw.wav. Nobody listened. No verdict of ours.
- Notes posted: baseline, FIRST, ROWS C, ROWS (A and B), ROWS A-sound (text: /home/smarton/fasth3/data/t2080/tmp/noteAsound.txt).
- Receipts on o1133: chunk-vs-latents-rows, flicker-rawframes-rows, hf8-exact-request-voice.
- Clean-up: yyz2-d26u08 folder removed (ledger 11577 closed); yyz2-c31u02 folder /mnt/raid/smarton/fasth3-t1735/t2080 removed
  (ledger 11593 closed).
- Not settled (follow-ups in result.json): which part of the ref2va path raises Flash's step (weights against picture entry);
  HyperFlow 8 first + last with no voice; why task 1785's served HyperFlow 8 file and Console's files read low on the step;
  why HyperFlow 8's likeness is 0.04 on job 432's request against 0.7 on task 1785's.
- Next step: none; hand-off written.
