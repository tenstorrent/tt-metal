# Task 1932: Flash a2 (plain picture + voice) again on the ltx-rt tip, measured on the authors' seconds

Measure task, `no_push`. Rows are due in chat about 06:15 PST, latest 07:30 PST 12-15.

## Plan
1. Device job on yyz2-d30u08 through the broker kit (`harness/templates/broker-box/send.sh run`, budget 570, tag `a2`):
   `t1932/drive1932.py` loads `t1808/drive1808.py` (arm a2, seeds 42-44 behind the untimed seed-41 clip), keeps each
   seed's final audio rows (`final-audio.npy`, host rows `[condition | target]`) and a meta with the start-noise
   hashes, on serving's device set (ring, 4352 B, l1_small 32768, 640 MiB). Tree `$T/t1925/tree-c43101b15110`
   (tip c43101b15110; the repair 0ef5cfaa8ead is an ancestor: checked), host libraries `$T/build-91b739f8f40b`,
   kernel root `$T/build-a29b7b89691c`, kernel path `$T/t1908/tree-c1386094baad`, T=/mnt/raid/smarton/fasth3-d30u08.
   Env as task 1808 a2: MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
   MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1; MINIMAX_H3_AUDIO_T_SHARD is not set (Flash's default on 4x8: no split).
2. Decode each seed's audio rows without a codec with a copy of `t1841/early1841.py` (`NAME=rows:FILE.npy`), on
   yyz2-d30u08 CPU with task 1841's venv and audio_vae (read only), into my own folder.
3. Measure on yyz2-c21u08 (task 1735's venv and scripts, read only; my own folder /mnt/raid/smarton/fasth3-t1932):
   `measure1735.py clips` and `t1841/span1841.py` (line 5.08-9.96 s, first 5 s, whole), without a codec and through
   AAC at the authors' bit rate; also the pre-repair tracks of seeds 42-44 (task 1808's audio.wav).
4. Notes: ROWS note, times note, reply to ltx-rt-mac (`ttp note --reply e507442db34a726d`), reply to serving
   (`ttp note --reply af2bdeceeab2b38a`), each under 900 characters, ending `[Authored by AI]`.

## Records
- Authors' rows (task 1841, seed 42): line 0.557 (export 0.568), first 5 s 0.511, whole 0.589.
- Ours before the repair, seed 42: 0.519 / 0.414 / 0.524 (AAC 0.521 / 0.412 / 0.530); as served 0.518 / 0.579 / 0.563
  for seeds 42 / 43 / 44 (task 1808's own window).
- Noise of task 1808 a2 seed 42 (sha20): video 86f4a49fd5b0211e64e8, audio 0373310fab9b8f55dd36, sheet
  38047242dbec3c7ca41e, cond_anchor d53b5df415da332cd106, cond_rows 1008.

## State (04:56 PST 12-15)
- Read phase done; nothing sent yet. Next: check the paths on the box, write drive1932.py / job1932.sh / job.env,
  ledger entry, stage, device-lint, send.
