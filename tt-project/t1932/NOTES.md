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

## State (05:02 PST 12-15)
- Written: drive1932.py (wraps drive1808.py of task 1808; per seed checks the start noise against task 1808's a2
  record and saves the final audio rows to dump/s<seed>/final-audio.npy + meta.json), job1932.sh (the job on the
  box), job.env. stage/ is the copy sent to the box (bin/{drive1932.py,drive1808.py,job1932.sh,SHA256}, job.env).
- Noise record of task 1808 a2 for seeds 42-44 is in drive1932.py (T1808_NOISE).
- Box: yyz2-d30u08, folder /mnt/raid/smarton/fasth3-d30u08/t1932 (ledger entry 10789, ends 2026-12-22), staged and
  sha256 checked at 05:01 PST. Broker: job 508 of another project running (25 min, 21 min in), nothing queued.
- Job command (tag a2, budget 570):
  bash /mnt/raid/smarton/fasth3-d30u08/t1932/bin/job1932.sh /mnt/raid/smarton/fasth3-d30u08/t1925/tree-c43101b15110
  c43101b15110 /mnt/raid/smarton/fasth3-d30u08/build-91b739f8f40b /mnt/raid/smarton/fasth3-d30u08/build-a29b7b89691c
- Outputs on the box: t1932/out/a2/a2/s<seed>/{frames.yuv,audio.npy,audio.wav,done}, t1932/out/a2/a2/results.jsonl,
  t1932/out/a2/dump/s<seed>/{final-audio.npy,meta.json}, t1932/out/a2/job.log, t1932/rc/a2.
- Next: device-lint, send with the kit (ttp detach + send.sh run yyz2-d30u08 1932 a2 570 ...), then decode without a
  codec (copy of t1841/early1841.py, on the box's CPUs at nice 19) and measure on yyz2-c21u08 (measure1735.py clips
  + span1841.py), tip tracks and task 1808's pre-repair tracks of seeds 42-44. Code 7 from the kit: send again with
  the same tag (kept seeds are skipped).

## State (05:09 PST 12-15, run 7655, after the 5th compaction)

Done:
- Job 509 on yyz2-d30u08 sent 05:05 PST through the kit, detached as `t1932-a2`
  (log `tt-project/state/runs/7655/t1932-a2.log`, rc file `.../t1932-a2.rc`;
  check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/7655/t1932-a2.rc`;
  kit probe: `tt-project/harness/templates/broker-box/send.sh probe yyz2-d30u08 1932 a2`).
  Code 7 = stopped on time: send again with the same tag (kept seeds are skipped).
- `stats1932.py`: level rows of a wav (clipped = |x| >= 32767 over both channels; matches task 1841's 59 for the
  authors' track). Rows before the repair: authors s42 59 clipped, -15.5 dB, -12.8 LUFS; ours s42 88, -15.1, -12.4;
  ours s43 51, -15.4, -12.7; ours s44 99, -14.9, -12.2.
- `post1932.sh` (project host: decode on the box with task 1841's early1841.py, pull, codec + 16 kHz tracks, level
  rows, start of the measure, pull of its rows) and `meas1932.sh` (yyz2-c21u08: span1841.py and the clips mode of
  measure1735.py side by side). Written, syntax checked, not yet run.

Next:
1. When the job has ended with code 0: read `T1932 DUMP` lines in `$Q/out/a2/job.log` on the box
   (`noise_same_as_t1808` per seed, `target_audio_rows` -> `TR=<rows>`).
2. Ledger entries before the new folders: `/home/smarton/fasth3/data/t1932` (project host) and
   `/mnt/raid/smarton/fasth3-t1932` (yyz2-c21u08), each with an end date.
3. `ttp detach t1932-post --idle-ok "waits on the scoring host" -- env TR=<rows> bash tt-project/t1932/post1932.sh`.
4. Table from `/home/smarton/fasth3/data/t1932/meas/{span.jsonl,measures.jsonl}` and `stats.jsonl`; ROWS note,
   times note, the two replies (e507442db34a726d to ltx-rt-mac, af2bdeceeab2b38a to serving), result.json.

## State (05:21 PST 12-15, run 7655, after the 6th compaction)

- Broker job 509 (sent 05:02 PST) never ran: yyz2-d30u08's broker power-cycled the box twice (05:13 and 05:16 PST,
  "idle escalation: 1/32 chip(s) off the bus") and the host rebooted, so the job expired in the queue
  (`tt-device-mcp status -j 509`: "Cause: the host rebooted since it was queued, so its client is gone"). The kit
  returned RC 75 SECONDS 0, chain 1 ended "END device job code 75: no post step". No device second was spent.
- 05:18 PST: the box is back (startup "all 32 chips' ARC heartbeat advancing", fabric-check 0, queue empty), my files
  on /mnt/raid are intact. Sent again at 05:19 PST with the same tag `a2` (broker job 523):
  detached `t1932-a2b` (the kit's send.sh run) and behind it `t1932-chain2` (chain1932.sh on t1932-a2b.rc: on code 0
  decode on the box, pull, tracks, measure on yyz2-c21u08, own-window measure; on code 7 it sends again, twice at most).
  Wake check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/7655/t1932-chain2.rc`;
  progress: `tail tt-project/t1932/chain.state` (the last line starts with END; `END ok` = rows are there).
- Measured already (05:12 PST, /home/smarton/fasth3/data/t1932/meas): the two check tracks reproduce task 1841's rows
  (authors 0.557 / 0.511 / 0.589, ours before the repair 0.519 / 0.414 / 0.524), and the served tracks of task 1808
  seeds 42-44 (before the repair): line window 0.519, 0.476, 0.466; first 5 s 0.414, 0.586, 0.547; whole 0.524,
  0.582, 0.563.
- Finding: before the repair, seeds 43 and 44 speak the line in the first 5 s and other speech follows (seed 44: the
  11 words at 0.0-3.86 s, 26 more words after; seed 43: only 5 of the 11 words found, 39 words heard). The fixed
  window 5.08-9.96 s is where seed 42 speaks the line, so on seeds 43/44 it reads other speech. The table gives the
  fixed windows as ordered plus, per track, where the line is heard and the likeness there (own1932.py; seed 44
  before the repair: 0.551 on 0.0-3.86 s). Whisper's word times on the authors' track span 0.0-9.98 s though its
  first 5 s is garbled speech: for the authors' row the fixed window stays the measure.
- New tools: own1932.py (ECAPA on a window of the track's own, runs on yyz2-c21u08), rows1932.py (`windows`: the
  arguments of own1932.py from measures.jsonl; `table`: the table, the NOISE lines and the ROWS line). post1932.sh's
  measure step ends with the own-window step.
- Ledger: #10789 (yyz2-d30u08 folder), #10791 (yyz2-c21u08 /mnt/raid/smarton/fasth3-t1932), #10792 (project host
  /home/smarton/fasth3/data/t1932).

Exact next step (a wake): `tail -n 3 tt-project/t1932/chain.state`.
- `END ok`: `python3 tt-project/t1932/rows1932.py table` (table, NOISE lines with the hash check per seed, ROWS line);
  `cat tt-project/t1932/broker/a2.rec` (RC 0 SECONDS, box hours booked); then the ROWS note, a `ROWS ..., times:` note,
  `ttp note --reply e507442db34a726d` (ltx-rt-mac: authors' final rows + tip rows, no verdict) and
  `ttp note --reply af2bdeceeab2b38a` (serving: tip rows), each under 900 characters, ending `[Authored by AI]`;
  result.json with `message` (the table for the chat), cells s42 s43 s44, no_push.
- `END device job code 75` again (the box went down again): look at `ssh yyz2-d30u08 tt-device-mcp status`; if the
  broker is up and free, send once more as above (new detach names); if the box keeps cycling, yyz2-c21u08 needs the
  stage copied first (tree, two builds, weights: check what is there under /mnt/raid/smarton) or hand off with the
  new time. Code 137 or a hung job: one urgent note to Quad with the last 20 log lines; never stop a device job.
- Clips stay on the box: /mnt/raid/smarton/fasth3-d30u08/t1932/out/a2/a2/s<seed>/{frames.yuv,audio.wav}.

## State (05:30 PST 12-15, run 7660): done

- The chain ended `END ok` at 05:25 PST: broker job 523 on yyz2-d30u08, 128 device seconds, rc 0 (box-hours row
  booked by the kit); decode, pull, tracks and measure done. The measure on yyz2-c21u08 ran without the cpu lock
  (Quad task #15905 held it), CPU only at nice 19 on 2 x 8 threads (`post.log` line 10).
- Table: `python3 tt-project/t1932/rows1932.py table` (inputs in `/home/smarton/fasth3/data/t1932/meas/` and
  `stats.jsonl`).
- Rows, seed 42 (43, 44), line window 5.08-9.96 s, no codec: tip 0.516 (0.527, 0.483); before the repair 0.519
  (0.476, 0.466); authors 0.557. Seed 42 through the codec 0.540 (before 0.521) against the authors' export 0.568.
  First 5 s 0.428 (before 0.414; authors 0.511). Whole clip 0.520 (before 0.524; authors 0.589).
- Seeds 43 and 44 speak the line at the start: own line window 0.479 (6 of 11 words) and 0.488 (9 of 11; before
  0.551 with 11 of 11). Seed 42 on the tip has 23 words before the line (0 before the repair).
- Start noise same as task 1808 on all three seeds; serving's device set; Flash ran without the voice split.
- Sent (texts in `sent/`): the ROWS note and the `ROWS ..., times:` note (run 7660 progress), the reply to
  ltx-rt-mac (note 45333b3318216b8a, waits for the Mac's daemon to fetch it) and the reply to sulphur (note
  27df3f916050696d).
- Nothing is left to do. The clips stay on yyz2-d30u08 under `/mnt/raid/smarton/fasth3-d30u08/t1932/out/a2/a2/s<seed>/`.
