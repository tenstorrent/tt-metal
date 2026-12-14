# Task 1841: Flash with a reference voice against the authors' code

State at 21:25 PST 12-13 (run 7188). Box: yyz2-d30u08 (moved from yyz2-d35u02 by the 21:10 PST update, order o913).
Arrangement = task 1808 arm a2: Flash ref2va, 243 frames, 1344x768, 6 forwards dense, references
[first.png as a plain picture reference, voice.wav], prompt.txt stripped, seed 42.

## State at 22:05 PST 12-13 (run 7188)
Done:
- wrapper with the reference path (ref1841.py), start noise equal to our device job's (noise1841.py: all four sha20 equal
  task 1808's row), inputs equal, text state made on the project host (text-voice-s42, 1873 s).
- Box: yyz2-d30u08 (moved from yyz2-d35u02 by the 21:10 PST update, order o913), folder /mnt/raid/smarton/fasth3-t1841,
  ledger entry #10208. Weights and model parts are read in place (the lane's H3 parts, task 1793's flash/ref2va_bf16):
  no 28 GB copy. The box's weight folder lacks the folder's small code file (hyperflow_h3_flash_transformer.py): the
  first set-up stopped on it (rc 5, 21:59 PST); it now comes staged in bin/wpy, checked against the same list, and
  /mnt/raid/smarton/fasth3-t1841/weights is a folder of links plus that file.
- Dump kit (drive1841.py, devjob1841.sh, send1841.sh) and compare (cmp1841.py): written, never run before job 022.

Running:
- `render1841` (detached on the box, started 22:02 PST, no cpu lock: task 1831's chain holds the box lock for the
  night): `job1841.sh setup`, then start1841.sh, which waits (one look a minute, at most 3 h) for the text state
  (seed/voice/text-state.pt + SEED.sha256) and then becomes the render (CPUs 32-55, 24 threads, nice 19).
  Check: `ttp detach --check --host yyz2-d30u08 --mirror <run dir> /mnt/raid/smarton/fasth3-t1841/detach/render1841`
  Rows: /mnt/raid/smarton/fasth3-t1841/rows-voice.txt (`forwardNN saved ...`, `DONE ...`, written by guard1841.sh).
- `copy2-1841` (detached on the project host by run 7188): the full stage with the 168 MB text state, waiting its turn
  in the shared copy queue (a 6.5 GB copy of another project was ahead, about 22:45 PST). If run 7188's copy job died:
  `ttp detach --step none --idle-ok "a file copy over the shared queue" copy3-1841 -- ttp copy -- rsync -a --partial
  /home/smarton/fasth3/data/flash-voice-authors/stage/fasth3-t1841/ yyz2-d30u08:/mnt/raid/smarton/fasth3-t1841/`
- Dump job: broker job 022 on yyz2-d30u08, sent 22:02:10 PST (tt-device-mcp run-bg, -t 600, preemptable, no lock of
  ours: order o918). `bash tt-project/t1841/send1841.sh status`. Out: /mnt/raid/smarton/fasth3-t1841/dev/out
  (job.rc, job.log, a2-s42/{DONE, meta.json, fNN-*.npy, start-*.npy, final-*.npy}).

## Next steps
1. Dump job: read job.rc, a2-s42/DONE and meta.json's errors; on a failure quote the last 20 log lines and the first
   error line; `bin/fasth3-box-hours add yyz2-d30u08 1841 <seconds> "dump job of arm a2 through the broker"`; set its
   sound beside task 1808's a2 s42 record (/home/smarton/fasth3/data/flash-voice-arms/out/vpic/a2/s42).
   A rerun: remove tt-project/t1841/devjob.id (and dev/out/vpic/a2/failed on the box if it is there), send again.
2. When rows-voice.txt has the first saved forward: copy cmp1841.py to the box (`ttp copy -- rsync`), run
   `nice -n 19 taskset -c 32-55 /mnt/raid/smarton/fasth3-t1841/venv/bin/python -I cmp1841.py --dev .../dev/out/a2-s42
   --ref .../ref-voice-s42 --out .../cmp-f1.json`, note `ROWS flash voice vs authors, forward 1: <PCCs>`.
3. Full run (6 forwards, then decode): listen and look first; likeness with measure1735.py on yyz2-c21u08
   (/mnt/raid/smarton/fasth3-t1735, HF_HOME its hf-home, nice 19, at most 8 threads; line 0.68); note
   `ROWS flash voice vs authors: authors <likeness> | ours 0.518 | <verdict>` and whether the voice goes on talking.
4. `ttp obligation progress o893 / o900` every 2 h (last 21:13 PST and at this hand-off), receipts at the end.
5. At the very end: remove /mnt/raid/smarton/fasth3-t1841 by the removal rule, close ledger entry #10208.

## State at 22:17 PST 12-13 (run 7188, hand-off)
- The authors' render runs: started 22:06:35 PST 12-13 on yyz2-d30u08 (pid 3567040 there, CPUs 32-55, 24 threads,
  nice 19; detached job `render1841` of run 7188, log /mnt/raid/smarton/fasth3-t1841/detach/render1841.log). Started
  without the box's cpu lock: at 22:02 PST `ttp lock --probe --cpu yyz2-d30u08` showed it held by task 1831's chain
  since 21:48 PST, which the 21:15 PST update covers (over 5 minutes behind a device job; the render opens no chip).
  Expected: forward 1 saved about 01:00 PST 12-14, the whole run by about 13:00 PST 12-14.
- Guard fault and fix: the first guard (pid 644980) wrote no rows: an apostrophe inside `${2:?the render's output
  folder}` opened a quoted string that swallowed the definitions of ROWS, say and mine. Line 8 reworded, the stage and
  MANIFEST rebuilt, the fixed guard copied and started 22:08:49 PST (pid 696815; `start:` line in guard-voice.log).
  The old guard was stopped by its pid at 22:13 PST (it stays a zombie under the render until the render ends: the
  render does not reap it; harmless). rows-voice.txt gets one line per saved forward from now on.
- Dump job: broker job 022 on yyz2-d30u08, sent 22:02:10 PST, still queued at 22:14 PST (position 4). After the
  22:10 PST update (the broker resets the mesh and holds the box about 4 minutes after a job that ends without
  exit 0) the job script on the box was replaced while the job waited (DEV.sha256 rebuilt and checked there): the
  broker sees exit 0 for our own stop codes 7 and 75, the true code is in dev/out/job.rc (`send1841.sh status` prints
  it); `timeout --preserve-status` so a stop on time reads 7, not 124; the holder check reads each command as one
  line. The check itself goes by who holds a chip file open, not by tool names.
- Watcher `watch1841` (run 7188, local, one ssh every 10 min): mirrors rows and the log's last line to
  /home/smarton/fasth3/data/flash-voice-authors/watch/ and records `ttp note` and the progress of o893 and o900
  every 110 min (rcs in watch/progress.log). It ends when the render job's rc file exists.
- Wake probes: `probe1841.sh dump` (the broker job has ended), `probe1841.sh f 1` (forward 1 saved),
  `probe1841.sh f 7` (6 forwards and DONE, or the render job ended).

## State at 22:40 PST 12-13 (run 7227) — this section replaces the "Running" and "22:17" parts above
- Dump job done: broker job 022 on yyz2-d30u08, exit 0, 89.8 s, 28 files in /mnt/raid/smarton/fasth3-t1841/dev/out/a2-s42
  (DONE, meta.json, f00..f05-{v,va,x,xa}.npy, start-*.npy, final-*.npy); box hours recorded (90 s).
  Still to do: read meta.json's errors/checks, set its sound beside task 1808's a2 s42 record.
- The first authors' render (`render1841`) DIED at 22:16 PST (rc 1): `--noise-dir: condition.pt has shape
  (1, 24, 1, 48, 84), the authors' draw (1, 24, 1, 128, 224)`.
- FINDING: the official pipeline (diffusers 0.40.0 modular minimax_h3, before_encoder.py:220 and :490) resizes a
  picture reference to a 2048-pixel short edge, upscaling included: first.png 1344x768 -> 3584x2048 -> latent 128x224
  -> 7168 condition rows (sequence about 88,300 tokens). Our port serves only reference_resize_mode="match"
  (1344x768 -> latent 48x84 -> 1008 rows; pipeline_minimax_h3.py:3096 refuses other modes). Task 1808's arm a2 gave the
  model a picture reference with 7x fewer rows than the authors' code does. Whether that moves the voice likeness: unknown.
- Two arms, run one after the other by `chain1841.sh` on the box (CPUs 32-55, 24 threads, nice 19):
  - arm B `voice768` (`--reference-image-short-edge 768`: the picture stays 1344x768, all three noise files ours):
    forward 1 only (STOP_AFTER=1, the render ends with 75 after forward00.pt). Out: ref-voice768-s42, rows-voice768.txt,
    chain-b.rc. This is the like-for-like forward-1 compare with the device dump.
  - arm A `voice` (the authors' code as released; `--noise-own condition`: the condition noise is the authors' own
    seeded draw, video and audio noise ours): 6 forwards + decode. Out: ref-voice-s42, rows-voice.txt, chain-a.rc.
    This gives the authors' likeness. Its forward 1 against our dump = how much the picture size matters.
  - If B's forward-1 PCC is low (a port fault): stop A by its pid, resume B with `C=voice768 bash job1841.sh`.
- Running: `chain1841` (detached on the box by run 7227, started 22:32:14 PST, pid 2020450 there, no cpu lock: task
  1831's device chain held it since 22:26 PST). Log /mnt/raid/smarton/fasth3-t1841/detach/chain1841.log, rc
  .../detach/chain1841.rc. Arm B's text state (text-voice-s42-e768, made 22:33 PST, 27 MB) is copied by the local
  detached job `copyb-1841` (run 7227); the chain waits for SEED-voice768.sha256 (at most 90 min, else chain-b.rc=6).
  Watcher `watch1841b` (run 7227, local): rows and the log's last line to
  /home/smarton/fasth3/data/flash-voice-authors/watch/, note + o893/o900 progress every 110 min.
- Restart after a reboot or a stop (it skips what is saved; a render resumes after its last saved forward):
  `ttp detach --remote yyz2-d30u08 --dir /mnt/raid/smarton/fasth3-t1841/detach chain1841 -- bash
  /mnt/raid/smarton/fasth3-t1841/bin/chain1841.sh` (first move the old detach/chain1841.rc aside if it exists).
- Order o919 (22:28 PST): Quad told (note 2170188ea9727112): the render saves after every forward, a reboot costs at
  most the forward in progress; cheapest right after a new line in rows-voice768.txt / rows-voice.txt.
- Wake probes: `probe1841.sh b1` (arm B's forward 1 saved, or the chain ended), `probe1841.sh a N` (arm A has N rows;
  7 = 6 forwards and DONE, or the chain ended).
- Times told (note of 22:38 PST): render start 22:40, forward-1 compare 01:30 PST 12-14, full run 20:00-22:00 PST 12-14.
  No forward has been timed yet: about 2.4 h (B) and 3 h (A) a forward are estimates.

## Next steps (run after 7227)
1. `probe1841.sh b1` passes: `cat` rows-voice768.txt and chain-b.rc on the box (75 + forward00.pt = as planned). Copy
   cmp1841.py to the box bin/ (`ttp copy -- rsync`), run `nice -n 19 taskset -c 32-55 $T/venv/bin/python -I
   $T/bin/cmp1841.py --dev $T/dev/out/a2-s42 --ref $T/ref-voice768-s42 --out $T/cmp-f1.json` only while arm A's render
   is between forwards or accept sharing the CPUs for the minute it takes; note
   `ROWS flash voice vs authors, forward 1: <PCCs>`. cmp1841.py was never run: check it reads forward00.pt's keys.
2. When rows-voice.txt has forward00: the same compare with --ref $T/ref-voice-s42 (video/audio rows only: the
   condition rows differ in count) = the picture-size row.
3. Full run of arm A: listen and look first; likeness with measure1735.py on yyz2-c21u08; note
   `ROWS flash voice vs authors: authors <likeness> | ours 0.518 | <verdict>` and whether the voice goes on talking.
4. Receipts for o893 / o900; remove /mnt/raid/smarton/fasth3-t1841 by the removal rule; close ledger entry #10208.

## 22:39 PST 12-13 (run 7227, hand-off)
- Arm B started 22:36:15 PST; at 22:37:45 PST all three noise files of ours were taken (condition (1, 24, 1, 48, 84),
  video (1, 24, 72, 48, 84), audio (810, 32); 76001 tokens, chunked attention 504 query rows a chunk) and forward 1 began.
  The first render had died at exactly this point. 406 GB still available on the box at 22:38 PST.
- cmp1841.py is on the box: /mnt/raid/smarton/fasth3-t1841/cmp/cmp1841.py (sha 286a7df69120a07b).
- probe1841.sh (b1 and a N) now also passes when the box rebooted since the chain started (boot id) or the chain's
  process is gone with no rc: then restart the chain with the command above (o919: reboots for tt-kmd 2.13.0 are planned).
- Dump record read: errors [], missing [], 6 forwards, final latents kept, noise_same_as_t1808 true, rows video
  1008 + 72576, audio 510 + 810.

## 22:41 PST 12-13 (run 7227, watcher fix)

- Fault: `watch1841.sh` mirrored nothing while the chain ran. Its remote command ended with `cat .../chain1841.rc`,
  which exits 1 until the chain ends, so the ssh counted as failed each time (watch/ files stayed at 22:24 PST).
- Fix: the remote command now ends with `; true`. Old watcher `watch1841b` stopped by its pid (169440), the fixed one
  runs as `watch1841c` (run 7227, wrapper pid 370266); first write 22:40:05 PST: watch/last.txt shows arm B in forward 1.
- A later run starts it again only if `watch/seen` is older than 15 min:
  `ttp detach --step none --idle-ok "one ssh every 10 min beside the render" watch1841d -- bash tt-project/t1841/watch1841.sh`
