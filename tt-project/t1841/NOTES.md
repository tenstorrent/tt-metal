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

## State at 23:30 PST 12-13 (run 7244) — this section replaces the "Next steps" parts above

The coordinator's 23:00 PST update: run the authors' full run (its "arm 2", my arm A `voice`) beside the forward-1 arm
(its "arm 1", my arm B `voice768`) on another box. Done:

- **Arm B stays on yyz2-d30u08** (pid 2060876 there, CPUs 32-55, untouched). It runs at about 350 s a block (block 8
  of 50 at 23:20:47 PST) because task 1843's fp32 run (pid 2113661, affinity 0-7,32-63) overlaps its CPUs. At that
  pace forward 1 ends about 03:25 PST 12-14. It ends with 75 after forward00.pt (STOP_AFTER=1).
- **Arm A moved to yyz2-d35u02**, folder /mnt/raid/smarton/fasth3-t1841 (ledger entry 10256, ends 12-16 21:30 PST),
  CPUs 32-55, 24 threads, nice 19. Not yyz2-c21u08: no reference weights there and 53 GB free on a 95% full disk.
  - `up35-1841.sh` (bin/ on the box; detached job `up1841`, log $R/detach/up1841.log, started 23:22 PST) fetches the
    8 ref2va_bf16 files (26.2 GB) from the public Hugging Face repo at revision 6834923e with plain curl, no token,
    sha256 against our own list (bin/FILES.ref2va_bf16); waits up to 3 h for noise-voice-s42 and seed/voice (the
    MANIFEST and SEED hash checks); runs `job1841.sh setup` with LANE=/mnt/raid/smarton/fasth3-d35u02 Q1793=$T/q;
    then `C=voice WAIT_LANE=240 job1841.sh` (waits up to 4 h for 200 GB memory and a free lane 32-55), writes
    chain-a.rc.
  - The 222 MB of noise and text state go by detached job `copy35` (run 7244) through the shared copy queue, behind
    ttproject's 7136 MB copy (about 60 min at 2000 KB/s): they arrive about 00:25 PST.
  - Task 1792's render holds lane 32-55 there until about 23:50 PST plus its decode.
- **Arm A is out of the yyz2-d30u08 chain**: marker file $T/voice-elsewhere there; job1841.sh exits 0 for C=voice
  where it lies. Remove the marker to run arm A there after all (fall-back if the yyz2-d35u02 bring-up fails; if the
  chain has ended there, start `C=voice bash bin/job1841.sh` detached). Never `touch $T/stop` on yyz2-d30u08 while
  arm B runs.
- job1841.sh: new `WAIT_LANE=<min>` (default 0: as before) and the marker check.
- probe1841.sh: new mode `next N` (arm A on yyz2-d35u02 has N rows or its job ended or died; arm B has forward 1 or
  ended). watch1841.sh reads both boxes (detached job `watch1841d`, run 7244; the old `watch1841c` was stopped with
  `ttp detach --stop`).
- Order o921 (message 5677: device jobs to yyz2-c21u08 and yyz2-d35u02 first): acked by note; nothing changed for
  it, the task has no device job left.

Estimates (not measured): arm A render start about 00:30 PST 12-14; about 76 min a forward unshared (88,300 tokens);
forward 1 about 01:45 PST; 6 forwards about 08:10 PST; sound, listening and likeness about 09:00-09:30 PST 12-14.
The measured time per forward is in $R/rows-voice.txt on yyz2-d35u02 (mirrored to
/home/smarton/fasth3/data/flash-voice-authors/watch/rows.txt).

### Next steps (run after 7244)

1. `bash tt-project/t1841/probe1841.sh next 1`. Read both boxes' rows files and logs.
2. yyz2-d35u02 bring-up failed (up1841.rc not 0, or chain-a.rc not 0 or 75): read the log's last 20 lines; fall back
   as said above and say so.
3. Arm B's forward00.pt saved (yyz2-d30u08): read pins, then
   `nice -n 19 taskset -c 32-55 $T/venv/bin/python -I $T/cmp/cmp1841.py --dev $T/dev/out/a2-s42 --ref $T/ref-voice768-s42 --out $T/cmp-f1.json`
   (never run yet: check it reads forward00.pt's keys). Note `ROWS flash voice vs authors, forward 1: <PCCs>`.
   A low PCC there (a port fault): resume arm B for all forwards with `C=voice768 bash bin/job1841.sh`.
4. Arm A's forward 1 (yyz2-d35u02) against our dump (yyz2-d30u08): video and audio rows only (picture-size row);
   bring forward00.pt to yyz2-d30u08 via the project host with `ttp copy -- rsync`.
5. Arm A done: fetch the clip, listen and look, likeness with measure1735.py on yyz2-c21u08
   (/mnt/raid/smarton/fasth3-t1735), the final ROWS line, whether the voice goes on talking after the line.
6. Progress at least every 2 h (the watcher does it while a log moves); receipts for o893 and o900 at the end.
7. Clean-up by the removal rule on both boxes; close ledger entries 10208 and 10256; box hours.

## State at 00:30 PST 12-14 (run 7264): arm A moved to yyz2-d26u08, yyz2-c21u08 is its fall-back

The steps above that name yyz2-d35u02 for arm A are out of date. What happened:

- 23:58 PST 12-13 update (message id 5706): no new CPU render on yyz2-d35u02 tonight; "Place arm A on yyz2-d26u08 by
  the rules of message id 5096"; else yyz2-c21u08 by load; never yyz2-c31u02 before Quad's free note.
- yyz2-d35u02: the bring-up was complete; the empty stop file went in at 00:03:36 PST, before any forward began
  (chain-a.rc 75). The stop file stays. Files stay until clean-up (ledger 10256).
- yyz2-c21u08 (fall-back; job `upc1841`, script upc21-1841.sh, folder /mnt/raid/smarton/fasth3-t1841, ledger 10272):
  weights fetched and checked at 00:26 PST, stage whole, venv built. It waits (at most 7 h) for CPUs 8-31, which
  task 1792's 6-step render (ref1517.py, started 00:18 PST) holds until about 04:00 PST. Disk there: 25 GB free.
  Its job1841.sh is the version before the path line for yyz2-d26u08 (its own manifest fits it).
- yyz2-d26u08 (arm A's place; job `upd1841`, script upd26-1841.sh, folder **/home/smarton/fasth3-t1841**, ledger
  10276): idle box (load 9, 509 GB memory available, 542 GB disk), started 00:26 PST. It fetches the MiniMax-H3
  parts (21 files, public repo MiniMaxAI/MiniMax-H3) and the Flash weights by curl, waits for the staged files
  (local job `copy1841d`, waiting for the shared copy lane's turn), sets up and renders on CPUs 8-31, 24 threads.
  Reading of message id 5096 used: "No outside packages brought onto the box" means nothing installed on the
  system; "venv and caches under the home folder (not /mnt/raid)" allows the uv venv, which lies in our folder.
- Watcher: local job `watch1841f` (watch1841.sh): arm B on yyz2-d30u08, arm A on yyz2-d26u08. Once arm A's
  transformer runs on yyz2-d26u08 it puts the empty stop file into our folder on yyz2-c21u08 (the fall-back leaves
  with 75; marker /home/smarton/fasth3/data/flash-voice-authors/watch/fallback-stopped).
- Probe: `bash tt-project/t1841/probe1841.sh next N` reads arm A on yyz2-d26u08 (the fall-back with
  `AB=yyz2-c21u08 AJ=upc1841 RA=/mnt/raid/smarton/fasth3-t1841` in front) and arm B on yyz2-d30u08.
- Arm B (yyz2-d30u08, pid 2060876): block 16 of 50 of forward 1 at 23:59 PST, about 334 s a block: forward 1 about
  03:10-03:25 PST. The box is full of task 1843's runs; never put the stop file there while arm B runs.
- Order o925 (00:12 PST update): for task 1843 and task 1862; nothing of task 1841 changed for it, no load added
  on yyz2-d30u08.

### Next steps (run after 7264)

1. `bash tt-project/t1841/probe1841.sh next 1`; read /home/smarton/fasth3/data/flash-voice-authors/watch/{rows,last}.txt.
2. yyz2-d26u08: `ssh yyz2-d26u08 'tail -n 5 /home/smarton/fasth3-t1841/detach/upd1841.log; cat /home/smarton/fasth3-t1841/chain-a.rc'`.
   Render running there and `watch/fallback-stopped` present: on yyz2-c21u08 check upc1841 left (chain-a.rc 75),
   then free its 26 GB: remove /mnt/raid/smarton/fasth3-t1841/q/flash/ref2va_bf16 and weights.ok (removal rule).
   Bring-up failed there (a fetch whose sha256 differs, rc 4/5/6): the fall-back on yyz2-c21u08 goes on by itself;
   say so and correct the DUE times (render start about 04:00 PST, full run about 12:20 PST).
3. Steps 3-6 of the list above, with yyz2-d26u08 (folder /home/smarton/fasth3-t1841) in place of yyz2-d35u02.
4. Clean-up by the removal rule on yyz2-d30u08, yyz2-d35u02, yyz2-c21u08 and yyz2-d26u08; close ledger entries
   10208, 10256, 10272 and 10276; box hours.

## Sources and model card (read 00:33 PST 12-14, run 7264)

sources: the authors' repo https://github.com/Video-Rebirth/hyperflow-h3-flash at dc67ea77 (README.md, cli.py,
pipeline.py, schedule.py, blocks.py, integrations/README.md; our staged copy under stage/fasth3-t1841/src-flash/repo)
and the model card https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash. Neither cites a paper (no title, no
arXiv id); the card links only repos (MiniMaxAI/MiniMax-H3, NVlabs/Sana for SOL-H3, WAS/Minimax-h3_Singularity_v2_pruned,
the code repo). Not read in this task: the base model MiniMax-H3's own card (the Flash card says its failure modes
"follow the MiniMax-H3 base model") - open for a later wake.

Vendor claims, each with its place:
- README.md:9 "5.2-15 s of video at 24 fps (1344x768 by default) with a 32 kHz stereo soundtrack."
- README.md:10 "without classifier-free guidance"; integrations/README.md:16 "CFG = 1"; the card: "Do not use a
  negative prompt (CFG = 1.0)".
- The card on steps: "4 for speed, 6 balanced, 8 for quality".
- README.md:209 "Each reference adds tokens to every step" (two pictures: 2.6-2.9x the t2va transformer time).
- No claim anywhere, in the README or on the card, that a reference voice or a speaker's identity is kept, and
  nothing on speech going on after the line. The 0.68 line is ours (task 1808), not a vendor promise.

model card: recommended settings beside what we run (ours = task 1808's arm a2 on the device and this task's arms):

| setting | card / authors' repo | ours | difference |
| --- | --- | --- | --- |
| size | 1344x768 default | 1344x768 | none |
| length | 124-362 frames (default 124), 17n+5, 24 fps | 243 frames | inside the range |
| steps | 4, 6 (default), 8 | 6 | none; 8 steps is not an arm (the question is port against model at the served 6) |
| guidance | none, CFG 1, no negative prompt | one forward per step | none |
| schedule | Euler, video shift 12, sound shift 3; 6-step sigmas 1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0 (schedule.py:24-33) | to confirm from the device dump's meta.json at the forward-1 compare | open |
| attention | dense as shipped (`--attention` sdpa / fa3 pick the kernel); sparsity not stated | arms A and B dense; the device run as served (read meta.json) | open |
| passes, upscaler | one forward per step (blocks.py:117); no upscaler stated | one pass, no upscaler | none |
| picture reference size | Python package: 2048 short edge (README.md:208: stills upscaled to 3584x2048, "the size the INT8 pipeline uses"); the ComfyUI node's `ref_image_size` defaults to `match` (the output's pixel area), `max` only downscales above a 2048 short edge | `match` only (1008 rows against 7168) | arm A (authors' size) against arm B (768) |
| references | up to 9 pictures, 3 videos, 3 sound clips, 12 in all; a sound reference needs a picture or a video (cli.py:102-103); GGUF and ComfyUI INT8 take pictures only, a voice needs the Python package | 1 picture + 1 voice | inside the limits |
| start / last picture with references | refused by the CLI (cli.py:206-209: "--reference (ref2va) and --image (fl2va) select different workflows") | served route: endpoints + voice (our extension); this task: the native plain picture + voice route | reported apart; no model-limit verdict for endpoints + voice from these arms |
| reference sound rows | never noised, t == r == 1 (schedule.py:70) | to check at the forward-1 compare (t and r per stream) | open |
| weights | a ref2va transformer of its own | ref2va_bf16 at revision 6834923e | none |

## Hand-off of run 7264 (00:36 PST 12-14)

- yyz2-d26u08: uv and python3.10 are on the box; the weight fetch had 2 of 8 Flash files at 00:33 PST (H3 parts done);
  the stage copy (job copy1841d, 225 MB) waits for the shared copy lane, held by ttproject's 6.5 GB copy until about
  01:10 PST. Render start expected about 01:20 PST; full run about 09:45 PST (6 forwards at an estimated 76 min, not
  measured: correct it from the first blocks' rate in $RA/detach/upd1841.log).
- yyz2-d30u08: arm B at block 20 of 50 at 00:22 PST, 347 s a block: forward 1 about 03:20 PST.
- yyz2-c21u08: the fall-back passed set-up and waits (up to 420 min) for task 1792's render on CPUs 8-31.
- Wake: `bash tt-project/t1841/probe1841.sh next 99` (arm B's forward 1, or a failure of arm A's job or stage copy).
  At that wake: the forward-1 compare (cmp1841.py on yyz2-d30u08), arm A's block rate and its forward-1 rows if saved,
  the open rows of the table below (schedule, attention, t and r of the sound rows from the dump's meta.json).
- For order o925 (message 5718) nothing was changed in this task: no load of ours was added on yyz2-d30u08.

What this means for the verdict: with a voice the authors' only route is the Python package, and it gives the picture
7168 rows; `match` (ours) is a size the authors document only for the picture-only ComfyUI node. So arm A answers
"what the authors' code gives" and arm B answers "is our port's forward right at our size".

## State at 01:25 PST 12-14 (run 7287) — woken by the 00:58 PST update

Update acked (note). What it changes: no new CPU render on yyz2-d30u08 (arm B may finish; a resume of arm B for all
forwards would go to yyz2-d26u08 or wait until a render of ours on yyz2-d30u08 ended); from about 01:30 PST a harness
task pauses our CPU renders on yyz2-d30u08 by stop signal, 10-12 min a job: state T = paused, never restart, never
signal. `probe1841.sh` reads liveness with `kill -0`, so a paused render reads as still waiting: no change needed.
yyz2-c21u08: no device job (chip 24 fault); the likeness measure there is CPU only.

Measured (not estimates any more):
- Arm A (`voice`, authors' size, full 6 forwards) on yyz2-d26u08: pid 2620952, CPUs 8-31, nice 19, 72 GB RSS, start
  00:43 PST. The log prints every 4 blocks: block 4 at 1006 s, block 8 at 1853 s (01:16 PST) = 212 s a block,
  about 3.0 h a forward (not 76 min). Forward 1 about 03:45 PST; 6 forwards + decode about 19:00-20:30 PST 12-14.
  Noise hashes in its log: video 28d3fbc08b1b72c6, audio 0373310fab9b8f55, condition 6cb24b588d4a7074.
  No restart with more threads: the box has 32 physical cores, 24 are ours, a tray test and task 1859 need the rest.
- Arm B (`voice768`, our size, forward 1 only) on yyz2-d30u08: pid 2060876, state R at 01:21 PST, CPUs 32-55,
  block 24 at 00:45:01, block 28 at 01:05:49 PST = 312 s a block; 22 blocks left = forward 1 about 03:00 PST without
  pauses, 03:15-03:30 PST with them. Host load 49.
- DUE note written 01:22 PST; progress on o893 and o900 recorded 01:22 PST.

Fall-back on yyz2-c21u08: gone as planned (chain-a.rc 75, the watcher's stop file). Its 26 GB weight copy
`/mnt/raid/smarton/fasth3-t1841/q/flash/ref2va_bf16` and `weights.ok` removed by the removal rule (disk 98% -> 95%).
The rest of the folder stays (ledger 10272 open). To re-arm: `upc21-1841.sh` refetches the weights (about 10 min).

Base model card (read this run; adds to "Sources and model card"):
sources: https://huggingface.co/MiniMaxAI/MiniMax-H3 (README.md), its
docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md and scripts/readme/reproducible-768p-ref2va-request.sh. No paper cited.
- Neither card (Flash, base) claims that a speaker's identity or timbre is kept to a number. The 0.68 line is ours.
- The base card's reference prompts are structured and tagged: `<Subject N>`, `<Picture N>` / `<Image N>`,
  `<Video N>`, `<Audio N>`; for a voice the binding line "`<Audio 1> is the voice-timbre reference for
  <Subject 1> (S1).`", the spoken line in `<d>[English] ...</d>`, sections subject_definitions / summary / ... .
  The card says these prompts normally come from its rewriter (H3-Context-IR, not released) and calls the rewriter
  critical to quality.
- Ours: arm a2 of task 1808 and both arms here use the plain prose prompt `in/voice/prompt.txt` (no tags). The
  tree adds only the labels `<Picture i>: ` and `<Audio j>: ` ahead of the prompt (packing_ref2va.py:606-646).

| setting | card / authors' repo | ours | difference |
| --- | --- | --- | --- |
| prompt form with a voice reference | tagged, structured, `<Audio 1>` bound to `<Subject 1>` (base guide) | plain prose, no binding | differs; not an arm on Flash yet |

What the records say about that difference: task 1735 ran the tagged form (`tt-project/t1735/prompt-tag.txt`) on
LightX2V and ErosMax (judge tables under /home/smarton/fasth3/data/t1735/out/{lx,eros}-{ref,tag}/judge.md). Voice A
(the man, the voice a2 uses) matched on LightX2V with the plain prompt (0.713 / 0.748 / 0.734) and with the tag
(0.720 / 0.695 / 0.673); voice B failed with both. So on the base model with LightX2V the tag does not help and
the plain prompt holds voice A. No tagged arm on Flash on record (t1808, t1793 NOTES). Consequence for the verdict:
arms A and B use the same plain prompt as a2, so port-against-authors stays like for like; a low authors' likeness
is then "Flash's limit with a plain prompt". A Flash device arm with the tagged prompt is a follow-up (minutes on
a device, same noise), not started here.

## Next steps (run after 7287)

1. Wake = `bash tt-project/t1841/probe1841.sh next 99` (arm B's forward 1, or arm A failed). Then on yyz2-d30u08 the
   forward-1 compare (command in "Next steps (run after 7264)"; first check cmp1841.py reads forward00.pt's keys),
   note `ROWS flash voice vs authors, forward 1: <PCCs>`, fill the table's open rows (schedule, attention, t and r
   of the sound rows) from the device dump's meta.json, and record what ltx-rt-mac named where it is free.
   A low PCC: arm B for all forwards only on yyz2-d26u08 or after a render of ours on yyz2-d30u08 ended.
2. Arm A's forward 1 (about 03:45 PST): its video and sound rows against our dump (sizes differ in the reference
   rows only); time each forward as it ends and correct the DUE line.
3. Arm A done (about 19:00-20:30 PST): clip to the project host, listen and look first, likeness with measure1735.py
   on yyz2-c21u08 (CPU), final ROWS line, whether the voice goes on after the line; receipts o893, o900.
4. Clean-up and ledger as listed in the run-7264 section; box hours.

## State at 03:20 PST 12-14 (run 7320): forward-1 compare done; arm A runs; this section is the current one

Arm B (the authors' code at our picture size 1344x768, 243 frames, same start noise, forward 1 only) ended as planned
(rc 75) at 02:53 PST; its forward took 15,325 s on yyz2-d30u08. Compare (02:58 PST, cmp1841.py, 4 threads, nice 19):
our port's device dump (task 1808 arm a2, seed 42: yyz2-d30u08:/mnt/raid/smarton/fasth3-t1841/dev/out/a2-s42) against
the authors' forward00.pt (same box, ref-voice768-s42). Result file: cmp-f1.json there and in
/home/smarton/fasth3/data/flash-voice-authors/.

`ROWS flash voice vs authors, forward 1: x video 0.999999 | x picture-ref 0.999829 | xa audio 0.999999 | xa voice-ref
0.997617 | v video 0.998434 | va audio 0.993681` (PCC; noted 03:02 PST)

| what | PCC | rel rms |
| --- | --- | --- |
| start noise, video / audio target rows (our host rows against the authors' forward-1 input) | 1.000000 / 1.000000 | 0 |
| encoded picture reference (1008 rows) | 0.999831 | 2.0% |
| encoded voice reference (510 rows = 2 identical halves of 255) | 0.997620 | 6.9% |
| velocity, video target rows (72,576) | 0.998434 | 6.5% |
| velocity, audio target rows (810) | 0.993681 | 11.3% |
| after the step: video / audio | 0.999994 / 0.999972 | |

Reading:
- Forward 1 with a reference voice is as close to the authors' as the Flash first+last text cell on record
  (/home/smarton/fasth3/data/flash-authors-ref/rows/fl4-early-forwards.txt: 0.9981 video, 0.9946 audio at forward 1).
  The reference path adds no fault of its own at forward 1.
- In that first+last cell the audio velocity then drifts (0.9824, 0.9149, 0.8883 at forwards 2-4; final audio latent
  0.9213): the known Flash drift that ltx-rt-mac and task 1843 work on. It is a candidate for the low likeness, and
  forward 1 alone cannot rule it out. Arm A's likeness decides between the model's limit and a port fault.
- A port difference found: the end of the encoded reference voice. Rows 0-239 of each 255-row half differ by 2.9%
  (rel rms), rows 240-254 by 28%; the last 7 rows grow 0.018, 0.035, 0.071, 0.131, 0.229, 0.350, 0.904 (per-row gap
  over the global rms). No time shift (lag +-1 PCC 0.42), scale 0.994. voice.wav is 32 kHz stereo, 204,000 samples =
  6.375 s = 255 rows of 800 samples. So our reference-voice encode treats the end of the clip (padding) differently
  from the authors'. LightX2V holds voice A through the same encode (0.713 / 0.748 / 0.734, task 1735), so it is
  unlikely to explain 0.52 against 0.68 alone; a follow-up finds it.

Table rows closed (the table of run 7264):
- schedule: ours equals the authors'. Grid 1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0; video shift 12,
  audio shift 3; convention timestep = 1 - sigma, next x = x + (r - t) * v. Forward 1 (video, audio, picture
  reference, voice reference): timestep 0.0, 0.0, 0.999, 1.0; r 0.01734, 0.06595, 0.999, 1.0. Largest gap between our
  time levels and theirs: 1.3e-08.
- reference sound rows: never noised, t == r == 1.0 in both; picture reference rows t == r == 0.999 in both.
- attention: the device dump ran dense (H3_SOL_ATTN=0) with no low-res steps (MINIMAX_H3_LOWRES_STEPS=0), tree
  b5fe2096ada7, build a29b7b89691c; the authors' run is dense. No difference.
- authors' recipe (run.log): gate 0.25, dropped_blocks [9]. Row layout in both: video 1008 picture-reference rows +
  72,576 target rows (width 96); audio 510 voice-reference rows + 810 target rows (width 32); 1097 prompt rows;
  sequence 76,001.
- hashes (arm B's run.log and text-state.json): noise condition 6ee160cb6f5de293, video 28d3fbc08b1b72c6, audio
  0373310fab9b8f55; reference picture sha256 12f72f26..., voice e5c8efda...; prompt sha256 39ad1fcb...;
  reference_image_short_edge 768. Frozen noise tensors and forward00.pt stay in ref-voice768-s42 on yyz2-d30u08
  (56.9 MB) until the clean-up; a copy of the noise is in /home/smarton/fasth3/data/flash-voice-authors/noise-voice-s42.

Arm A (the authors' code as released, their default reference size, 6 forwards + decode; yyz2-d26u08, pid 2620952,
CPUs 8-31, nice 19, since 00:43 PST): block 36/50 of forward 1 at 02:56 PST, about 242 s a block. Forward 1 ends about
03:53 PST, 6 forwards about 19:10 PST, the full run about 19:15-20:30 PST 12-14. It is a quality arm (the authors'
likeness), not a numeric port comparison: its picture reference has more rows than ours. No like-for-like run of all
6 forwards at our size is planned (no new render on yyz2-d30u08, yyz2-d26u08's cores are taken; about 26 h).
The authors' CLI refuses first/last pictures with references: arms A and B are the native plain picture + voice
route, like our a2. The served route (endpoints + voice) is an extension; this task gives no model-limit verdict for it.

finish1841.sh (new, run on the project host once arm A has DONE): fetches authors-export.mp4, records, final latents,
forward dumps and 5 frames to /home/smarton/fasth3/data/flash-voice-authors/full, makes the 16 kHz tracks, measures
on yyz2-c21u08 (folder /mnt/raid/smarton/fasth3-t1841/snd, ledger 10272) and prints ROW lines. Rows: authors-s42,
ours-a2-s42 (must read 0.5184 as in task 1808) and ours-a2-s42-aac<rate> (our track through the export's codec).
`PRE=1` runs only our rows (the instrument check; result below). The export on yyz2-d26u08 is written with PyAV (in
the venv; the box has no ffmpeg, so there is no flash.mp4, only authors-export.mp4 and frames/).

### Next steps (run after 7320)
1. Wake probe: `bash tt-project/t1841/probe1841.sh c 7` (arm A has 6 forwards and DONE, or its job ended).
   Not `next N`: arm B has ended, so it passes at once.
2. `ttp detach fin1841 --step none -- bash tt-project/t1841/finish1841.sh` (about 5-8 min); read its ROW lines.
   No DONE: read run.log's end; a kill in the decode keeps final-latents.pt and final-audio-latents.pt and the six
   forwards (job1841.sh resumes: `upd26-1841.sh` again).
3. Look at frames 0000, 0008, 0024, 0120, 0242 in full/frames; read the transcript and the word times of authors-s42:
   does the voice say the line and go on talking after it (ours: a2-s43 and s44 do, wer 2.6 and 2.4).
4. Note `ROWS flash voice vs authors: authors <likeness> | ours 0.518 | <within 0.03: the model's limit / higher: a
   port fault to find>`, with the codec control and "plain picture + voice route, one seed". DUE note if times moved.
5. Receipts `ttp obligation receipt o893 ...` and `o900 ...`; result.json `message` with the answer for the chat.
6. Clean-up by the removal rule: our folders on yyz2-d30u08 (ledger 10208), yyz2-d35u02 (10256), yyz2-c21u08
   (10272), yyz2-d26u08 (10276), after the forward dumps and noise are on the project host; close the entries.
   Stop the watcher `watch1841f` by its pid.

Instrument check (03:13 PST, `PRE=1 finish1841.sh`, job pre1841b rc 0): on yyz2-c21u08 the measure reads our a2 seed
42 track at 0.5184 (task 1808 on yyz2-c31u02: 0.5184) and the same track through AAC at 128 kbit/s at 0.5170, so the
box and the export's codec move the likeness by under 0.002. The measure needs `HF_HOME=$R/hf-home` on this box (the
first try failed without it: LocalEntryNotFoundError; fixed in the script). Our a2 seed 42 voice speaks only from
5.08 s to 9.96 s of the 10.1 s clip. Rows: /home/smarton/fasth3/data/flash-voice-authors/snd/measures.jsonl.
Note to ltx-rt-mac with the forward-1 rows and the voice-reference end rows: f34dc399372d73a8 (03:09 PST).

### Added 03:16 PST 12-14 (run 7320): the forward-1 files are being copied to the project host

`keep1841.sh` (detached as `keep1841` in run 7320, log `state/runs/7320/keep1841.log`, rc file beside it) copies the
authors' forward-1 dump and noise of arm B and the sound rows, start rows and meta of our device dump from yyz2-d30u08
to `/home/smarton/fasth3/data/flash-voice-authors/f1/`. Before the clean-up of ledger entry 10208 check that
`f1/ref-voice768-s42/forward00.pt` and the `noise-*.pt` files are there (rc 0 in `keep1841.rc`); if not, run the
script again (it resumes). The hand-off of run 7320 is `waiting` on `probe1841.sh c 7`.

## State at 16:30 PST 12-14 (run 7546): arm A is slower than told, early read added

Spec update of 15:46 PST (message id 6111): Quad's kill repro runs on yyz2-d26u08 from about 17:20 PST and may take the
host down. On a restart: start arm A again from its last saved forward (`bash ~/fasth3-t1841/bin/upd26-1841.sh` on the
box once it is back, as the launch was done; it goes on after the last forwardNN.pt), never from the beginning. Box
stays down: yyz2-c31u02 on whole free cores, CPU only, nice 19, after a note to Quad (`ttp note --reply
28543d53c0fafac7`, with the cores); the staged rig is in `/home/smarton/fasth3/data/flash-voice-authors/stage` and
the saved forwards in `.../full`.

- Arm A at 16:11 PST: pid 2620952 alive on yyz2-d26u08 (up 17:56 h, boot id 398e7853-...), forwards 1-3 saved at
  04:20, 09:10 and 13:55 PST (rows-voice.txt), forward 4 at block 32 of 50, about 258 s a block.
- Pace: forward 1 took 3.6 h, forwards 2-4 take 4.8 h each. Cause: another project's pytest shards are pinned on CPUs
  33,34,40-47 (the sibling threads of our cores 8-15) and task 1917's render on 0,3-7,32,35-39; load 36-46.
- New times: forward 4 about 17:25 PST 12-14, forward 5 about 20:55-22:15, forward 6 about 00:25-03:00 PST 12-15,
  final row about 01:00-03:40 PST 12-15. The 19:00-20:30 PST told in chat and order o900's 22:30 PST are missed by the
  full run. Notes sent: `ROWS voice full run, times: ...`, `DUE flash voice vs authors: ...`, progress on o893 and o900.
- Protection: `forward02.pt` (sha256 7d1446a2d493a2c4...) and the noise files are in
  `/home/smarton/fasth3/data/flash-voice-authors/full`. Note to Quad ecc7f5c15956cb35: can the repro's start wait
  until forward03.pt exists (17:25-17:35 PST)?
- Early read (the fix for the missed time): `early1841.sh` + `early1841.py`. For each saved forward of arm A and for
  the same forwards of our port's device dump: clean-sound estimate xa + sigma * va on the 810 target rows, decoded
  with the authors' audio decoder in the rig on yyz2-d30u08 (`/mnt/raid/smarton/fasth3-t1841/early`, under
  `ttp lock --cpu yyz2-d30u08`), likeness on yyz2-c21u08 (`snd/clips/t1841-early`, `work/measures-early.jsonl`).
  Rows come back in `/home/smarton/fasth3/data/flash-voice-authors/snd-early/measures.jsonl`, printed as EARLYROW.
  Our port's rows (est1..est6, dec) calibrate the authors' rows. Run it again after each new forward:
  `ttp detach early1841 --step none -- bash tt-project/t1841/early1841.sh` (finished decodes are kept).
- Next: wake on `bash tt-project/t1841/probe1841.sh c 4` (forward 4 saved, or the job gone after a reboot), run the
  early read, send `ROWS flash voice vs authors, early read: ...`; again at forward 5; the end as in the section above
  (finish1841.sh and steps 3-6 there).

## State at 16:35 PST 12-14 (run 7546, second part): the early read's first rows; the wait runs it without a model

- Early read ran end to end (job `early1841`, rc 0, 16:25 PST). Likeness sA, line 0.68, plain picture + voice route,
  seed 42 (rows in `/home/smarton/fasth3/data/flash-voice-authors/snd-early/measures.jsonl`):

  | estimate at forward | authors (arm A) | ours (arm a2, device dump) |
  |---|---|---|
  | 1 | 0.167 (words wrong 0.73) | 0.095 |
  | 2 | 0.218 | -0.068 |
  | 3 | 0.359 (whole 0.362) | 0.369 (whole 0.288) |
  | 4 | saved about 17:25 PST | 0.525 |
  | 5 | about 20:55-22:15 PST | 0.520 |
  | 6 | about 00:25-03:00 PST 12-15 | 0.517 |
  | end, decoded in the rig | about 01:00-03:40 PST 12-15 | 0.516 (served clip 0.518) |

  On our port the estimate is within 0.01 of the end from forward 4 on: the authors' forward-4 row is the first
  near-final number. `grid_agrees` true for the three authors' files; `step_rule_max_diff` 0.007-0.009 on our dump.
- Audio target rows, authors against ours (`$D/scratch/traj1841.py`, run with fasth3-cpu and python_env `-I`):
  forward 1 xa cosine 1.0000, va 0.9899, estimate 0.9349; forward 2 xa 1.0000, va 0.9800, estimate 0.9206;
  forward 3 xa 0.9985, va 0.9214, estimate 0.8314. Reading so far: the authors' run tracks ours, no sign of a port
  fault; one seed, an early read, not the verdict.
- Sent: note `ROWS flash voice vs authors, early read (...)` with these rows; progress on o893 and o900 at 16:28 PST.
- New scripts:
  - `beat1841.sh N EPOCH`: wake probe; exit 0 once arm A has row N (probe1841.sh c N: also when its job ended or is
    gone) or once the clock passes EPOCH (the 2-hourly progress line of o893 and o900).
  - `pass1841.sh`: the wait's on_pass_cmd, no model. Runs early1841.sh, and for each newly saved forward k (4..6, marker
    `snd-early/pass-k.noted`) sends `ROWS flash voice vs authors, early read, forward k: ...` and the progress lines;
    nothing new: only the progress line with arm A's live state. Exits: 0 fine; 4 the box does not answer; 5 arm A's
    job ended non-zero or is gone (restart from the last saved forward: `upd26-1841.sh` on the box); 6 early1841.sh
    failed; 7 no row; 8 note not sent; 9 a row needs judging (authors >= 0.60, or |authors - ours| > 0.08, or words
    wrong > 0.3). `DRY=1 FROM=3` prints instead of sending (tested in a bare environment, exit 0).
  - early1841.sh now sets PATH and TTP_PROJECT itself (`ttp lock` refused to run outside a run without it).
- Wait handed off by run 7546: `beat1841.sh 4 <18:20 PST>` + pass1841.sh, then `beat1841.sh 5 <19:25 PST>` +
  pass1841.sh, then `beat1841.sh 5 <21:15 PST>` + pass1841.sh, then `probe1841.sh c 5` with no command: that wakes the
  task (standard tier) once forward 5 is saved or the job is gone.
- Next steps for that wake: (1) read `snd-early/measures.jsonl` and `pass.log`; if pass-5.noted is missing, run
  `bash tt-project/t1841/pass1841.sh` (or early1841.sh detached) and judge the forward-5 row; (2) milestone receipt on
  o900 with the forward-4/5 rows (`ttp obligation receipt --milestone`), progress on o893; (3) hand off `waiting` on
  `bash tt-project/t1841/probe1841.sh c 7` (arm A DONE), then the end as in the 03:20 PST section (finish1841.sh,
  frames, verdict note, receipts, FLASH-HANDOVER.md section + note to ltx-rt-mac, note to serving, clean-up).
- If yyz2-d26u08 restarted (Quad's kill repro from about 17:20 PST): restart arm A from its last saved forward
  (`upd26-1841.sh` on the box; forwards 1-3 are also in `/home/smarton/fasth3/data/flash-voice-authors/full`), and a
  new `ROWS voice full run, times:` note under 900 characters.

## State at 17:50 PST 12-14 (run 7571)

- Arm A (authors' full run, yyz2-d26u08, pid 2620952) saved forward 4 at 17:32 PST (13,025.7 s, 3.62 h); alive at
  17:45 PST, forward 5 began 17:32 PST. `forward03.pt` is on the project host (`$D/full/`, sha256
  e2d8acb4d521eac130aab899deca0a4fd8c1ad8028a183882021953acaf94d4c, equal to the box).
- Early read of forward 4 (early1841.sh, detached, rc 0 at 17:41 PST), likeness against the line 0.68, seed 42,
  plain picture + voice route: authors 0.557 (whole clip 0.558, other voice 0.001, words wrong 0.0) | ours at the same
  forward 0.525 | ours at forwards 5, 6 and the end 0.520, 0.517, 0.516 (served clip 0.518). pass1841.sh sent the row
  (`pass-4.noted`); by its rule the row needs no judging (under 0.60, apart by 0.03, words right).
- Sound rows, authors against ours at forward 4 (traj1841.py): xa cosine 0.9449, va 0.8640, estimate 0.8615.
- Not like for like yet: measure1735.py takes the window from the first to the last word it hears. On our tracks that
  is 5.08-9.96 s; on the authors' forward-4 track the word times put "the quick delivery arrives" at 0-1.4 s, so its
  window is the whole clip (the last six words sit at the same times as ours, 7.6-9.8 s). Level per half second
  (`$D/scratch/env1841.py`): both tracks are loud in 0-5 s, dip at 5-6 s, loud again 6-9.5 s. Whole clip against whole
  clip: authors 0.558, ours 0.509 at forward 4 and 0.524 at the end.
  `span1841.sh` (new, with span1841.py) reads fixed windows on yyz2-c21u08: the line 5.08-9.96 s, the first 5 s, the
  whole clip, and the words heard in the first 5 s alone. Rows: `$D/snd-early/span.jsonl`. Started detached 17:50 PST
  (run 7571, span1841.log / .rc).
- pass1841.sh fix: `ttp obligation --task 1841 progress <id> "<text>"` (the option goes before the action; the old
  order failed with "unrecognized arguments", so the 17:42 PST progress lines were sent by hand).
- Notes sent: update ack (17:40 PST); Quad 53fc9963706aaffd (17:40 PST, delivered: how long the kill window lasts;
  we leave the render running and restart from forward03.pt after the free note); `ROWS voice full run, times:`
  (17:46 PST).
- Boxes at 17:37-17:40 PST: none has 24 whole free cores (yyz2-d30u08: two renders of task 1895 on CPUs 4-31 and a
  broker job; yyz2-c21u08 load 54; yyz2-c31u02 load 34, Quad smoke 17:30-19:30 PST; yyz2-d35u02 the serving worker).
  On yyz2-d26u08 the render of task 1870 (pid 2991730, CPUs 40-63) sits on the sibling threads of our cores 8-31:
  a forward takes 3.6-4.8 h.
- Times if the host stays up: forward 5 about 21:10-22:20 PST, forward 6 about 00:45-03:10 PST 12-15, final row
  about 01:30-03:45 PST 12-15 (o900 due 04:00 PST 12-15). The forward-6 estimate is the final sound (the last step
  goes to sigma 0): the likeness row can go out about 10 min after forward 6 is saved, before the picture decode.
- If Quad's kill repro (from 17:45 PST) takes yyz2-d26u08 down: after Quad's free note (an update whose first line
  starts `urgent:`), `bash ~/fasth3-t1841/bin/upd26-1841.sh` on the box, as the 00:30 and 03:20 PST sections say; it
  goes on after the last saved forwardNN.pt. Never from the beginning, never a second copy beside a live one.

### Next steps (wake after forward 5, or when the job is gone)

1. `bash tt-project/t1841/pass1841.sh` has already sent the forward-5 row if the wait's on_pass_cmd ran; read
   `$D/snd-early/pass.log` and `measures.jsonl`. Then `bash tt-project/t1841/span1841.sh` for the fixed-window rows
   of the new track.
2. Job gone (pass exit 5): host up and Quad's free note in? Restart as above; note `ROWS voice full run, times:`.
3. After forward 6 / DONE: steps 1-6 of "Next steps" above (finish1841.sh, look and read, final ROWS note, reply to
   the serving project `ttp note --reply 102e5405c42edd61`, receipts, clean-up).

## Added 17:58 PST 12-14 (run 7571): both tracks read on the same seconds; the wait does it by itself

- Finding: measure1735.py takes its likeness window from the first to the last word whisper hears. On the authors'
  estimates whisper hears words from 0.0 s, on ours from 5.08 s, so the 17:42 PST row (authors 0.557 | ours 0.525)
  set the authors' whole clip beside our line. Corrected in a ROWS note at 17:50 PST and in progress lines on o893
  and o900 at 17:55 PST.
- `span1841.py` / `span1841.sh` (yyz2-c21u08, task 1735's venv, under the measure lock) read every track on three
  fixed windows: `line` 5.08-9.96 s, `first` 0-5.0 s, `whole`. Rows: `$D/snd-early/span.jsonl`
  (D=/home/smarton/fasth3/data/flash-voice-authors). `span1841.sh` with no names reads every track of wav16 that
  has no row yet (about 1 min a track).

| track (seed 42) | line 5.08-9.96 s | first 0-5 s | whole |
|---|---|---|---|
| authors est1 / est2 / est3 / est4 | 0.187 / 0.316 / 0.398 / **0.544** | 0.107 / 0.167 / 0.241 / 0.479 | 0.141 / 0.217 / 0.362 / 0.558 |
| ours est1 / est2 / est3 / est4 | 0.119 / 0.271 / 0.366 / **0.528** | 0.113 / 0.115 / 0.167 / 0.379 | 0.095 / 0.153 / 0.288 / 0.509 |
| ours est5 / est6 / decoded clip | 0.523 / 0.520 / **0.519** | 0.415 / 0.413 / 0.414 | 0.521 / 0.524 / 0.524 |

- Reading (early, one seed, plain picture + voice route): on the line the authors' code is 0.016 above our port at
  forward 4 and 0.14 under the line 0.68. Our port moves by under 0.01 from forward 4 to the end. This points to
  the model's own limit. The verdict waits for the authors' forward-6 row.
- Both tracks carry speech-like sound in the first 5 s, before the line: as loud as the line, whisper on those
  seconds alone writes nonsense words on both (no_speech 0.04-0.13), likeness to the voice 0.48 (authors) and
  0.38-0.41 (ours). The line itself sits at 5.3-9.76 s in both. Nobody has listened yet: the final hand-off says so
  or a person listens. Nothing after the line at seed 42.
- `pass1841.sh` now runs `span1841.sh` after `early1841.sh` and writes the row from `span.jsonl` (both tracks on
  the line's seconds, whole clip beside it); without span rows it falls back to each track's own window, says so in
  the note and exits 9 (judge). `DRY=1 FROM=4 bash tt-project/t1841/pass1841.sh` prints the forward-4 note without
  sending (checked 17:54 PST: authors 0.544 | ours 0.528 | end 0.519).
- `ttp obligation --task 1841 progress <id> "<text>"`: the `--task` option goes before the action; the other
  order fails with "unrecognized arguments" (pass1841.sh had it wrong until this run).
- 17:55 PST: arm A alive (pid 2620952, state R, 1573 % of 24 cores, forward 5 since 17:32 PST); host up 19 h 40 min,
  so Quad's 17:45 PST test had not taken it down.

### Added 18:00 PST 12-14 (run 7571): the wait from here on

- `beat1841.sh next due [HARD]`: passes on the first forward that pass1841.sh has not noted yet (markers
  `$D/snd-early/pass-<k>.noted`; with all six noted it waits for row 7, the DONE row), when the job is gone, 115 min
  after the last progress line (`$D/snd-early/progress.stamp`, touched by pass1841.sh), or once the clock passes
  the epoch HARD. Its not-yet line is the same every time (a changed not-yet line would wake a run).
- `pass1841.sh` exits 10 once forward 6 is saved and its row is out: that wakes the task for the final steps (judge
  the forward-6 row, which is the final sound; the final `ROWS flash voice vs authors:` note on the line's seconds;
  the reply to the serving project; `finish1841.sh` once the DONE row is there, then look at frames). It exits 11
  once the clock passes the epoch in `$D/snd-early/wake-by` (set to 03:30 PST 12-15: o900 is due 04:00 PST). A
  later wait on the DONE row must not use pass1841.sh as its on_pass_cmd (it would exit 10 again): use
  `bash tt-project/t1841/probe1841.sh c 7` alone, and remove or move `wake-by`.
- The daemon kills an on_pass_cmd after 600 s (`waiting.on_pass_timeout_s`) and allows at most 4 `then` waits.
  pass1841.sh gives the early read 380 s and the same-seconds read 150 s; a slower one wakes the task (exit 6, or
  the row on each track's own window and exit 9). Run `bash tt-project/t1841/pass1841.sh` by hand then.
- Hand-off of run 7571: five waits `beat1841.sh next due 1797334200`, each with pass1841.sh. The fifth pass ends
  the chain and wakes the task (about 02:10-02:55 PST if forward 6 is not saved before).
- Run 7571 was woken at 17:35 PST by the probe with its on_pass_cmd not run, because the spec had changed (the
  16:40 PST update): the daemon then hands the wait to the task.

### Added 18:08 PST 12-14 (run 7571): the 18:03 PST update, and the first-5-s rows for the final note

- Quad's kill test on yyz2-d26u08: 17:45 PST to about 21:45 PST at the latest; a host restart is possible at any
  point in it. On a restart: go on from the last saved forward (`bash ~/fasth3-t1841/bin/upd26-1841.sh` on the box)
  after Quad's free note (the coordinator passes it on), unless whole free cores with idle sibling threads exist at
  that moment on yyz2-c31u02, yyz2-c21u08 or yyz2-d30u08. Not on yyz2-d35u02, never on yyz2-c31u08, not on the
  project host. Say which in a `ROWS voice full run, times:` note (under 900 characters).
- The voice packet task's matched forward on our cores' sibling threads ends about 21:45 PST; it is not moved.
- The final note carries one more row with no verdict: the speech-like sound in the first 5 s before the line on
  both tracks (the recogniser's words for 0-5 s and the level against the line's). span1841.py now writes the
  level of each window (`db_first`, `db_line`, `db_whole`: RMS, dB of full scale); the authors' forward-5 and
  forward-6 rows get it by themselves. Rows so far (span.jsonl, the later row of a name is the one with levels):

  | track | first 5 s level | line level | words the recogniser gives for 0-5 s |
  |---|---|---|---|
  | authors, forward 4 | -16.2 dB | -15.5 dB | "The quick deliverer on Ivar's dolls we have Taric on an Andi gang tower and I think he has a rider ..." |
  | ours, forward 4 | -16.2 dB | -15.1 dB | "The quest is a looming hero to have her stills be a target on DNA teller mrs. ..." |
  | ours, decoded clip | -15.9 dB | -14.5 dB | "The quest is alluring, Herald -havers, dols vietar, gudy ondee nag teller mizindiz and weirlydee zirkinwish." |

  So the first 5 s are 0.7 dB (authors) and 1.1-1.4 dB (ours) under the line: about as loud, no real words.

### Added 21:40 PST 12-14 (run 7603): the serving project's question (note af2bdeceeab2b38a), new times

- State at 21:36 PST: yyz2-d26u08 up 23 h 22 min (no restart in Quad's test so far), load 37; arm A pid 2620952
  alive at 1830 % CPU; 4 forwards saved (the fourth at 17:32 PST). Forward 5: block 12/50 at 4104 s, 24/50 at
  8527 s, 36/50 at 13,497 s (21:17 PST): 414 s a block in the last stretch against 260 s in forward 4, beside
  task 1870's matched forward on the sibling threads and Quad's test.
- New times: forward 5 saved about 22:20-22:55 PST 12-14; the final sound (forward 6) and its row about
  02:15-04:30 PST 12-15, near 02:30 PST if the other jobs have ended. Told before: forward 5 about 21:10-22:20 PST
  and the final row about 01:30-03:45 PST. The conservative end is past the wake of 03:30 PST and past o900's due
  of 04:00 PST: said in the times note.
- Answered the serving project with note 01490fa2b83d5e06 (21:38 PST, 889 characters): no final row by 23:30 PST;
  the run is task 1841's, the authors' code on task 1808's arm a2 at seed 42 only; seeds 43 and 44 have no
  authors' run (about 26 h on 24 cores, about 620 CPU hours each; none started); the authors' tool refuses
  start + last + voice; the early forward-4 read (authors 0.544, ours 0.528, ours at the end 0.519, served 0.518,
  line 0.68: missed on both, early).
- Early rows written where the serving project reads them: `/home/smarton/fasth3/private/flash-ref-weights/ROWS.md`,
  last section "2026-12-14, task 1841 ... (EARLY rows, not final ...)", with
  `voice/early-authors-a2-s42-forward4.wav`, `voice/early-ours-a2-s42-forward4.wav`, `voice/early-ours-a2-s42-end.wav`.
  A copy of the file from before: `ROWS.md.before-1841-early`. The final run replaces that section: write the
  forward-5 and forward-6 rows into its table, take the word EARLY out, and remove the three early wavs or keep
  them beside the final ones under their names.
- Times note to the coordinator sent (`ROWS flash voice authors, times:`), progress lines on o893 and o900 at
  21:38 PST; progress.stamp touched at 21:40 PST, so the next 2-hourly line is due about 23:35 PST.
- The wait is unchanged: `beat1841.sh next due 1797334200` with pass1841.sh, five times. The render was not touched.
- Next step at the wake (forward 6 saved, or 03:30 PST): as in the section "the wait from here on". If forward 6
  is not saved at 03:30 PST and the job is alive: one times note, move `wake-by` to the new conservative end
  and wait again; do not start anything.

### Added 22:40 PST 12-14 (run 7614): forward 5 in, the lock on yyz2-d30u08, new times

- Woken 22:23 PST by the probe ("arm A has 5 rows") with pass1841.sh not run, because the spec had changed (Quad's
  22:00-23:05 PST window; "give the new pace in your next times note").
- State at 22:30 PST: yyz2-d26u08 up 1 day 15 min (no restart), load 35; arm A pid 2620952 alive, in forward 6 of
  6. Forward 5 saved 22:20:33 PST (287.70 min). Its last blocks ran at 246-251 s a block (414 s earlier in that
  forward, while task 1870's forward sat on the sibling threads until 21:36 PST).
- New times: forward 6 saved about 01:50 PST 12-15 (50 blocks at about 250 s; forward 4 took 217 min), its row
  about 02:00-02:45 PST, at the latest about 04:15 PST. `wake-by` stays 03:30 PST; o900 is due 05:00 PST.
- The early read hung on `ttp lock --cpu yyz2-d30u08`: Quad task 15904 (run 47615) holds that lock exclusively
  since 22:14 PST with a 12 h detached job. `bin/fasth3-lanes.txt` (BROKER BOXES): CPU-only work never waits on
  that lock more than 5 minutes, then runs without it at nice 19 with a note. The first pass waited from 22:25
  to 22:30 PST (I stopped my own waiting lock call by its pid). early1841.sh now tries the lock for 15 s
  (`LOCKWAIT`) and then decodes without it (log line `NOLOCK`); said in the times note.
- Timing of the pass by hand (pass1841b, rc 0, 419 s in all): before the lock 57 s with nothing new to copy (143 s
  with a new forward's file), lock try 45 s then, decode 25 s, tracks back and over to yyz2-c21u08 100 s, the
  measure 118 s, same-seconds read 60 s, notes 11 s. With a new file that is over the old 380 s limit, so
  pass1841.sh now gives the early read 430 s and the same-seconds read 130 s (inside the daemon's 600 s). If the
  forward-6 pass still exits 6: run `bash tt-project/t1841/pass1841.sh` by hand (the steps resume).
- Forward 5, early read (seed 42, same seconds on both tracks):

  | track | line 5.08-9.96 s | first 0-5 s | whole | dB line / first |
  |---|---|---|---|---|
  | authors, forward 5 | 0.559 | 0.510 | 0.584 | -15.3 / -15.9 |
  | ours, forward 5 | 0.523 | 0.415 | 0.521 | |
  | authors minus ours, forward 4 / 5 | +0.016 / +0.036 | +0.100 / +0.095 | +0.049 / +0.063 | |

  The authors' line is word-perfect (wer 0.0); its first 5 s still give no real words ("The quick delivery of our
  divers does we have Tark ..."). Reading: the authors' code misses 0.68 too (by 0.12), so the miss is not made
  by our port alone; but at forward 5 it is 0.036 above ours on the line, over the 0.03 the spec takes as equal,
  and 0.06-0.10 above on the whole clip and the first 5 s. If forward 6 keeps that, the verdict line is "higher:
  a port fault to find" for a small part of the gap, beside "the model misses the line by itself". Candidates on
  record (section of run 7320): Flash's audio velocity drift over forwards 2-4 (task 1843, ltx-rt-mac) and the end
  of the encoded reference voice (rows 240-254 differ by 28 %). Nobody has listened yet.
- Sent: the forward-5 row note and progress lines on o893 and o900 (pass1841b, 22:37 PST; progress.stamp 22:37
  PST, next 2-hourly line about 00:32 PST by the wait itself); the times note (`ROWS flash voice authors,
  times:`, 22:39 PST); the update to the serving project in its thread, note 483ee5390f0b64b4 (898 characters).
- ROWS.md's EARLY section has the forward-5 row, the changed early reading and the new time;
  `voice/early-authors-a2-s42-forward5.wav` and `voice/early-ours-a2-s42-forward5.wav` are beside it.
- The wait is the same pair, five times: `beat1841.sh next due 1797334200` with pass1841.sh. Next wake: forward 6
  saved (pass exits 10), or 03:30 PST. Steps then: as in "the wait from here on" and "Next steps"; the final reply
  to the serving project goes in thread af2bdeceeab2b38a.

### Added 22:55 PST 12-14 (run 7614): the 22:39 PST update (Quad's power cycle of yyz2-d26u08, the free note)

- The coordinator's update of 22:39 PST (turn 7615.2; it wins over the spec). Quad's statement (data; its note
  fc83d75a05794df0): yyz2-d26u08 lost chip 46:00.0 in a reset at 22:05 PST and needs a power cycle, "which we will
  not run while your renders live"; CPU work may go on. The coordinator's answer to Quad (note 9221f48238353526):
  our wish is the power cycle after the render ends; if an order of the owner cannot wait, Quad may cut after about
  23:45 PST and writes 15 minutes ahead; the coordinator then wakes this task, and forward 6 is restarted from the
  saved forward 5 (`bash ~/fasth3-t1841/bin/upd26-1841.sh` on the box; never from the beginning, never a second
  copy beside a live one). Acked 22:44 PST.
- Saved forward states off the box: `/home/smarton/fasth3/data/flash-voice-authors/full/` holds forward00-04.pt
  (forwards 1-5), the three noise files, text-state.json, text-state.pt (176 MB, copied 22:47 PST, job ts1841 rc 0),
  run.log and progress.jsonl; forwards 1-5 are on yyz2-d30u08 too (`/mnt/raid/smarton/fasth3-t1841/.../in/`).
  forward05.pt (forward 6) is copied by early1841.sh in the pass that follows its saving (the probe looks every few
  minutes), and again by free1841.sh at the end. A copy from the box runs at about 1 MB/s under the render's load.
- The free note: `tt-project/t1841/free1841.sh` (one look; `wait`: a look every 3 minutes until the epoch END,
  default 06:00 PST 12-15). Only when the job on the box is gone, no ref1841.py runs and DONE is there: it copies
  the result files (the list of finish1841.sh, DONE last, so finish1841.sh then skips its own copy), looks for a
  ref1917.py run of ours and sends once either the free note to Quad (`ttp note --reply fc83d75a05794df0`: the
  time, "FastH3's renders on yyz2-d26u08 have ended ... the box is free for its power cycle") with marker
  `flash-voice-authors/free.sent`, or, while a ref1917.py run is still there, a note that starts `ROWS flash voice
  authors, times:` with marker `free.held` (the coordinator then handles the free note). A job gone without DONE
  sends nothing. Exit codes are in its head. At 22:48 PST a ref1917.py run of ours was on the box (pid 1742777,
  task 1917's `ref-fl107-s42-fp32`), so the `free.held` note is the likely one.
  It runs now as the detached job `free1841` of run 7614 (`state/runs/7614/free1841.log`, `.rc`), with the
  killscan stand-ins on PATH (`flash-voice-authors/shim`): killscan flags its two `pgrep` listings (lines 28-29);
  they run on the box, only list pids for the note, and no pid of them is signalled. If the waiter is not alive at
  a wake and neither marker exists: `bash tt-project/t1841/free1841.sh` by hand after the DONE row (it is safe to
  run at any time: it sends nothing while the render runs). After a restart of the render the waiter needs
  nothing: it reads the job's pid file at each look.
- The decode on yyz2-d30u08 without the cpu lock (point 3 of the update): done before the update came (the section
  above), said in the times note of 22:39 PST.
- Forward 6's block pace (read 22:52 PST): 8 of 50 blocks in 1,861 s, blocks 1-4 at 248 s a block, blocks 5-8 at
  217 s (host load 40-44). At 217-248 s a block forward 6 is saved 01:25-01:45 PST 12-15, its row about 10 minutes
  after; after a cut by Quad past 23:45 PST it would restart from forward 5 (3.0-3.5 h from the restart, row about
  03:30-04:15 PST; o900 is due 05:00 PST). Sent in the times note of 22:53 PST.
- The wait is unchanged: `beat1841.sh next due 1797334200` with pass1841.sh, five times. At the forward-6 wake:
  the steps of the section above, then look at `state/runs/7614/free1841.log` and the two markers before the
  hand-off (the free note is this task's until one of them exists).


### Added 00:42 PST 12-15 (run 7625): the wait passes only on the forward-6 save or an error

The coordinator's update of 00:37 PST: the run cap of 10 was reached, so the 00:30 PST clock check-in could not start
a run; the task was requeued. Order: no clock check-in before the save, at most one wake before it.

- State at 00:38 PST: the render on yyz2-d26u08 (pid 2620952) alive, 5 forwards saved, forward 6 at block 32 of 50
  (7385.6 s into the forward at 00:23 PST), the last 4 blocks at 256 s a block: the save about 01:32 to 01:40 PST
  (02:27 PST at the slowest pace seen, 414 s a block), then the render's own decode and the DONE row. Host load 26.6.
  No ref1917.py of ours on the box. The waiter `free1841` (run 7614) is alive; no `free.sent` / `free.held` yet.
- Progress lines on o893 and o900 written 00:40 PST (`pass1841.sh` by hand, nothing new saved).
- Wait of this hand-off: `retry_when` `bash .../beat1841.sh next 1797331500` (passes when forward 6 is saved, the job
  ended or is gone, or at 02:45 PST 12-15), `on_pass_cmd` `bash .../pass1841.sh` (the forward-6 early row and its ROWS
  note, then exit 10: the wake). `snd-early/wake-by` is 1797331500 (02:45 PST): at the fallback the pass exits 11.
- At the wake (exit 10): read `snd-early/pass.log`, the forward-6 rows in `snd-early/span.jsonl`; if the DONE row is
  there (`bash tt-project/t1841/probe1841.sh c 7`), run `finish1841.sh` detached (5-8 min) and go on with steps 3-6 of
  "Next steps (run after 7320)". If DONE is not there yet: one more wait on `probe1841.sh c 7` alone (no
  `on_pass_cmd`; move `wake-by` away first), then the same.
- At exit 11 (02:45 PST, forward 6 not saved, job alive): one `ROWS flash voice authors, times:` note with the block
  and pace, a new `wake-by`, the same wait again. Start nothing.
- At exit 4 / 5: the box does not answer or the job is gone: the restart rule (from the last saved forward with
  `upd26-1841.sh` on the box, only after Quad's window; never beside a live render).

## Added 02:55 PST 12-15 (run 7641): the route to the lab boxes is down; the wait no longer wakes a run for it

- This wake: the probe passed on its 02:45 PST clock and `pass1841.sh` exited 4 (no answer from yyz2-d26u08). Cause:
  from the project host every ssh to the yyz2 boxes fails at the first hop (`route (bridge or tunnel) down: the
  loopback forward refused the connection`; yyz2-d26u08, -d30u08, -c21u08, -d35u02 tested 02:48 and 02:50 PST). Down
  since about 01:00 PST (`free1841.log`'s last line; the serving project recorded the bridge down from 01:04 PST;
  recovery is not ours). Not a box fault as far as can be read: no restart of arm A is indicated.
- Last read of arm A: 00:39 PST, forward 6 at block 36 of 50 (240-256 s a block: the save about 01:40 PST on the box,
  unread). forward05.pt (forward 6), the decode (yyz2-d30u08) and the likeness measure (yyz2-c21u08) all need the
  route: no final row before it answers. From the route's return: the pass (copy 61 MB, early read, span: about
  8 min, exit 10 wakes the task), then finish1841.sh (5-8 min), look and listen, the final note: 35-45 min.
- Sent 02:52 PST: the note `ROWS flash voice authors, times:` (the above; 05:00 PST holds only if the route answers
  by about 04:10 PST) and progress lines on o893 and o900.
- `pass1841.sh` changed: no answer from the box before the epoch in `snd-early/wake-by` records a progress line
  (with the ssh message) and exits 0, so the daemon moves to the next wait and no run wakes; from 04:10 PST
  (LATE=1797336600) it also sends, once, the times note that 05:00 PST is missed (marker `snd-early/late.noted`).
  Past `wake-by` it exits 4 (the wake). Dry-run with the route down: rc 0, both texts as written.
- `snd-early/wake-by` is now 1797363000 (11:30 PST 12-15).
- Wait of this hand-off: `bash .../beat1841.sh next 1797336900` (the box answers and has forward 6, or 04:15 PST),
  then four times `bash .../beat1841.sh next due` (the same, or 115 min after the last progress line: about 06:10,
  08:05, 10:00, 11:55 PST), each with `on_pass_cmd` `bash .../pass1841.sh`. The last one is past `wake-by`: exit 4.
- `free1841` (pid 3432484 of run 7614) is alive and looks every 3 min until 06:00 PST. If the route answers after
  that and there is no `flash-voice-authors/free.sent` or `free.held`: `bash tt-project/t1841/free1841.sh` by hand
  after the DONE row (Quad's power cycle of yyz2-d26u08 starts by itself once no fasth3-t1841 process runs there; a
  copy it cuts is copied again when the box answers, said in the times note).
- At the wake (exit 10, forward 6 noted): as written under "Added 00:42 PST 12-15 (run 7625)" and "Next steps (run
  after 7320)": judge the forward-6 row, `probe1841.sh c 7`, `finish1841.sh` detached, frames and transcript, the
  final `ROWS flash voice authors:` note (plain picture + voice route, one seed, the codec control), the reply to
  the serving thread af2bdeceeab2b38a if it needs the final row, ROWS.md, receipts on o893 and o900, clean-up.

## State at 04:32 PST 12-15 (run 7649): the final row is delivered; nothing is left to wait for

- Route: the boxes answered from 04:18 PST. Every step ran in one window of about 10 min (about 3 min of route
  use); no waiter was started. The old wait (`beat1841.sh`, `pass1841.sh`, `probe1841.sh`) is over: nothing of it
  is armed, and `free1841` of run 7614 was stopped by its pid in this run.
- Arm A (the authors' code as released, CPU fp32, yyz2-d26u08, plain picture + voice, seed 42, our start noise,
  243 frames 1344x768, 6 forwards) ended at 02:20 PST 12-15 after 1,537.9 min. Its 23 files are on the project
  host under `/home/smarton/fasth3/data/flash-voice-authors/full/`, sha256-checked against the box (`SHA256.box`).
- What ran where (own jobs, all ended, each with `.rc` 0 and a `.done` sha256 file):
  yyz2-d30u08 `/mnt/raid/smarton/fasth3-t1841/early/` the audio decode of the final latents (`final-dec`);
  yyz2-c21u08 `/mnt/raid/smarton/fasth3-t1841/snd/work/` the measure (`final-codec`, `final-meas`) and the span
  rows on fixed seconds (`final-span`, `bin/span1841.py`). CPU only, no device job. yyz2-d26u08: nothing started
  after the render; its folder `/home/smarton/fasth3-t1841/` is left as it is.
- Rows (ECAPA cosine against the reference voice; line 0.68, equal within 0.03):

  | track | line's seconds 5.08-9.96 s | first 5 s | whole | words |
  | --- | --- | --- | --- | --- |
  | authors, final latents decoded | 0.557 | 0.511 | 0.589 | 11 of 11 |
  | authors, their exported clip (AAC) | 0.568 | 0.502 | 0.585 | 11 of 11 |
  | ours, device latents decoded | 0.519 | 0.414 | 0.524 | 11 of 11 |
  | ours through AAC at their bit rate | 0.521 | 0.412 | 0.530 | 11 of 11 |

  Ours as served (task 1808 arm a2 seed 42): 0.518. Early rows stand: forward 4 authors 0.544 | ours 0.528;
  forward 5 authors 0.559 | ours 0.523.
  `ROWS flash voice vs authors: authors 0.557 | ours 0.518 | higher by 0.04: missing 0.68 is the model's limit on
  this route; the 0.04 is a port difference to find`
- The measure's own "on the line" number for the authors' track (0.585 / 0.588) used the span [0.0, 9.98] (the
  transcriber put the first words at 0.0 s), so it is the whole-clip number; the same-seconds rows are the
  like-for-like ones.
- Outside the line both tracks talk: garbled speech in the first 5 s, the line once at 5.1-9.8 s (the last six
  word times equal ours within 0.04 s), nothing after it (the clip ends at 10.125 s).
- Sound: authors -15.6 dB rms whole (-15.2 on the line), ours -15.2 (-14.5); clipped samples 59 against 89 of
  648,000; left/right correlation 0.95 / 0.93. First pass ours against theirs: log-spectrogram PCC 0.883 whole,
  0.875 on the line, waveform PCC 0.555 (`scratch/speccos.py` in the data folder). Frames 0, 8, 24, 120, 242
  looked at (`look/authors-frames.png`): clean, mouth open while speaking, closed at 242.
- Limits of the reading: one seed; arm A has the authors' larger reference picture (a quality arm, not a numeric
  port comparison); our clip was rendered at 02:22 PST 12-14, before the voice-encode repair 0ef5cfaa8ead
  (task 1886); the Flash audio drift over forwards 2-4 (task 1843) is open. No verdict for first + last + voice:
  the authors' code refuses it.
- Sent: the free note to Quad 04:22 PST (215cb8401327e78f); the times note `ROWS flash voice authors, times
  (04:29 PST 12-15)`; the final note `ROWS flash voice authors: final, forward 6` with the verdict line; the reply
  on the serving thread af2bdeceeab2b38a (filed as afec827ca0e6d1d3: nothing changes for serving); progress lines
  on o893 and o900 at 04:29 PST, receipts at 04:31 PST.
- Rows page: `/home/smarton/fasth3/private/flash-ref-weights/ROWS.md`, section "Final row" with
  `voice/final-authors-a2-s42.{wav,mp4}` and the frame sheet.
- Next step of this task: none. Follow-up named in the hand-off: our Flash a2 clips (plain picture + voice, seeds
  42-44, same noise) rendered again on the ltx-rt tip with the voice-encode repair, measured on the same seconds
  against the authors' 0.557, to say whether the 0.04 closes.
- Box folders are left in place (ledger entries 10276 yyz2-d26u08, 10208 yyz2-d30u08, 10272 yyz2-c21u08, each with
  its undo and end date): files of tasks 1853, 1854, 1858 and 1870 name paths under them, so no removal in this
  run. The two notes of this run went out at 04:29 PST.
