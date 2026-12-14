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
