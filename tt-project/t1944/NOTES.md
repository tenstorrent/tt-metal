# Task 1944: task 1841's folder on yyz2-c21u08 removed

State at 21:55 PST 12-15: done. Nothing left to do.

- Folder: `yyz2-c21u08:/mnt/raid/smarton/fasth3-t1841` (FastH3's own, change-ledger entry 10272).
- Its results were already on the project host: `/home/smarton/fasth3/data/flash-voice-authors/box-yyz2-c21u08`
  (task 1933's BOX-FILES.sha256, PULLED.sha256, ALREADY-ON-HOST.tsv). Nothing was pulled.

## What ran (one ssh each, scripts fed through stdin)

| Step | Time (PST 12-15) | Script | Output | Result |
|---|---|---|---|---|
| 1 use check, folder facts | 21:52 | `lib1944.sh` + `check1944.sh` | `check-step1.out` | 0 uses; exactly the 13 expected outside links |
| writes of the last 24 h | 21:53 | `recent1944.sh` | `recent.out` | last write 04:26 PST 12-15 (task 1841's sound measures), all in task 1933's lists |
| 2 + 3 unlink, re-check | 21:53 | `unlink1944.sh` | `unlink-step2.out` | 13 link names removed; 0 not owned by smarton, 0 outside links, 0 mount points |
| 4 remove | 21:54 | `remove1944.sh` | `remove-step4.out` | folder gone, rm rc 0 |
| 5 ledger | 21:55 | `ttp machines change close 10272` | | closed |

## Numbers

- Removed: 49,347 entries, 1,615,163,392 bytes (1.6 G).
- df /mnt/raid before: 665G used, 216G free (used 713,051,693,056 bytes).
- df /mnt/raid after: 663G used, 217G free (used 711,436,529,664 bytes). Difference 1,615,163,392 bytes.
- The 13 links unlinked by name only: 7 `model/*` (to the lane's `fasth3-c21u08/models/minimax-h3/*`),
  5 `snd/work/ecapa-run/*` (to task 1735's folder, already gone), `venv/bin/python` (to `/usr/bin/python3.10`).
  Targets untouched: the lane's models and `/usr/bin/python3.10` are still there.

## Limits of the use check

No sudo on this box. For processes of our own account the cwd, exe, open files and maps were read; for other
accounts' processes only the command lines (same as task 1933's check). No process environment was read.
Before the removal: 0 hits on 1026 processes, no container mounted the folder, the box lock was free,
and no open FastH3 task named the folder.

No device job, no broker action, no sudo. Task 1940's CPU run and other projects' files were not touched.
