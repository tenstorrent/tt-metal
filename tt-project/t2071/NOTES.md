# Task 2071: exabox /data/smarton/fasth3 clean-up (2026-12-17)

Spec: free space on exabox's shared `/data` (ttproject's note 12c73cc4f8828be1). Times here are PST unless a
`Z` follows (exabox logs are UTC; PST = UTC - 8 h). No code change: `no_push`.

## Route and rules that held
- Every exabox call: `timeout N ttp lock exabox -- tt-project/harness/bin/fasth3-exabox-conn ssh '<cmds>' < /dev/null`,
  short. Long work runs on the login node as `nohup setsid` scripts inside `/data/smarton/fasth3` (coordinator
  update 12:23 PST), or on the host in the detached driver.
- t9145, h3-tt-metal, h3-dist: not ours, not touched, not measured. Nothing outside `/data/smarton/fasth3` changed.

## df of /data (`df -k`, KB)
- before, 12:13 PST: total 85,899,345,920; used 82,037,140,224; free 3,862,205,696; 96% (`df -h`: 80T, 77T, 3.6T)
- 20:28:19Z used 81,643,632,384 free 4,255,713,536 (96%)
- 20:32:02Z used 81,411,497,728 free 4,487,848,192 (95%)
- 20:39:16Z used 81,431,412,224 free 4,467,933,696 (95%)
- Others write too, and the server frees space with a delay: df moves both ways. Folder sizes below are du (MiB).

## Removed (script `rm-remote.sh` = exabox `t2071-rm.sh`, log `/data/smarton/fasth3/t2071-rm.log`)
Each: one `find -xdev` pass (no foreign owner, links only inside our folder), no mount, no process cwd or fd,
no Slurm job, then `rm -rf --one-file-system <full path>`.
- dit_cache 298,590 MiB, 20:26:12Z; models 218,338 MiB, 20:26:20Z; t1451 120,958 MiB, 20:28:19Z (12:28 PST).
- Phase 1 continues on exabox (pid 1091145): trees (about 19,547), jit (17,059), cpm-cache (6,878),
  uv-cache (6,096), python_env (3,289), ccache (2,171). Ends with log line `DONE dit_cache models ... ccache`.
- Phase 2 queued behind it there (`t2071-rm2.sh`, one sub-level allowed): t48 (1,258), vbench_env (1,996),
  vbench_cache (891), t772 (26 MB; all 8 files verified on the host). Ends with `DONE t48 vbench_env vbench_cache t772`.

## Result folders (runs, score, t789, t832, t1029, t772, t793)
- Manifest of exabox (size and sha256 of each of 8,331 files, no links): `/home/smarton/fasth3/data/t2071/manifest.*`.
- `compare.py` against the host by size and sha256: `cmp.matched.tsv` (on the host already: remote path, size,
  sha256, local path), `cmp.unmatched.txt` (only on exabox: 1,257 files, about 3.0 GB: runs 484 files 973 MB,
  score 435 / 36 MB, t1029 7 / 102 MB, t789 195 / 1,201 MB, t832 132 / 675 MB, t793 4 / 13 MB).
- The unmatched files are copied to `/home/smarton/fasth3/data/exabox-keep/` (ledger #11481, expires in 14 d),
  about 0.66 MB/s, so about 75 min; `verify.py` checks each by size and sha256 and writes `copied.tsv`.

## Detached driver (`driver.sh`, log `/home/smarton/fasth3/data/t2071/driver.log`)
copy in chunks -> verify -> wait for the two DONE lines above -> phase 3 on exabox
(`t2071-rm2.sh score runs t789 t832 t1029 t1424/in`, DONE line `DONE score ...`) -> `final.txt` (removal log,
df, listing) -> removes my helper files on exabox (the removal log stays). It stops at the first failure;
rerun the same `ttp detach` line to resume.

## State at 13:02 PST (run 8452, woken by the coordinator's 12:55 PST update; the driver still runs)
- Driver: 7 of 43 chunks copied at 12:57 PST, about 1.7 min a chunk, so the copy ends about 14:00 PST.
- Exabox phase 1 (pid 1091145) alive at 21:01:56Z: `CHECK trees` passed at 20:49:21Z (find took 21 min, 300 links,
  none to outside), `rm -rf --one-file-system /data/smarton/fasth3/trees` running since 20:49Z (ltxroot and
  quad-rt run removals of their own there too: the file system is slow). Still to go in phase 1: jit, cpm-cache,
  uv-cache, python_env, ccache; phase 2 (pid 1188394) waits behind it. df 20:59:31Z: used 81,399,513,600,
  free 4,499,832,320 (95%).
- The driver waits at most 150 looks (one a minute) for phase 1's DONE line after the copy, then 60 for phase 2.
  If it ends with `no 'DONE ...' after N looks` while the exabox pid still runs: rerun the same detach line.
- Likely end of everything 15:00 PST, conservative 16:30 PST.

## What was written where (coordinator update 12:55 PST: say it exactly in the final hand-off)
- Exabox: only below `/data/smarton/fasth3`. Removed folders (proof: the `CHECK` and `RM` lines of
  `/data/smarton/fasth3/t2071-rm.log`, copied into `final.txt` at the end). Helper files written there:
  `t2071-manifest.{sh,sizes,sha256,err,done,pid}`, `t2071-rm.sh`, `t2071-rm2.sh`, `t2071-rm.pid`,
  `t2071-rm2.pid`, later `t2071-rm3.pid`, and `t2071-rm.log`. The driver removes them at the end; the log stays.
- Project host (blx04):
  - `/home/smarton/fasth3/data/exabox-keep/` (the kept results, ledger #11481, 14 d);
  - `/home/smarton/fasth3/data/t2071/` (manifest, compare lists, chunks, driver log, later copied.tsv and
    final.txt; ledger #11494, 14 d, added 12:58 PST);
  - `/tmp/t2071-rm.sh` (first host-side helper, written 12:20 PST): moved at 12:58 PST to
    `tt-project/t2071/rm-host-first.sh`; nothing of the task is left in /tmp;
  - `tt-project/t2071/` and the note block in `tt-project/exabox/STAGED.md` (tracked, committed with tp-commit);
  - the detached jobs' files in the run folder `tt-project/state/runs/8441/` (t2071-driver.*, t2071-keep.*).

## Table draft for the hand-off (sizes: du in MiB; result folders: sum of file sizes in the manifest)
The final wake fills the action column from the RM lines of final.txt (`rc=0 left=no`), nothing else changes.
| folder | size before | planned action | reason |
|---|---|---|---|
| dit_cache | 298,590 | removed 12:26 PST | converted weight caches, rebuilt from weights |
| models | 218,338 | removed 12:26 PST | staged weights, copies of the project host's |
| t1451 | 120,958 | removed 12:28 PST | task 1451's weights, upscaler, kernel cache (the note's 119 GB) |
| trees | 19,547 | phase 1 (rm running 12:49 PST) | source trees and builds |
| jit | 17,059 | phase 1 | kernel caches |
| cpm-cache | 6,878 | phase 1 | build dependency cache |
| uv-cache | 6,096 | phase 1 | package cache |
| python_env | 3,289 | phase 1 | venv |
| ccache | 2,171 | phase 1 | compiler cache |
| vbench_env | 1,996 | phase 2 | scoring venv |
| t48 | 1,258 | phase 2 | staged copy |
| vbench_cache | 891 | phase 2 | scoring model cache |
| t772 | 25 | phase 2 | results; all 8 files on the host (size, sha256) |
| score | 7,353 (5,653 files) | phase 3: 435 files (34 MiB) copied, then removed | 5,218 files already on the host |
| runs | 1,760 (1,329) | phase 3: 484 files (928 MiB) copied, then removed | 845 already on the host |
| t789 | 1,145 (195) | phase 3: all 195 copied, then removed | only on exabox |
| t832 | 644 (134) | phase 3: 132 files (644 MiB) copied, then removed | 2 already on the host |
| t1029 | 165 (1,008) | phase 3: 7 files (97 MiB) copied, then removed | 1,001 already on the host |
| t1424/in | see final.txt | phase 3 | packed python trees |
| t793 | 12 (4) | kept on exabox, also copied | under 100 MB, not a copy |
Removed by 12:28 PST: 637,886 MiB (623 GiB). Phase 1 rest: 55,040 MiB; phase 2: 4,170 MiB; phase 3: about 11,070 MiB.
If all pass: about 708,000 MiB (691 GiB). Copied to the host first: 1,257 files, 2,860 MiB (3.0 GB).

## Kept on exabox
bin (toolkit), nodes (pre-check files), uv-python (107 MiB: `fh-score-env.sh` needs it to rebuild the scoring
env), t778 (65), t417 (39), t793 (13 MB, not a copy), t1424 logs, t1110, t160, t482, t496, score-nodes, small
loose files, `t2071-rm.log`.

## Ledger
closed #8180, #8456 (t1451); added #11481 (blx04, exabox-keep) and #11494 (blx04, data/t2071).
To do after the driver: close #7943 (trees/t1451) and #7750 (t1424 packed trees); edit #6362 (t778) and #6401
(t800 toolkit; trees/t800a and jit caches gone) `--what` to what is left. #6438, #8455, #8867, #7950, #7984,
#8074 stay. Sulphur's entries are not ours.

## Notes sent to ttproject on 12c73cc4f8828be1
first 6e5b9ae9e5392b48, second (t1451 gone) 5fecb7a12388ebcc. Last one: to do.

## Wake checklist (when the driver's rc file exists)
1. `tail -5 /home/smarton/fasth3/data/t2071/driver.log`; rc 0 and `driver done`? Else read the failing step,
   fix, rerun the detach line (it resumes).
2. `grep -E 'RM |NOT REMOVED|SKIP' /home/smarton/fasth3/data/t2071/final.txt`: every RM `rc=0 left=no`.
   A folder not removed: say why, leave it.
3. Ledger steps above. `tt-project/exabox/STAGED.md` note block: match it to what was removed; commit.
4. Last reply: `ttp note --reply 12c73cc4f8828be1 "... [Authored by AI]"`: removed folders with sizes, kept and
   why, df before and after, du against df.
5. result.json: the 'What was written where' block above, word for word in the summary, with the RM lines of
   final.txt as proof; then the table (folder, size before, action, reason), GB freed, note ids, `copied.tsv` and
   `cmp.matched.tsv`, ledger ids, `no_push`, follow-up or statement: exabox staging (weights, caches, trees,
   device env, scoring env via `exabox/score-stage.sh cache` then `env`) must be redone before the next exabox job.

## State at 18:00 PST 12-17 (run 8503)

- The first driver ended rc=4 (`no 'DONE dit_cache' after 150 looks`): the removals are slow, not failed. `trees`
  (19,547 MiB of small files) took from 12:49 to 16:53 PST; `RM trees: rc=0 left=no`. `jit` passed its check at
  16:57 PST and its `rm` runs. Removed so far 657,433 MiB (642 GiB by du). Remote pids: phase 1 1091145, phase 2
  1188394 (waits behind phase 1); phase 3 is started by the driver.
- `driver.sh` now waits long (phase 1 up to 24 h, phases 2 and 3 12 h each), looks every 5 minutes, checks that the
  remote script is alive (two looks with it gone and no DONE: rc 6), retries a failed ssh step 12 times, and the
  final read also lists the sizes left (`===DU`). Relaunched from run 8503 with `ttp detach t2071-driver`.
- Ledger this run: closed #7943; #6401 edited (final text comes from finish.sh).
- `finish.sh` + `finish.py`: the wait's `on_pass_cmd`, model-free. Checks `driver.log` ends `driver done` and every
  planned folder has `RM <name>: rc=0 left=no` in `final.txt`; edits ledger #6362, #6401, #7750; sends the last reply
  on note 12c73cc4f8828be1 (text in `data/t2071/last-note.txt`, output in `last-note.out`); writes the `done`
  hand-off. Each step leaves a marker (`.ledger-<id>.ok`, `.note-last.ok`) in `/home/smarton/fasth3/data/t2071`, so a
  second run repeats nothing.
- If a wake comes instead: read the tail of `/home/smarton/fasth3/data/t2071/driver.log` and finish.sh's output.
  rc 6 or a `NOT REMOVED` line: read `t2071-rm.log` on exabox (one look), remove what is left with
  `rm-remote2.sh <names>` the same way, relaunch the driver. Then `bash tt-project/t2071/finish.sh`.
