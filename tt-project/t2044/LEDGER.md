# Task 2044: ledger of device calls of the Flash sparse experiment (tasks 2011 and 2029)

Made 2026-12-16 about 20:10 PST from saved records only, by `mk_ledger.py` in this folder (it reads files and starts
nothing). No render, device job, broker call, scoring or timing run was made for it.

A "device call" here is one call of the pipeline that renders a clip on the device. Each of the four broker jobs ran
one process that loaded the pipeline once and then made the calls below. Times are the start of each call (the driver
takes the time just before the call), in PST on 2026-12-16.

## Render calls

| # | task | broker job | box | start, PST 12-16 | arm:seed | what it was | cold | instrumented | wall s | outcome | clip row | frames sha256 (12) | driver sha256 (12) | tree head |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2011 | 228 | blx04 | 16:07:56 | D:42 | render, pilot seed (dense reference) | first call of the process | no | 49.24 | returned | accepted | df3c3c7e26f9 | drive2011.py c04127dfbd39 | c24324150f4f |
| 2 | 2011 | 228 | blx04 | 16:08:46 | M234:42 | render, pilot seed | first sparse forward of the process (forward 1) | yes (mask reads) | 38.15 | returned | accepted | f0b5317c91ea | drive2011.py c04127dfbd39 | c24324150f4f |
| 3 | 2011 | 228 | blx04 | 16:09:26 | N:42 | render, pilot seed | no | yes (mask reads) | 27.75 | returned | accepted | 9534d9e01255 | drive2011.py c04127dfbd39 | c24324150f4f |
| 4 | 2011 | 228 | blx04 | 16:09:56 | NE:42 | render, pilot seed | no | no | 13.82 | returned | accepted | 31c3c275400b | drive2011.py c04127dfbd39 | c24324150f4f |
| 5 | 2011 | 236 | blx04 | 16:32:14 | D:51 | render, held seed (dense reference) | first call of the process | no | 43.91 | returned | accepted | 76ca0237fa5b | drive2011.py c04127dfbd39 | c24324150f4f |
| 6 | 2011 | 236 | blx04 | 16:32:59 | N:51 | render, held seed | first sparse forward of the process (forward 2) | no | 13.19 | returned | accepted | 0b6da9aabc70 | drive2011.py c04127dfbd39 | c24324150f4f |
| 7 | 2011 | 236 | blx04 | 16:33:12 | NE:51 | render, held seed | no | no | 13.87 | returned | accepted | 7f1eed4bf959 | drive2011.py c04127dfbd39 | c24324150f4f |
| 8 | 2011 | 236 | blx04 | 16:33:27 | D:52 | render, held seed (dense reference) | no | no | 15.42 | returned | accepted | 6861e59100e7 | drive2011.py c04127dfbd39 | c24324150f4f |
| 9 | 2011 | 236 | blx04 | 16:33:43 | N:52 | render, held seed | no | no | 12.44 | returned | accepted | 213c4a7522cb | drive2011.py c04127dfbd39 | c24324150f4f |
| 10 | 2011 | 236 | blx04 | 16:33:56 | NE:52 | render, held seed | no | no | 13.94 | returned | accepted | 6add21720514 | drive2011.py c04127dfbd39 | c24324150f4f |
| 11 | 2029 | 257 | blx04 | 18:13:24 | D:52 | dense twin, fresh | first call of the process | no | 43.89 | returned | accepted | 6861e59100e7 | drive2029.py f5ea2da30bed | c24324150f4f |
| 12 | 2029 | 257 | blx04 | 18:14:09 | NE4:52 | arm render | first sparse forward of the process (forward 2) | no | 13.53 | returned | accepted | d78d2048912a | drive2029.py f5ea2da30bed | c24324150f4f |
| 13 | 2029 | 257 | blx04 | 18:14:23 | D:52 | repeat 1 of the dense twin | no | no | 15.4 | returned | accepted | 6861e59100e7 | drive2029.py f5ea2da30bed | c24324150f4f |
| 14 | 2029 | 257 | blx04 | 18:14:39 | NE4:52 | repeat 1 of the arm | no | no | 12.73 | returned | accepted | d78d2048912a | drive2029.py f5ea2da30bed | c24324150f4f |
| 15 | 2029 | 257 | blx04 | 18:14:53 | D:52 | repeat 2 of the dense twin | no | no | 15.42 | returned | accepted | 6861e59100e7 | drive2029.py f5ea2da30bed | c24324150f4f |
| 16 | 2029 | 257 | blx04 | 18:15:10 | NE4:52 | repeat 2 of the arm | no | no | 12.74 | returned | accepted | d78d2048912a | drive2029.py f5ea2da30bed | c24324150f4f |
| 17 | 2029 | 262 | blx04 | 18:35:22 | D:52 | dense twin, fresh | first call of the process | no | 42.03 | returned | accepted | 6861e59100e7 | drive2029k.py f2aa0204c5f6 | 46d172a0a88f |
| 18 | 2029 | 262 | blx04 | 18:36:04 | N:52 | key validation: key unset (control) | first sparse forward of the process (forward 2) | no | 14.94 | returned | accepted | 213c4a7522cb | drive2029k.py f2aa0204c5f6 | 46d172a0a88f |
| 19 | 2029 | 262 | blx04 | 18:36:20 | K:52 | key validation: key set (arm K) | no | no | 12.69 | returned | accepted | d78d2048912a | drive2029k.py f2aa0204c5f6 | 46d172a0a88f |

Columns: "cold" names a first call of the process or the first sparse forward of the process; "instrumented" is the
mask-read instrumentation of drive2011.py (inside the render, no extra call); "outcome" is the row of `renders.jsonl`
(`outcome`, `full`); "clip row" is `accepted` of the arm folder's `results.jsonl`.

## Total

**19 render calls in 4 broker jobs on blx04: job 228: 4, job 236: 6, job 257: 6, job 262: 3.**
Task 2011: 10 (jobs 228 and 236). Task 2029: 9 (jobs 257 and 262).
This equals ltx-rt-mac's lower bound of 19 (task 2011's 10 + job 257's 6 + job 262's 3): the records hold no call
beyond those 19.

By kind: 4 cold first calls of a process (rows 1, 5, 11, 17, all dense); 4 first sparse forwards of a process
(rows 2, 6, 12, 18); 2 instrumented renders (rows 2 and 3, job 228); 4 repeats (rows 13-16, job 257); 3 calls of the
key validation job (rows 17-19, job 262: a fresh dense twin, the key-unset control N, the key-set arm K).
Failed, aborted, dropped or rejected render calls: **none on record** (19 rows `outcome: returned`, `full: true`;
19 clip rows `accepted: true`; no line matching reject, Traceback or abort in the four run logs). No warm-up render.

## Jobs

| broker job | task, stage | chain submit, PST | process log | chain end, PST | end state | rc file | box-hours rows (s) |
|---|---|---|---|---|---|---|---|
| 228 | 2011, pilot | 15:58:26 | `data/t2011/out/run-pilot-1216-160712.log` | 16:10:34 | completed exit 0 | run 8145 `t2011-pilot.rc` = 0 | 728 submit to end; 202 device |
| 236 | 2011, held | 16:29:36 | `data/t2011/out/run-held-1216-163121.log` | 16:34:38 | completed exit 0 | run 8175 `t2011-held.rc` = 0 | 302 submit to end; 197 device |
| 257 | 2029, ne4 | 18:12:45 | `data/t2029/out-ne4/run-ne4-1216-181244.log` | 18:15:47 | completed exit 0 | run 8204 `t2029-ne4.rc` = 0 | 182 submit to end; 183 device |
| 262 | 2029, key | 18:33:57 | `data/t2029/out-key/run-key-1216-183430.log` | 18:36:58 | completed exit 0 | run 8231 `t2029-key.rc` = 0 | 181 submit to end; 129 device |

`data/` is `/home/smarton/fasth3/data/`; run folders are `tt-project/state/runs/<run>/`; box-hours rows are in
`/home/smarton/fasth3/data/box-hours/2026-12-16.tsv`. `chain.log` of each task has exactly 2 "submitted" lines
(4 jobs in all). Trees: jobs 228, 236, 257 on tree head c24324150f4f; job 262 on the frozen landing tree
46d172a0a88f (`/home/smarton/fasth3/data/t2029/tree-key`).

## Events that made no device call

- Submit refusals before any job id (the submit script's own gate; nothing reached the broker): task 2011 108 lines
  (first 14:45:24 PST, pilot try 1; last 16:28:59 PST, held try 8); task 2029 9 lines for stage ne4
  (18:07:57-18:12:04 PST), 0 for stage key. Reasons as logged: another FastH3 job ran or waited there, a job of
  another owner waited, blx04 was held by a live stream, another task went first, and 8 times
  `blx04-submit.sh: Permission denied`.
- Routes to f201, f202 and yyz2-c21u08 were refused 13:37-13:41 PST and 14:54-14:55 PST; nothing was sent
  (`tt-project/t2011/NOTES.md` lines 79, 104, 129, 181).
- Task 2011's first driver (commit c9602bc375d5, sha256 3852cf8299f9...) never ran a job: "No job ever ran on the old
  driver; out/ was empty" (`tt-project/t2011/NOTES.md` line 37).
- Run 8204 `t2029-copyw`: an rsync of weights to a lane, 18:10:33-18:15:26 PST, stopped (exit 20); no device.
- Run 8231 `t2029-checks`: `ttp checks` on CPU, stopped (exit 137) and restarted detached; no device.
- Scoring ran on CPU hosts (see RECEIPTS.md); no device.

## What this ledger rests on, and what was not read

Read: the chain state files (`data/t2011/{pilot,held}.state`, `data/t2029/{ne4,key}.state`), the chain logs, the
detached-step rc files of runs 8145, 8175, 8204 and 8231, `renders.jsonl`, the arm folders' `results.jsonl`,
`setup.jsonl` (load and bindings rows), the four process logs and the box-hours file.
Not read: the blx04 broker's own job list (task 2044 makes no broker call). Whether the broker holds a job of these
two tasks that left no trace in the files above: no record either way in what was read; the chain logs show 4
submissions and the task records name no other.
Scope: tasks 2011 and 2029 are the tasks of the HyperFlow-Flash sparse schedule experiment in FastH3's task list.
