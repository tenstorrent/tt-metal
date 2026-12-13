# t1714: f301 (om-f3-gbh01, OM-F3-GBH01) as a FastH3 guest box

## State (run 6685, 14:12 PST 12-12, after the 3rd compaction)
Done (read-only so far, nothing written on the box, no ledger entry, no note sent):
- route: `machines.allowed` names om-f3-gbh01; ssh answers; `ttp occupancy om-f3-gbh01 --step test` free.
- room: /mnt/sulphur 7.0 T, 5.4 T free; /mnt/sulphur/fasth3 does not exist. Lane folder = /mnt/sulphur/fasth3 as on f302
  (same owner ubuntu, same layout), under 150 G.
- tree: ltx-rt tip d9649bb06011; its build key a29b7b89691c, built on blx04 at /home/smarton/fasth3/data/builds/a29b7b89691c.
- sulphur's weights on f301 (read in place by links, judged by sha256 against blx04's lists):
  /mnt/sulphur/models/minimax-h3 (base + transformer), lightx2v-h3-turbo (v1.3 fl2v, sha256 equals blx04's),
  hyperflow/minimax_h3_hyperflow_8step_v1.0.safetensors, v1/ (v1t, v1tm, v1n, upscaler), mystic-h3/.
  No hyperflow-flash copy on f301: Flash comes by public Hugging Face fetch (no token) into our lane (26 G).
- broker: /usr/local/bin/tt-device-mcp; run-bg takes -w, -e <env file>, -t, --preemptable. TT_METAL_HOME goes in the
  submit call's environment and in the -e file (tt-buddy: a guest job without it is refused at submit).
- box at 14:02 PST: sulphur's worker (job 033, ltx-host, preemptable) loading a model; idle check rc 1; nothing queued.
  tt-buddy's row: guest_jobs_accepted true, stream_hold false.

## Plan
The recipe is t1599's (f302), ported by cp + sed: stage1714.sh, setup1714.sh, box1714.sh, job1714.sh, submit1714.sh,
send1714.sh, cmp1714.py, READY.tmpl. Twin of the proof clip: blx04 job 366 (ex4s-n243-f6-e-s44, Flash 10 s first + last).
The tip differs from f302's tree in one ttnn commit (a29b7b89691c, ring joint SDPA worker cores), so bytes may differ from
job 366: then a twin at the tip from a READY lane is needed.

## Next step
1. Port the scripts, bash -n, commit. 2. Note to sulphur (folder, terms, ask for the free window). 3. stage1714.sh prep,
lane, small; ledger entry; setup1714 detached. 4. When the gate reads free: leaf-build job, then the proof clip.

## 14:16 PST, after the 4th compaction
Done: t1599's files copied here by cp + sed (stage1714.sh setup1714.sh box1714.sh job1714.sh submit1714.sh send1714.sh cmp1714.py
READY.tmpl STOPPATH LANE). Nothing written on f301 yet, no ledger entry, no note to sulphur yet.
Not committed: tp-commit's `git add -f` of a new tt-project/ file is refused by the root git guard (gitguard.py root_refusal, harness
change of 12-12). A tt-project fault: files stay on disk (ignored), hand-off gets an `upstream:` follow-up. No workaround.
Choices: driver = tt-project/t1598/drive_flash1598.py at ecd815daadbf (STOPPATH). ErosMax/Mystic: links models/v1/{v1t,v1tm,upscaler}
and models/mystic-h3 to sulphur's /mnt/sulphur/models/v1 and mystic-h3, judged by sulphur's own v1/SHA256SUMS on the box (v1t 204b9a5d...
also in tt-project/t1523/FACTS-recipe.md). Flash: no copy on f301, public Hugging Face fetch into the lane (26 G).
Hand edits left (then bash -n, parse test, ttp killscan job1714.sh):
- submit1714.sh: run-bg line gets TT_METAL_HOME=$T/build-a29b7b89691c in its env and -e $T/tasks/broker.env
- stage1714.sh prep: write tasks/broker.env (TT_METAL_HOME=<lane>/build-a29b7b89691c)
- box1714.sh link adapters: skip a file missing in one of sulphur's two folders; link v1 / mystic
- setup1714.sh: box fetch flash instead of the link; two adapter links; v1 + mystic links; ROUTE with ready= /health
- READY.tmpl: at most 150 G
Then: note to sulphur (heads-up + 60-min question), stage prep/lane/small under ttp lock, ledger entry, ttp detach setup1714.

## 14:15 PST, after the 5th compaction (run 6685)
Done on blx04 only (nothing written on f301 yet, no ledger entry, no note to sulphur yet):
- submit1714.sh: TT_METAL_HOME in the run-bg call's environment and in `-e tasks/broker.env`; broker.env check; FULL gate over 110 G.
- stage1714.sh prep_small: writes tasks/broker.env, in/SHA256SUMS.v1, in/NAMES.mystic.
- box1714.sh: parts v1 and mystic, adapters linked from two folders, modes firstsha and tidy.
- READY.tmpl: 150 G / 110 G wording. setup1714.sh rewritten (links + Flash fetch + sha + route). All scripts pass bash -n.
Next, in this order:
1. `submit1714.sh parse` test on a sample status text; `ttp killscan` on job1714.sh.
2. heads-up `ttp note --to sulphur` (folder, terms as on f302, 60-minute question).
3. `stage1714.sh prep`; `ttp lock om-f3-gbh01 -- stage1714.sh lane`; `... small`; ledger entry
   (`ttp machines change add om-f3-gbh01 ... --undo "rm -rf /mnt/sulphur/fasth3" --expires 14d`).
4. `ttp detach setup1714 --lock om-f3-gbh01 --step none -- tt-project/t1714/setup1714.sh`; hand off waiting on it.
5. Later run: gate free -> note sulphur, leaf-build job (build.env, 570), proof clip, rows, ready, lanes line, final note.
Obligation o674: record progress with `ttp obligation progress o674 "<evidence>"`.

## 14:24 PST, after the 6th compaction (run 6685): stopped by the route, hand-off `waiting`
Done since the last section:
- `submit1714.sh parse` test passed (worker-only status -> GO rc 0; a smarton job running -> BUSY rc 75); `ttp killscan` on
  job1714.sh, box1714.sh, submit1714.sh: no kills by name or pattern.
- `stage1714.sh prep`: PREP_OK, staging on blx04 `/home/smarton/fasth3/data/t1714/stage` (256 M: bin/, in/, tasks/,
  tree-d9649bb06011, SHA256SUMS.small).
- Note 467c3337241a4836 to sulphur (text: note-sulphur-1.txt): folder /mnt/sulphur/fasth3 under 150 G on f301, terms as on
  f302, two questions (is the folder fine; which models users ran in the last 60 min and are they warm elsewhere).
  Sulphur's daemon read it. Correction note 3edbe371cf0ea02d (route down since about 14:17 PST, not 14:25).
- Box row at 14:17 PST (tt-buddy's free-device-boxes.json): guest_jobs_accepted true, stream_hold false, edge jobs_running 1,
  queue 0, broker job 033 of ltx-host [PREEMPTABLE]. So the box was serving at that moment: no device job yet.
Stopped by: the ssh route blx04 -> TYO2 (om-f3-gbh01 = 127.0.0.1:23124) refuses since about 14:18 PST; tries at 14:20 and
14:22 PST refused too. `ttp machines outage`: "Mac bridge route down since 14:20 PST: box unreachable, not known faulty",
filed by sulphur, owner the user's Mac bridge (ttproject), until 14:51 PST. Not ours to repair.
Nothing is written on f301 yet, no ledger entry, no device job, no box-hours line.
Wait: `tt-project/t1714/probe1714.sh` (exit 0 once the ssh answers).
Exact next steps (next run):
1. Read sulphur's answer (updates of this task; `ttp note --status 467c3337241a4836`). A no or another folder wins:
   then change `tt-project/t1714/LANE` and the `/mnt/sulphur/*` checks, or wait.
2. `ttp lock --shared om-f3-gbh01 -- ssh om-f3-gbh01 'ls -ld /mnt/sulphur; id -un; test -w /mnt/sulphur && echo WRITABLE;
   test -e /mnt/sulphur/fasth3 && echo LANE_EXISTS; df -h /mnt/sulphur | tail -n 1'`. Not writable without sudo: the room
   is not plain -> ask sulphur, hand off waiting.
3. `ttp lock om-f3-gbh01 -- tt-project/t1714/stage1714.sh lane`, then `... small`; in the same run
   `ttp machines change add om-f3-gbh01 "<what and why>" --undo "rm -rf /mnt/sulphur/fasth3" --expires 14d`.
4. `ttp detach setup1714 --lock om-f3-gbh01 --step none -- tt-project/t1714/setup1714.sh`; hand off waiting on its probe.
5. Later run (gate free, sulphur's word on the 60-minute question): note sulphur, leaf-build job
   (`send1714.sh submit <tag> 570 <label> build.env`), proof clip, `wait`, `after`, `rows`, box-hours line per job,
   `ready`, lane line in fasth3-lanes.txt, final note to sulphur, `ttp obligation receipt o674 "<evidence>"`.

## Run 6695 (12-12, 14:34 PST on): route back, lane folder made, set-up chain running detached
- Route blx04 -> om-f3-gbh01 answers again since 14:33 PST (the user's Mac changed network at about 14:16 PST).
  Sulphur's automatic outage note 1606d58e5bff4833 answered once (7f8a39cd8ac3c1f3): do not answer it again.
- /mnt/sulphur on f301 is ubuntu-owned and writable without sudo, 5.4 T free. Lane folder made 14:35 PST:
  /mnt/sulphur/fasth3 (LANE_OK). Machine change #9704 on om-f3-gbh01 (undo `ssh om-f3-gbh01 'rm -rf /mnt/sulphur/fasth3'`,
  ends 2026-12-26 14:35 PST).
- A foreground `stage1714.sh small` under `timeout 285` ended (rc 143) with 8 MB copied: copies over the bridge queue in
  the shared "bridge copy lane" (log line `ttp copy: waiting for the bridge copy lane (N ahead ...)`), and the line gives
  about 2 MB/s. Coordinator update 14:38 PST: remote copies run detached, never in the foreground.
- Running now, detached (started about 14:42 PST): `tt-project/t1714/chain1714.sh` = `stage1714.sh small` (rsync -z,
  resumes) then `setup1714.sh` (build copy, venv, import check, links to sulphur's weights read in place, Flash from public
  Hugging Face, sha256 checks, ROUTE). Under `ttp lock om-f3-gbh01`. It opens no device and submits nothing.
  Log tt-project/state/runs/6695/setup1714.log, rc file tt-project/state/runs/6695/setup1714.rc.
  Exit codes: 2 small copy, 3 build copy or venv, 4 import check, 5 link or fetch, 6 sha of Flash or base, 7 ROUTE,
  8 later sha (adapters, transformer, v1, mystic), 9 tidy. Every step has a DONE marker on the box: a rerun of the same
  detach command goes on where it ended.
- Box log /home/smarton/fasth3/data/box-hours/2026-12-12.tsv: two WAIT lines written (14:16 PST route down 17 min; 14:33 PST
  2 min until the probe woke the run). Still to write: one WAIT line for the set-up itself (14:35 PST until the chain's
  end time, cause: CPU-and-disk set-up, copies queued in the bridge copy lane at 2 MB/s), then one line per device job.
- Sulphur read note 467c3337241a4836 and has not answered. That note said "we send no device job until you say the box is
  free for one". The gate of the spec and of fasth3-lanes.txt (correction #5011) does not need sulphur's word. So the
  note before the first job says plainly: the gate of user message 5011 decides now (row guest_jobs_accepted true,
  stream_hold false, no user job running or queued, no user job in the last 60 min by the broker's status or log, or
  those models warm on another box); a no from sulphur at any time closes the box (we write HOLD).
- tp-commit of the new t1714 files: see the hand-off of run 6695 (the root's git guard refused new files in earlier runs).

Exact next steps (next run, standard tier):
1. `tail -n 5 tt-project/state/runs/6695/setup1714.log; cat tt-project/state/runs/6695/setup1714.rc`. rc 0 and `SETUP_OK`:
   go on. Another rc: read the log's last lines, fix, start the same detach command again
   (`ttp detach --lock om-f3-gbh01 --idle-ok "copies over a 2 MB/s line to om-f3-gbh01" setup1714 -- tt-project/t1714/chain1714.sh`).
   Write the WAIT line of the set-up.
2. Gate, read only: the box's row in /home/smarton/tt-buddy-work/tt-project/state/free-device-boxes.json (key
   broker_guest_boxes): guest_jobs_accepted true, stream_hold false, worker idle; then
   `ttp lock --shared om-f3-gbh01 -- ssh om-f3-gbh01 '/mnt/sulphur/fasth3/bin/submit1714.sh check; /usr/local/bin/tt-device-mcp status | tail -n 30'`
   and from the broker's status or recent-jobs list: no user job in the last 60 min (ltx-host's own [PREEMPTABLE] worker
   is not a user job; the edge's /health jobs_running and its request log tell user requests). Busy: hand off `waiting`.
3. `ttp note --to sulphur` before the first job (terms as above) `[Authored by AI]`.
4. Leaf-build job: `tt-project/t1714/send1714.sh submit <tag> 570 <label> build.env`; hand off waiting on it
   (`send1714.sh wait`); then the proof clip (the clip of blx04 job 366: ex4s-n243-f6-e-s44, Flash 10 s first + last
   frame), `send1714.sh after`, `send1714.sh rows`, `cmp1714.py` against the twin. Bytes differ from job 366 (the tip has
   one more ttnn commit than f302's tree): get the twin at the tip from a READY lane of fasth3-lanes.txt, same job shape.
   After each device job: `bin/fasth3-box-hours add om-f3-gbh01 1714 <seconds> <what>`.
5. Bytes equal: `send1714.sh ready` (writes READY on the box), the line `om-f3-gbh01 om-f3-gbh01 /mnt/sulphur/fasth3` and
   its rules in tt-project/harness/bin/fasth3-lanes.txt (tp-commit), the final note to sulphur (box, folder, what runs,
   preemptable, how to close the box to FastH3: a note, or `touch`-free: we write HOLD on their word), then
   `ttp obligation receipt o674 "<evidence>"`.
A failed device open, a hang or a chip that does not read: stop, note to sulphur (the box's recovery owner), hand off.

## Run 6714 (12-12, 15:51 PST on)

- At wake the set-up chain of run 6695 (`setup1714`) was still in the build copy (0.57 of 2.07 GB through, waiting again
  in the shared copy queue). Coordinator's order of 15:46 PST: nothing over about 200 MB into the queue, weights never
  cross it, a tree is staged against one already on the box. Stopped the chain 15:55 PST (`ttp detach --stop`).
- sulphur's answer 88e9686b16e15d84 (15:35 PST): yes to `/mnt/sulphur/fasth3` under 150 G, read only on everything of
  theirs, keep 200 G free on /mnt/sulphur (5.4 T free at 16:00 PST), its check
  `warm_cover.py f301 --what fasth3-guest` (never --take) before each device job, a note before the first job and after
  each batch. The check is now in `send1714.sh submit` (through `harness/bin/fasth3-warm-cover om-f3-gbh01`; not 0: exit 75).
- `pre1714.py` (new): `list` on blx04 gives sha256, size, mtime, mode of the build copy's 28,182 files
  (`/home/smarton/fasth3/data/t1714/pre/build.list`); `check`/`apply` on the box (`/mnt/sulphur/fasth3/tmp/`) finds what
  is already there. 16:00 PST `apply`: 539 MB were whole, 566 MB copied from the same path in sulphur's built tree
  `/mnt/sulphur/tt-metal-ltx-rt-b` (commit 54bc1bd94258; read only, sha256-equal), 391 MB from duplicates inside our own
  copy; left 2,771 files, 478 MB raw, 82 MB as zstd (`pre/need.txt`).
- 16:02 PST: chain `setup1714b` started (`tt-project/t1714/setup1714b.sh`, detached under `ttp lock om-f3-gbh01`; log and
  rc in `tt-project/state/runs/6714/setup1714b.{log,rc}`): the build's rest through the queue (empty at 16:02 PST),
  beside it the links to sulphur's weights, Flash from public Hugging Face on the box, the sha256 checks, ROUTE; then
  the whole build's sha256 against `build.list` (`BUILD_EQUAL`), the import check, tidy, `SETUP_OK`.
  Exit codes: 3 build, 4 import, 5 link or fetch, 6 sha256 of Flash or base, 7 route, 8 other sha256, 9 tidy, 20 rest too big.
- No device job has run on om-f3-gbh01. Nothing of sulphur's was written.

Exact next steps (replace the list above from step 1 on):
1. `tail tt-project/state/runs/6714/setup1714b.log`: `SETUP_OK` and rc 0. Not 0: the code above names the step; a second
   run of the chain goes on where it ended.
2. Gate (read only): tt-buddy's row for om-f3-gbh01 (`broker_guest_boxes`: guest_jobs_accepted true, stream_hold
   false, no user job running or queued), `tt-project/t1714/send1714.sh check`, no user job in the broker's last 60 min.
3. `ttp note --to sulphur` before the first job (box, folder, the two jobs, preemptable, HOLD file closes the lane).
4. `tt-project/t1714/send1714.sh submit <tag> 570 <label> build.env` (leaf build), `send1714.sh wait`, then the proof
   clip, `after`, `rows`, `cmp1714.py` against the twin; box-hours line after each job; note to sulphur after the batch.
5. Bytes equal: `send1714.sh ready`, the line in `harness/bin/fasth3-lanes.txt`, `ttp obligation receipt o674`.

## End of run 6714 (12-12, about 16:25 PST): the set-up chain FAILED (rc 3), no device job sent, driver not started
- setup1714b ended at 16:12 PST: "weights and route rc=8" (a sha256 check of a set other than Flash and base did not pass)
  and "build rest rc=255" (rsync of the build's 82 MB zstd rest ended with code 255). Flash (26 G, fetched on the box in
  96 s) and base are sha256-equal, ROUTE is written. First error lines: /home/smarton/fasth3/data/t1714/pre/end-err.txt; last 20 lines: /home/smarton/fasth3/data/t1714/pre/end-tail.txt;
  route probe at the end of the run: /home/smarton/fasth3/data/t1714/pre/end-route.txt.
- 16:05 PST update: (1) warm-cover check is in send1714.sh before the submit, bash -n passes; (3) ref2va: both
  /mnt/sulphur/models/minimax-h3/transformer_ref and /mnt/sulphur/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
  exist on the box; blx04 has sha256 for both. Not linked yet.
- Written, syntax-checked, NOT run: t1714/ref1714-box.sh (the two read-only links + sha256, DONE-ref, prints REF_OK/REF_NO)
  and t1714/run1714.sh <rc file of the set-up chain> (model-free: waits for the chain, ref links, note to sulphur before the
  first job, jobs b1..b3 with build.env then p1..p3, after + box-hours after each, rows, note after the batch).
  Before starting run1714.sh check three things I could not confirm: (a) "send1714.sh wait" prints the line
  "job <ID> tag <TAG>: <RESULT>" (the driver parses "tag <tag>: "); (b) "send1714.sh after" exits 0 only on WORKER_BACK;
  (c) who reads T1588_BUILD=1 of tasks/build.env (grep found no such name in job1714.sh).
- Exact next step: read /home/smarton/fasth3/data/t1714/pre/end-err.txt, name the set whose sha256 differs (a file of sulphur's that differs from ours is
  left out of the lane and named in READY, not copied over the queue); start the chain again (it resumes by DONE markers,
  rsync --partial): the same ttp detach line as in "Run 6714" above with a new name; then
  ttp detach --step none --idle-ok "waits on the om-f3-gbh01 broker" run1714 -- tt-project/t1714/run1714.sh <new chain rc file>;
  on BYTES_EQUAL: send1714.sh ready (READY says audio-ref jobs can run if /home/smarton/fasth3/data/t1714/pre/../run/ref says REF_OK), the lanes line, receipt o674.
- The WAIT line for 16:02 PST on is written by run1714.sh (fasth3-box-hours add --wait); not written yet.
- Correction (16:27 PST): the route probe says the ssh route (the Mac bridge) is down; the log has SHA_OK for flash, base
  and adapters and no mismatch line. The rc 8 and the rsync 255 at 16:11-16:12 PST are most likely the dropped route, not
  a differing file. The rerun shows it. Hand-off: waiting on t1714/probe1714.sh. tp-commit was refused again (no worktree).

## Run 6750 (18:24 to 18:35 PST 12-12): route still down; the wait now ends in one model-free start step

- The ssh route blx04 -> om-f3-gbh01 was still down at 18:24 and 18:29 PST ("connect to host 127.0.0.1 port 23124:
  Connection refused": the loopback forward of the Mac bridge). Down since about 16:12 PST. Nothing of ours runs on
  the box; no device job was ever sent there; the folder of machine change 9704 stays.
- Update of 17:21 PST: sulphur's note 7c28d52bde1da3e8 is answered by the coordinator (reply e058060c5eb5de64): do
  not answer it again. If sulphur asks for the folder's removal: remove it once the box answers, close change 9704,
  tell them. Owed in the hand-off once copies run: one evidence line on the shared copy queue (a small copy's wait
  line from the chain's log, or that it did not wait, with the time), for upstream note c85a6d793f3abe24.
- The three open points on run1714.sh are confirmed by reading the code: (a) the box's `submit1714.sh status` prints
  "job <ID> tag <TAG>: <RESULT>" (line 159), what the driver parses; (b) `send1714.sh after` exits 0 only on
  WORKER_BACK; (c) T1588_BUILD=1 from tasks/build.env reaches drive_flash.py (line 235) through job1714.sh's EXTRA.
- Box log: WAIT lines written for 16:02-16:12 PST (the chain ran) and 16:12-18:30 PST (route down).
  `/home/smarton/fasth3/data/t1714/run/wait-from` holds the end of the last WAIT line ("<epoch> <HH:MM PST>").
  go1714.sh writes the next route-down line from it; run1714.sh's own line then covers only the chain's rest.
- New: `tt-project/t1714/go1714.sh` (inside a run; `ttp detach` refuses outside one, so it cannot be an on_pass_cmd):
  checks the route, writes the route outage's WAIT line, starts `setup1714b.sh` as detached job setup1714c (under
  the box's lock) and `run1714.sh <its rc file>` as detached job run1714c, records both in
  `/home/smarton/fasth3/data/t1714/run/go`. Safe to run twice. Exit 75: the route does not answer.
  `tt-project/t1714/probe1714b.sh`: passes once the driver's rc file exists (2 = never started or stood still 5 h).

Exact next step (light wake once `tt-project/t1714/probe1714.sh` passes): run `tt-project/t1714/go1714.sh`; on exit 0
hand off `waiting`, `retry_when` `/home/smarton/fasth3/tt-metal/tt-project/t1714/probe1714b.sh`, `wake_tier`
standard; on exit 75 hand off `waiting` on probe1714.sh again, light.
Standard wake after the driver ended: read its rc (codes in run1714.sh's header) and `$D/ROWS.txt`; the chain's log
for sha256 lines that differ and for the copy-queue evidence line; on BYTES_EQUAL: `send1714.sh ready`, the box's
line and rules in `tt-project/harness/bin/fasth3-lanes.txt` (tp-commit), the last note to sulphur, the box-hours
lines, `ttp obligation receipt o674`, hand off done with the nine cells and what a first job costs. To start the
chain or driver again: remove `/home/smarton/fasth3/data/t1714/run/go` first.

## Run 6752 (18:33 to 18:38 PST 12-12): the route answers; chain and proof driver started

- `probe1714.sh` passed at 18:33 PST. `go1714.sh` exit 0: WAIT line 18:30-18:33 PST written (route down), detached
  jobs started in `tt-project/state/runs/6752/`: `setup1714c` (pid 1691218, holds lock om-f3-gbh01; log
  `setup1714c.log`, rc `setup1714c.rc`) and `run1714c` (pid 1692333; log `run1714c.log`, rc `run1714c.rc`).
  `/home/smarton/fasth3/data/t1714/run/go` names both.
- Chain log at 18:35 PST: the build's rest (2771 files, 82 MB as zstd) went into the copy queue at 18:33:41 PST;
  Flash fetched (26G there already); "Flash and base sha256-equal, ROUTE written"; sha of flash, base, adapters and
  transformer "already done". No differing sha256 line so far. No copy-queue wait line seen yet (owed for upstream
  note c85a6d793f3abe24: read `grep -n -i "wait\|queue" setup1714c.log` at the next wake).
- tp-commit of the t1714 files refused once more ("git add refused: a run without its own worktree never ... commits
  in the project root"): gitguard.root_refusal refuses `git add` in the root for a task run; `git commit` of an
  already tracked tt-project/ file passes (notes_commit), so the fasth3-lanes.txt line can be committed with tp-commit.
  The t1714 files are untracked and ignored (tt-project/.gitignore `*`): `tp-commit --check` lists none.

Exact next step (standard wake once `tt-project/t1714/probe1714b.sh` passes): as in "Run 6750" above: read
`tt-project/state/runs/6752/run1714c.rc` (codes in run1714.sh's header), `/home/smarton/fasth3/data/t1714/ROWS.txt`
and `setup1714c.log`; on BYTES_EQUAL: `send1714.sh ready`, the lanes line (tp-commit), the last note to sulphur,
box-hours line, `ttp obligation receipt o674`, hand off done with the nine cells.

## Run 6754 (18:40-18:55 PST 12-12)

- The proof driver of run 6752 ended 75 at 18:41 PST: tt-buddy's row showed om-f3-gbh01 as skipped (sulphur's outage
  record for the Mac bridge route). New `wait1714.sh`: runs `run1714.sh` again while it ends 75 (every 2 min, 5 min after
  a pass that sent a job) until 23:14 PST. Detached as `run1714d` (rc and log in `state/runs/6754/`; the current pass
  writes `/home/smarton/fasth3/data/t1714/run/last.out`). `run1714.sh`: the gate also refuses a stale row, and the wait
  before a submit gets its WAIT line in the box log (`waitline`).
- 18:44:58 PST: first guest job sent, broker job 040 (tag b1, cache build). Device open 18:45:27 PST; stopped by its own
  users-first rule at 18:46:01 PST (93 s from submit to end): the hold check read `/health answered 503` twice. The
  broker's list shows why: the serving worker came back as job 041 on release 4c7e8bd5 at 18:46:31 PST, ended after
  149.5 s and came back at 18:49:22 PST as job 042 on release 4620ef1b: the serving project deployed a release on the box
  in those minutes. So the stop was right, not a fault of the lane. Job b2 was refused at 18:47 PST (the same 503);
  18:50 PST the idle check read "the worker is loading model". The wrapper sends b2 once the box reads idle.
- New `finish1714.sh` (model-free end step, safe to run twice): only on BYTES_EQUAL in ROWS.txt it runs
  `send1714.sh ready`, puts the box's line and rules in `harness/bin/fasth3-lanes.txt` (tp-commit) and files the last
  note to sulphur. Its list edit was dry-run on a copy. Exit 3: no BYTES_EQUAL, nothing changed.
- Copy-queue line for upstream note c85a6d793f3abe24: the build's last 82 MB (2771 files) went into the shared copy queue
  at 18:33:41 PST and that step ended rc 0 by 18:37:55 PST (254 s at most, about 330 KiB/s or better); the chain's log
  has no waiting line: the small copy did not wait behind another copy.
- Next (standard wake once `t1714/probe1714b.sh` exits 0): read `state/runs/6754/run1714d.rc` and `.log`,
  `/home/smarton/fasth3/data/t1714/run/jobs` (tag, seconds, result) and `/home/smarton/fasth3/data/t1714/ROWS.txt`.
  rc 0 and BYTES_EQUAL: `t1714/finish1714.sh` (if the wake's on_pass_cmd has not run it: `run/ready.out`,
  `run/note-after`), then `ttp obligation receipt o674`, `tp-commit --check`, hand off done with the nine cells and what a
  first job costs (seconds of the b and p jobs in `run/jobs`). rc 75: the box did not open before 23:14 PST: start
  `wait1714.sh` again with a new end, hand off waiting. rc 30/31/40/41/50 or BYTES_DIFFER: no READY, no list line; quote
  the job's last 20 log lines and first error line.

## Run 6757 (about 19:00 PST 12-12)
The hand-off of run 6754 was refused: its on_pass_cmd wrote no hand-off. Now: retry_when probe1714c.sh (probe1714b.sh, over at 20:45 PST at the latest so that o674 gets its line), on_pass_cmd end1714.sh: runs finish1714.sh when the driver ended 0 and writes done (BYTES_EQUAL, READY, list line, note; o674 receipt) or needs_review with the facts (o674 progress) to $TTP_RESULT; base of that hand-off: /home/smarton/fasth3/data/t1714/run/base.json. The driver run1714d of run 6754 still runs; never start it twice.
The lanes list is tracked in the harness repository (tt-project/harness), not in tt-metal: end1714.sh commits only bin/fasth3-lanes.txt there after finish1714.sh ended 0 (its tp-commit step finds nothing to do).

## Run 6768 (19:10-19:30 PST 12-12): the coordinator's update of 19:08 PST (sulphur updates f201 and f301)

Done:
- No job went out in this run. The driver `run1714d` (run 6754; wait1714.sh -> run1714.sh every 2 min, gives up at
  23:14 PST) is alive and held by the serving project's warm-cover check: `warm-cover f301 rc=75 waiting: no other ready
  box holds h3-10eros-max-nt-acc warm (msg #8488)` (since 18:52 PST; before that /health 503 from 18:46 PST, their deploy,
  which stopped job b1 after 93 s).
- `/etc/ltx-host/deploying` cannot be read by our user on the box: `/etc/ltx-host` is `drwxr-x--- root ltx-host`, we are
  `ubuntu`, not in that group (`stat: cannot statx ... Permission denied`), and sudo is not ours. A `test -e` would read
  "absent" whatever is there, so none was added. The read that stands in: the host itself answers "device not ready"
  (/health 503 or device_ready false) while the marker stands for a release it does not run yet and is under 1800 s old
  (sulphur's `ltx_server/broker.py` deploy_reason, DEPLOY_MARK_MAX_S), and the lane's gate already refuses a submit then
  (submit1714.sh gate: ltx-idle-check, then /health must say status ok, device_ready and worker_up). That is what
  refused b2 at 18:47 PST.
- New, read only: `same1714.sh <epoch>` (blx04) + `same1714-box.sh` (fed over ssh): sha256 of the tree's 14,911 files
  against the staged copy (`$D/run/tree.sha256`, the list goes over stdin), the ten DONE markers, COMMIT, nothing under
  tree, build, venv, bin, in, tasks newer than our last write (`__pycache__` apart), every model link leads to a file
  that is not newer, and the build's 28,182 files against blx04's list (pre1714.py check). About 100 s at nice 19.
  Run at 19:18 PST, after their update (/health at 19:11 PST: ok, device ready, worker up, prewarm tree 372c0cd84cd5):
  `SAME_OK` on every point, 5.4T free on /mnt/sulphur. Line: `$D/run/same-try.out`.
- run1714.sh (installed by rename, sha256 d2c809b3b257, in use since the 19:20 PST pass): new `pre <tag>` before the
  first submit of a batch: warm-cover (exit 0 or 75 with its cause in busy-why), `send1714.sh check`, same1714.sh
  (`$R/same`; SAME_NO ends the driver with the new exit code 60 and no submit; no answer = 75), then one note to sulphur
  per batch (`$R/note-batch`, removed when the batch ends; a refused submit within 30 min sends no second one). The
  submit itself runs the gates again. Jobs stay one at a time, 570 s body: b2/b3 cache build, then p1..p3 proof clip.
- end1714.sh knows exit code 60 (needs_review with the line of `$R/same`). probe1714d.sh = probe1714b.sh with a cap at
  21:15 PST (o674 got its line at about 19:30 PST).

Next step (mechanical): `retry_when` tt-project/t1714/probe1714d.sh, `on_pass_cmd` tt-project/t1714/end1714.sh.
If the driver still runs at 21:15 PST: o674 progress line, hand off waiting again on probe1714b.sh with a later cap.
If it ended 60: read `$D/run/same`, tell sulphur what differs, repair only our own folder, start the driver again
(`ttp detach --step none --idle-ok "waits on the om-f3-gbh01 broker" run1714e -- tt-project/t1714/wait1714.sh
<chain rc file from $D/run/go> <end epoch>`, and put the new rc file in `$D/run/go`).

## Run 6818 (23:15 to 23:25 PST 12-12): the driver ended without a job; result: NOT READY

Result: om-f3-gbh01 (f301) is set up but is not a lane: no proof clip, no READY, no lane line. Not usable while it
alone holds that model warm (and, since about 22:25 PST, while f302 has no worker up).

- Driver `run1714d` (run 6754) ended rc 75 at 23:14 PST: "the box did not open before the end of this wait". It sent
  no job after b1. `$D/run/jobs` has one line: b1 (cache build, broker job 040) ran 93 s and was stopped by the
  serving project's deploy at 18:46 PST (/health 503, KeyboardInterrupt: signal 15). No proof clip, no bytes to compare.
- What kept the box closed, by the serving project's own checks (all read only, nothing of theirs stopped):
  18:46 PST its deploy; 18:52 to about 22:20 PST warm-cover rc 75 ("no other ready box holds h3-10eros-max warm",
  later the same for h3-10eros-max-nt-acc); 22:23 and 22:34 PST "front-door job table unread", counted as a user job;
  22:25 to 23:15 PST the stream-hold check ("the other F3 box is not serving: f302 has no worker up", /health 503,
  1 job pending).
- Live check at 23:17 PST: `harness/bin/fasth3-warm-cover om-f3-gbh01` rc 0, but `t1714/send1714.sh check` rc 75
  (stream-hold: f302 has no worker up). Coordinator's update of 21:35 PST: no further wait loop, hand off done.
- Nothing of ours runs or waits on the box: `send1714.sh wait` rc 0 (job 040 left the broker), run1714d ended.
- Written: `$D/ROWS.txt` = NOT_RUN line (so `send1714.sh ready` refuses: no verdict); box log
  `/home/smarton/fasth3/data/box-hours/2026-12-12.tsv` line 144 (wait 268 min, 18:47 to 23:15 PST, the true cause);
  note e51b41b8f06549dc to sulphur (driver ended, nothing of ours runs, folder stays under change 9704, f301 not a
  lane); harness commit 742973e7 (the om-f3-gbh01 block in `harness/bin/fasth3-lanes.txt`: set up, NOT a lane yet).
- The folder `/mnt/sulphur/fasth3` stays (machine change 9704, ends 2026-12-26 14:35 PST; undo
  `ssh om-f3-gbh01 'rm -rf /mnt/sulphur/fasth3'`). At 19:18 PST `same1714.sh` said SAME_OK (tree 14911 files and build
  28182 files sha256-equal to blx04's; 5.4T free on /mnt/sulphur).
- What a first job costs: not measured. b1 was stopped at 93 s, before the cache build ended. Plan unchanged: two
  cache-build jobs of 570 s (b2, b3), then the proof clip (p1..p3, one 570 s job each at most).

To finish later (a task with a run of its own, once `tt-project/t1714/send1714.sh check` exits 0):
1. `tt-project/t1714/same1714.sh` must still say SAME_OK (the tree on the box against d9649bb06011 and the build).
2. Remove the NOT_RUN line: `rm /home/smarton/fasth3/data/t1714/ROWS.txt` (the driver's `rows` step writes it new).
3. Start the driver detached: `ttp detach --step none --idle-ok "waits on the om-f3-gbh01 broker" run1714e --
   tt-project/t1714/wait1714.sh <chain rc file from $D/run/go> <end epoch>`, and put the new rc file in `$D/run/go`.
   It sends the batch note to sulphur itself, one job at a time, 570 s body at most, preemptable, never --take.
4. End step `tt-project/t1714/end1714.sh` (on driver rc 0 it runs finish1714.sh: READY, the lane line, the note,
   the o674 receipt). Only BYTES_EQUAL writes READY.
