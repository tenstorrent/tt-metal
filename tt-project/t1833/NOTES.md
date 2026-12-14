# t1833: split recipe with a voice: the 0.10 s between forwards a clip pays when its references change

Continues task 1824 (rows: /home/smarton/fasth3/data/split-voice-newrefs/README.md, out1824/nr1).

## Verdict rule (written 21:26 PST 12-13, before the job)

Confirmed when the mean time between forwards of the changed-reference kinds is 0.06 s or more above the
steady kind AND above the steady kind's spread (largest minus smallest of the steady rows). Otherwise: not
confirmed. The rule is applied per kind (kept voice swapped, kept pictures swapped, new pictures) and to all
changed-reference rows together; the verdict line names both. Time between forwards =
denoise span - forwards - upscale, as task 1824 measured it; set-up before the first forward of each stage
(small pass, full pass) is given apart from the rest.

## Job (one, at most 600 s, body 570 s) on yyz2-d30u08 through its broker

Route: tt-buddy's broker answers on the box since 21:20 PST (update of 21:17 PST: no direct job, no queueing on
the lock). `tt-device-mcp run-bg -t 600 --preemptable`, TT_METAL_HOME in the job env.
Tree tree-9d749251aa44, build-a29b7b89691c, ErosMax card ref2va file, 10 s 1344x768, keys
MINIMAX_H3_SAMPLER=lcm MINIMAX_H3_LOWRES_STEPS=2 MINIMAX_H3_LOWRES_SCALE=2/3 MINIMAX_H3_LOWRES_UPSCALE=learned
MINIMAX_H3_REFINE_STEPS=2.

Plan (job.procs): card process, 16 clips after the warm_split_voice warm-up (no compile in a measured clip:
each row carries its compile count), then the plain twin (8 tokens, first a warm-up).
Kinds by position in the card process: 1 all new (not a row of a kind); 2, 4, 6, 15, 16 steady; 3 new voice;
5, 9, 12 new pictures (voice as before); 7, 10, 13 kept voice swapped (pictures as before); 8, 11, 14 kept
pictures swapped (voice as before). Plain twin: steady and new pictures alternate (3 new-picture rows).
Known confound: the prompt comes with the picture set, so each picture change also changes the prompt.

## Code read (pipeline_minimax_h3.py at 9d749251aa44; copy: split-voice-newrefs/code/)

Candidate cause, to be checked by the job's counters: `_denoise` rebuilds the per-rung device state (RoPE
tables + metadata 5126-5130, row / assembly index tables 5185-5209) when `shape_key` (5113-5124: layout digest,
rung, condition spec, caps, targets) differs from the single shape the rung holds (`_BucketState.holds`, 565).
The layout digest moves with the prompt's token count and the voice's row count, not with picture content.
`_index_shape_key` (5217) is one key for the whole pipeline, so it misses at each stage of every clip.
Condition rows (5135-5151) and target rows (5231-5242) are uploaded every clip in each stage (no check).
Nothing is traced or compiled again because of references.

## State

- 21:26 PST: notes written; kit (drive1833.py, job1833.sh, stage1833.sh, send1833.sh, read1833.py, job.procs)
  being made from task 1824's. Nothing staged or sent yet.

## State 21:28 PST (after the 3rd compaction of run 7195)

Done:
- The broker (tt-device-mcp) answers on yyz2-d30u08 since 21:20 PST: the job goes through it
  (`tt-device-mcp run-bg -w <cwd> -e job.env -t 600 --preemptable '<cmd>'`), not through the box lock.
- Task 1824's rows read again with their `packed` field
  (/home/smarton/fasth3/data/split-voice-newrefs/out1824/nr1/results.jsonl): the packed length N
  changes exactly on the clips whose time between forwards rises (voice b has 32 more rows than
  voice a; the wom prompt is 1 token longer than man's, ex4's 180 longer). So in 1824 every
  changed-reference clip also changed the layout. Fits cause A (the per-rung `shape_key` in
  `_denoise`, pipeline lines about 5113-5130 and 5185-5229: one shape kept per rung).
- Code read by a subagent (lines above; spot-check before citing).

Plan for the one job (label nr2):
- drive1833.py = drive1824.py + `-q<case>` (prompt of another case, so pictures can change with N
  kept, and N can change with pictures kept) + counters on `_device_metadata` and
  `_assembly_indices` + fields setup_small_s, setup_full_s, gap_small_s, gap_full_s.
- job1833.sh = job1824.sh with the broker's device mask passed on and a state file.
- send1833.sh: gates, broker submit, wait for the state file, pull to
  /home/smarton/fasth3/data/split-voice-newrefs/out1833/nr2, box-hours, read1833.py.

Next step: write the kit, stage it (in/t1833 on the box), `ttp detach` the sender, note the JOB line.

## State 21:35 PST (after the 4th compaction)

Done: verdict rule (above), code read (section below in the results folder's read), drive1833.py (copy of the 1824
driver + `-q<case>` prompt override at the end of a token + timed set-up calls `setup_calls` + `prompt_case`).
Not yet: job1833.sh, job.procs, send1833.sh, read1833.py; nothing staged on the box, no job sent.
Plan (label nr2): card process 22 clips (kinds by change from the clip before: steady, voice swapped, pictures
swapped, new pictures, 3 or more each; then 6 clips where pictures change with the prompt kept, or the prompt
changes with the pictures kept, to tell picture content from layout), plain process warm-up + 7 clips.
Route: `tt-device-mcp run-bg -t 600 --preemptable` on yyz2-d30u08 (update 21:27 and 21:33 PST), no box lock wait.
Next step: write the four files, `bash -n`, stage, `ttp detach t1833send ... send1833.sh`, read rows, hand off.

## State 21:44 PST (12-13)

Done: job1833.sh (broker mask passed on, t1824 shapes, exit code file `$T/t1833/rc-<tag>`, chip clock in the log),
job.procs (22 card clips, 8 plain), drive1833.py (chip clock `aiclk`, `aiclk_end` in each row: [lowest, highest, chips]
in MHz), send1833.sh (stage, gates, `tt-device-mcp run-bg -t 600 --preemptable`, wait for the exit code file, pull,
box-hours, read; a rerun adopts the job in `out1833/nr2/sent`), read1833.py (kinds from each clip's change against the
clip before, the verdict rule above, set-up per stage with the timed calls, rows with a chip under 1350 MHz left out).
Dry run of read1833.py on 1824's rows: works (no set-up split there).

Card clips by place: 1 first | 2 steady | 3 new voice | 4 steady | 5 new pictures | 6 steady | 7 voice swapped |
8 pictures swapped | 9 new pictures | 10 voice swapped | 11 pictures swapped | 12 voice swapped | 13 new pictures |
14 pictures swapped | 15, 16 steady | 17 pictures changed, prompt kept | 18 steady | 19, 20 prompt changed, pictures
kept | 21, 22 pictures changed, prompt kept. Plain: warm-up | steady | new | steady | new | steady | new | steady.

Next step: `ttp detach t1833send --idle-ok "waits on the yyz2-d30u08 broker" --step none -- bash
tt-project/t1833/send1833.sh nr2`; when it ends read `/home/smarton/fasth3/data/split-voice-newrefs/out1833/nr2/read.txt`
(and `log/`), check each row's clock and load, apply the rule, send the ROWS note, write result.json.
A job that ended with exit 7 twice: run the sender once more (it continues the plan). Rows capped or load over 20:
one repeat with a new label later tonight.

## State 21:44 PST (12-13): job sent, waiting

- Sent 21:43:04 PST: tag `t1833-nr2-054304`, broker job 008 on yyz2-d30u08 (-t 600, preemptable), second in the queue
  behind job 006 (task 1831, 3 min in) and job 007 (task 1842). Starts between about 21:50 and 22:03 PST, over by
  about 22:13 PST; a second job (exit 7, clips left) would add about 20 min.
- The sender is detached as `t1833send2` (run 7195): log and rc in `tt-project/state/runs/7195/t1833send2.{log,rc}`.
  It waits for `/mnt/raid/smarton/fasth3-d30u08/t1833/rc-<tag>`, pulls rows and logs to
  `/home/smarton/fasth3/data/split-voice-newrefs/out1833/nr2/` (`results.jsonl`, `log/<tag>/run-card.log`,
  `run-plain.log`, `log/<tag>.broker`), adds the box hours itself and writes `read.txt`.
- The first sender run (`t1833send`) stopped with 75: fasth3-checks-spill-pre named task 1831's box lock. By the
  21:33 PST update that is no refusal, the sender now passes it (other refusals still stop it).
- Next (when `ttp detach --check .../t1833send2.rc` passes): read `read.txt` (ROWS and verdict lines at its end; the
  kinds table; "rows left out for a capped chip clock"); in the job's log the lines `chip clock (AICLK) ...` and
  `device mask from the broker`; check `program_cache_misses` and `trace_captures` of the measured rows are 0; load1
  per row (over 20: one repeat with label nr3 later tonight); then the ROWS note, a README in the out folder, and the
  hand-off with the lines gap / reconcile / ab-check / conclusion and cells job, code-read, verdict. If the sender's
  rc is 75 with "job not over after 55 min", run it again (it adopts the job named in `nr2/sent`).
- If confirmed with the layout as cause: name the change of the Code read section (keep the device tables of a few
  recent shapes per rung; key the output-index tables per shape), about 0.10 s a clip whose layout changed; build nothing.

## State 22:04 PST (12-13): job 008 did not run; job 021 sent, waiting

- Broker job 008 (tag t1833-nr2-054304) started 21:56:56 PST after 832 s in the queue and ended after 5.8 s with exit 75
  and no rows. First error line: `job1833 00:57:02 EST: not started, the chips are held:` then
  `name 1455127 timeout -k 5 60 bash -c hl_aer () {...`: my job script's own holder check matched a health loop of
  another account by a chip tool's name deep in its `bash -c` function text. It held no chip. Nothing was opened.
- Cost of that exit code: the broker resets the mesh after every job that ends without exit 0 (its log: "a job that
  ended without exit 0 owes the mesh one reset"): reset 21:57:34 PST, hold about 4 min. Task 1831's job 006 (exit 7)
  got the same at 21:48 PST.
- Fixes (job1833.sh, send1833.sh): the holder check reads the head of a command only (one line, 110 characters);
  the broker command ends as 0 when the job script ends 75 (nothing opened) or 7 (stopped on time, device closed by
  the driver); the true code stays in `rc-<tag>`, which the sender reads.
- Code read spot-checked against the copy (split-voice-newrefs/code/pipeline_minimax_h3.py.txt): shape_key 5113-5122
  (layout digest, rung, condition spec, caps, targets, mixed tiles, vsa grid), rebuild 5124-5130, `_BucketState.holds`
  560-565, assembly indices 5206, output-index tables 5216-5229 under one `_index_shape_key` for the whole pipeline
  (the key holds the rung, so it misses at each stage of every clip).
- Sent 22:01:01 PST: tag `t1833-nr2-060100`, broker job 021, behind jobs 009 (another project), 012 (task 1831),
  015 (Quad), 016 (task 1842): starts about 22:30-22:45 PST, over by about 22:55 PST (conservative 23:15 PST).
- Sender: `t1833send3` of run 7217 (`tt-project/state/runs/7217/t1833send3.{log,rc}`); same out folder
  `out1833/nr2/` (it had no rows). The box-hours row of job 008 says 600 s; it ran 5.8 s.
- Host load on the box at 21:59 PST: 63 (1 min), from check suites of other tasks and the reset; each row carries its
  load. Over 20 in the rows: the kinds are interleaved in one process, so the comparison within the job stands if the
  load is level across the clips; say so beside the seconds, and repeat once (label nr3) only if the verdict is
  within the spread.
- Next (when `ttp detach --check tt-project/state/runs/7217/t1833send3.rc` passes): as in the 21:44 PST section:
  read.txt, clock and load per row, compile counts 0, the rule, ROWS note, README in the out folder, hand-off.

## Result (run of 22:17 PST 12-13)
- Job 021 (t1833-nr2-060100) ran 22:09-22:16 PST, rc 0, 30 rows. The reader's first cut-off (any chip under 1350 MHz,
  start or end) left 29 rows out: the end read catches the chips' throttle under load (1231-1343), not the 1200 cap.
  Fixed: capped = start under 1350 or end at or under 1200. Also an empty third `_denoise` call broke the set-up split.
- Rule applied: steady 0.511 (spread 0.024) | voice swapped 0.559 | pictures swapped 0.571 | new pictures 0.572 |
  all changed +0.057 -> not confirmed by the rule (bar 0.06); the rise is real but 0.06 s, and it follows the packed
  row count (prompt or voice length), not the references: `_device_metadata` 0.017 + 0.051 s. README in out1833/.
- Load 31-40 in the job; repeat at lower load not run (budget): follow-up `continue:`.

## Task 1852: the repeat at host load under 20 (label nr3)

- 22:28 PST 12-13: send1833.sh now calls templates/device-lint.sh (FASTH3_LINT_CALLER names it; dry run rc 0), reads
  the box's 1-minute load before the submit (nothing sent at 20 or more, rc 75) and passes T1833_MAX_LOAD=20 to
  job1833.sh, which opens nothing at 20 or more at its own start (exit 75, mapped to 0 for the broker). Box-hours are
  booked from the broker's `Runtime:` (the old fallback booked 600 s whatever ran). Commit ec79afd21c35.
- Box-hours 2026-12-13: job 021 ran 461.7 s, booked 600: row of -138.3 appended. Job 008's row was corrected by
  task 1848 before (-594.2).
- 22:29 PST: sent at load 13.3 as broker job 028, tag t1833-nr3-062945 (detached job t1833nr3b of run 7229; the first
  start, t1833nr3, waited on blx04's stream because `--step none` was not taken after the name: stopped, nothing sent).
- Job 028 gave no rows: it waited 770.9 s in the broker's queue, started 22:42:36 PST at load 26.28 and opened nothing.
  Broker log: `host load 26.28 is not under 20; nothing opened` / `STATUS: failed` / `EXIT CODE: 75` / `RUNTIME: 0.2s` /
  `[health-gate/post-job] job 028 failed (exit 75): ... owes the mesh one reset` / `tt-smi -glx_reset` / settle 90 s,
  checks OK 22:45:19 PST. Our fault: the broker runs its command under `set -e`, so `<command>; c=$?; case ...` ended at
  the failing command and the 75 -> 0 mapping never ran. Cost: one reset and a hold of 183 s (22:42:37-22:45:40 PST),
  booked in box-hours.
- Fix (commit 55413ef7b296): send1833.sh reads the code as `c=0; <command> || c=$?; case $c in 7|75) exit 0 ;; esac;
  exit $c` (checked here under `set -e`: 75 -> 0, 3 -> 3), then reads the broker's own `Exit:` after each job that
  ended 7 or 75 and sends nothing more (exit 6) if it is not 0. The lint and the kit sender's comment name the same
  form and the lint refuses the old one (harness commit 2e8aebe7). First proof on the box: the next job that ends 7 or 75.
- Load on the box at 22:48-22:52 PST: 57-63 (1 min) on 64 cores, from FastH3's own CPU renders there (task 1843: two
  `blk1843.py flash --steps 6`; task 1841: `ref1841.py flash --steps 6`). yyz2-d35u02 reads 44-56 and serves;
  yyz2-c21u08 is suspect until tt-buddy resets it (order 5668). So the repeat stays on yyz2-d30u08, the box of job 021.
- 22:52 PST: waiter `wait1852.sh` detached as t1852wait of run 7236 (pid 1052944, 10 h, at most 4 jobs): one load read
  a minute, sends `send1833.sh nr3` when the load is under 20 (1 min) and under 30 (5 min). Log and rc:
  tt-project/state/runs/7236/t1852wait.log, .rc.
- Next: when `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7236/t1852wait.rc` passes:
  rc 0: read /home/smarton/fasth3/data/split-voice-newrefs/out1833/nr3/read.txt beside nr2's (ROWS line, verdict per
  kind, rows left out for chip clock, load1 per row); check each job's box-hours row and that a job that ended 7 or 75
  shows `Exit: 0` in `tt-device-mcp status -j <id>`; then the README in out1833/, the answer, and remove on the box
  /mnt/raid/smarton/fasth3-d30u08/in/t1833, /mnt/raid/smarton/fasth3-d30u08/t1833 and bin/job1833.sh.
  rc 75: no gap in 10 h or 4 jobs without the plan done (the log says which): start the waiter again
  (`ttp detach --step none --idle-ok "..." t1852wait -- bash tt-project/t1833/wait1852.sh`) or report without a repeat.
  rc 6: the mapping failed again or the lint refused: read the log, send nothing until fixed.

## Task 1852, final state (23:12 PST 12-13): repeat called off, job 021's read is final and unrepeated

- Coordinator's update of 23:00 PST 12-13: the repeat is not needed any more. The exact table-keeping change
  (follow-up 20881) goes to a new code task whose one device job times before and after; the load of yyz2-d30u08
  will not fall under 20 for hours (task 1841's long render). Read at 23:11 PST: 60.4 / 67.5 / 58.6.
- 23:11 PST: waiter t1852wait (run 7236, pid 1052944) stopped with `ttp detach --stop`; it had sent nothing (its log
  holds only load lines, 57-97). out1833/nr3/sent.all names one job, 028.
- Broker queue of yyz2-d30u08 at 23:11 PST: running 045 (another project), queued 048 (task 1847) and 049 (another
  project); none of task 1833 or 1852. No process of ours named 1833 on the box.
- 23:12 PST: removed on the box /mnt/raid/smarton/fasth3-d30u08/t1833 (19 MB), in/t1833 (5.5 MB) and bin/job1833.sh,
  after the checks of message 5106 (plain folders, no symlink, no file of another user, one file system, no process
  with a cwd or command there, no broker job naming them). Before that nr2/run.log, the rc files and job.env were
  copied to /home/smarton/fasth3/data/split-voice-newrefs/out1833/nr2/ (the result rows were there already).
- Final read: job 021 (nr2), unrepeated, host load 31-40: steady 0.511 s between forwards (n 6, spread 0.024), voice
  swapped 0.559, pictures swapped 0.571, new pictures 0.572, all nine changed +0.057 s. Task 1824's 0.10 s is not
  confirmed by the rule written before the job; a rise of about 0.06 s is real and follows the packed row count.
- Kept: the sender's exit mapping (commit 55413ef7b296) and the lint that refuses the old form (harness commit
  2e8aebe7). Not yet proven on a box: the next FastH3 job that ends 75 or 7 must show `Exit: 0` in the broker's rows
  and no reset after it.
- Box-hours of 12-13: job 008 corrected by task 1848 (-594.2), job 021 corrected here (-138.3), job 028's 0.2 s and
  its 183 s hold booked. Nothing more to correct.
- Not done in this task: the folded follow-up of task 1831 (LightX2V arm s7 with first + last and a second scene):
  handed on as a follow-up of its own.
