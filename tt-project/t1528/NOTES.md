# Task 1528: picture-row device lane on yyz2-d26u02 through tt-buddy's broker (state at 12:12 EST 12-08, run 5722)

## Where it stands
- Step 1 (owners' word): ASKED, NO ANSWER YET. Asks sent about 11:55 EST: note 91420af0bab637eb to sulphur, note
  778a17a0af77b28b to tt-buddy (both were still in FastH3's outbox at 12:09 EST, the hourly limit). Rows read 11:59 EST:
  Quad's row `free|no Quad run; Quad keeps its own runs off (hold)||open|yes: no Quad run|08:54 PST 12-08`; tt-buddy's
  list: reachable, free, no blockers, device_jobs, broker, route broker, claimed_by None; `ttp occupancy yyz2-d26u02
  --step test`: free. NO DEVICE JOB WITHOUT BOTH ANSWERS. A row that reads busy, serving or held wins over a note.
- Step 2 (staging, CPU and disk only): DONE for the Flash picture job. In T=/mnt/raid/smarton/fasth3-dev1452 on the box:
  tree 74d30a3909cd with built files, venv, sfpi, models/minimax-h3 (task 1467's send, ledger #8128, all DONE markers
  there), models/flash/fl2va_bf16 (DONE-flash-fl2va_bf16), and from this task at 12:00 EST (ledger #8233, ends 12-21):
  port tree tree-ddc859a8060c, tasks/t1467/flash.sh, bin/drive_flash1467.py, bin/setup1467.sh, bin/flash1467.sh.
  CPU preflight 12:02 EST: `pytest --collect-only` in the job's environment collected 1 test, rc 0.
  Staging ran at nice 19 on CPUs 60-63 (stage1528.sh).
- Step 3 (wrapper): task 1486's FIRST note (12:02 EST, run 5713) names the fix: fasth3-opt 358e9d4faac3, lane hold out
  in e586be182c02. My own copies from e586be182c02 are in this folder: job1528.sh (wrapper; on the box bin/job1528.sh),
  run1528.sh, start1528.sh, gate1528.sh, fetchflash1528.sh. Differences: names, yyz2-d26u02 only, the job's host CPUs
  0,3,32,35,42-47 (task 1467's list 0,3-5,32,35-47 overlaps the push checks' 4,5,36-41), fetch on CPUs 42-45, EST in
  the start note. Never edit tt-project/t1467 (task 1486's files).
- Step 4 (proof clip) and step 5 (lane line, FIRST note): NOT DONE; they wait on both answers.

## Exact next steps
1. If not done (see the ledger for a `bin/job1528.sh` entry): `bash tt-project/t1528/stage1528.sh wrapper job1528.sh`
   (not in minutes ending 7, 8, 9), then `ttp machines change add yyz2-d26u02 ...` for bin/job1528.sh (undo: rm -f of
   that file; ends 2026-12-21T03:00), then the read-only holders check:
   `timeout 150 tt-project/harness/bin/ttp lock --shared yyz2-d26u02 -- tt-project/harness/bin/ssh -o BatchMode=yes
   -o ConnectTimeout=45 yyz2-d26u02 "bash /mnt/raid/smarton/fasth3-dev1452/bin/job1528.sh holders hpre1528"`
   (expect `holders: none`).
2. Wait: `bash tt-project/t1528/wait1528.sh` (exit 0 once both owners answered). Read both answers. A no, or a busy
   row: hand off 'not free' with what was read, `ttp note "FIRST: lane yyz2-d26u02: not free; ..."`.
3. Both yes and `bash tt-project/t1528/gate1528.sh` rc 0: ONE Flash proof job, inside a worker run:
   `bash tt-project/t1528/start1528.sh own <newtag> 570 t1467/flash.sh` (never more than 570; the broker's -t is 600).
   Hand off `waiting` on the retry_when it prints. Result 7 = stopped on its own time (cold caches on this box): send
   again with a new tag. Then
   `tt-project/harness/bin/ttp lock --shared yyz2-d26u02 -- bash tt-project/t1528/fetchflash1528.sh bdev1 ex4s-n243-f6-e-s44`
   prints `TWIN same` or the fields that differ (blx04 twin: task 1474 job 756, latent_sha256 159226131eb4ea20,
   frames_sha256 29748527ff2509df...). A mismatch is reported with its numbers. No other clip.
4. Hand-off: lane line, ledger entries (#8128, #8233, the wrapper's), owners' answers, lane end; then
   `ttp note "FIRST: lane yyz2-d26u02: ready|not free; <one line>"`.

## Lane line (draft; true only after step 3 passes)
Submit from a worker run on blx04: `bash tt-project/t1528/start1528.sh own TAG 570 <folder>/<script>` (script staged
under /mnt/raid/smarton/fasth3-dev1452/tasks/ on the box; TAG a-z0-9, new per job; budget 150..570 s; result 7 = send
again with a new tag). Limits: only through tt-buddy's broker; one FastH3 job at a time (exclusive `ttp lock
yyz2-d26u02`); every job ends by itself with exit 0 when its work passed; never 1200; no reset, power, clock, voltage,
PCIe or TDP change; files only under /mnt/raid/smarton; both owners' files re-read before each job; leave at once when
asked; a chip error: stop, tell Quad and tt-buddy, reset nothing; no ssh in minutes ending 7, 8, 9; picture rows only
(seconds read there are never set beside blx04 rows).
Staged: MiniMax-H3 base parts, tree 74d30a3909cd (built), port tree ddc859a8060c, HyperFlow Flash fl2va_bf16.
Not staged: Flash ref2va_bf16 (`CPUS1467=<cores> bash bin/flash1467.sh get ref2va_bf16` on the box), ErosMax weights
and the learned upscaler, the author's tree 4bf18ea1f153, warm caches (cache/jit and cache/dit fill with the first job).
