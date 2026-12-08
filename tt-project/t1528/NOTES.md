# Task 1528: picture-row device lane on yyz2-d26u02 through tt-buddy's broker (state at 12:56 EST 12-08, run 5746)

## Where it stands
- Step 1 (owners' word): DONE, BOTH YES (read 12:50 EST 12-08).
  - sulphur (note d159c4ba2c439ed2, answer to 91420af0bab637eb): yes; it uses only the host CPU there (check suites,
    which start only while the broker holds no job); nothing to stay off for; keep CPU staging off cores 4,5,36-41; if
    it ever asks us to leave, that comes as a ttp note, and finishing the running job (at most 570 s) is fast enough.
  - tt-buddy (note a416162e6469a6dd, answer to 778a17a0af77b28b): yes, through its broker, one at a time; no hours to
    avoid; it restarts its broker only when no job is queued or running; if the broker holds the device for its own
    recovery our queued job waits (no work-around); never touch /opt/tt-device-broker, /etc/default/tt-device-broker,
    the broker's systemd units or its hugepage pool; no reset or tt-smi -r in a job; exit 0 when the work passed, no
    process left behind; no announcement needed; send it the job id if a job fails or the box holds.
  - Rows at 12:53 EST: Quad's row `free|no Quad run; Quad keeps its own runs off (hold)||open|yes: no Quad run|09:52
    PST 12-08`; tt-buddy's list: reachable, free, no blockers, device_jobs, broker, route broker, claimed_by None;
    `ttp occupancy yyz2-d26u02 --step test`: free. A row that reads busy, serving or held wins over a note.
- Step 2 (staging, CPU and disk only): DONE for the Flash picture job. In T=/mnt/raid/smarton/fasth3-dev1452 on the box:
  tree 74d30a3909cd with built files, venv, sfpi, models/minimax-h3 (task 1467's send, ledger #8128, all DONE markers
  there), models/flash/fl2va_bf16 (DONE-flash-fl2va_bf16), and from this task at 12:00 EST (ledger #8233, ends 12-21):
  port tree tree-ddc859a8060c, tasks/t1467/flash.sh, bin/drive_flash1467.py, bin/setup1467.sh, bin/flash1467.sh.
  CPU preflight 12:02 EST: `pytest --collect-only` in the job's environment collected 1 test, rc 0.
  Staging ran at nice 19 on CPUs 60-63 (stage1528.sh).
- Step 3 (wrapper): task 1486's FIRST note (12:02 EST, run 5713) names the fix: fasth3-opt 358e9d4faac3, lane hold out
  in e586be182c02. My own copies from e586be182c02 are in this folder: job1528.sh (wrapper; on the box bin/job1528.sh,
  sha256 8082bb7d3d8798d9, ledger #8236, ends 12-21), run1528.sh, start1528.sh, gate1528.sh, fetchflash1528.sh,
  chain1528.sh. Differences: names, yyz2-d26u02 only, the job's host CPUs 0,3,32,35,42-47 (task 1467's list
  0,3-5,32,35-47 overlaps the push checks' 4,5,36-41), fetch on CPUs 42-45, EST in the start note. Never edit
  tt-project/t1467 (task 1486's files).
- Step 4 (proof clip): RUNNING. Job 1: tag fl1t1254, broker job id 019 on yyz2-d26u02 (broker log
  /var/log/tt-device-broker/2026-12-08_175404_019.log), queued 12:54 EST, budget 570 s, script tasks/t1467/flash.sh
  (label bdev1, plan wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44). Before it: gate yes, occupancy free, `holders: none`
  (chips 33 = entries of /dev/tenstorrent, load 43.8). Watched detached under the exclusive lock:
  log tt-project/state/runs/5746/devfl1t1254.log, rc file tt-project/state/runs/5746/devfl1t1254.rc.
- Step 5 (lane line, FIRST note): NOT DONE; it waits on the proof clip.

## Exact next steps
The follow-on runs model-free since 12:56 EST (after1528.sh, detached from run 5746; log
tt-project/state/runs/5746/after1528.log, rc file tt-project/state/runs/5746/after1528.rc): it waits for job 1's rc,
then on 0 fetches the record and compares it with the blx04 twin; on 7 (stopped on its own time: weight leaves or
programs still to build on this box's cold caches) chain1528.sh sends the same clip again, each job behind the gate,
occupancy and holders checks, at most 4 more jobs and none started after 50 minutes, then fetches; on any other rc
nothing more is sent.
1. Wait: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/5746/after1528.rc`. Then read
   `cat /home/smarton/fasth3/data/t1528/chain/state` (one line) and `tail /home/smarton/fasth3/data/t1528/chain/chain.log`.
   - `done after N jobs: TWIN same ...`: the lane is ready (fetch.log has the per-field lines; blx04 twin: task 1474
     job 756, latent_sha256 159226131eb4ea20, frames_sha256 29748527ff2509df...).
   - `done ...: TWIN differs: <fields>`: report it with its numbers (`... fetchflash1528.sh bdev1 ex4s-n243-f6-e-s44
     /home/smarton/fasth3/data/t1528/chain pick` under `ttp lock --shared yyz2-d26u02` fetches frames 0, 8, 24, 120,
     240 for `cmp1452.py rows`). Never waved through. No other clip.
   - `cap`/`max`: the clip is not done after the allowed jobs; say how far it got (the <tag>.log files), lane not
     proven; the decision to send more is the next run's (the caches fill, so more jobs get further).
   - `gate`/`occupancy`/`holders`: an owner's row or the box said no: lane 'not free' for now, with what was read.
   - `failed ...`: quote the job log's last 20 lines and first error line, send tt-buddy the job id
     (`ttp note --to tt-buddy`), reset nothing, start nothing more.
2. Hand-off: lane line, ledger entries (#8128, #8233, #8236), owners' answers, lane end (the owners named no end date;
   the ledger entries end 12-21); then `ttp note "FIRST: lane yyz2-d26u02: ready|not free; <one line>"`.

## Lane line (draft; true only after the proof clip matches)
Submit from a worker run on blx04: `bash tt-project/t1528/start1528.sh own TAG 570 <folder>/<script>` (script staged
under /mnt/raid/smarton/fasth3-dev1452/tasks/ on the box; TAG a-z0-9, new per job; budget 150..570 s; result 7 = send
again with a new tag). Limits: only through tt-buddy's broker; one FastH3 job at a time (exclusive `ttp lock
yyz2-d26u02`); every job ends by itself with exit 0 when its work passed; never 1200; no reset, power, clock, voltage,
PCIe or TDP change; never touch the broker's files, units or hugepage pool; files only under /mnt/raid/smarton; CPU
staging off cores 4,5,36-41; both owners' files re-read before each job; leave at once when asked; a failed job or a
chip error: stop, send tt-buddy the job id, tell Quad, reset nothing; no ssh in minutes ending 7, 8, 9; picture rows
only (seconds read there are never set beside blx04 rows).
Staged: MiniMax-H3 base parts, tree 74d30a3909cd (built), port tree ddc859a8060c, HyperFlow Flash fl2va_bf16.
Not staged: Flash ref2va_bf16 (`CPUS1467=<cores> bash bin/flash1467.sh get ref2va_bf16` on the box), ErosMax weights
and the learned upscaler, the author's tree 4bf18ea1f153, warm caches (cache/jit and cache/dit fill with the first job).
