# FastH3 picture-row device lane on yyz2-d26u02 (task 1528; ready since 13:13 EST 12-08)

For picture rows only (hashes, frames, quality measures). No speed measurement there: seconds read on this box are
never set beside blx04 rows. Use it when blx04 is held; blx04 through its own broker stays the first box.

## Submit (from a worker run on blx04, project root)
    bash tt-project/t1528/start1528.sh own TAG BUDGET_S <folder>/<script>
- `<folder>/<script>` is under /mnt/raid/smarton/fasth3-dev1452/tasks on the box (example: `t1467/flash.sh`, the
  proof clip). The wrapper gives it T1467_T (the lane folder), T1467_JOB, T1467_JOBDIR and T1467_DEADLINE.
- TAG: a-z and 0-9, new for each job. BUDGET_S: 150 to 570, never more, never 1200.
- The script exits 0 when its work passed, 7 when it stopped on time before the limit (send it again with a new
  tag: cold weight caches fill job by job), and leaves no process behind. The wrapper always hands the broker exit 0
  unless the work failed.
- start1528.sh reads both owners' files (gate1528.sh), `ttp occupancy`, and the live holders of the chips, then queues
  ONE job in tt-buddy's broker under the exclusive `ttp lock yyz2-d26u02`, detached; it prints the `retry_when`.
  Exit 1: an owner's file says no; 4: chips held or no answer; 75: the box is held. Then the lane is 'not free': wait.
- A chain that resends on result 7: copy `chain1528.sh` (at most 5 jobs, a last start time).
- Results back: `ttp lock --shared yyz2-d26u02 -- bash tt-project/t1528/fetchflash1528.sh LABEL TOKEN [OUT_DIR] [pick]`
  (the record, and with `pick` frames 0, 8, 24, 120, 240). Never the yuv (376 MB over a 0.5 MB/s link).
- Staging a new script or weights: CPU and disk only, nice 19, on CPUs 60-63 (see stage1528.sh; the job itself
  uses host CPUs 0,3,32,35,42-47); each change gets its own `ttp machines change add yyz2-d26u02 ...` entry.

## The owners' conditions (they hold for every task that sends a job there)
- sulphur (note d159c4ba2c439ed2): yes. It uses only the host CPU there, for check suites that start only while
  tt-buddy's broker holds no job. Keep FastH3's CPU staging off cores 4, 5 and 36-41. If sulphur needs us to leave it
  sends a ttp note; finishing the running job (at most 570 s) is enough.
- tt-buddy (note a416162e6469a6dd): yes. Jobs through its broker, one at a time; no hours to avoid; it restarts the
  broker only when no job is queued or running. If the broker holds the device for its own recovery, a queued job
  waits and is never worked around. Never touch /opt/tt-device-broker, /etc/default/tt-device-broker, the broker's
  systemd units or its hugepage pool. No reset and no tt-smi -r inside a job. Exit 0 when the work succeeds and leave
  no process behind (a non-zero exit makes the broker run a mesh reset and a check). Send tt-buddy the job id if a
  job fails or the box holds.
- Quad's row and tt-buddy's free-box list are re-read before each job: a row that reads busy, serving users or held
  by another team wins over any note.

## Other limits
- One FastH3 job at a time. No reset, power, clock, voltage, PCIe or TDP change; never set_tdp_limit.
- Files only under /mnt/raid/smarton. No ssh in minutes ending 7, 8, 9 (tt-buddy's reach check).
- A failed job or a chip error: stop, send tt-buddy the job id, tell Quad, reset nothing, start nothing more.
- Known wrinkle: tt-buddy's list reads our running broker job as an outside holder until its next 10-minute read.
  The gate accepts that only for the job ids in /home/smarton/fasth3/data/t1528/own-jobs (run1528.sh writes them);
  tt-buddy was asked to leave a broker job's own holders out (note ee4303cf31706eee).

## What equals blx04
One clip, the proof: HyperFlow Flash, case ex4, start + last frame, 243 frames (10 s), 1344x768, 6 forwards, seed 44,
port tree ddc859a8060c (broker job 020, tag fl2t1005, 13:05-13:12 EST 12-08). Its noise, latent and frames sha256
equal the blx04 twin's (task 1474, blx04 job 756): latent 159226131eb4ea20, frames 29748527ff2509df...896d0f28.
Record: /home/smarton/fasth3/data/t1528/chain/ (fetch.log, bdev1-ex4s-n243-f6-e-s44.json). No other model or shape
has been matched: a task that brings another one matches its first clip against a blx04 twin before it trusts rows.

## Staged and not staged (in /mnt/raid/smarton/fasth3-dev1452)
- Staged: MiniMax-H3 base parts, tree 74d30a3909cd (built), port tree ddc859a8060c, HyperFlow Flash fl2va_bf16,
  the weight caches the proof clip filled (cache/).
- Not staged: Flash ref2va_bf16 (`CPUS1467=<cores> bash bin/flash1467.sh get ref2va_bf16` on the box), ErosMax and
  Mystic weights, the learned upscaler, LightX2V and HyperFlow adapters, the authors' tree 4bf18ea1f153.

## Ledger and end
Ledger entries on yyz2-d26u02: #8128 (staging folder, task 1467), #8233 (port tree, task script, driver), #8236
(wrapper bin/job1528.sh); each ends 2026-12-21 03:00 EST. The owners named no end date; the lane ends when an owner
says so, when a row turns to serving, or on 12-21 unless the entries are renewed.
