# t716: 10Eros H3, the call's host torch work on 8 threads (FastH3 task #716, user #796)

All times PST. Continues #714 (tt-project/t714/NOTES.md).

## The change (done)
- Branch `ttp/t716-10eros-h3-run-the-request-s-host-torch-w`, worktree
  /home/smarton/fasth3/tt-metal/tt-project/worktrees/t716, one commit on origin/ltx-rt e6de7f07de2:
  `2aa2c934a839fc61d1d5f48c92c10f2f0fa50c55` "MiniMax H3: run a call's host torch work on at most 8 threads".
- `models/tt_dit/utils/torch_threads.py`: `cap_torch_threads(limit)` (only lowers, restores after, usable as
  a decorator); `cap_torch_threads_to_half_the_cpus` calls it.
- `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py`: `@cap_torch_threads(_CALL_TORCH_THREADS)` (8)
  above `@torch.no_grad()` on `MiniMaxH3Pipeline.__call__`.
- One new test in `models/tt_dit/tests/unit/test_torch_threads.py`. CPU tests: 18 passed with
  `cd /home/smarton/fasth3/tt-metal/tt-project/worktrees/t716 && T=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t701 && env PYTHONPATH=$PWD:$T/ttnn:$T/tools LD_LIBRARY_PATH=$T/build_Release/lib TT_METAL_HOME=$T TTP_NO_DEVICE=1 PYTHONDONTWRITEBYTECODE=1 /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest --rootdir=. --confcutdir=. -q -p no:cacheprovider models/tt_dit/tests/unit/test_torch_threads.py models/tt_dit/tests/unit/test_minimax_h3_shape_cache.py`
  (the root python env's own ttnn is older, so the built t701 tree supplies ttnn).
- Not pushed: the spec says no `ttp push`; the daemon's review lands it.

## The device job (one blx06 broker job)
- Files: /home/smarton/fasth3/tt-metal/tt-project/t716/ (run716.sh, test_t716_drive.py, blx06-submit.sh,
  chain716.sh, compare716.py, arm/orig and arm/fix = the two changed files at e6de7f07de2 and at the commit).
  Staged on blx06 at the same path (machine change #5633, a test, ends 2026-11-27).
- The job installs arm/fix into t701's staged tree on blx06 (machine change #5605, at e6de7f07de2), runs the
  driver, and puts arm/orig back on exit (the chain checks this: `tree=restored` in chain716.results).
- Plan: 2 unscored warm-ups (A, B), then 12 blocks of `A ctl, B fix, A fix, B ctl` (A seeds 0-11, B seeds
  2-13): 48 scored clips, 24 (shape, seed) pairs, each once per mode. Shapes alternate, so every request
  rebuilds the preamble. Control is `MiniMaxH3Pipeline.__call__.__wrapped__` (the same call without the cap).
- Serving parity: pytest's conftest sets torch to os.cpu_count() threads (64), which no worker runs. Sulphur's
  worker pins itself to one hardware thread per core and leaves torch at its default: 32 threads on 32 CPUs
  (/home/smarton/sulphur/ltx-server/ltx_server/worker.py, reexec_pinned). So run716.sh runs pytest under
  `taskset -c` on one CPU per core and the driver sets torch to that count (32). Control runs 32, fix 8.
- Around each preamble the driver records /proc/loadavg, the /proc/stat cpu line and every thread's schedstat.
- Output: blx06 and (fetched) blx04 /home/smarton/fasth3/data/t701/out_t716_ab/ (gen_<tag>.json, run.log,
  key.txt, summary.json). Reference hashes: /home/smarton/fasth3/data/t701/out_base/gen_{a0,a1,a2,b2}.json.
- Chain: `ttp detach --step none --idle-ok "waits on the blx06 broker" chain716b -- bash /home/smarton/fasth3/tt-metal/tt-project/t716/chain716.sh`
  (run 2777, started 08:58 PST). Job id: in /home/smarton/fasth3/tt-metal/tt-project/t716/chain716.state.
  Done check: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/2777/chain716b.rc`.
  The first launch without `--step none` waited on blx04's live stream (sulphur serves there); the chain adds
  no load on blx04, it only waits on blx06's broker, so it was stopped and relaunched.

## Next step (when the chain ends)
1. Read /home/smarton/fasth3/tt-metal/tt-project/t716/chain716.results and
   /home/smarton/fasth3/tt-metal/tt-project/t716/compare_ab.txt (its last line is the verdict).
2. Stop checks: no landing if preamble saving < 0.05 s per clip, if any video or audio sha256 differs
   (control vs fix on every pair; both vs out_base a0, a1, a2, b2), or if mean wall_s is worse with the fix.
   compare716.py exits 0 only when all three pass (3: stop, 2: too few records).
3. Pass: hand off done with commit 2aa2c934a83, no `ttp push`. Stop: hand off with the numbers, no landing.
4. A preempted or failed job: quote the last 20 lines and first error line of
   /home/smarton/fasth3/data/t701/out_t716_ab/run.log; one rerun: `J=ab2` in front of the chain command
   (then the outputs are out_t716_ab2 and compare_ab2.txt; add out_t716_ab2 to change #5633's undo).
5. Close machine change #5633 after removing the staged files on blx06 (its undo command).

## 09:35 PST: job 863 never ran; rerun under key ab2
- blx06 job 863 (key ab) expired unstarted: blx06's broker went into device recovery at 09:19 PST (chip 27 off
  the PCIe bus, a tenant-independent fault), power-cycled at 09:22 PST and the host rebooted (up 09:28 PST).
  Broker log of 863: "[EXPIRED before it started] the host rebooted since it was queued ... The broker did not
  dispatch this job; the device was not touched." No out_t716_ab on blx06, no records.
- Rerun, same job under key ab2 (machine change #5635 for its output dir):
  `ttp detach --step none --idle-ok "waits on the blx06 broker" chain716c -- env J=ab2 bash /home/smarton/fasth3/tt-metal/tt-project/t716/chain716.sh`
  (run 2781; pid 4125427). It retries a refused submit every 300 s, up to 40 times.
  Done check: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/2781/chain716c.rc`.
- Hand-off without a model: `/home/smarton/fasth3/tt-metal/tt-project/t716/onpass716.sh ab2` writes the result
  from /home/smarton/fasth3/tt-metal/tt-project/t716/compare_ab2.txt when the job is complete and the verdict is
  PASS (ready to land, commit 2aa2c934a83) or STOP (no landing). Any other end exits 1 and wakes a worker: then
  quote the last 20 lines and first error line of /home/smarton/fasth3/data/t701/out_t716_ab2/run.log and of
  `tt-device-mcp logs <job id>` on blx06 (job id in /home/smarton/fasth3/tt-metal/tt-project/t716/chain716.state).
- Still open at the end: remove the staged files on blx06 with the undo commands of machine changes #5633 and
  #5635, then close both (they end by themselves on 2026-11-27).

## 10:19 PST (#722, finishes #716): compare fixed, verdict PASS
- Job 882 (key ab2) completed, exit 0, 48 scored clips, 32 chips after, tree restored. The compare had crashed
  on its host line: summary.json's `cpus_allowed` is a count, and compare716.py took its `len()`. Fixed that
  one line and reran on the fetched copy /home/smarton/fasth3/data/t701/out_t716_ab2 (blx04).
- /home/smarton/fasth3/tt-metal/tt-project/t716/compare_ab2.txt, exit 0:
  `VERDICT: PASS bitid=yes saving_preamble_s=0.1170+-0.0196 saving_wall_s=0.2117+-0.0218 pairs=24`
  - sha256: control and fix match on 24 of 24 pairs (video and audio); both match out_base a0, a1, a2, b2
    (and a3). 24 distinct video hashes over the 24 pairs.
  - preamble_s: control 0.2835 (32 threads), fix 0.1665 (8 threads): 0.117 s per clip saved, fix lower on 19/24.
    Unstalled, 32 threads is about 0.02 s faster (control min 0.1385); the stalls cost far more.
  - wall_s: control 11.1019, fix 10.8902: 0.212 s per clip saved, fix lower on 24/24 (the cap also trims
    encoder 0.033 s, audio 0.019 s and vae 0.008 s; steps 2..n unchanged, 2.2613 vs 2.2618 s).
- Commit 2aa2c934a83 is ready to land; the review lands it (no `ttp push` here).
- Checked beside the script: all 100 hash fields are 64-hex; a0, a1, a2, b2 each match out_base in both modes
  (video and audio); the blx04 copy equals blx06's (same sha256 over the 50 gen files and summary.json, C
  locale order); at 10:20 PST blx06's t701 tree was still restored and broker job 882 read completed, exit 0.
- `ttp checks` passed on 2aa2c934a839 (4 checks, run 2787).
- Still open (10:23 PST): blx06 stopped answering ssh right after that read (10:20 PST "Connection refused", 10:22 PST
  "No route to host"), so the staged files are still there. When it is back, run the undo commands of machine
  changes #5633 and #5635 (both only remove our own files) and close both; they end by themselves 2026-11-27.
