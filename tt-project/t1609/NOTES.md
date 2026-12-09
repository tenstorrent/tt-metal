# t1609 notes (FastH3 task 1609: Flash forward 0, single-block CPU replay on the device's own inputs)

No device job. CPU only, on f201's host CPUs (nice 19, at most 16 threads), files only in
`/home/smarton/fasth3-f201/t1609`. `no_push`: a diagnostic read and notes only.

## State at 02:27 EST 12-09 (run 6076)

- yyz2-c31u02 does not answer ssh; yyz2-c21u08 has load 44 (task 1542's CPU render and a test suite). f201: free
  (`ttp occupancy f201 --step test` at 02:13 EST), 64 CPUs with avx512_bf16, 513 GB RAM free, 4.0 T free.
- The link blx04 -> f201 (an ssh tunnel) gives about 0.5-1.6 MB/s a stream; streams add up (4 extra streams
  gave 1.9 MB/s beside a running rsync). So: no copy of the CPU float32 dump (35-60 GB). The float32 forward 0
  is run again on f201 from `forward00.pt` + `layout.pt` (same torch 2.14.0+cpu, shipped as `site-ref`) with a
  dump per block, and checked against blx04's float32 `forward00.pt` (v, va). Only the device tensors are
  copied (in, ares, out of blocks 0, 24, 30, 38: 12 x 388 MB), in parallel streams.
- Running: `copyenv1609` (detached from run 6076: `tt-project/t1609/copy1609.sh env`), venv-ref's site-packages
  and the authors' src to f201; 589 MB of 1.2 GB at 02:25 EST.
- Device block i = authors' block kept[i] (authors' 6, 21, 22 are dropped): 0->0, 24->27, 30->33, 38->41.

## Plan

1. `replay1609.py` on f201 (python of `/home/smarton/fasth3-f201/venv`, `-I -S`, sys.path = site-ref + src):
   stages `fwd32` (float32 forward 0 with a dump per block), `halves` (per device block: the authors' attention
   half and feed-forward half in float32 and bf16 on the device's own input of that half, against the device's
   output of that half), `fwd16` (bf16 forward 0 with a dump per block), `curve` (bf16 block outputs against
   float32 ones). Each stage skips what is on disk (f201 rebooted at about 01:40 EST: must resume).
2. `table1609.py` here: JSON rows -> `tt-project/t1609/halves-table.md`, and the bf16 curve beside the device's
   in `tt-project/t1577/blocks-table.md`.
3. Clean `/home/smarton/fasth3-f201/t1609` (keep `out/`), close the f201 ledger entry, result.json with the cells
   block0, block24, block30, block38, bf16-curve.

## Measures (per block, half and row group)

Xd, Xc: device / CPU input of the half; Yd, Yc: device / CPU output; Yf = H_f32(Xd); Yb = H_bf16(Xd).
input error |Xd-Xc|/|Xc|; total |Yd-Yc|/|Yc|; device's own |Yd-Yf|/|Yc|; given error after the half
|Yf-Yc|/|Yc|; gain |Yf-Yc|/|Xd-Xc|; bf16's own |Yb-Yf|/|Yc|; own/bf16; the same on the update |Yf-Xd|.

## 02:33 EST: replay1609.py written (compiles); not yet run
- `replay1609.py` stages: probe, fwd32, halves, fwd16, curve (docstring at its top). Runs on f201 as
  `nice -n 19 /home/smarton/fasth3-f201/venv/bin/python -I -S replay1609.py <stage> --root /home/smarton/fasth3-f201/t1609
  --weights /home/smarton/fasth3-f201/models/flash/fl2va_bf16 --threads 16` with `T1609_SITE=<root>/site-ref T1609_SRC=<root>/src`.
- Still to do: `run1609.sh` (fwd32, halves, fwd16, halves, curve), rewrite `copy1609.sh` phase1 (small files + 12 device
  tensors in parallel streams, `dev/bNN.done` markers), probe on f201, start with `ttp detach --remote f201`, Quad note,
  o639 progress, `table1609.py` on blx04 after the results are back.
- `copyenv1609` (site-packages, then src, to f201) still running at 02:32 EST.

## 02:42 EST 12-09: both jobs run; what the next wake does

Done so far:
- Probe on f201 passed (rc 0): the model loads (50 blocks, 47 kept after the authors' 6, 21, 22 are dropped), the
  by-hand halves equal the authors' block call exactly in float32 and in bf16 (max abs diff 0.0).
- `copy1609.sh small` done at 02:35 EST (drivers, layout, both forward-0 input files, the device's entry and meta).
- Job `replay1609` on f201 (pid 2017671, started 02:36:55 EST, `run1609.sh` with no argument: fwd32, halves, fwd16,
  halves, curve). Log `/home/smarton/fasth3-f201/t1609/replay1609.log`, rc file beside it. At 02:41 EST the float32
  forward had finished 5 of 47 blocks (under a minute a block).
- Job `copydev1609` on blx04 (`copy1609.sh dev`): the device's tensors of blocks 00, 24, 30, 38 to f201; log and rc
  in the run folder 6076. If its rc is not 0, run `copy1609.sh dev` again (it skips finished blocks).
- Ledger entries on f201: #8502 (the task folder) and #8504 (the run). The one note to Quad is sent.
- `table1609.py` (JSON to markdown, and the bf16 curve into task 1577's table) and `fetch1609.sh` (fetch `out/*.json`
  from f201, then the tables) are written and compile; the fetch was tried at 02:41 EST (4 progress files came).

Wake check (one line, model-free):
`/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check --host f201 --mirror /home/smarton/fasth3/tt-metal/tt-project/state/runs/6076 /home/smarton/fasth3-f201/t1609/replay1609`

Exact next step, once it passes:
1. `tt-project/t1609/fetch1609.sh tt-project/t1577/blocks-table.md`: prints the log's last lines and the rc, fetches
   the JSON, writes `halves-table.md` and puts the curve section into task 1577's table.
2. rc not 0: read the log's last 20 lines and its first error line. A missing `dev/bNN.done`: `copy1609.sh dev`, then
   start `run1609.sh` again with `ttp detach --remote f201 --dir /home/smarton/fasth3-f201/t1609 replay1609b -- ./run1609.sh`
   (every stage resumes from what is on disk).
3. Judge the numbers, write `reading.md` (which half and which blocks make error of their own above the bf16 run's,
   what is not known), run `table1609.py --curve tt-project/t1577/blocks-table.md` again so the reading is in the table.
4. tp-commit `tt-project/t1609/` and `tt-project/t1577/blocks-table.md`; `tp-commit --check`.
5. f201 clean-up: remove `site-ref`, `src`, `dev`, `cpu`, `f32` from `/home/smarton/fasth3-f201/t1609`; keep `bf16`
   (the per-block dump the spec orders) and `out`; close #8504, and bring #8502 to the kept folder.
6. `ttp obligation receipt o639`, the final result.json with cells block0, block24, block30, block38, bf16-curve.

## 03:35 EST 12-09 (run 6129): the four blocks are read; the bf16 curve still runs

Done:
- `out/halves-b00, b24, b30, b38.json` fetched (rc 0 of both stages; float32 forward on f201 against blx04's: velocity
  7.7e-04 %, audio 4.8e-04 % off; the float32 halves on the float32 run's own inputs give its outputs exactly).
- `halves-table.md` (the table) and `reading.md` (what it means; included in the table file) committed: dce5e5a0fe88.
  `results/` holds the JSON rows (out/ is ignored by git).
- Reading: the device's attention half adds 0.8-1.8 % of its own in all four blocks (2.9-4.4x the authors' bf16 on
  the same input); the feed-forward half is at bf16's level (1.0-1.4x); blocks 24, 30, 38's output error is 95-99.8 %
  error they are given, which the float32 block itself multiplies by 1.1-1.4.
- Expectation written before the curve (in reading.md): the authors' bf16 forward at about a third of the device's
  curve (video rows: 1.5-2 % at block 24, 6-8 % at block 30, 11-15 % at block 38).

Running: job `replay1609` on f201, stage fwd16 (bf16 forward 0 with a dump per block), block 7 of 47 at 03:32 EST,
about 31 s a block: ends about 03:55 EST, then `halves` (skips, on disk) and `curve` (a few minutes).

Wake check: `tt-project/harness/bin/ttp detach --check --host f201 /home/smarton/fasth3-f201/t1609/replay1609`
(1 while it runs, 0 once it ended with rc 0, 4 once it failed).

Exact next step:
1. `tt-project/t1609/fetch1609.sh tt-project/t1577/blocks-table.md` (fetches `out/curve-rows.json`, `fwd16.json`;
   writes the curve section into task 1577's table). rc 4: the log's last 20 lines and first error line; start again
   with `ttp detach --remote f201 --dir /home/smarton/fasth3-f201/t1609 replay1609b -- ./run1609.sh` (resumes).
2. Set the curve beside the expectation above; add a section `### The bf16 curve` to `reading.md` (holds / does not
   hold, the numbers at blocks 0, 16, 24, 30, 38, 46 and the final velocity); `python3 table1609.py --curve
   tt-project/t1577/blocks-table.md` again; `cp out/curve-rows.json out/fwd16.json results/`.
3. tp-commit `tt-project/t1609/` files and `tt-project/t1577/blocks-table.md`; `tp-commit --check`.
4. `tt-project/t1609/clean1609.sh` (removes site-ref, src, dev, cpu, f32 on f201; keeps bf16 and out). Close ledger
   entry #8504 (`ttp machines change close 8504`); close #8502 and add one entry for the kept folder (bf16 dump and
   out, undo `ssh f201 rm -rf /home/smarton/fasth3-f201/t1609`, expires 2026-12-16).
5. `ttp obligation receipt o639 "<commit, table path>"`; result.json `done`, `no_push`, cells block0, block24, block30,
   block38, bf16-curve.

## 04:15 EST 12-09 (run 6149): the bf16 curve is in; the task is done

- Job `replay1609` on f201 ended rc 0 (03:59 EST). `fetch1609.sh` fetched `curve-rows.json` and `fwd16.json`; the
  curve is in `../t1577/blocks-table.md` (section "The authors' bf16 forward 0 beside the device"), the reading in
  `reading.md` (section "The bf16 curve"), rows in `results/`. Commits 930f89e660fd and the one after it.
- Curve, video rows, % off float32, device / bf16: block 0 2.14 / 0.67, 16 1.99 / 0.82, 24 5.09 / 1.50, 30 20.74 / 6.90,
  38 39.24 / 18.49, 46 20.06 / 8.93; final velocity 9.60 / 4.16. The f201 bf16 run equals blx04's bf16 run of task
  1517 exactly. Expectation: held at blocks 24 and 30, not at 38 (the device is 3.0-3.5x bf16 at blocks 24-30, 2.0-2.3x
  from block 36 on).
- f201: `clean1609.sh` ran (site-ref, src, dev, cpu, f32 removed; bf16 dump 17 G and out kept; no process left).
  Ledger: #8502 and #8504 closed; #8530 holds the kept folder (undo `ssh f201 rm -rf /home/smarton/fasth3-f201/t1609`,
  ends 2026-12-16).
- Nothing is left to do in this task. No device job, no speed number.
