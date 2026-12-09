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
