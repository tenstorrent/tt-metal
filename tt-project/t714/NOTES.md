# t714 notes (FastH3 #714, user #796): why the 10Eros H3 denoise preamble's host steps are 10x slower on some requests

Run 2772, 2026-11-20 08:35 PST. Step 1 only (CPU, no device job, no code change; stopped on the coordinator's
08:33 PST budget note).

## Finding

No background thread of ours is alive in the preamble: the h3_yuv_finish pool and the yuv_d2h pool take
`.result()` on every future inside the decode, `utils/progress.py` and `utils/watchdog.py` only sleep on
events, and the t701 driver and `MiniMaxH3Pipeline.__call__` start none.

The slow state is torch's own thread team. Every preamble builder is a chain of small torch ops, and each op
over 32768 elements opens an OpenMP region on torch's default team (32 threads, one per physical core). A
region ends when its slowest thread ends, so when any of the 32 is behind another busy thread the op costs
about 5-6 ms instead of about 0.03 ms. The blx06 stamps are whole multiples of that: build_slot_routing
5.59-5.65 ms (1 region; 21 of 24 requests), `_row_indices` 24.5 ms (5 calls), adaln_indices 15-21 ms (3 ops),
tilerow_remap 21-26 ms.

Reproduced on blx04 with other tenants' load at 55 of 64 (`sweep.py`, the pure-torch builders once each in the
preamble's order, 7 passes 0.5 s apart):

    threads 32: sum ms min 103.1 med 240.6 max 290.7 | bsr 8.62 brt 92.54 prt 55.19 adi 22.68 trm 23.58 cast5 30.36
    threads 16: sum ms min  25.9 med  33.4 max  68.9 | bsr 3.09 brt  8.75 prt 16.70 adi  2.21 trm  0.63 cast5  0.17
    threads  8: sum ms min  26.3 med  32.1 max  45.6 | bsr 0.45 brt  8.51 prt 19.73 adi  0.33 trm  0.62 cast5  0.15
    threads  4: sum ms min  45.9 med  52.8 max  63.2
    threads  2: sum ms min  73.7 med  96.7 max 108.5
    threads  1: sum ms min 119.7 med 167.6 max 182.4
    threads 32: sum ms min 148.4 med 188.2 max 221.0   (again, last)

`omp_probe.py`: one `torch.full((73728,))` costs 5.98-6.02 ms on the 32-thread team, back to back, and
0.01-0.06 ms on 1 thread.

So the trigger is CPU competition and the cause we control is our thread count. Whether other tenants loaded
blx06 during jobs 781 and 794 is unknown: blx06 keeps no load history (no sar or atop) and
`ttp machines activity blx06` has no entry in either window. sulphur's worker pins itself to 32 CPUs (one per
core, `reexec_pinned` in ltx_server/worker.py) and never sets torch's thread count, so it runs 32 torch
threads on 32 CPUs, the sensitive case.

## Likely saving

blx06 job 781 (every request rebuilds, as about 96% of sulphur's do): mean preamble 0.26 s over 11 requests,
fast floor 0.147 s. At 8 threads the builders cost about 0.03 s against 0.012 s in the fast state, so the
expected saving is about 0.09 s per clip, up to 0.2 s on a slow request. Not measured on a device.

## Not done

The fix and its device job (see the `continue:` follow-up in run 2772's result.json): cap torch at 8 threads
for `MiniMaxH3Pipeline.__call__`, as the VAE decode already does for itself (`_DECODE_TORCH_THREADS = 8`).

Repro: `cd <a worktree at ltx-rt> && PYTHONPATH=$PWD /home/smarton/fasth3/tt-metal/python_env/bin/python
/home/smarton/fasth3/tt-metal/tt-project/t714/sweep.py /home/smarton/models/minimax-h3/transformer/config.json 32,8,32`
