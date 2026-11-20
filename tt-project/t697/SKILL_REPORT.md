tt-profiler skill report (FastH3 #697, first device run)

Tested: skills branch smartonTT/tt-profiler-streaming-profiler (SKILL.md and references/capture.md, read 19:36 PST 11-19, unchanged at 21:00 PST). Box blx06, 32-chip Blackhole Galaxy, 4x8 ring mesh, tt-metal ltx-rt e0812fb0b0d, broker job 647, a 10-op test (5 matmul + add pairs). The full 10Eros profile is queued behind it.

Verdict: every streaming command works as written. The skill is enough to capture, but not to answer "which op is slow": it does not say how to get op names.

Commands
1. `ls tt_metal/api/tt-metalium/experimental/streaming_profiler.hpp tt_metal/tools/profiler/STREAMING_PROFILER.md`: worked as written.
2. "A Tracy-enabled build": the skill gives no command. `./build_metal.sh --enable-ccache` produced one (ENABLE_TRACY is ON by default).
3. `TT_METAL_STREAMING_PROFILER=1 <program>`: worked as written. No files, as the skill says; the log shows "[streaming profiler] active on 32 device(s)".
4. `TT_METAL_STREAMING_PROFILER_OPS_CSV=<path>` and `_ZONE_CSV=<path>`: worked as written. Ops CSV 320 rows (32 chips x 10 ops); zone CSV 332,958 rows, 34 MB, 0 dropped bytes.
5. `TT_METAL_STREAMING_PROFILER_TRACY=1 <program>`: worked, with a change to run without a GUI: first start `./build/tools/profiler/bin/tracy-capture -o run.tracy -f -p <port>`, then run the program with `TRACY_PORT=<port>`.
6. `./build/tools/profiler/bin/tracy-capture -o run.tracy`: the binary is at that path; worked with `-f -p <port>` added. The skill lists it only under the device profiler.

Wrong or missing
- Op names. The CSVs carry only GLOBAL CALL COUNT. Recipe that worked: add `TTNN_OP_PROFILER=1`, capture with tracy-capture, run `./build/tools/profiler/bin/tracy-csvexport -m -s ";" run.tracy` and read the `TT_DNN_DEVICE_OP` messages. Their last number is (GLOBAL CALL COUNT << 10) + DEVICE ID. All 320 rows matched.
- `python -m tracy` sets TT_METAL_DEVICE_PROFILER=1 by default (tools/tracy/__main__.py:390), which is fatal next to the streaming switch. The skill should say so. `--no-device` should avoid it; not tested.
- references/op-report.md and csv-format.md describe the device profiler only. The streaming ops CSV (19 columns, ns per chip and per RISC) is not described; the streaming zone CSV has 17 columns (adds logical_x, logical_y), not 15.
- Volume: the zone CSV is about 1,000 rows per op per chip. The skill warns about volume only for the device profiler. On a full model, write the ops CSV only.
- The first run with the switch compiles every kernel again (`-DPROFILE_STREAMING`): 78 compiles for this 10-op test. Not stated.
- When the CSVs are written is not stated (ours were complete after the mesh closed).
- STREAMING_PROFILER.md is only a Tracy GUI primer. The options are in STREAMING_PROFILER_DETAILED.md section 1; `_SYNC_EVENTS` and `_SYNC_CHECK` from there are not in the skill.
- Too few idle Ethernet cores is a TT_FATAL at bring-up (DETAILED.md line 148). The skill names the requirement, not the failure. Not hit on this box.
- Examples use `./your_program`. A pytest line would help: `TT_METAL_STREAMING_PROFILER=1 TT_METAL_STREAMING_PROFILER_OPS_CSV=ops.csv pytest <test id>`.

Not tested yet: the profiler on the full 10Eros pipeline and its overhead. That run is next in the blx06 queue; I will add its result.

## Part 2 (2026-11-20, full 10Eros H3 pipeline, blx06, 32 chips)

- `TT_METAL_STREAMING_PROFILER=1` with `_OPS_CSV` ran the full pipeline (about 37,000 programs) with about 0-1%
  overhead on a steady clip (11.16 s against 10.99-11.23 s without it) and the same output video (same sha256).
- The ops CSV was empty in 2 of 2 jobs (blx06 683, 695): after the test passed the process never exited, and the
  broker ended it as hung 5 min later. The CSV is written only at teardown, so nothing was saved. The 10-op smoke
  run on the same mesh wrote its CSV. Cause not yet known (slow drain or deadlock in the profiler teardown);
  job 702 reruns it with a thread watch and about 1000 s for the teardown.
- The op-name join through Tracy (`TTNN_OP_PROFILER=1`, tracy-capture, `tracy-csvexport -m`) worked on the full run.

## Part 3 (2026-11-20, job 702 and the coverage check, FastH3 #700): final verdict

Job 702 (blx06, same full 10Eros run, 1000 s allowed for teardown): exit 0, ops CSV 943,232 rows (97 MB).

- Teardown took 474 s. The test passed at 00:00:08 PST and the CSV appeared at about 00:08:00 PST, written in one
  go (0 bytes at +450 s, 97 MB at +480 s). Jobs 683 and 695 were not deadlocked: the broker ended them as hung
  5 min into the same drain. Capture size: 380,414,243 frames, 62,988 MB from 32 devices, about 37,000 ops.
- Missed frames. One warning at teardown: `consumer "ops-csv" missed 28056912768 bytes of frames`, 44.5% of the
  capture. The CSV has no marker for it. The loss fell on the first (warm) clip: of its 24,243 ops, 5,832 are on
  no device and 5,370 on only some (46% not complete). The second (steady) clip is complete: 12,576 ops on all 32
  devices.
- The join with op names worked for every row of the steady clip (32 op names).
- Summed per-op kernel time matches the wall time of a device-bound stage within 0.5% (denoise step: 2.237 s
  against 2.246 s), so the durations are usable as they are.

Final verdict: the skill's streaming commands all work as written, on a 10-op test and on the full 32-chip
pipeline, with 0-1% overhead and the same output. The skill is enough to capture. It is not enough to get a
trustworthy per-op answer on a full model; it needs these caveats:

1. Op names are not in the CSVs. Give the recipe (Part 1: `TTNN_OP_PROFILER=1`, tracy-capture,
   `tracy-csvexport -m`, id = (GLOBAL CALL COUNT << 10) + DEVICE ID).
2. The ops CSV is written only at teardown, and teardown is slow on a big capture: 474 s for 63 GB of frames
   (about 13 s per 1,000 ops on 32 chips). Say so, and say that a job runner's hang timeout must allow for it,
   or everything is lost.
3. Frames can be missed without a row-level sign. Tell the reader to look for the `missed ... bytes of frames`
   warning and to check that every call count appears on every device before using sums. Here the early part of
   the run lost data and the last clip did not, so profile only the steady clip, or put it last.
4. Say what the columns mean. `DEVICE KERNEL DURATION [ns]` and the per-RISC columns are spans from the first
   kernel start to the last kernel end on a chip, not busy time. An op that waits on another chip (all-gather,
   ring attention) includes that wait, so the CSV cannot split compute from link wait, and two neighbouring ops
   can trade time between chips (here ring attention and the next all-gather, correlation -0.997 over chips).
5. Rows with EXECUTION=1 (53,987 here) are a second kernel run under the same call count; add them to the op.
6. From Part 1, still open: `python -m tracy` sets the device profiler switch, which is fatal next to the
   streaming switch; the first run recompiles every kernel; the zone CSV is about 1,000 rows per op per chip; the
   streaming CSV columns are not described.

Analysis scripts: tt-project/t697/names700.py (op names from the Tracy messages), profile700.py (coverage,
per-stage and top ops), breakdown700.py (per program).
