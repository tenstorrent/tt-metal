#!/usr/bin/env python3
"""t864: time the H3 VAE decode's host-side clip joining with no device (after t851/blend_bench.py).

Loads one `temporal_minimax_h3.py` source file (the base commit's or the new one) and the tree's
`host_buffers.py` by path, and joins made-up planar YUV chunks shaped like a served 1344x768 clip.
Per call: wall time, CPU time, page faults, involuntary context switches.

Usage: join_bench.py <temporal source> <host_buffers.py> <chunks> <calls> <batch|stream> [pause s]
  chunks: 9 = 6 s clip, 14 = 10 s clip
  batch: assemble_clip_parts (H3_VAE_ASSEMBLE_BESIDE_DECODE=0). stream: StreamingClipAssembly (default).
The clip buffer is dropped before the next call, as the served worker does. Threads are 4, not 8
(fasth3-cpu rule).
"""
import hashlib
import importlib.util
import resource
import sys
import time

import numpy as np

source_path, buffers_path, chunks, calls, path = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
pause = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0

spec = importlib.util.spec_from_file_location("host_buffers", buffers_path)
host_buffers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(host_buffers)

text = open(source_path).read()
line = "from ....utils.host_buffers import empty_uint8\n"
assert line in text
text = text.replace(line, "").replace("from __future__ import annotations\n", "")
capped = text.replace("min(8, len(jobs))", "min(4, len(jobs))").replace("max_workers=8", "max_workers=4")
assert capped != text, "no thread count to cap"
ns = {"empty_uint8": host_buffers.empty_uint8, "__name__": "temporal_under_test"}
exec(compile(capped, source_path, "exec"), ns)

# One decoded chunk: 28 frames of planar yuv420 at 1344x768, as the readback hands them over.
FRAMES, CHUNK_FRAMES, PRE_PAD, OVERLAP = 28, 20, 3, 5
rng = np.random.default_rng(0)
clips = [rng.integers(0, 256, size=(FRAMES, 768 * 3 // 2, 1344), dtype=np.uint8) for _ in range(3)]


def run_batch():
    parts, overlap = [], None
    for i in range(chunks):
        part, tail = ns["split_clip"](clips[i % 3], CHUNK_FRAMES, PRE_PAD, 3)
        parts.append((part, overlap))
        overlap = tail
    parts.append((overlap, None))
    return ns["assemble_clip_parts"](parts, OVERLAP)


def run_stream():
    stream = ns["StreamingClipAssembly"](
        chunks,
        chunk_num_frames=CHUNK_FRAMES,
        frame_pre_padding=PRE_PAD,
        token_drop=3,
        frame_overlap=OVERLAP,
        trim=0,
        on_frames=lambda frames: None,
    )
    try:
        for i in range(chunks):
            stream.add(clips[i % 3])
        return stream.result()
    finally:
        stream.close()


def usage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime, r.ru_stime, r.ru_minflt + r.ru_majflt, r.ru_nivcsw


run = run_stream if path == "stream" else run_batch
print(f"source {source_path} path {path} chunks {chunks} load {open('/proc/loadavg').read().split()[0]}")
print("call wall_s user_s sys_s faults invol_switches out_mb sha256")
for i in range(calls):
    u0, s0, f0, c0 = usage()
    t0 = time.perf_counter()
    out = run()
    wall = time.perf_counter() - t0
    u1, s1, f1, c1 = usage()
    digest = hashlib.sha256(out).hexdigest()[:16]
    print(f"{i} {wall:.3f} {u1 - u0:.3f} {s1 - s0:.3f} {f1 - f0} {c1 - c0} {out.nbytes >> 20} {digest}", flush=True)
    del out
    time.sleep(pause)
