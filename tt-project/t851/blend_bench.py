#!/usr/bin/env python3
"""t851: time the H3 VAE decode's host-side clip assembly (the `blend` phase) with no device.

Runs the served tree's own `assemble_clip_parts` and `host_buffers` (read from the files, nothing
there is changed or imported as a package) on made-up planar YUV chunks shaped like a served clip,
and prints per call: wall time, CPU time, page faults and involuntary context switches. That tells
fresh-memory cost (many faults, system time) from CPU contention (wall far above CPU time).

Usage: blend_bench.py <tt-metal tree> <chunks> <calls> <release|hold> [pause s] [served|scratch]
  chunks: 9 = 6 s clip (252 units), 14 = 10 s clip (392 units)
  release: the clip buffer is dropped before the next call, as the served worker does after handback
  hold: the last two clip buffers stay referenced, as a test that keeps its results does
  served: the tree's assemble_clip_parts as it is. scratch: the same float32 seam arithmetic, but
  written through two scratch frames each worker thread keeps (threads kept too), so a call maps
  no new memory; its output is checked equal to the served function's on the first call.
Threads are 4, not the served 8 (fasth3-cpu rule).
"""
import ast
import importlib.util
import os
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

tree, chunks, calls, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
pause = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
variant = sys.argv[6] if len(sys.argv) > 6 else "served"

spec = importlib.util.spec_from_file_location("host_buffers", f"{tree}/models/tt_dit/utils/host_buffers.py")
host_buffers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(host_buffers)

source = open(f"{tree}/models/tt_dit/models/vae/minimax_h3/vae_minimax_h3.py").read()
wanted = {"clip_num_frames", "clip_frames", "blend_clip_frames", "assemble_clip_parts"}
module = ast.parse(source)
module.body = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
assert {node.name for node in module.body} == wanted
text = ast.unparse(module)
assert "min(8, len(jobs))" in text
text = text.replace("min(8, len(jobs))", "min(4, len(jobs))")
ns = {"np": np, "ThreadPoolExecutor": ThreadPoolExecutor, "empty_uint8": host_buffers.empty_uint8}
exec(compile(text, "served_vae_functions", "exec"), ns)
assemble_clip_parts = ns["assemble_clip_parts"]

import threading

_pool = ThreadPoolExecutor(max_workers=4)
_local = threading.local()


def _write_scratch(out, start, segment, previous, frame_overlap):
    frames = segment.shape[0]
    slab = out[start : start + frames]
    extent = 0 if previous is None else min(previous.shape[0], frames, frame_overlap)
    if extent:
        if getattr(_local, "shape", None) != segment.shape[1:]:
            _local.a = np.zeros(segment.shape[1:], dtype=np.float32)
            _local.b = np.zeros(segment.shape[1:], dtype=np.float32)
            _local.shape = segment.shape[1:]
        a, b = _local.a, _local.b
        positions = np.arange(extent, dtype=np.float32)
        fade_out, fade_in = 1.0 - positions / extent, positions / extent
        tail = previous[-extent:]
        for k in range(extent):
            np.multiply(tail[k], fade_out[k], out=a)
            np.multiply(segment[k], fade_in[k], out=b)
            np.add(a, b, out=a)
            np.rint(a, out=a)
            np.clip(a, 0, 255, out=a)
            slab[k] = a
    np.copyto(slab[extent:], segment[extent:])


def assemble_scratch(parts, frame_overlap):
    total = sum(segment.shape[0] for segment, _ in parts)
    out = host_buffers.empty_uint8((total, *parts[0][0].shape[1:]))
    jobs, start = [], 0
    for segment, previous in parts:
        jobs.append(_pool.submit(_write_scratch, out, start, segment, previous, frame_overlap))
        start += segment.shape[0]
    for job in jobs:
        job.result()
    return out

# One decoded chunk: 28 frames of planar yuv420 at 1344x768, as the readback hands them over.
FRAMES, CHUNK_FRAMES, PRE_PAD, OVERLAP = 28, 20, 3, 5
clip = np.empty((FRAMES, 768 * 3 // 2, 1344), dtype=np.uint8)
clip[:] = (np.arange(clip.shape[2], dtype=np.uint32) % 251).astype(np.uint8)
clip += (np.arange(FRAMES, dtype=np.uint32) * 7 % 256).astype(np.uint8).reshape(-1, 1, 1)  # frames differ
parts, overlap = [], None
for _ in range(chunks):
    parts.append((clip[:CHUNK_FRAMES][PRE_PAD:], overlap))
    overlap = clip[CHUNK_FRAMES:FRAMES][PRE_PAD:]
parts.append((overlap, None))


def usage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime, r.ru_stime, r.ru_minflt, r.ru_nivcsw


def meminfo():
    out = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        if k in ("MemFree", "Cached", "AnonHugePages"):
            out[k] = int(v.split()[0]) // 1024
    return out


if variant == "scratch":
    same = np.array_equal(assemble_scratch(parts, OVERLAP), assemble_clip_parts(parts, OVERLAP))
    print(f"scratch output equal to the served function's: {same}")
    assert same
    time.sleep(pause)
run = assemble_scratch if variant == "scratch" else assemble_clip_parts
print(
    f"variant {variant} malloc_env {os.environ.get('MALLOC_MMAP_THRESHOLD_', '-')}/{os.environ.get('MALLOC_TRIM_THRESHOLD_', '-')} "
    f"mode {mode} chunks {chunks} pool_mb {os.environ.get('TT_DIT_HOST_BUFFER_POOL_MB', '3072')} "
    f"spares {os.environ.get('TT_DIT_HOST_BUFFER_SPARES', '1')} "
    f"numpy_hugepage {os.environ.get('NUMPY_MADVISE_HUGEPAGE', 'default')} "
    f"load {open('/proc/loadavg').read().split()[0]} meminfo_mb {meminfo()}"
)
print("call wall_s user_s sys_s faults invol_switches out_mb")
held = []
for i in range(calls):
    u0, s0, f0, c0 = usage()
    t0 = time.perf_counter()
    out = run(parts, OVERLAP)
    wall = time.perf_counter() - t0
    u1, s1, f1, c1 = usage()
    print(f"{i} {wall:.3f} {u1 - u0:.3f} {s1 - s0:.3f} {f1 - f0} {c1 - c0} {out.nbytes >> 20}", flush=True)
    if mode == "hold":
        held.append(out)
        del held[:-2]
    del out
    time.sleep(pause)
