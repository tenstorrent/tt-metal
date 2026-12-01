#!/usr/bin/env python3
"""t1091: the host blend path of the H3 video decode alone, on synthetic clips of the real shapes.

Runs the tree's own StreamingClipAssembly and host_buffers pool, 5 decodes in one process, and prints
for each decode the seconds and the page faults (resource.getrusage, whole process). No device, no ttnn.

  --consumer none    what our own drivers pass: the runs are dropped
  --consumer copy    what sulphur's server passes (ltx_server/h3_stream.py StreamedEncode.feed):
                     each run copied with frames.copy(), queued for a writer thread, freed when written
  --consumer pooled  the same, the copy taken from the tree's pool (host_buffers.empty_uint8 + np.copyto)
  --consumer hold    the same, no copy: the writer holds the view until it is written
  --thp off          huge pages off for this process only (prctl PR_SET_THP_DISABLE), before any large allocation

Run through tt-project/harness/bin/fasth3-cpu with PYTHONPATH at the tree under test.
"""
import argparse
import ctypes
import hashlib
import json
import os
import queue
import resource
import sys
import threading
import time

ap = argparse.ArgumentParser()
ap.add_argument("--chunks", type=int, default=14, help="decoded clips a decode: 14 for the 10 s clip, 6 for 4 s")
ap.add_argument("--consumer", choices=("none", "copy", "pooled", "hold"), default="none")
ap.add_argument("--thp", choices=("host", "off"), default="host")
ap.add_argument("--decodes", type=int, default=5)
ap.add_argument("--wave-ms", type=float, default=80.0, help="pause between clips, as the device hands them out")
ap.add_argument("--write-ms", type=float, default=40.0, help="time the writer holds a run (the pipe to ffmpeg)")
ap.add_argument("--gap-s", type=float, default=2.0, help="pause between decodes (the next clip's denoise)")
args = ap.parse_args()

if args.thp == "off":
    PR_SET_THP_DISABLE = 41
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) != 0:
        sys.exit(f"prctl(PR_SET_THP_DISABLE): errno {ctypes.get_errno()}")

import numpy as np  # noqa: E402

from models.tt_dit.models.vae.minimax_h3.temporal_minimax_h3 import StreamingClipAssembly  # noqa: E402
from models.tt_dit.utils import host_buffers  # noqa: E402

H, W = 768, 1344
CLIP_FRAMES, CHUNK_FRAMES, PRE_PADDING, TOKEN_DROP, OVERLAP, CLIP_LENGTH = 28, 20, 3, 3, 5, 17
canvas_shape = (CLIP_FRAMES, H * 3 // 2, W)
out_shape = (args.chunks * CLIP_LENGTH + OVERLAP, H * 3 // 2, W)

# Three source clips, written once: a decode copies them into pooled canvases, as the readback does.
rng = np.random.default_rng(1091)
sources = [rng.integers(0, 256, size=canvas_shape, dtype=np.uint8) for _ in range(3)]

END = object()
dev_null = os.open("/dev/null", os.O_WRONLY)


def faults():
    u = resource.getrusage(resource.RUSAGE_SELF)
    return u.ru_minflt, u.ru_majflt, u.ru_stime


def thp_kb():
    with open("/proc/self/smaps_rollup") as f:
        for line in f:
            if line.startswith("AnonHugePages:"):
                return int(line.split()[1])
    return -1


def decode(index: int) -> dict:
    q: queue.Queue = queue.Queue()
    seen = hashlib.sha256()
    spent = {"consumer": 0.0}

    def write():
        while True:
            frames = q.get()
            if frames is END:
                return
            seen.update(frames)
            os.write(dev_null, memoryview(frames).cast("B")[:65536])
            time.sleep(args.write_ms / 1000.0)
            del frames

    def feed(frames):
        t = time.perf_counter()
        if args.consumer == "copy":
            frames = frames.copy()
        elif args.consumer == "pooled":
            kept = host_buffers.empty_uint8(frames.shape)
            np.copyto(kept, frames)
            frames = kept
        if args.consumer != "none":
            q.put(frames)
        spent["consumer"] += time.perf_counter() - t

    writer = threading.Thread(target=write, name="t1091-writer")
    writer.start()
    host_buffers.reserve(out_shape)  # the pipeline reserves the output before the denoise
    time.sleep(args.gap_s)
    load = os.getloadavg()[0]
    minflt0, majflt0, sys0 = faults()
    started = time.perf_counter()
    stream = StreamingClipAssembly(
        args.chunks,
        chunk_num_frames=CHUNK_FRAMES,
        frame_pre_padding=PRE_PADDING,
        token_drop=TOKEN_DROP,
        frame_overlap=OVERLAP,
        trim=0,
        on_frames=feed,
    )
    try:
        for k in range(args.chunks):
            canvas = host_buffers.empty_uint8(canvas_shape)
            np.copyto(canvas, sources[(index + k) % len(sources)])
            canvas[0, 0, 0] = (index * 31 + k) % 256  # every decode's frames differ
            stream.add(canvas)
            del canvas
            time.sleep(args.wave_ms / 1000.0)
        mark = time.perf_counter()
        out = stream.result()
    finally:
        stream.close()
    ended = time.perf_counter()
    minflt1, majflt1, sys1 = faults()
    q.put(END)
    writer.join()
    return {
        "decode": index,
        "blend_s": round(ended - mark, 4),
        "consumer_s": round(spent["consumer"], 4),
        "decode_s": round(ended - started, 4),
        "minflt": minflt1 - minflt0,
        "majflt": majflt1 - majflt0,
        "system_s": round(sys1 - sys0, 3),
        "thp_mb": thp_kb() // 1024,
        "load1": round(load, 1),
        "out_sha": hashlib.sha256(out).hexdigest()[:16],
        "seen_sha": seen.hexdigest()[:16] if args.consumer != "none" else None,
    }


head = {"chunks": args.chunks, "frames": out_shape[0], "out_mb": round(np.prod(out_shape) / 2**20, 1)}
print("RUN", json.dumps({**vars(args), **head}), flush=True)
for i in range(args.decodes):
    print("DECODE", json.dumps(decode(i)), flush=True)
