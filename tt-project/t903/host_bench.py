"""t903 host bench: one decode's readback memory, as cpu() takes it (a new zeroed block per shard and wave, freed
when the wave's host half ends) against kept blocks. Models only the host memory: the device copy is a memcpy.

    host_bench.py <old|new> <waves: 8 at 6 s, 13 at 10 s> <decodes>
Prints one JSON line per decode: wall s, minor faults, system s, load1. Run through fasth3-cpu (4 threads)."""
import ctypes
import json
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor

arm, waves, decodes = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
SHARDS, BYTES = 96, 49 * 2**20 // 96  # 32 chips x 3 planes; 390 MB over a 6 s decode's 8 waves
libc = ctypes.CDLL("libc.so.6")
libc.malloc.restype = ctypes.c_void_p
libc.malloc.argtypes = [ctypes.c_size_t]
libc.memset.argtypes = libc.memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
libc.memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
libc.free.argtypes = [ctypes.c_void_p]
source = ctypes.create_string_buffer(b"\x01" * BYTES)
pool = ThreadPoolExecutor(4)
kept: list[list[int]] = []


def read(block):
    libc.memcpy(block, source, BYTES)


def new_block(_):
    block = libc.malloc(BYTES)
    libc.memset(block, 0, BYTES)  # std::vector's zero fill
    read(block)
    return block


def decode():
    live = []
    for _ in range(waves):
        if arm == "old":
            live.append(list(pool.map(new_block, range(SHARDS))))
        else:
            blocks = kept.pop() if kept else list(pool.map(new_block, range(SHARDS)))
            list(pool.map(read, blocks))
            live.append(blocks)
        if len(live) > 1:  # two reads in flight, as the decode keeps them
            done = live.pop(0)
            kept.append(done) if arm == "new" else list(pool.map(libc.free, done))
    for done in live:
        kept.append(done) if arm == "new" else list(pool.map(libc.free, done))


for n in range(decodes):
    before, t0 = resource.getrusage(resource.RUSAGE_SELF), time.perf_counter()
    decode()
    wall, after = time.perf_counter() - t0, resource.getrusage(resource.RUSAGE_SELF)
    print(
        json.dumps(
            {
                "arm": arm,
                "waves": waves,
                "decode": n,
                "wall_s": round(wall, 4),
                "minflt": after.ru_minflt - before.ru_minflt,
                "system_s": round(after.ru_stime - before.ru_stime, 4),
                "load1": float(open("/proc/loadavg").read().split()[0]),
            }
        ),
        flush=True,
    )
