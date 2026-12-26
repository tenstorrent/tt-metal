"""Prefill: timeline of a layer's trace, program by program, from the device profiler; nothing in the kernels is changed for it.
  TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR=work/ptime python -m ...tests.test_p_time layer:T:text ...      (tools/djob.sh)
  python -m ...tests.test_p_time read file.csv layer:T:text ...   (host; the cases in the order in which they ran)
Each case is tests/test_p_layer.py as it is (from gate x values on), all under one mesh. The table is of the last replay of the trace."""
import contextlib, os, sys
import numpy as np

EDGE = ["shuffle out", "boundary", "shuffle in"]
MLP = ["matmul 1", "glue 1", "shuffle 1", "glue 2", "experts", "sums to bf16", "tilize", "shuffle 2", "add parts", "matmul 2", "matmul 3", "glue 5"]


def names(T):
    return ["o_proj", "o_proj to bf16", *EDGE, *["park"] * (T > 1024), *MLP, *["unpark"] * (T > 1024), *EDGE]


def run(cases):
    from models.autoports.tencent_hy4_1_flash.tests import test_p_layer
    from models.autoports.tencent_hy4_1_flash.tools.probes import common

    rc, real = 0, common.mesh
    with real("FABRIC_1D_RING", trace=40_000_000) as m:
        common.mesh = contextlib.contextmanager(lambda *a, **k: (yield m))
        for c in cases:
            layer, T, text = c.split(":")
            print("RES ==== case", c, flush=True)
            try:
                test_p_layer.main(int(layer), int(T), text, 1)
            except SystemExit as e:
                rc |= int(e.code or 0)
    log = os.environ.get("TT_METAL_PROFILER_DIR", "") + "/.logs/profile_log_device.csv"  # written when the mesh closes
    if os.path.exists(log):
        read(log, cases)
    print("RES ALL", "FAIL" if rc else "PASS", flush=True)
    sys.exit(rc)


def read(path, cases):
    f = open(path)
    mhz = float(f.readline().split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    f.readline()
    ev = {}  # trace -> (chip, replay, program; the id has the chip in its low 10 bits) -> (core, risc) -> [start, end]
    for l in f:
        v = l.split(",")
        if len(v) < 12 or not v[9].strip() or not v[10].endswith("KERNEL"):
            continue
        z = ev.setdefault(int(v[8]), {}).setdefault((int(v[0]), int(v[9]), int(v[7]) // 1024), {}).setdefault((int(v[1]), int(v[2]), v[3]), [0, 0])
        z[v[11] == "ZONE_END"] = int(v[5])
    assert len(ev) == len(cases), (sorted(ev), cases)
    for c, t in zip(cases, sorted(ev)):
        table(c, ev[t], mhz)


def table(case, ev, mhz):
    """the slowest chip and, per program, its cores' first start, last end and the end of the median core"""
    layer, T, text = case.split(":")
    chips, last = sorted({k[0] for k in ev}), max(k[1] for k in ev)
    ids = sorted({k[2] for k in ev if k[1] == last})
    label = names(int(T))
    assert len(ids) == len(label), (len(ids), len(label))
    t = np.zeros((len(chips), len(ids), 5))
    who = {}
    for a, c in enumerate(chips):
        for b, i in enumerate(ids):
            z = ev[c, last, i]
            cores = {}
            for (x, y, risc), (s, e) in z.items():
                o = cores.setdefault((x, y), [s, e, risc])
                if e > o[1]:
                    o[1:] = e, risc
                o[0] = min(o[0], s)
            ends = {k: v[1] for k, v in cores.items()}
            slow = max(ends, key=ends.get)
            own = [e - s for s, e, _ in cores.values()]
            t[a, b] = min(v[0] for v in cores.values()), ends[slow], np.median(list(ends.values())), max(own), len(cores)
            who[a, b] = slow, cores[slow][2]
    base = t[:, :1, :1]
    t[:, :, :3] -= base
    t[:, :, :4] /= mhz
    c = int(np.argmax(t[:, -1, 1]))
    print(f"RES {case}: replay {last}, chip {chips[c]} of {len(chips)} (ends of the chips {', '.join(f'{v:.0f}' for v in t[:, -1, 1])} us)")
    print(f"RES {'program':16s} {'start':>7s} {'end':>7s} {'time':>7s} {'median end':>10s} {'gap before':>10s}  slowest core")
    for b, n in enumerate(label):
        s, e, md, _, k = t[c, b]
        print(f"RES {n:16s} {s:7.0f} {e:7.0f} {e - s:7.0f} {md - s:10.0f} {s - (t[c, b - 1, 1] if b else s):10.1f}  {who[c, b][0]} {who[c, b][1]}, {k:.0f} cores")
    print(f"RES sum of times {(t[c, :, 1] - t[c, :, 0]).sum():.0f}, of gaps {(t[c, 1:, 0] - t[c, :-1, 1]).sum():.0f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "read":
        read(a[1], a[2:])
    else:
        run(a)
