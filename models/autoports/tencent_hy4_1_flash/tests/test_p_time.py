"""Prefill: timeline of a layer's trace, program by program, from the device profiler; nothing in the kernels is changed for it.
  TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR=work/ptime python -m ...tests.test_p_time layer:T:text ...      (tools/djob.sh)
  python -m ...tests.test_p_time read file.csv layer:T:text ...   (host; the cases in the order in which they ran)
  TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT=2000 (and the two above) python -m ...tests.test_p_time chain T text     (tools/djob.sh)
  python -m ...tests.test_p_time readchain file.csv file.json T      (host)
chain: layers 0-5 with their attentions (tests/test_p_chain.py), time by kind of layer and program, and from it the time of 42 layers
(layer 0 is the dense one; the last layer only writes its state and is not counted).
Each case is tests/test_p_layer.py as it is (from gate x values on), all under one mesh. The table is of the last replay of the trace."""
import contextlib, os, sys
import numpy as np

SPARSE = ("keys and state", "scores", "lists", "choice", "sparse attention", "parts", "sum of parts")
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


def chain(T, text):
    import json
    from models.autoports.tencent_hy4_1_flash.tests import test_p_chain
    from models.autoports.tencent_hy4_1_flash.tt.prefill import chain as C

    d, real = os.environ["TT_METAL_PROFILER_DIR"], C.Chain.trace

    def trace(self):
        json.dump([(l, n) for l, n, _, _ in self.progs], open(d + "/chain.json", "w"))
        real(self)

    C.Chain.trace, rc = trace, 0
    try:
        test_p_chain.main(0, 5, T, text)
    except SystemExit as e:
        rc = int(e.code or 0)
    readchain(d + "/.logs/profile_log_device.csv", d + "/chain.json", T)
    sys.exit(rc)


def readchain(path, names_, T):
    """each program's time is from the first core's start to the first core's start of the next, so the parts add up to the whole"""
    import json
    from models.autoports.tencent_hy4_1_flash.tools.prefill_floor import parts as floors
    from models.autoports.tencent_hy4_1_flash.tt.weights import layout as L

    lab = [tuple(x) for x in json.load(open(names_))]
    f = open(path)
    mhz = float(f.readline().split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    f.readline()
    ev = {}  # (chip, replay, program) -> [start, end]
    for l in f:
        v = l.split(",")
        if len(v) < 12 or not v[9].strip() or not v[10].endswith("KERNEL"):
            continue
        z, t = ev.setdefault((int(v[0]), int(v[9]), int(v[7]) // 1024), [1 << 62, 0]), int(v[5])
        z[0], z[1] = min(z[0], t), max(z[1], t)
    chips, replay = sorted({k[0] for k in ev}), max(k[1] for k in ev)
    ids = sorted({k[2] for k in ev if k[1] == replay})
    assert len(ids) == len(lab), (len(ids), len(lab))
    t = np.array([[ev[c, replay, i] for i in ids] for c in chips]).astype(float) / mhz
    t -= t[:, :1, :1]
    c = int(np.argmax(t[:, -1, 1]))
    span, busy = np.r_[np.diff(t[c, :, 0]), t[c, -1, 1] - t[c, -1, 0]], t[c, :, 1] - t[c, :, 0]
    print(f"RES replay {replay}, chip {chips[c]}: {t[c, -1, 1] / 1e3:.2f} ms for {len(ids)} programs, gaps {(span - busy).sum():.0f} us (ends of the chips {(t[:, -1, 1] / 1e3).round(2).tolist()} ms)")
    kind, parts, part, seen = {}, {}, "start", {}
    for b, (l, n) in enumerate(lab):
        if n.startswith("engram"):
            part = "engram"
        elif part == "engram" and n not in ("boundary", "shuffle in"):
            part = None
        elif part == "start" and n == "attention matmul":
            part = None
        # programs in front of a layer carry the number of the layer before
        k = part or ("dense" if l == 0 else "sparse" if l in L.DSA else "sliding")
        i = seen[k, l, n] = seen.get((k, l, n), 0) + 1
        parts.setdefault(k, {}).setdefault(n + f" {i}" * (n in ("shuffle out", "boundary", "shuffle in")), {}).setdefault(l, 0)
        parts[k][n + f" {i}" * (n in ("shuffle out", "boundary", "shuffle in"))][l] += span[b]
    floor, low, att = floors(T), {}, ("swa", *SPARSE)
    n, total, rows = {"start": 1, "dense": 1, "engram": len(L.ENGRAM), "sparse": len(L.DSA) - 2, "sliding": 42 - len(L.DSA)}, 0, {}
    for k, q in parts.items():
        print(f"RES -- {k} ({n[k]} in the model): " + "; ".join(f"{a} {'/'.join(f'{v:.0f}' for v in x.values())}" for a, x in q.items()))
        for a, x in q.items():
            v = n[k] * np.mean(list(x.values())) / 1e3
            a = a if a[-2:] not in (" 1", " 2", " 3") or not a.startswith(("shuffle out", "shuffle in", "boundary")) else a[:-2]
            a = "attention" if a in att else a
            rows[a], total = rows.get(a, 0) + v, total + v
            if a in floor and a != "attention" and k in ("sliding", "sparse"):
                low[a] = low.get(a, 0) + n[k] * floor[a][k == "sparse"] / 1e3
    low["attention"] = (n["sliding"] * floor["attention"][0] + (n["sparse"] + 1) * floor["attention"][1]) / 1e3
    print(f"RES SUMMARY 42 layers from layers 0-5: {total:.1f} ms; by program, time / floor / gap, ms (floors: tools/prefill_floor.py; none for the start, the engram layers and layer 0's MLP):")
    for a, v in sorted(rows.items(), key=lambda x: low.get(x[0], 0) - x[1]):
        print(f"RES   {a:18s} {v:6.1f} {low[a] if a in low else float('nan'):6.1f} {v - low.get(a, 0):6.1f}")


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
    elif a[0] == "readchain":
        readchain(a[1], a[2], int(a[3]))
    elif a[0] == "chain":
        chain(int(a[1]), a[2])
    else:
        run(a)
