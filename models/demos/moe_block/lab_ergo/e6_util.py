"""Per-op math / DRAM / link utilization of the Ergo block on the QB 1x4 (lab).

python3 e6_util.py <ops_perf_results csv> <chunk> <rows per chip, comma-separated> [row_chunks of the head]

Utilization = the op's useful work at 100 % of a resource / its measured device time (per chip, then the slowest chip's
op time is used for the time and that chip's own work for the numerator). Peaks (a p300c chip, fast dispatch):
  math  110 Tensix x 4096 FLOP/cycle x 1.35 GHz = 608 TFLOP/s at LoFi; HiFi2 / 3 / 4 take 2 / 3 / 4 passes - "math"
        is against the op's own fidelity (the hardware's peak at that fidelity), "LoFi-eq" against LoFi
  DRAM  512 GB/s
  link  25 GB/s per link per direction (200G; the QB measured 22.7 = 91 %), 2 links a direction; the busiest link
Bytes are the algorithmic minimum (each weight once, activations read / written once); where an op moves more
(the head's weights re-streamed per row chunk, the tail's DRAM staging) the actual is given too.
"""
import csv
import statistics as st
import sys

import roofline as R

CORES, CLK, FPC = 110, 1.35e3, 4096
PEAK_LOFI = CORES * FPC * CLK * 1e6  # FLOP/s
DRAM = 512e9
LINK = 25e9
FID = dict(LoFi=1, HiFi2=2, HiFi3=3, HiFi4=4)
H, I, Is, E, K, TP, N = 8192, 4096, 8192, 64, 8, 4, 4
EPC = E // N
BF4, BF16 = 0.5625, 2
ERGO64 = dict(E=E, K=K, H=H, I=I, Is=Is, gated=False)


def per_op_times(path):
    rows = list(csv.DictReader(open(path)))
    k = [c for c in rows[0] if "DEVICE KERNEL DURATION" in c][0]
    out = {}
    for r in rows:
        name = r["OP CODE"]
        dur = float(r[k]) / 1e3
        if name.startswith("GenericOp") and dur > 500:
            continue  # (the test's setup generic ops)
        out.setdefault(name, {}).setdefault(int(r["DEVICE ID"]), []).append(dur)
    return out


def main():
    path, T = sys.argv[1], int(sys.argv[2])
    rows_chip = [int(v) for v in sys.argv[3].split(",")]
    head_chunks = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    o, q = T / N, T
    L = R.loads("1x4", ERGO64, T, presum=False)
    t = per_op_times(path)

    def med(name, chip):
        v = t[name][chip]
        return st.median(v[1:] if len(v) > 2 else v)

    def slow(name):
        return max(range(N), key=lambda c: med(name, c))

    row = H * BF16
    # (math FLOP at its fidelity, DRAM bytes (useful, actual), busiest-link bytes) per chip
    def head(c):
        f_se, f_rt = 4 * q * H * (Is / TP), 2 * q * (H / TP) * E
        w = 2 * H * (Is / TP) * BF4 + (H / TP) * E * 2
        act = 2 * o * H * BF16
        link = 1.5 * o * H * BF16 + 1.5 * o * E * 4 / 2
        return [(f_se, "HiFi2"), (f_rt, "HiFi3")], (w + act, w * head_chunks + act), link

    def dispatch(c):
        return [], (o * row + rows_chip[c] * row,) * 2, L["dX"] * row

    def experts(c):
        f = 4 * H * I * rows_chip[c]
        w = EPC * 2 * H * I * BF4
        landed = T * K / N  # (rows summed at this home chip: its g[e] rows read from DRAM, route norm)
        useful = w + rows_chip[c] * row + o * row
        return [(f, "LoFi")], (useful, useful + landed * row), L["cX"] * row

    def norm(c):
        return [(4 * o * H, "HiFi4")], (2 * o * row,) * 2, 0

    def tail(c):
        useful = 3 * o * row  # (y_own + shared read, the output written)
        return [], (useful, useful + 2 * 0.75 * o * row), R.a2a_load(TP, True) * o * (H / TP) * BF16 / 2

    ops = [("head", "MoEHeadDeviceOperation", head), ("dispatch", "SparseDispatch2dDeviceOperation", dispatch),
           ("experts+combine", "RoutedExpertsCombineDeviceOperation", experts),
           ("shared norm", "GenericOpDeviceOperation", norm), ("tail", "MoETailDeviceOperation", tail)]
    print(f"chunk {T}: per chip o {o:.0f} home tokens, routed rows per chip {rows_chip}; head row chunks {head_chunks}")
    print(f"{'op':17s} {'chip':>4s} {'us':>7s} | {'math':>6s} {'LoFi-eq':>7s} | {'DRAM':>6s} {'(actual)':>8s} {'GB/s':>6s} | "
          f"{'link':>6s} {'GB/s':>6s}")
    for label, name, fn in ops:
        if name not in t:
            continue
        c = slow(name)
        us = med(name, c)
        sec = us * 1e-6
        flops, (d_use, d_act), lb = fn(c)
        m = sum(f * FID[fid] for f, fid in flops) / PEAK_LOFI / sec if flops else 0
        m_lofi = sum(f for f, _ in flops) / PEAK_LOFI / sec if flops else 0
        print(f"{label:17s} {c:4d} {us:7.1f} | {100 * m:5.1f}% {100 * m_lofi:6.1f}% | {100 * d_use / DRAM / sec:5.1f}% "
              f"{100 * d_act / DRAM / sec:7.1f}% {d_act / sec / 1e9:6.0f} | {100 * lb / LINK / sec:5.1f}% {lb / sec / 1e9:6.1f}")
    other = {name: [round(med(name, c)) for c in range(N)] for _, name, _ in ops if name in t}
    print("per-chip medians (us):", {k.replace("DeviceOperation", ""): v for k, v in other.items()})


if __name__ == "__main__":
    main()
