"""Summarise a run.sh log: one line per test (case, variant, device-kernel ns, PCC, rel RMS, plan)."""
import re
import sys

cur, info, order, info_ids = None, {}, [], set()
for l in open(sys.argv[1] if len(sys.argv) > 1 else "/tmp/wmi_last.log"):
    m = re.search(r"test_wmi\[(conv2d-\d+)-([\w.]+)\]", l)
    if m and "::test_wmi[" in l and m.group(0) not in info_ids:
        info_ids.add(m.group(0))
        cur = (m.group(1), m.group(2))
        order.append(cur)
        info[cur] = {}
    if cur is None:
        continue
    if l.startswith("conv2d_nhwc plan"):
        p = re.search(
            r"block_m_tiles=(\d+).*block_n_tiles=(\d+).*k_block_taps=(\d+), k_block_chunk_tiles=(\d+), "
            r"block_k_tiles=(\d+).*weight_mcast=(\w+), weight_depth=(\d+)\).*upc=(\d+) nkb=(\d+)",
            l,
        )
        info[cur]["plan"] = "bm%s bn%s bk%s(%sx%s) mc=%s wd%s upc%s nkb%s" % (
            p.group(1),
            p.group(2),
            p.group(5),
            p.group(3),
            p.group(4),
            p.group(6)[0],
            p.group(7),
            p.group(8),
            p.group(9),
        )
    m = re.search(r"window_depth=(\d+)( a_bf8=(\d))?", l)
    if m:
        info[cur]["win"] = "wdw%s a_bf8=%s" % (m.group(1), m.group(3) or "-")
    m = re.search(r"WMI_METRICS variant=[\w.]+ Metrics\(pcc=([\d.]+), rms=([\d.]+)", l)
    if m:
        info[cur]["pcc"] = "pcc=%.6f rms=%.5f" % (float(m.group(1)), float(m.group(2)))
        h = re.search(r"out_sha1=(\w+)", l)
        if h:
            info[cur]["pcc"] += " sha=" + h.group(1)
    m = re.search(r"Device kernel duration perf summary.*min=(\d+)ns", l)
    if m:
        info[cur]["ns"] = int(m.group(1))
    if "FAILED" in l or "HANG" in l:
        info[cur]["fail"] = True
# ns = "Device kernel duration perf summary" (device profiler, one op per test)
for k in order:
    v = info[k]
    print(
        f"{k[0]} {k[1]:5s} ns={v.get('ns', '-'):>8} {v.get('pcc', '')} | {v.get('plan', '')} {v.get('win', '')}"
        + (" FAIL" if v.get("fail") else "")
    )
