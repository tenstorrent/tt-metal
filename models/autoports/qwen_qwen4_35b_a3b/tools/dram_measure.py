"""Record a served init's measured DRAM headroom into tools/dram_measured.json (read by gen_core.dram_plan_measured).

The server must have run with QWEN4_DRAM_PEAK=1 (tt/generator.py DramPeak) and a pinned QWEN4_KV_POOL_TOKENS. The last
QWEN4_DRAM_PEAK line in the log is used (the poller's peak only grows and its lowest free only drops, so the last line
covers the warm-up and every prefill logged before it).

    python tools/dram_measure.py --log <serve_logs/.../server.log> [--log ...] [--source tag] [--out json]
"""

import argparse
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def parse(log):
    peak, pool, ctx = None, None, None
    for line in open(log, errors="replace"):
        m = re.search(r"QWEN4_DRAM_PEAK (\{.*\})", line)
        if m:
            peak = json.loads(m.group(1))
        m = re.search(r"max_tokens_all_users=(\d+)", line)
        if m:
            pool = int(m.group(1))
        m = re.search(r"'max_model_len': (\d+)", line)
        if m and ctx is None:
            ctx = int(m.group(1))
    if peak is None or pool is None:
        raise SystemExit(f"{log}: no QWEN4_DRAM_PEAK line or max_tokens_all_users (QWEN4_DRAM_PEAK=1 run?)")
    return peak, pool, ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", action="append", required=True)
    ap.add_argument("--source", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "dram_measured.json"))
    a = ap.parse_args()
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for log in a.log:
        p, pool, ctx = parse(log)
        rec = dict(pool_tokens=pool, num_vblocks=p["num_vblocks"], min_free_bytes=p["min_free_bytes"],
                   min_largest_free_bytes=p["min_largest_free_bytes"], peak_alloc_bytes=p["peak_alloc_bytes"],
                   steady_bytes=p["steady_bytes"], total_bytes=p["total_bytes"], kv_bytes_per_token=p["kv_bytes_per_token"],
                   samples=p["samples"], tag=p["tag"], source=a.source or os.path.dirname(log))  # fmt: skip
        rec["max_model_len"] = ctx
        key = str(p["slots"]) if ctx in (None, 65536) else f"{p['slots']}@{ctx}"
        if p.get("variant"):  # tt/gen_core.dram_variant: the layout (e.g. ple_bfp8) the server ran with
            key += "/" + p["variant"]
            rec["variant"] = p["variant"]
        out[key] = rec
        print(f"slots {p['slots']}: pool {pool}, headroom {min(rec['min_free_bytes'], rec['min_largest_free_bytes']) / 1e9:.3f} GB "
              f"(peak {rec['peak_alloc_bytes'] / 1e9:.3f} of {rec['total_bytes'] / 1e9:.3f} GB, {rec['samples']} samples, {rec['tag']})")  # fmt: skip
    json.dump(out, open(a.out, "w"), indent=1, sort_keys=True)
    open(a.out, "a").write("\n")


if __name__ == "__main__":
    main()
