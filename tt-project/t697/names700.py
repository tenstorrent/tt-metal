#!/usr/bin/env python3
"""t700: op names and host timestamps per GLOBAL CALL COUNT from a `tracy-csvexport -m -s ';'` dump.

Usage: python3 -I names700.py <messages.csv> <out dir>
Writes names.pkl: one row per op (gcc) with name, program hash, cache hit, input shapes, a short attribute
string, and the host timestamps (ns) of its first and last per-device TT_DNN_DEVICE_OP message.
"""
import json
import re
import sys

import pandas as pd

HEAD = re.compile(r'^`TT_DNN_DEVICE_OP: "([^"]+)", (\d+), (\d+), (\w+), (\d+) ->$')
ONE = re.compile(r'^`TT_DNN_DEVICE_OP: "([^"]+)", (\d+), (\d+), (\w+), (\d+)`;(\d+)$')
TAIL = re.compile(r"^}`;(\d+)$")
KEEP = ("program_config", "compute_kernel_config", "dim", "output_dtype", "memory_config", "topology", "num_links")


def shape(t):
    s = t.get("shape", {})
    dims = [s.get(k, "1[1]").split("[")[0] for k in ("W", "Z", "Y", "X")]
    return "x".join(dims) + ":" + t.get("dtype", "?")[:4] + ":" + t.get("layout", "?")[:3]


def main(src, out):
    ops = {}
    progs = {}  # program hash -> details from its cache-miss message (hits carry no JSON)
    cur = None
    body = []

    def add(name, phash, dev, hit, ident, ts):
        gcc = ident >> 10
        assert ident & 1023 == dev, (ident, dev)
        o = ops.setdefault(gcc, {"gcc": gcc, "name": name, "hash": phash, "ts_min": ts, "ts_max": ts, "ndev": 0, "hit": hit == "true"})
        o["ts_min"] = min(o["ts_min"], ts)
        o["ts_max"] = max(o["ts_max"], ts)
        o["ndev"] += 1
        if dev == 0:
            o["ts0"] = ts

    with open(src, errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if cur is None:
                m = ONE.match(line)
                if m:
                    name, phash, dev, hit, ident, ts = m.groups()
                    add(name, int(phash), int(dev), hit, int(ident), int(ts))
                    continue
                m = HEAD.match(line)
                if m:
                    name, phash, dev, hit, ident = m.groups()
                    cur = (name, int(phash), int(dev), hit, int(ident))
                    body = []
                continue
            m = TAIL.match(line)
            if not m:
                if cur[1] not in progs:
                    body.append(line)
                continue
            name, phash, dev, hit, ident = cur
            add(name, phash, dev, hit, ident, int(m.group(1)))
            if phash not in progs:
                try:
                    j = json.loads("\n".join(body) + "}")
                    a = j.get("attributes", {})
                    progs[phash] = {
                        "inputs": " | ".join(shape(t) for t in j.get("input_tensors", [])),
                        "attrs": "; ".join(f"{k}={str(v)[:200]}" for k, v in a.items() if any(x in k for x in KEEP)),
                        "allattrs": json.dumps(a)[:3000],
                    }
                except Exception as e:
                    progs[phash] = {"inputs": f"PARSE_ERROR {e}", "attrs": "", "allattrs": ""}
            cur = None
    for o in ops.values():
        o.update(progs.get(o["hash"], {"inputs": "?", "attrs": "", "allattrs": ""}))
    df = pd.DataFrame(sorted(ops.values(), key=lambda o: o["gcc"]))
    df.to_pickle(f"{out}/names.pkl")
    print("ops", len(df), "gcc", df.gcc.min(), df.gcc.max(), "ndev", df.ndev.min(), df.ndev.max())
    print("parse errors", int(df.inputs.str.startswith("PARSE_ERROR").sum()), "no details", int((df.inputs == "?").sum()), "no dev0", int(df.ts0.isna().sum()))
    print("distinct names", df.name.nunique(), "distinct hashes", df.hash.nunique())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
