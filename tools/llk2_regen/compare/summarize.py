#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""One line per compare result JSON (verdict, failed checks, key metrics, golden PCC).

Usage: summarize.py RESULT.json [...]
"""
import json
import sys


def fmt(v):
    return f"{v:.6g}" if isinstance(v, float) else str(v)


def main(paths):
    if not paths:
        print(__doc__.strip().splitlines()[-1])
        return 2
    for p in paths:
        r = json.load(open(p))
        if r.get("verdict") == "error":
            print(f"{r.get('name')}: ERROR {r.get('error')}")
            continue
        for o in r["outputs"]:
            m = o["metrics"]
            failed = [k for k, c in o["checks"].items() if not c["ok"]]
            g = o.get("golden")
            gs = f" golden_pcc a={fmt(g['a']['pcc'])} b={fmt(g['b']['pcc'])}" if g else ""
            print(
                f"{r['name']}[{o['name']}] {r['verdict'].upper()} failed={failed or '-'} pcc={fmt(m['pcc'])} "
                f"max_abs={fmt(m['max_abs'])} max_rel={fmt(m['max_rel'])} ulp_max={fmt(m['ulp_max'])} "
                f"ulp_mean={fmt(m['ulp_mean'])} nonfinite_a={sum(m['nonfinite_a'].values())} "
                f"nonfinite_b={sum(m['nonfinite_b'].values())} mismatch={m['nonfinite_mismatch']} "
                f"bit_exact={m['bit_exact']}{gs}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
