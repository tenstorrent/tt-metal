#!/usr/bin/env python3
"""table1608.py <base blocks-rows.json> <arm blocks-rows.json> [<arm meta.json>]: task 1608's table.

The fp32 arm's video relative L2 against the authors' f32 CPU run, block by block, beside the base arm's (task 1577,
label flashorefp), and the verdict against the pass line of the spec (written before the read):
forward-0 velocity error at or below 4.13 % and device blocks 20, 30, 38 below 3.1, 20.7, 39.2 %.
Both files are cmp1577.py's --json output. Prints markdown.
"""
import json
import sys

LINE_V = 0.0413  # the authors' bf16 run's forward-0 velocity error
LINE_BLOCKS = {20: 0.031, 30: 0.207, 38: 0.392}


def load(path):
    j = json.load(open(path))
    v = j["verdict"]
    return j, {int(b["dev"]): b for b in v["blocks"]}, v


def pct(x):
    return "-" if x is None else f"{100 * x:.2f} %"


def main():
    base_j, base, bv = load(sys.argv[1])
    arm_j, arm, av = load(sys.argv[2])
    meta = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else {}
    out = []
    t = meta.get("t1608") or {}
    if t:
        out.append(
            f"Arm: fp32_dest_acc_en on {t.get('armed_blocks')} blocks, {t.get('fp32_calls')} fp32 calls of the ring SDPA, "
            f"(q, k) chunks ran {t.get('pair')} (the model's own {t.get('own_pair')}), refused: "
            + ("none" if not t.get("refused") else "; ".join(f"{r['pair']}: {r['error'][:300]}" for r in t["refused"]))
        )
        out.append("")
    if arm_j.get("partial"):
        out.append("**The arm's dump is partial.**")
        out.append("")
    out.append("| item | base arm O (task 1577) | fp32 arm | fp32 / base | authors' block |")
    out.append("| --- | --- | --- | --- | --- |")
    out.append(f"| hidden-in | {pct(bv.get('entry_rel'))} | {pct(av.get('entry_rel'))} | - | - |")
    for i in sorted(set(base) | set(arm)):
        b, a = base.get(i, {}).get("rel"), arm.get(i, {}).get("rel")
        ratio = "-" if not b or a is None else f"{a / b:.2f}"
        mark = " **(pass line)**" if i in LINE_BLOCKS else ""
        out.append(f"| block {i:02d}{mark} | {pct(b)} | {pct(a)} | {ratio} | {base.get(i, arm.get(i, {})).get('cpu', '-')} |")
    for name, key in (("forward-0 velocity (video)", "final_v"), ("forward-0 velocity (audio)", "final_va")):
        b, a = bv.get(key), av.get(key)
        ratio = "-" if not b or a is None else f"{a / b:.2f}"
        out.append(f"| {name} | {pct(b)} | {pct(a)} | {ratio} | - |")
    out.append("")
    checks = [("forward-0 velocity <= 4.13 %", av.get("final_v"), LINE_V, lambda a, lim: a is not None and a <= lim)]
    for i, lim in LINE_BLOCKS.items():
        checks.append((f"block {i} < {100 * lim:.1f} %", arm.get(i, {}).get("rel"), lim, lambda a, lim: a is not None and a < lim))
    ok = True
    for name, a, lim, fn in checks:
        good = fn(a, lim)
        ok = ok and good
        out.append(f"- {name}: {pct(a)}: {'met' if good else 'NOT met'}")
    out.append("")
    out.append(f"PASS LINE: {'PASS' if ok else 'FAIL'}")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
