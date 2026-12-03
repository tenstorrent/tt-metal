#!/usr/bin/env python3
"""rows1220.py: the report's blx04 table rows and RULE.txt clause rows from refold.sh's files (task #1220, CPU only).
Reads t1205/rows.json (fold1220.py) and t1205/tone.json (tone1220.py) under /home/smarton/fasth3/private/lx-chain-runaway
and prints markdown rows on the chat's scale. Verdicts: the coordinator's rule ('runs away' = D up at each of the first
three steps and D_4 >= 1.5 x D_1; 'level' = last D within 0.8-1.25 of D_1 and no clip above 1.6), RULE.txt's clauses
a, b, c, d, f and the tone clause g (RULE-TONE.txt). The look (clause e) is not in here."""
import json, sys

P = "/home/smarton/fasth3/private/lx-chain-runaway/t1205/"
ARMS = [("a", "as served", "none"),
        ("lev085", "detail levelled to 0.85 (what conditions the model; pin as sent)", "one picture step a clip; needs the first picture"),
        ("mlev085", "luma mean, spread, saturation matched, then detail levelled to 0.85 (same place)", "one picture step a clip; needs the first picture"),
        ("m", "luma mean, spread, saturation matched only", "one picture step a clip; needs the first picture"),
        ("lev10", "detail levelled to 1.0", "one picture step a clip; needs the first picture"),
        ("b06", "blur 0.6 px on every start frame", "one blur a clip"),
        ("b09", "blur 0.9 px on every start frame", "one blur a clip"),
        ("bf06", "blur 0.6 px on fed-back frames only", "one blur a clip; must know the frame is fed back"),
        ("c95", "start-frame strength 0.95", "tree change"),
        ("c85", "start-frame strength 0.85", "tree change"),
        ("d", "8 forwards", "serving table edit; twice the denoise"),
        ("e9", "video shift 9.0", "per-box setting"),
        ("e3", "video shift 3.0", "per-box setting")]
JOIN_LIMIT = 2.01


def f2(v):
    return " ".join(f"{x:.2f}" for x in v)


def tone_fail(t):
    a, b = t[0], t[-1]
    out = []
    if abs(b["luma_mean"] - a["luma_mean"]) > 8:
        out.append(f"luma mean {b['luma_mean'] - a['luma_mean']:+.0f}")
    for k, n in (("luma_spread", "spread"), ("saturation", "saturation")):
        r = b[k] / a[k] - 1
        if abs(r) > 0.10:
            out.append(f"{n} {r * 100:+.0f}%")
    for k, n in (("dark_share", "under 24"), ("bright_share", "over 232")):
        d = (b[k] - a[k]) * 100
        if abs(d) > 3:
            out.append(f"{n} {d:+.1f} points")
    return out


def main():
    rows = json.load(open(P + "rows.json"))
    tone = json.load(open(P + "tone.json"))
    clause = []
    for arm, label, cost in ARMS:
        r = rows.get(arm) or {}
        d = r.get("d_last") or []
        t = tone.get("blx04-" + arm) or []
        n = min(len(d), len(t)) if t else len(d)
        if n < 2 and arm != "a":
            print(f"| {label} ({arm}) | {max(n - 1, 0)} of its own | - | - | - | - | - | - | no clip yet | - | {cost} |")
            continue
        d, t = d[:n], t[:n]
        away = n >= 4 and d[1] > d[0] and d[2] > d[1] and d[3] > d[2] and d[3] >= 1.5 * d[0]
        level = 0.8 <= d[-1] / d[0] <= 1.25 and max(d) <= 1.6
        if not t:
            print(f"| {label} ({arm}) | {n} | {f2(d)} | - | - | - | - | - | tone not folded yet | {f2(r['first25'][:n])} | {cost} |")
            continue
        tf = tone_fail(t)
        if away:
            v = f"runs away (D_4/D_1 {d[3] / d[0]:.2f})"
        elif level:
            v = f"detail level{' so far' if n < 8 else ''} (last/first {d[-1] / d[0]:.2f}, highest {max(d):.2f})"
        else:
            v = f"detail not level (last/first {d[-1] / d[0]:.2f}, highest {max(d):.2f})"
        if not away and not level and n < 4 and all(y > x for x, y in zip(d, d[1:])):
            v = f"rises at every step (x{d[-1] / d[0]:.2f} by clip {n}): not level"
        if tf:
            v += "; tone does not hold: " + ", ".join(tf)
        elif n < 8:
            v += f"; tone inside the limits after {n} clips (spread {(t[-1]['luma_spread'] / t[0]['luma_spread'] - 1) * 100:+.0f}%)"
        else:
            v += "; tone holds"
        if level and not tf:
            v = "**" + v + "**"
        ar = lambda k, s=1.0, p=0: f"{t[0][k] * s:.{p}f} -> {t[-1][k] * s:.{p}f}"
        print(f"| {label} ({arm}) | {n} | {f2(d)} | {ar('luma_mean')} | {ar('luma_spread', 1, 1)} | {ar('saturation')} | {ar('dark_share', 100, 1)} | {ar('bright_share', 100, 1)} | {v} | {f2(r['first25'][:n])}; joins {min(r['join'][:n - 1]):.2f}-{max(r['join'][:n - 1]):.2f} | {cost} |")
        if n >= 8:
            g, m, j = r["grey_last"][:n], r["d_mid"][:n], r["join"][:n - 1]
            ok = lambda c: "yes" if c else "no"
            ca, cb, cc, cd = min(d) >= 0.8 and max(d) <= 1.6, d[-1] <= 1.25 * d[0], abs(g[-1] - g[0]) <= 8, min(m) >= 0.8
            cf = sum(x <= JOIN_LIMIT for x in j)
            res = [k for k, c in zip("abcdfg", (ca, cb, cc, cd, cf == len(j), not tf)) if not c]
            clause.append(f"| blx04 {label} ({arm}) | {ok(ca)} ({min(d):.2f}-{max(d):.2f}) | {ok(cb)} ({d[-1] / d[0]:.2f}) | {ok(cc)} ({g[0]:.0f} -> {g[-1]:.0f}) | {ok(cd)} ({min(m):.2f}-{max(m):.2f}) | LOOK | {ok(cf == len(j)) if cf == len(j) else f'{cf} of {len(j)}'} ({min(j):.2f}-{max(j):.2f}) | {ok(not tf)}{' (' + ', '.join(tf) + ')' if tf else ''} | {'fails ' + ', '.join(res) if res else 'passes a-d, f, g'} |")
    print()
    print("\n".join(clause))


if __name__ == "__main__":
    main()
