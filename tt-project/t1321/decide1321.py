"""decide1321.py ROWS.jsonl: RULE-PIN.txt's decisions read off the rows (task #1321). Prints each part with its figures.
Labels: v13-s<seed>-{pin,nopin,raw,raw23,raw23sf}, v12-s<seed>-{raw,raw23,raw23sf}, console-s<seed>."""
import json
import sys

rows = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    rows[r["label"]] = r
SEEDS = [s for s in (44, 42, 43) if f"v13-s{s}-pin" in rows]


def yn(x):
    return "yes" if x else "no"


print("DECISION 1: the pin (a seed votes 'drop' only if a, b, c and d all hold)")
votes = 0
a_fail = 0
need_level = []
for s in SEEDS:
    pin, nop, raw = rows[f"v13-s{s}-pin"], rows[f"v13-s{s}-nopin"], rows[f"v13-s{s}-raw"]
    sp = pin["export"]["8"]["D"] / pin["export"]["0"]["D"]
    sn = nop["export"]["8"]["D"] / nop["export"]["0"]["D"]
    a = sp >= 1.15 or sp <= 0.87
    b = abs(sn - 1) <= 0.5 * abs(sp - 1)
    e0 = nop["export"]["0"]
    c = abs(e0["L"]) <= 2.0 and nop["P"]["pcc"] >= 0.98 and e0["D"] >= 0.90 and e0["Hfur"] >= 0.90
    fp, fn = pin["F"]["0-24"], nop["F"]["0-24"]
    d = fn["text"] <= fp["text"] + 0.07 and fn["leaves"] <= fp["leaves"] + 0.07
    vote = a and b and c and d
    votes += vote
    a_fail += not a
    print(f"  seed {s}: a. S(pin) {sp:.2f} (step if >= 1.15 or <= 0.87): {yn(a)}")
    print(f"           b. S(nopin) {sn:.2f}, |S-1| {abs(sn - 1):.3f} against limit {0.5 * abs(sp - 1):.3f}: {yn(b)}")
    print(f"           c. nopin frame 0: L {e0['L']:+.2f} (|L| <= 2.0), PCC {nop['P']['pcc']:.4f} (>= 0.98), "
          f"D {e0['D']:.2f}, H(fur) {e0['Hfur']:.2f} (each >= 0.90): {yn(c)}")
    print(f"           d. flicker 0-24 text {fn['text']:.2f} against pin {fp['text']:.2f}, leaves {fn['leaves']:.2f} "
          f"against pin {fp['leaves']:.2f} (not above by more than 0.07): {yn(d)}")
    print(f"           vote: {'drop the pin' if vote else 'the pin stays'}"
          + ("" if vote else " (failed: " + ", ".join(k for k, v in zip("abcd", (a, b, c, d)) if not v) + ")"))
    l_raw = raw["export"]["0"]["L"]
    if abs(l_raw) > 2.0:
        need_level.append(s)
    print(f"           raw frame 0 L {l_raw:+.2f} (level match needed without the pin if |L| > 2.0): {yn(abs(l_raw) > 2.0)}")
print(f"  votes to drop: {votes} of {len(SEEDS)} (needs 2 of 3 and the look); a. fails on {a_fail} seed(s)")
print(f"  by the figures: {'drop is open to the look' if votes >= 2 and len(SEEDS) == 3 else 'the pin stays'}")
print(f"  level match without the pin: {'needed (seeds ' + ', '.join(map(str, need_level)) + ')' if need_level else 'not needed by the rule (raw |L| at frame 0 <= 2.0 on every seed)'}")

print("\nDECISION 2: why Console's frame 0 reads sharper than the picture (raw23 D at frame 0 against Console's, within 10%)")
for ad in ("v13", "v12"):
    n = 0
    seen = 0
    for s in SEEDS:
        k, c = f"{ad}-s{s}-raw23", f"console-s{s}"
        if k not in rows or c not in rows:
            continue
        seen += 1
        dr, dc = rows[k]["export"]["0"]["D"], rows[c]["export"]["0"]["D"]
        ok = abs(dr / dc - 1) <= 0.10
        n += ok
        sf = rows.get(f"{ad}-s{s}-raw23sf")
        extra = f"; Console-header recipe {sf['export']['0']['D']:.2f} ({100 * (sf['export']['0']['D'] / dc - 1):+.1f}%)" if sf else ""
        print(f"  {ad} seed {s}: raw23 {dr:.2f} against Console {dc:.2f} ({100 * (dr / dc - 1):+.1f}%): within 10% {yn(ok)}{extra}")
        if "D16" in rows[k]["export"]["0"] and "D16" in rows[c]["export"]["0"]:
            er, ec = rows[k]["export"]["0"]["D16"], rows[c]["export"]["0"]["D16"]
            print(f"      beside the rule, with the 16-pixel border left out (D16): raw23 {er:.2f} against Console {ec:.2f} "
                  f"({100 * (er / ec - 1):+.1f}%): within 10% {yn(abs(er / ec - 1) <= 0.10)}")
    if seen:
        print(f"  {ad}: within 10% on {n} of {seen} seeds")
    else:
        print(f"  {ad}: no rows (not rendered)")

print("\nDECISION 3: adapter v1.2 against v1.3 (raw arm, mean over frames 8, 24, 120 of D and of H(fur))")
any12 = False
for s in SEEDS:
    k = f"v12-s{s}-raw"
    if k not in rows:
        continue
    any12 = True
    m2, m3 = rows[k]["mean_8_24_120"], rows[f"v13-s{s}-raw"]["mean_8_24_120"]
    rd, rh = m2["D"] / m3["D"], m2["Hfur"] / m3["Hfur"]
    word = "sharper" if rd >= 1.10 and rh >= 1.10 else "softer" if rd <= 0.90 and rh <= 0.90 else "the same within 10%"
    print(f"  seed {s}: D {m2['D']:.2f} against {m3['D']:.2f} ({100 * (rd - 1):+.1f}%), H(fur) {m2['Hfur']:.2f} against "
          f"{m3['Hfur']:.2f} ({100 * (rh - 1):+.1f}%): {word}")
if not any12:
    print("  no v1.2 rows: v1.2 was not rendered; decisions 2 and 3 are answered for v1.3 only (the rule's last line of decision 3)")
    for s in SEEDS:
        c = rows.get(f"console-s{s}")
        if c:
            m3, mc = rows[f"v13-s{s}-raw23sf"]["mean_8_24_120"], c["mean_8_24_120"]
            print(f"  beside it, not the rule's pair: seed {s} Console's clip (v1.2 on its own stack) D {mc['D']:.2f}, H(fur) {mc['Hfur']:.2f}; "
                  f"ours v1.3 at Console's export recipe D {m3['D']:.2f}, H(fur) {m3['Hfur']:.2f}")
