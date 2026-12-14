# RA.3 (reproduce the roofline numbers on c10u02): RA.1 vs the c03u08 reference vs RA.3, per unique layer type and per piece.
# python3 RA.3_compare.py <ra1 wd4.json.gz> <ra1 profile dir> <ra3 wd4.json.gz> <ra3 profile dir> > RA.3_tables.md
# Rows come from the unchanged RA.1 extractors (median of the runs); the run-to-run spread is the same extractor run on
# each run alone. Run from the repo root (the extractor imports the model's wd1_tables).
import glob
import gzip
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

here = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    s = importlib.util.spec_from_file_location(name, os.path.join(here, path))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


R = load("ra1", "RA.1_roofline.py")
U = load("util", "roofline_utilization.py")
REF = json.load(open(os.path.join(here, "RA.3_ref_c03u08.json")))
TMP = tempfile.mkdtemp(prefix="ra3_")
CELLS = ("4x2k|steady|131072", "4x2k|steady|1024000")
DCELLS = ("single|dec|131072", "single|dec|1024000")


def ex_wd4(gz):
    out = os.path.join(TMP, os.path.basename(gz) + f".{abs(hash(gz))}.rows.json")
    subprocess.run(
        [sys.executable, os.path.join(here, "RA.1_extract_wd4.py"), gz, out], check=True, stdout=subprocess.DEVNULL
    )
    return json.load(open(out))


def ex_prof(wdrows_path, files):
    out = os.path.join(TMP, f"dec.{abs(hash(tuple(files)))}.rows.json")
    subprocess.run(
        [sys.executable, os.path.join(here, "RA.1_extract_profiles.py"), wdrows_path, out, *files],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return json.load(open(out))


def per_run_wd4(gz):
    d = json.load(gzip.open(gz))
    n = min(len(d[k]["prof"]) for k in CELLS)
    runs = []
    for i in range(n):
        dd = {k: (dict(v, prof=[v["prof"][i]]) if k != "meta" else v) for k, v in d.items()}
        p = os.path.join(TMP, f"run{i}.{abs(hash(gz))}.json.gz")
        json.dump(dd, gzip.open(p, "wt"))
        runs.append(ex_wd4(p))
    return runs


def gather(gz, pdir):
    wd = ex_wd4(gz)
    wdp = os.path.join(TMP, f"wd.{abs(hash(gz))}.json")
    json.dump(wd, open(wdp, "w"))
    files = sorted(glob.glob(os.path.join(pdir, "*.json")))
    dec = ex_prof(wdp, files)
    return {**wd, **dec}, [r for r in per_run_wd4(gz)], [ex_prof(wdp, [f]) for f in files]


def mods(rows, pos, types):
    return R.analyse(rows, pos, types)


def pct(a, b):
    return f"{100 * (b - a) / a:+.0f} %" if a > 0.0005 else "-"


def main():
    a1, a1_wd_runs, a1_dec_runs = gather(sys.argv[1], sys.argv[2])
    a3, a3_wd_runs, a3_dec_runs = gather(sys.argv[3], sys.argv[4])
    runs1 = {c: [r[c] for r in a1_wd_runs] for c in CELLS}
    runs3 = {c: [r[c] for r in a3_wd_runs] for c in CELLS}
    for c in DCELLS:
        runs1[c] = [r[c] for r in a1_dec_runs if c in r]
        runs3[c] = [r[c] for r in a3_dec_runs if c in r]

    # totals
    print("## Totals: device ms a chunk (rows summed; per run)\n")
    print("| cell | RA.1 median | RA.1 runs | c03u08 | RA.3 median | RA.3 runs | RA.3 vs RA.1 |")
    print("|---|---|---|---|---|---|---|")
    for c in CELLS + DCELLS:
        lay = {f"L{i}" for i in (range(21) if "4x2k" in c else range(40))}
        t1 = sum(r[5] for r in a1[c] if r[0] in lay)
        t3 = sum(r[5] for r in a3[c] if r[0] in lay)
        r1 = [round(sum(r[5] for r in rs if r[0] in lay), 1) for rs in runs1[c]]
        r3 = [round(sum(r[5] for r in rs if r[0] in lay), 1) for rs in runs3[c]]
        pos = c.split("|")[2]
        ref = REF["totals"].get(("serving_" if "4x2k" in c else "decoder_") + pos + "_runs")
        print(f"| {c} | {t1:.1f} | {r1} | {ref} | {t3:.1f} | {r3} | {pct(t1, t3)} |")

    print(
        "\nDecoder profiles, device ms from the profile's sections (the number RA.1 and c03u08 quote; it leaves out the MoE"
    )
    print("dispatch / head / tail rows that only the per-op rows carry):\n")
    print("| position | RA.1 runs | c03u08 runs | RA.3 runs |")
    print("|---|---|---|---|")
    for pos in (131072, 1024000):
        sec = lambda d: [
            round(sum(x for x in json.load(open(f))["sections_ms"].values() if isinstance(x, (int, float))), 1)
            for f in sorted(glob.glob(os.path.join(d, "*.json")))
            if json.load(open(f))["chunk"][0] == pos
        ]
        print(f"| {pos} | {sec(sys.argv[2])} | {REF['totals'][f'decoder_{pos}_runs']} | {sec(sys.argv[4])} |")

    # per unique layer type
    beyond = []
    for (c131, c1m), types, title in (
        (CELLS, R.TYPES, "Serving path (layers 0-19 + layer 20's KV head; 4x2k steady, harness entry)"),
        (DCELLS, R.DEC_TYPES, "Decoder layers (single 8192 request, decoder skip off)"),
    ):
        print(f"\n## Per unique layer type: {title}\n")
        print(
            "c03u08's per-layer rows were not printed in the surviving reference: that column is empty here (see the piece tables).\n"
        )
        for cell in (c131, c1m):
            pos = int(cell.split("|")[2])
            m1, m3 = mods(a1[cell], pos, types), mods(a3[cell], pos, types)
            s1 = [mods(r, pos, types) for r in runs1[cell]]
            s3 = [mods(r, pos, types) for r in runs3[cell]]
            print(f"\n### position {pos}\n")
            for t in types:
                tot1 = sum(v[0] for v in m1[t].values())
                tot3 = sum(v[0] for v in m3[t].values())
                print(f"\n#### {t}: RA.1 {tot1:.2f} / RA.3 {tot3:.2f} ms a layer ({pct(tot1, tot3)})\n")
                print(
                    "| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |"
                )
                print("|---|---|---|---|---|---|---|---|---|---|")
                keys = sorted(set(m1[t]) | set(m3[t]), key=lambda m: -max(m1[t].get(m, [0])[0], m3[t].get(m, [0])[0]))
                for m in keys:
                    v1, v3 = m1[t].get(m), m3[t].get(m)
                    x1, x3 = (v1[0] if v1 else 0.0), (v3[0] if v3 else 0.0)
                    if max(x1, x3) < 0.01:
                        continue
                    sp1 = [s[t].get(m, [0])[0] for s in s1]
                    sp3 = [s[t].get(m, [0])[0] for s in s3]
                    b1 = v1[2].most_common(1)[0][0] if v1 and v1[2] else "none (latency)"
                    b3 = v3[2].most_common(1)[0][0] if v3 and v3[2] else "none (latency)"
                    rt1 = f"{(x1 - v1[3]) / v1[1]:.1f}x" if v1 and v1[1] > 0 else "-"
                    rt3 = f"{(x3 - v3[3]) / v3[1]:.1f}x" if v3 and v3[1] > 0 else "-"
                    big = max(x1, x3) >= 0.05 and x1 > 0 and abs(x3 - x1) / x1 > 0.10
                    out_sp = (max(sp3) < min(sp1) or min(sp3) > max(sp1)) if sp1 and sp3 else False
                    flag = "**yes**" if big and out_sp else ""
                    if flag:
                        beyond.append((cell, t, m, x1, x3))
                    bd = b1 if b1 == b3 else f"**{b1} / {b3}**"
                    print(
                        f"| {m} | {x1:.3f} | | {x3:.3f} | {pct(x1, x3)} | {min(sp1):.3f}-{max(sp1):.3f} | {min(sp3):.3f}-{max(sp3):.3f} | {bd} | {rt1} / {rt3} | {flag} |"
                    )

    print(
        "\n## Rows beyond run-to-run spread (|delta| > 10 %, a side >= 0.05 ms a layer, RA.3's runs and RA.1's runs do not overlap)\n"
    )
    print("| cell | layer type | module | RA.1 ms | RA.3 ms | delta |")
    print("|---|---|---|---|---|---|")
    for cell, t, m, x1, x3 in beyond:
        print(f"| {cell} | {t} | {m} | {x1:.3f} | {x3:.3f} | {pct(x1, x3)} |")

    # per piece utilization
    for cell, layers, title in (
        (CELLS[0], range(21), "Serving path (layers 0-20), 131072"),
        (CELLS[1], range(21), "Serving path (layers 0-20), 1024000"),
        (DCELLS[0], range(20, 40), "Decoder path (layers 20-39), 131072"),
        (DCELLS[1], range(20, 40), "Decoder path (layers 20-39), 1024000"),
    ):
        pos = int(cell.split("|")[2])
        lay = {f"L{i}" for i in layers}
        p1, p3 = U.pieces(a1[cell], pos, lay), U.pieces(a3[cell], pos, lay)
        tot3 = sum(a["ms"] for a in p3.values())
        ref = REF["pieces"].get(cell, {})
        print(f"\n## Per piece utilization: {title} (RA.3 {tot3:.1f} ms a chunk)\n")
        print(
            "% = the time that limit alone needs at its peak / the measured time (RA.3's measurement; c03u08's in brackets where it survives).\n"
        )
        print(
            "| piece | RA.1 ms | c03u08 ms | RA.3 ms | delta % RA.3 vs RA.1 | share (RA.3) | matmul FPU % | DRAM % | links % | closest limit RA.1 -> RA.3 |"
        )
        print("|---|---|---|---|---|---|---|---|---|---|")

        def util(a):
            u = {k: 100 * a[k] / a["mod_ms"] if a["mod_ms"] > 0 else 0.0 for k in U.RES}
            best = max(U.RES, key=lambda k: u[k]) if max(u.values()) > 0 else None
            return u, best

        for m, a in sorted(p3.items(), key=lambda x: -x[1]["ms"]):
            if a["ms"] < 0.05:
                continue
            u3, b3 = util(a)
            x1 = p1[m]["ms"] if m in p1 else 0.0
            u1, b1 = util(p1[m]) if m in p1 else ({}, None)
            r = ref.get(m)
            rms = f"{r[0]:.2f}" if r else ""

            def cell_u(k, i):
                s = f"{u3[k]:.0f}"
                if r and r[i] is not None:
                    s += f" ({r[i]:.0f})"
                return s

            lim1 = f"{b1} {u1[b1]:.0f} %" if b1 else "latency"
            lim3 = f"{b3} {u3[b3]:.0f} %" if b3 else "latency"
            print(
                f"| {m} | {x1:.2f} | {rms} | {a['ms']:.2f} | {pct(x1, a['ms'])} | {100 * a['ms'] / tot3:.1f} % | "
                f"{cell_u('FPU', 1)} | {cell_u('DRAM', 2)} | {cell_u('link', 3)} | {lim1} -> {lim3} |"
            )

    # top-5 gaps
    print("\n## Top-5 gaps over the roofline floor (ms a chunk, measured - floor of the modelled ops, per module)\n")
    for cell, layers in (
        (CELLS[0], range(21)),
        (CELLS[1], range(21)),
        (DCELLS[0], range(20, 40)),
        (DCELLS[1], range(20, 40)),
    ):
        pos = int(cell.split("|")[2])
        lay = {f"L{i}" for i in layers}
        g1 = R.chunk_gaps(a1[cell], pos, lay)
        g3 = R.chunk_gaps(a3[cell], pos, lay)
        top = lambda g: sorted(g, key=lambda m: -(g[m][0] - g[m][1]))[:5]
        t1, t3 = top(g1), top(g3)
        refg = REF["gaps"].get(str(pos), {}) if "4x2k" in cell else {}
        print(
            f"\n### {cell}: top 5 {'same' if t1 == t3 else ('same set, order differs' if set(t1) == set(t3) else 'CHANGED')}\n"
        )
        print("| rank | RA.1 | gap ms | c03u08 gap ms | RA.3 | gap ms | bound RA.1 / RA.3 |")
        print("|---|---|---|---|---|---|---|")
        for i in range(5):
            m1, m3 = t1[i], t3[i]
            rg = refg.get(m1)
            print(
                f"| {i + 1} | {m1} | {g1[m1][0] - g1[m1][1]:.1f} | {'' if rg is None else rg} | {m3} | {g3[m3][0] - g3[m3][1]:.1f} | {g1[m1][3]} / {g3[m3][3]} |"
            )


if __name__ == "__main__":
    main()
