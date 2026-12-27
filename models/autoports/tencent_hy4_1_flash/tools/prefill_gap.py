# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Prefill's gap to its FPU floor, part by part, for whole prompts (host only): from one log with tests/test_p_table.py's times and two profiles
of layers 0 to 5 (tests/test_p_time.py chain, 128 and 2048 tokens at position 0).

  python tools/prefill_gap.py LOG [n=seconds,..]      n=seconds: these times in place of the log's (e.g. before the million is measured)

Time of a part: its time in the profile's chunk times the prompt's chunks. The profile stands at position 0, so what the measured prompt takes beyond
that is a line of its own: the sparse attention's growth with the tokens in front (the only stage whose work depends on them), and with it whatever the
host adds between chunks. Under 2,048 tokens that line is host and profile error only, and may be negative.
FPU floor: tools/prefill_floor.py's cycles (dense weights 3 phases, experts and scores 2) for chunks of 2048, layers 0 to 40 whole and of layer 41 only the
state that it leaves: the boards do no more of it. Parts that do not need the FPU have none; their DRAM and link floors are PREFILL.md's."""
import os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prefill_floor as F

C = 2048
GROUPS = {  # programs of the profile -> parts of the table
    "Experts": ("experts",),
    "Sparse attention, at position 0": ("sparse",),
    "Sliding attention": ("swa",),
    "Matmuls: attention, o_proj, router and shared expert": ("attention matmul", "o_proj", "matmul 1", "matmul 2", "matmul 3"),
    "Exchanges between the chips, with the layer boundary": ("edge", "shuffle out", "shuffle in", "shuffle 1", "shuffle 2", "boundary"),
    "Choice of the 16 experts": ("glue 2",),
}
REST, GROWS = "Engram, start, layer 0's MLP, format changes", "Sparse attention's growth with the prefix, host"
NAMES = [*GROUPS, REST, GROWS]


def profiles(text):
    """{T: {part: ms of a chunk}}"""
    out = {}
    for block in re.split(r"(?=RES ==== profile \d+)", text)[1:]:
        T = int(re.match(r"RES ==== profile (\d+)", block)[1])
        ms = {a.strip(): float(v) for a, v in re.findall(r"^RES   (\S[^\n]{17}) +([\d.]+) +(?:nan|[\d.]+) +-?[\d.]+$", block, re.M)}
        whole = float(re.search(r"SUMMARY 42 layers from layers 0-5: ([\d.]+) ms", block)[1])
        assert abs(sum(ms.values()) - whole) < 0.05 * len(ms) + 0.1, (T, sum(ms.values()), whole)
        slide = re.search(r"RES -- sliding \((\d+) in the model\): .*?swa ([\d/]+)", block)
        v = [float(x) for x in slide[2].split("/")]
        ms["swa"] = int(slide[1]) * sum(v) / len(v) / 1e3
        ms["sparse"] = ms.pop("attention") - ms["swa"]
        out[T] = {g: sum(ms.pop(p, 0.0) for p in ps) for g, ps in GROUPS.items()} | {REST: 0.0}
        out[T][REST] = sum(ms.values())
        assert abs(sum(out[T].values()) - whole) < 0.05 * 40, T
    return out


def floors(n):
    """{part: FPU floor in s} of a prompt's first n tokens"""
    out = dict.fromkeys(NAMES, 0.0)
    for at in range(0, n, C):
        T = min(C, n - at)
        f0, f = F.parts(T, 0), F.parts(T, at)
        for i in range(41):
            x, dsa = F.layer(i, T, at, 3)[0], i in F.DSA
            own = f["attention"][dsa] / 1e6  # with the head matmuls that run inside the attention's program
            if dsa:
                out["Sparse attention, at position 0"] += f0["attention"][1] / 1e6
                out[GROWS] += own - f0["attention"][1] / 1e6
            else:
                out["Sliding attention"] += own
            out["Experts"] += x.get("experts", 0)
            out[REST] += x.get("mlp", 0)
            out["Matmuls: attention, o_proj, router and shared expert"] += sum(x.values()) - own - x.get("experts", 0) - x.get("mlp", 0)
        out["Sparse attention, at position 0"] += (96 * 18 + 32 * 64) * 3 * T / 32 * 16 / F.CHIPS / F.CORES / F.HZ  # layer 41: latents and keys
    return out


def main(path, given):
    text = open(path, errors="replace").read()
    prof = profiles(text)
    s = {int(n): float(t) for n, t in re.findall(r"RES TABLE (\d+) tokens: prefill ([\d.]+) s", text)} | given
    first = {int(n): float(t) for n, t in re.findall(r"RES TABLE (\d+) tokens:.*?first token ([\d.]+) s", text)}
    print("| Tokens | Prefill, s | First token, s | FPU floor, s | FPU utilization | Gap, s |\n|---|---|---|---|---|---|")
    rows = {}
    for n, t in sorted(s.items()):
        T, fl = 128 if n <= 128 else C, floors(n)
        k = -(-(n - 1) // T)
        ms = {g: v * k / 1e3 for g, v in prof[T].items()}
        ms[GROWS] = t - sum(ms.values())
        rows[n] = ms, fl
        total = sum(fl.values())
        print(f"| {n:,} | {t:.3f} | {first[n]:.3f} | {total:.4f} | {total / t:.3f} | {t - total:.3f} |" if n in first and n not in given else f"| {n:,} | {t:.3f} (given) | - | {total:.4f} | {total / t:.3f} | {t - total:.3f} |")
    print("\nGap part by part: seconds, FPU floor in brackets, share of the whole gap\n\n| Part | " + " | ".join(f"{n:,}" for n in sorted(rows)) + " |\n|---|" + "---|" * len(rows))
    for g in NAMES:
        line = []
        for n in sorted(rows):
            ms, fl = rows[n]
            gap = sum(ms.values()) - sum(fl.values())
            d = 4 if n <= 128 else 3 if n <= C * 16 else 2
            line.append(f"{ms[g]:.{d}f} ({fl[g]:.{d}f}), {100 * (ms[g] - fl[g]) / gap:.0f} %")
        print(f"| {g} | " + " | ".join(line) + " |")


if __name__ == "__main__":
    main(sys.argv[1], {int(a.split("=")[0]): float(a.split("=")[1]) for w in sys.argv[2:] for a in w.split(",")})
