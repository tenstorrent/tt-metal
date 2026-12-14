"""t1856: rows of the A/B job. Usage: rows1856.py <results.jsonl>

One process rendered blocks t:X h:X h:Y t:Y (t: the tip's rotary-table build, h: the head's). A clip's kind is what
changed against the clip before it in the plan; the first clip of a block is no row. Prints per kind and arm the seconds
between forwards, the table-build seconds and the clip seconds, then the byte compare of each clip between the arms.
"""
import json
import re
import statistics as st
import sys

rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
rows = [r for r in rows if "call_s" in r and r.get("rope_arm")]
KINDS = ("steady", "new voice", "new prompt", "new pictures")
cells, by_token, left_out, compiles = {}, {}, [], []
prev = None
for r in rows:
    tok = re.sub(r"-a[th]$", "", r["token"])
    by_token.setdefault(tok, {})[r["rope_arm"]] = r
    now = (r["case"], r["voice"], r["prompt_case"])
    block_start = prev is None or prev["rope_arm"] != r["rope_arm"] or r["seed"] in (42, 52)
    if block_start or r.get("warm_up_clip") or r.get("first_clip_of_process"):
        left_out.append(r["token"])
    else:
        was = (prev["case"], prev["voice"], prev["prompt_case"])
        kind = (
            "steady" if now == was else
            "new pictures" if now[0] != was[0] else
            "new voice" if now[1] != was[1] else "new prompt"
        )  # fmt: skip
        meta = [s for n, _, s in r["setup_calls"] if n == "_device_metadata"]
        cells.setdefault((kind, r["rope_arm"]), []).append(
            (r["stages"]["between_forwards_s"], sum(meta), sum(r["rope_build_s"]), r["call_s"], r["load1"], len(meta))
        )
        if r.get("trace_captures") or re.search(r"[1-9]", str(r.get("program_cache_misses") or "")):
            compiles.append(r["token"])
    prev = r

mean = lambda xs: st.mean(xs) if xs else float("nan")
print(
    f"rows {len(rows)}, left out (first of a block) {len(left_out)}, measured clips with a compile: {compiles or 'none'}"
)
print(
    f"chip clock {sorted({tuple(r['aiclk']) for r in rows})}, host load {min(r['load1'] for r in rows):.0f}-{max(r['load1'] for r in rows):.0f}"
)
print("kind | arm | n | between forwards s (each) | table calls s | rotary build s | clip s | rebuilds a clip")
for kind in KINDS:
    for arm in "th":
        c = cells.get((kind, arm), [])
        print(
            f"{kind} | {'tip' if arm == 't' else 'head'} | {len(c)} | {mean([x[0] for x in c]):.3f} ({' '.join(f'{x[0]:.3f}' for x in c)})"
            f" | {mean([x[1] for x in c]):.3f} | {mean([x[2] for x in c]):.3f} | {mean([x[3] for x in c]):.2f} | {sorted({x[5] for x in c})}"
        )
changed = {a: [x for k in KINDS[1:] for x in cells.get((k, a), [])] for a in "th"}
steady = {a: cells.get(("steady", a), []) for a in "th"}
for name, col in (("between forwards", 0), ("table calls", 1), ("rotary build", 2), ("clip", 3)):
    t, h = mean([x[col] for x in changed["t"]]), mean([x[col] for x in changed["h"]])
    st_t, st_h = mean([x[col] for x in steady["t"]]), mean([x[col] for x in steady["h"]])
    print(
        f"ROWS {name}: changed clips tip {t:.3f} head {h:.3f} saved {t - h:.3f} s (n {len(changed['t'])}/{len(changed['h'])}) | steady tip {st_t:.3f} head {st_h:.3f}"
    )
same = diff = 0
for tok, pair in sorted(by_token.items()):
    if len(pair) < 2:
        continue
    eq = all(pair["t"][k] == pair["h"][k] for k in ("frames_sha256", "audio_sha256", "latent_sha256"))
    same, diff = same + eq, diff + (not eq)
    if not eq:
        print(
            f"DIFFERS {tok}: "
            + ", ".join(k for k in ("frames_sha256", "audio_sha256", "latent_sha256") if pair["t"][k] != pair["h"][k])
        )
print(f"ROWS byte compare tip against head (frames, sound, latent sha256): {same} clips equal, {diff} differ")
