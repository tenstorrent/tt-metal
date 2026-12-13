"""Task 1722: the rows of the device pair. Usage: rows1722b.py <out/run folder>. Writes <folder>/rows.md and rows.short."""
import json, sys
from pathlib import Path

O = Path(sys.argv[1])
out = []
short = []
clips = {}
J603 = {
    "a5-s42": ("8f51c38b2981", "65973b7642bb"),
    "a8-s42": ("12b036e1026d", "fb32480ebd2e"),
    "anc-s42": ("b8872b87d7b1", "56a8797e1572"),
}
KEYS = (
    "encode_references",
    "ref_encode:audio",
    "encode_prompt",
    "_denoise",
    "_decode_video",
    "_decode_audio",
    "export",
)
arms = sorted(
    (d.name for d in O.iterdir() if (d / "results.jsonl").exists()), key=lambda a: (not a.startswith("base"), a)
)
for arm in arms:
    recs = [json.loads(l) for l in (O / arm / "results.jsonl").read_text().splitlines() if l.strip()]
    sha = next((r.get("sha") or r.get("tree") for r in recs if r.get("sha") or r.get("tree")), None)
    out.append(f"## arm {arm} (tree {str(sha)[:12]}), box blx04, done={'yes' if (O / arm / 'done').exists() else 'no'}")
    out.append(
        "| clip | warm-up | request s | call s | "
        + " | ".join(KEYS)
        + " | encoder loads | cache misses | load1 | frames sha | audio sha |"
    )
    out.append("|" + "---|" * (len(KEYS) + 9))
    rows = {}
    for r in recs:
        if "name" not in r:
            continue
        t = r.get("timers") or {}
        loads = {k: v.get("s") for k, v in t.items() if "udio" in k and k not in KEYS}
        asha = r.get("audio_sha256")
        rows[r["name"]] = r
        clips[(arm, r["name"])] = (r.get("frames_sha256"), asha)
        out.append(
            f"| {r['name']} | {r.get('warm_up')} | {r.get('request_s')} | {r.get('total_s')} | "
            + " | ".join(str((t.get(k) or {}).get("s")) for k in KEYS)
            + f" | {json.dumps(loads)[:140]} | {r.get('program_cache_misses')} | {r.get('load1_start')} | "
            f"{str(r.get('frames_sha256'))[:12]} | {str(asha)[:12]} |"
        )
    twin = rows.get("anc-s42")
    d = []
    for n, r in rows.items():
        if twin and n != "anc-s42" and not r.get("warm_up"):
            d.append(
                f"{n} {r['total_s'] - twin['total_s']:+.2f} s (encode {((r.get('timers') or {}).get('encode_references') or {}).get('s')})"
            )
    out.append(f"- same job, clip minus twin (anc-s42 {twin and twin['total_s']} s): " + ("; ".join(d) or "no rows"))
    short.append(f"{arm}: " + ("; ".join(d) or "no rows") + f"; twin {twin and twin['total_s']} s")
    for n, (f, a) in J603.items():
        if (arm, n) in clips:
            c = clips[(arm, n)]
            out.append(
                f"- {n} against job 603: frames {'equal' if str(c[0]).startswith(f) else 'DIFFER'}, audio {'equal' if str(c[1]).startswith(a) else 'DIFFER'}"
            )
if len(arms) > 1:
    out.append(f"## bytes against arm {arms[0]}")
    for arm in arms[1:]:
        for (a, n), v in sorted(clips.items()):
            if a == arms[0] and (arm, n) in clips:
                c = clips[(arm, n)]
                line = f"{arm} {n}: frames {'equal' if v[0] == c[0] else 'DIFFER'}, audio {'equal' if v[1] == c[1] else 'DIFFER'}"
                out.append("- " + line)
                short.append(line)
text = (
    f"# task 1722 device pair rows, box blx04 (through its broker), run {O.name}; one arm a job: cross-job, same box\n"
    + "\n".join(out)
    + "\n"
)
(O / "rows.short").write_text(" | ".join(short) + "\n")
(O / "rows.md").write_text(text)
print(text)
