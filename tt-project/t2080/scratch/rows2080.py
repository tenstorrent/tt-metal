"""Task 2080: rows of the HyperFlow 8 clips of job 432's request, in task 2073's row form (its hf8rows.py / ROWS-hf8.md),
with task 2073's baseline rows copied beside them.  python rows2080.py <rows.jsonl> <rows-signal.json> <ROWS-hf8.md> <out.txt>
A recognizer's text judges no word; nobody listened."""
import json
import sys

rows = {json.loads(l)["label"]: json.loads(l) for l in open(sys.argv[1]) if l.strip()}
sig = {r["label"]: r for r in json.load(open(sys.argv[2]))}
base = [l.rstrip("\n") for l in open(sys.argv[3])]
out = []
f2 = lambda v: "none" if v is None else f"{v:.2f}"
hz = lambda p: "none" if not p or "f0_median" not in p else f'{p["f0_median"]:.0f}'
out.append(
    "ROWS, HyperFlow 8 forwards on job 432's exact request (first + last + voice.wav, two-speaker prompt), read with "
    "task 2073's reader (read2073.py, unchanged, on yyz2-c31u02) and signal rows (sig2073.py, on blx04). "
    "No listen done; a recognizer's text judges no word."
)
out.append(
    "clip | likeness to voice.wav, whole / hedgehog's line / rabbit's line | hedgehog-rabbit | pitch Hz, whole / hedgehog / rabbit "
    "| hedgehog's line, recognizer 1 (of 10) / 2 | rabbit's line, recognizer 1 (of 13) / 2 | words outside the lines (rec 1) "
    "| LUFS, samples at full scale | left against right: correlation, side under mid whole / 1-2 kHz"
)
for lab, r in rows.items():
    if "missing" in r:
        out.append(f"{lab} | MISSING {r['missing']}")
        continue
    h, b = r["speakers"]["hedgehog"], r["speakers"]["rabbit"]
    g = sig.get(lab, {})
    st = g.get("stereo", {})
    out.append(
        f'{lab} | {f2(r.get("likeness_whole"))} / {f2(h.get("likeness_to_reference"))} / {f2(b.get("likeness_to_reference"))} '
        f'| {f2(r.get("likeness_hedgehog_rabbit"))} | {hz(r.get("pitch_whole"))} / {hz(h.get("pitch"))} / {hz(b.get("pitch"))} '
        f'| {h["heard_in_order"]} of {h["line_words"]} / "{h.get("second_recognizer")}" '
        f'| {b["heard_in_order"]} of {b["line_words"]} / "{b.get("second_recognizer")}" | {r.get("n_extra")} '
        f'| {g.get("lufs")}, {g.get("samples_at_full_scale")} | {st.get("corr")}, {st.get("side_vs_mid_db")} / {st.get("side_vs_mid_db_1_2k")}'
    )
    out.append(f"   exact: likeness whole {r.get('likeness_whole')} hedgehog {h.get('likeness_to_reference')} rabbit {b.get('likeness_to_reference')}; "
               f"pitch whole {r.get('pitch_whole')}; peak {g.get('peak')}; seconds {g.get('seconds')}")
    out.append(f"   rec1: {r.get('text')}")
    out.append(f"   rec2 whole: {r.get('second_text')}")
    out.append(f"   left: {r.get('text_left')} | right: {r.get('text_right')}")
    out.append(f"   missed (rec 1): hedgehog {h.get('missed')} rabbit {b.get('missed')}; line times hedgehog {h.get('t0')}-{h.get('t1')} rabbit {b.get('t0')}-{b.get('t1')}")
    out.append(f"   outside the lines: {[w[0] for w in r.get('extra_words', [])]}")
    out.append(f"   doubtful: {[(d['word'], d['prob'], d['read_alone'], d['second_alone']) for d in r.get('doubtful_words', [])]}")
    out.append("")
out.append(f"BASELINE rows, copied unchanged from task 2073's record {sys.argv[3]} (its own header line first):")
keep = [l for l in base if l.startswith(("clip |", "HF8 voice", "HF8 no voice", "Flash ", "Reference pitch"))]
out.extend(keep)
out.append("Limits of the baseline (task 2073's notes): the task 1785 HF8 clips used a one-speaker prompt (the rabbit's 11 words), "
           "the same two pictures in another encode, and the same voice recording 6.4 dB lower (the reader's pitch moves about 20 Hz with that level); "
           "Flash rows are on job 432's two-speaker prompt.")
open(sys.argv[4], "w").write("\n".join(out) + "\n")
print("\n".join(out[:2 + 9 * len(rows)])[:6000])
