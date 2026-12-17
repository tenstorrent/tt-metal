"""Task 2047: the table under ROWS.md's head, from the rows of read2047.py.
  python3 -I rows2047.py <new read jsonl>... -- <saved old read jsonl>...
Old columns and old verdict as tt-project/t2037/rows2037.py (task 2003's line); the rule as written in ROWS.md's head.
Prints markdown: the table, the rows whose verdict changes, the spans read alone, the check against the saved reads."""
import json
import re
import sys

SHORT = "The quick delivery arrives on Tuesday morning before the market opens."
LONG = SHORT[:-1] + ", so please check the front door and sign for the boxes."
MAX_EXTRA, MIN_UNDERSTOOD = 3, 0.7
WHAT = {
    "default": "text form, 6 forwards (default), seed 42", "fast": "text form, 4 forwards (fast), seed 42",
    "lofi6": "text form, LoFi arm, seed 42", "steve_raw": "voice form, the raw clip Steve heard (task 1808), seed 42",
    "voice_new": "voice form, reference at its own length, before the fix, seed 42",
    "voicepad": "voice form, padded reference, seed 42", "voicerows": "voice form, bisect arm (voice rows), seed 42",
    "voicenofloor": "voice form, bisect arm (no floor), seed 42", "voicefix": "voice form with the padding fix, seed 42",
    "own": "voice form, reference at its own length", "pad": "voice form, padded reference",
    "cv": "voice form with the limiter (part C)", "ct42": "text form, default, with the limiter, seed 42",
    "cf": "text form, fast, with the limiter", "dn": "voice form, denoised reference (part D)",
    "vl": "voice form, 22-word line", "ct": "text form, default", "vf": "voice form, final head af9b6fc1e621",
}
ORDER = ["default", "fast", "lofi6", "ct42", "cf42", "ct43", "ct44", "steve_raw", "voice_new", "voicerows", "voicenofloor",
         "voicepad", "voicefix", "own43", "own44", "pad43", "pad44", "cv42", "cv43", "cv44", "dn42", "dn43", "dn44",
         "vl43", "vl44", "vf42", "vf43", "vf44"]


def what(label):
    if label in WHAT:
        return WHAT[label]
    mm = re.fullmatch(r"(text|voice)-s(\d+)-(plain|cue)", label)
    if mm:
        return f"task 2037: {mm[1]} form, seed {mm[2]}, {'with the silence cue' if mm[3] == 'cue' else 'plain'}"
    mm = re.fullmatch(r"([a-z]+)(\d+)", label)
    return f"{WHAT[mm[1]]}, seed {mm[2]}"


def is_text(label):
    return label.startswith("text-") or label in ("default", "fast", "lofi6") or label[:2] in ("ct", "cf")


def toks(text):
    return re.sub(r"[^a-z0-9' ]", " ", text.lower().replace("-", " ")).split()


def lcs(a, b):
    t = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) - 1, -1, -1):
        for k in range(len(b) - 1, -1, -1):
            t[i][k] = t[i + 1][k + 1] + 1 if a[i] == b[k] else max(t[i + 1][k], t[i][k + 1])
    return t[0][0]


def load(paths):
    rows = {}
    for p in paths:
        for l in open(p):
            i = l.find("{")
            if i >= 0:
                r = json.loads(l[i:])
                rows[r["label"]] = r
    return rows


def judge(r):
    line = toks(LONG if r["label"].startswith("vl") else SHORT)
    heard = [t for w in r["words"] for t in toks(w[0])]
    n = lcs(line, heard)
    d = {"heard": len(heard), "line_words": n, "of": len(line), "extra": len(heard) - n,
         "understood": round(r["words_understood"], 2), "likeness": r.get("likeness_span")}
    d["inside"] = d["extra"] <= MAX_EXTRA and d["understood"] >= MIN_UNDERSTOOD
    d["not_clean"] = r["unread_loud_s"] >= 1.0 or r["span_words"] > 0
    return d


def main():
    cut = sys.argv.index("--")
    new, old = load(sys.argv[1:cut]), load(sys.argv[cut + 1 :])
    labels = [l for l in ORDER if l in new] + sorted(l for l in new if l not in ORDER)
    print("| clip | what it is | words heard | line words in order | extra words | understood | likeness | old verdict "
          "| at speech level s | unread s | longest span s | span words | unread s, no cap | by the rule | verdict changes |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    changed, missing, unclean_out, differ, spans = [], [], [], [], []
    for lab in labels:
        r = new[lab]
        if "missing" in r:
            missing.append(f"{lab}: {r['missing']}")
            print(f"| {lab} | {what(lab)} | missing | | | | | | | | | | | missing | |")
            continue
        d = judge(r)
        lik = "-" if is_text(lab) or d["likeness"] is None else f"{d['likeness']:.3f}"
        rule = "NOT CLEAN" if d["not_clean"] else "clean"
        ch = "YES" if d["inside"] and d["not_clean"] else "no"
        if ch == "YES":
            changed.append(lab)
        elif d["not_clean"]:
            unclean_out.append(lab)
        print(f"| {lab} | {what(lab)} | {d['heard']} | {d['line_words']} of {d['of']} | {d['extra']} | {d['understood']:.2f} "
              f"| {lik} | {'INSIDE' if d['inside'] else 'OUTSIDE'} | {r['loud_s']} | {r['unread_loud_s']} "
              f"| {r['longest_span_s']} | {r['span_words']} | {r['unread_loud_s_nocap']} | {rule} | {ch} |")
        for s in r["spans"]:
            spans.append(f"- {lab}: {s['t0']}-{s['t1']} s, {s['rms_db']} dBFS, {s['words']} words: \"{s['text']}\"")
        for w in r["capped_words"]:
            spans.append(f"- {lab}: word \"{w[0]}\" timed {w[1]}-{w[2]} s, cover cut to 1 s")
        if lab in old and old[lab].get("text", "").strip() != r["text"].strip():
            differ.append(f"- {lab}: saved read \"{old[lab].get('text', '').strip()}\" | this read \"{r['text'].strip()}\"")
    print(f"\nRows read: {len(labels) - len(missing)} of {len(labels)}. Missing: {len(missing)}"
          + ("" if not missing else " (" + "; ".join(missing) + ")") + ".")
    print(f"Verdict changes (INSIDE by the old line, NOT CLEAN by the rule): {len(changed)}"
          + ("" if not changed else ": " + ", ".join(changed)) + ".")
    print(f"OUTSIDE by the old line and also NOT CLEAN by the rule (verdict stays OUTSIDE): {len(unclean_out)}"
          + ("" if not unclean_out else ": " + ", ".join(unclean_out)) + ".")
    print("\n### Stretches read alone, and words whose cover the cap cut\n")
    print("\n".join(spans) if spans else "None.")
    n_old = sum(1 for l in labels if l in old)
    print(f"\n### This read against the saved reads ({n_old} of {len(labels)} clips have a saved read)\n")
    print("\n".join(differ) if differ else "The words of every clip equal the saved read.")
    print("\nJSON", json.dumps({"rows": len(labels) - len(missing), "missing": missing, "changed": changed,
                                "unclean_outside": unclean_out, "differ": len(differ)}))


if __name__ == "__main__":
    main()
