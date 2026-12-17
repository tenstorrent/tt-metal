# Task 2037: the rows and the verdict by PASSLINE.md, from task 2003's reader rows and metrics rows.
#   python -I rows2037.py <read-text.jsonl> <metrics-text.log> [<read-voice.jsonl> <metrics-voice.log>]
# Per clip: words heard, line words found in order (LCS of 11), extra words (heard - LCS), words after the last
# line word, the second the line ends, share of the line understood, likeness (voice form), clipped samples, LUFS.
import json
import re
import sys

LINE = "The quick delivery arrives on Tuesday morning before the market opens."
MAX_EXTRA, MIN_UNDERSTOOD, MIN_LIKENESS = 3, 0.7, 0.52


def toks(text):
    return re.sub(r"[^a-z0-9' ]", " ", text.lower().replace("-", " ")).split()


def lcs_pairs(a, b):
    n, m = len(a), len(b)
    t = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for k in range(m - 1, -1, -1):
            t[i][k] = t[i + 1][k + 1] + 1 if a[i] == b[k] else max(t[i + 1][k], t[i][k + 1])
    i = k = 0
    pairs = []
    while i < n and k < m:
        if a[i] == b[k]:
            pairs.append((i, k))
            i += 1
            k += 1
        elif t[i + 1][k] >= t[i][k + 1]:
            i += 1
        else:
            k += 1
    return pairs


def clip_row(r, met):
    line = toks(LINE)
    words = [(toks(w[0]), w[1], w[2]) for w in r.get("words", [])]
    heard = [(t, w[1], w[2]) for w in words for t in w[0]]
    pairs = lcs_pairs(line, [h[0] for h in heard])
    last = pairs[-1][1] if pairs else -1
    extra = len(heard) - len(pairs)
    row = {"label": r["label"], "heard": len(heard), "line_words": len(pairs), "extra": extra,
           "after_line": len(heard) - 1 - last if pairs else len(heard),
           "line_ends_s": round(heard[last][2], 2) if pairs else None,
           "last_word_s": round(heard[-1][2], 2) if heard else None,
           "understood": round(r["words_understood"], 2), "likeness": r.get("likeness_span"),
           "clipped": met.get("at_or_over_full_scale"), "lufs": met.get("lufs"), "text": r["text"].strip()}
    row["inside"] = extra <= MAX_EXTRA and row["understood"] >= MIN_UNDERSTOOD
    return row


def form_rows(read_path, met_path):
    met = {}
    for l in open(met_path):
        if "T2003 row " in l:
            m = json.loads(l.split("T2003 row ", 1)[1])
            met[m["label"]] = m
    last = {}
    for l in open(read_path):
        if l.strip():
            r = json.loads(l)
            last[r["label"]] = r
    return {lab: clip_row(r, met.get(lab, {})) for lab, r in last.items()}


def main():
    rows, verdict = {}, []
    for i in range(1, len(sys.argv) - 1, 2):
        rows.update(form_rows(sys.argv[i], sys.argv[i + 1]))
    print("| form | seed | prompt | words heard | line words in order (of 11) | extra words | line ends (s) | last word (s) "
          "| understood | likeness | clipped (>=0.9999) | LUFS | inside the line |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for lab in sorted(rows, key=lambda s: (s.split("-")[0], s.split("-")[1], s.split("-")[2] != "plain")):
        r = rows[lab]
        form, seed, kind = lab.split("-")
        lik = "-" if form == "text" or r["likeness"] is None else f"{r['likeness']:.3f}"
        print(f"| {form} | {seed[1:]} | {kind} | {r['heard']} | {r['line_words']} | {r['extra']} | {r['line_ends_s']} | "
              f"{r['last_word_s']} | {r['understood']:.2f} | {lik} | {r['clipped']} | {r['lufs']} | "
              f"{'yes' if r['inside'] else 'no'} |")
    print()
    for lab in sorted(rows):
        print(f"- {lab}: \"{rows[lab]['text']}\"")
    print()
    ok = True
    for form in sorted({k.split("-")[0] for k in rows}):
        for seed in (42, 43, 44):
            r = rows.get(f"{form}-s{seed}-cue")
            if r is None:
                ok = False
                verdict.append(f"{form} s{seed} cue: no row")
                continue
            if not r["inside"]:
                ok = False
                verdict.append(f"{form} s{seed} cue: outside the line (extra {r['extra']}, understood {r['understood']:.2f})")
            if form == "voice" and (r["likeness"] is None or r["likeness"] < MIN_LIKENESS):
                ok = False
                verdict.append(f"voice s{seed} cue: likeness {r['likeness']} under {MIN_LIKENESS}")
    forms = sorted({k.split("-")[0] for k in rows})
    print(f"VERDICT ({'+'.join(forms)}): {'PASS' if ok else 'MISS'}" + ("" if ok else ": " + "; ".join(verdict)))
    print("ROWSJSON " + json.dumps(rows))


main()
