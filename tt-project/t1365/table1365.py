#!/usr/bin/env python3
"""Task 1365: the table and the per-clip readings by RULE-REFS.txt, from the rows refs1365.py wrote.

  table1365.py OURS.jsonl CHECK.jsonl REFS.jsonl|- OUT.txt OUT.json
CHECK rows are tagged check-<console|chili>-<A|B>-<our clip tag> (rule 7's check clip) or extra-... (one more
clip of ours re-encoded the same way: for information, decides nothing). No number is chosen here: every
threshold is the rule's.
"""
import json
import statistics as st
import sys

WHO = {"ttc": ("tenstorrent/minimax-h3-fl2va-lightx2v", "TT Console"), "chili": ("Mystic (assumed)", "Chili"),
       "lx": ("h3-lightx2v", "our serving"), "hf": ("h3-hyperflow", "our serving"),
       "em": ("h3-10eros-max", "our serving"), "my": ("h3-10eros-max-mystic", "our serving"),
       "row44-erosmax4": ("erosmax, 4 forwards (file name)", "ours, row44 folder"),
       "row44-erosmax8": ("erosmax, 8 forwards (file name)", "ours, row44 folder"),
       "row44-mystic4": ("mystic, 4 forwards (file name)", "ours, row44 folder"),
       "row44-mystic8": ("mystic, 8 forwards (file name)", "ours, row44 folder")}
NAMED = ("text", "leaves")


def load(p):
    return [json.loads(line) for line in open(p)] if p != "-" else []


def group(tag):
    t = tag.split("-", 3)[3] if tag.startswith(("check-", "extra-")) else tag
    return t.rsplit("-s", 1)[0]


def grid(row):
    """Rule 4: valid tiles at or above the clip's median detail, the half with the lowest plain_c, at least 4."""
    tiles = row["tiles"]
    med = st.median(t["detail24"] for t in tiles)
    ok = sorted((t for t in tiles if t["valid"] and t["detail24"] >= med), key=lambda t: t["comp"]["plain"])
    if len(ok) < 4:
        return None
    pick = ok[:max(4, (len(ok) + 1) // 2)]
    r = [t["comp"]["R"] for t in pick]
    r4 = [st.median(t["comp"]["R4"][p] for t in pick) for p in range(4)]
    return dict(R=st.median(r), n=len(pick), valid=len(ok), share=sum(v >= 1.3 for v in r) / len(r),
                L=st.median(t["comp"]["L"] for t in pick), plain=st.median(t["comp"]["plain"] for t in pick),
                R4=r4, c3=st.median(t["comp"]["c3"] for t in pick), c5=st.median(t["comp"]["c5"] for t in pick),
                sh17=[st.median(t["comp"]["sh17"][k] for t in pick) for k in range(17)])


def candidates(row):
    """Every read of a clip: (name, kind, window, usable-by-itself, numbers)."""
    out = []
    for w in NAMED:
        x = row[w]
        out.append((f"{w} R", "R", w, x["still"], dict(R=x["R1360"], L=x["L1360"], plain=x["plain1360"],
                                                         R4=x["raw"]["R4"], c3=x["raw"]["c3"], c5=x["raw"]["c5"],
                                                         sh17=x["raw"]["sh17"])))
    for w in NAMED:
        x = row[w]
        out.append((f"{w} Rc", "Rc", w, x["valid"], x["comp"]))
    g = grid(row)
    out.append(("grid Rc", "grid", "grid", g is not None, g))
    return out


def calibrate(ours):
    """Rule 4: Rc of a window, and the grid, may decide only if they read 1.3+ on 80% of our pulsing still rows."""
    use, note = {}, {}
    for w in NAMED:
        base = [r for r in ours if r[w]["still"] and r[w]["R1360"] >= 1.3]
        hit = [r for r in base if r[w]["comp"]["R"] >= 1.3]
        use[w] = bool(base) and len(hit) / len(base) >= 0.8
        note[w] = f"{len(hit)}/{len(base)}"
    base = [r for r in ours if any(r[w]["still"] and r[w]["R1360"] >= 1.3 for w in NAMED)]
    hit = [r for r in base if (grid(r) or {"R": 0})["R"] >= 1.3]
    use["grid"] = bool(base) and len(hit) / len(base) >= 0.8
    note["grid"] = f"{len(hit)}/{len(base)}"
    return use, note


def deciding(row, use):
    for name, kind, w, ok, x in candidates(row):
        if ok and (kind == "R" or use[w]):
            return name, kind, w, x
    return None


def power(ours, use):
    """Rule 6: the median plain level of our own pulsing rows, per read."""
    lv = {}
    for r in ours:
        for name, kind, w, ok, x in candidates(r):
            if ok and x["R"] >= 1.3:
                lv.setdefault(name, []).append(x["plain"])
    return {k: st.median(v) for k, v in lv.items()}


def reading(row, use, plain0, e4=None):
    """The clip's reading by rule 5 and 6: pulse, pulse-other-layout, none, weak or unknown."""
    d = deciding(row, use)
    if d is None:
        return dict(read="not readable", verdict="unknown")
    name, kind, w, x = d
    e4 = (e4 or {}).get(name)
    p4 = max(range(4), key=lambda p: x["R4"][p])
    r4, c = x["R4"][p4], max(x["c3"], x["c5"])
    out = dict(read=name, R=x["R"], L=x["L"], plain=x["plain"], R4=r4, p4=p4, c=c,
               rank0=1 + sum(v > x["sh17"][0] for v in x["sh17"]), best17=max(range(17), key=lambda k: x["sh17"][k]),
               bestR17=max(x["sh17"]))
    bf = row["meta"]["types"]["B"] > 0
    pph = max(range(4), key=lambda p: row["meta"]["p_by_phase4"][p])
    if x["R"] >= 1.3:
        out["verdict"] = "pulse"
    elif r4 >= 1.3 and (r4 - 1) >= 2 * (c - 1):
        if bf and p4 == pph:
            out["verdict"] = "unknown (read 4 on the P-frame phase: cannot be told from the encoder)"
        elif bf and (e4 is None or (r4 - 1) < 2 * (e4 - 1)):
            out["verdict"] = "unknown (read 4 under the encoder floor)"
        else:
            out["verdict"] = "pulse, other layout"
    elif x["R"] < 1.15:
        ref = plain0.get(name)
        out["power"] = None if ref is None else x["plain"] / ref
        out["verdict"] = "none" if ref is not None and x["plain"] <= 1.5 * ref else "unknown (no detection power)"
    else:
        out["verdict"] = "weak"
    return out


def lines(row, use, rd):
    m, tag = row["meta"], row["tag"]
    model, who = WHO[group(tag)]
    if tag.startswith(("check-", "extra-")):
        who = "ours, re-encoded here (%s settings, %s%s)" % (
            tag.split("-")[1], "crf" if tag.split("-")[2] == "A" else "average bitrate",
            "; rule 7's check clip" if tag.startswith("check-") else "; for information")
    e = m["enc"]
    head = (f"{tag} | {model} | {who} | {m['frames']} frames | {m['rate']} | {m['w']}x{m['h']} | "
            f"{m['bytes'] / 1e6:.2f} MB | video {m['bitrate'] / 1e6:.2f} Mbit/s | {m['codec']} x264 {m['x264']} "
            f"{'crf=' + e['crf'] if e['rc'] == 'crf' else 'abr=' + e['bitrate']} bframes={e['bframes']} "
            f"(I{m['types']['I']} P{m['types']['P']} B{m['types']['B']})"
            + (f" | frame time steps not 1/24 s: {m['odd_steps']}" if m.get("odd_steps") else ""))
    if not row.get("fits"):
        return [head, "  re-timed, cannot be compared"]
    out = [head]
    for name, kind, w, ok, x in candidates(row):
        if x is None:
            out.append(f"  {name:<10} no row (fewer than 4 valid tiles)")
            continue
        if kind == "grid":
            state = f"n={x['n']} of {x['valid']} valid, share>=1.3 {x['share']:.2f}"
        elif kind == "R":
            state = f"still={'yes' if ok else 'no'} ({row[w]['c133']:.2f},{row[w]['c242']:.2f})"
        else:
            state = f"valid={'yes' if ok else 'no'} (shift<=1px on {row[w]['shift_ok']:.2f}, median {row[w]['shift_med']:.2f}px)"
        p4 = max(range(4), key=lambda p: x["R4"][p])
        mark = " <- deciding" if rd.get("read") == name else ""
        out.append(f"  {name:<10} read17 shift0 ratio {x['R']:.2f}  L {x['L']:.3f}  plain {x['plain']:.3f} | "
                   f"read4 best phase {p4} ratio {x['R4'][p4]:.2f} (floor {max(x['c3'], x['c5']):.2f}) | "
                   f"best of 17 shifts: {max(range(17), key=lambda k: x['sh17'][k])} at {max(x['sh17']):.2f} | "
                   f"{state}{mark}")
    v = rd["verdict"] + (f" (plain {rd['power']:.2f}x our pulsing rows)" if rd.get("power") else "")
    out.append(f"  reading: {v}")
    return out


def main(p_ours, p_check, p_refs, out_txt, out_json):
    ours, check, refs = load(p_ours), load(p_check), load(p_refs)
    use, note = calibrate(ours)
    plain0 = power(ours, use)
    res = {"usable": use, "usable_counts": note, "plain0": plain0, "clips": {}}
    e4 = {}
    for r in check:                                   # encoder floor of read 4: the A re-encode with the Console's settings
        if r["tag"].startswith("check-console-A-") and r.get("fits"):
            e4["ttc"] = {name: max(x["R4"]) for name, kind, w, ok, x in candidates(r) if x is not None}
    txt = ["Sign-text pulse on reference clips beside ours (task 1365). Rule: RULE-REFS.txt. All reads from mp4 files.",
           "ratio = L / plain: change in grey levels at the frames where a new latent frame starts (L) over the other",
           "frames (plain), stored Y plane, frames after 24. R = window as it is; Rc = global motion compensated.",
           f"Rc may decide (reads 1.3+ on our own pulsing still rows): text {note['text']}, leaves {note['leaves']}, "
           f"grid {note['grid']} -> usable {use}", ""]
    for title, rows_ in (("REFERENCES", refs), ("OURS, RE-ENCODED WITH THE REFERENCE'S SETTINGS (rule 7)", check),
                         ("OURS, AS SERVED", ours)):
        txt.append("== " + title)
        for r in rows_:
            rd = reading(r, use, plain0, e4.get(group(r["tag"]))) if r.get("fits") else dict(verdict="re-timed")
            res["clips"][r["tag"]] = rd
            txt += lines(r, use, rd)
        txt.append("")
    res["references"] = {}
    for ref, mate, kind in (("ttc", "lx", "console"), ("chili", "my", "chili")):
        v = [res["clips"].get(f"{ref}-s{sd}", {}).get("verdict", "missing") for sd in (42, 43, 44)]
        mv = [res["clips"].get(f"{mate}-s{sd}", {}).get("verdict", "missing") for sd in (42, 43, 44)]
        # rule 7: the check clip's own deciding still window, read as it is in the re-encode
        same, ok = {}, {}
        for r in check:
            if not r["tag"].startswith(f"check-{kind}-"):
                continue
            k, src = r["tag"].split("-")[2], r["tag"].split("-", 3)[3]
            sr = res["clips"].get(src, {})
            w = (sr.get("read") or "").split(" ")[0]
            if not r.get("fits") or not sr.get("read", "").endswith(" R") or sr.get("R", 0) < 1.3:
                same[k], ok[k] = f"{src}: no still-window pulse row to check", False
                continue
            same[k] = f"{src} {w} R {sr['R']:.2f} -> {r[w]['R1360']:.2f} (still={'yes' if r[w]['still'] else 'no'})"
            ok[k] = bool(r[w]["R1360"] >= 1.3)
        n_pulse = sum(x.startswith("pulse") for x in v)
        n_none = sum(x == "none" for x in v)
        if not refs:
            ans = "not read yet"
        elif not ok.get("A"):
            ans = "cannot be decided (encode): our check clip does not read 1.3 in the same window after the A re-encode"
        elif n_pulse >= 2:
            ans = "pulses like ours"
        elif n_none >= 2 and ok.get("B") and sum(x.startswith("pulse") for x in mv) >= 2:
            ans = "does not pulse, so it sits in our port"
        elif n_none >= 2 and not ok.get("B"):
            ans = "cannot be decided (encode): the check clip loses its pulse at the reference's bitrate (B)"
        else:
            ans = "cannot be decided (motion, weak rows or layout: see the clips' readings)"
        res["references"][ref] = dict(seeds=v, ours_same_model=mv, check_ok=ok, check_same_window=same, answer=ans)
        txt.append(f"ANSWER {ref}: {ans} | seeds 42,43,44: {v} | our {mate}: {mv} | check clip, same window, as "
                   f"served -> re-encoded: {same} | passes: {ok}")
    open(out_txt, "w").write("\n".join(txt) + "\n")
    json.dump(res, open(out_json, "w"), indent=1)
    for k, v in res["clips"].items():
        print(k, v.get("read"), "R=%.2f" % v["R"] if "R" in v else "", v["verdict"])
    print("usable", use, note)
    print(json.dumps(res["references"], indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
