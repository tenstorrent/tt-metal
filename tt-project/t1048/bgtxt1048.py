"""t1048 low-res row: bg.txt from bgstab's rows (bg/rows.jsonl: arm against the 1344x768 control; bg/one.jsonl:
the 1344x756 clips scored alone). Outside rule as confirm1048.py: own-mask swim over 1.5x the control's, or the
static share under 0.7x the control's."""
import json, os, re, sys, time

DEST = "/home/smarton/fasth3/private/fine-noise/lowres-upscale"
CASES = {"c4": "hedgehog", "c1": "owl", "ca": "alley"}


def load(name):
    p = os.path.join(DEST, "bg", name)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def key(label):
    m = re.match(r"(turbo|mystic)-(\d+)f-(\d+x\d+)-dense-(c\w+)-s(\d+)$", label)
    return m.group(1), int(m.group(2)), m.group(3), m.group(4), int(m.group(5))


def main():
    rows, ones = load("rows.jsonl"), load("one.jsonl")
    ctl = {}
    for r in rows:
        mo, fw, _, ca, sd = key(r["label"])
        ctl[(mo, fw, ca, sd)] = r["dense"]
    out = []
    for r in rows:
        mo, fw, sz, ca, sd = key(r["label"])
        d, a = r["dense"], r["arm"]
        ok = r["valid"] and r.get("ratio_own") is not None
        outside = None if not ok else (r["ratio_own"] > 1.5 or a["static_frac"] < 0.7 * d["static_frac"])
        out.append((mo, fw, sz, ca, sd, d["swim_mean"], a.get("own", {}).get("swim_mean"), r.get("ratio_own"),
                    d["static_frac"], a["static_frac"], a.get("mask_iou"), outside, "pair"))
    for r in ones:
        mo, fw, sz, ca, sd = key(r["label"])
        d = ctl.get((mo, fw, ca, sd))
        ok = r["valid"] and d is not None and d.get("valid")
        ratio = round(r["swim_mean"] / max(d["swim_mean"], 1e-6), 3) if ok else None
        outside = None if not ok else (ratio > 1.5 or r["static_frac"] < 0.7 * d["static_frac"])
        out.append((mo, fw, sz, ca, sd, d and d["swim_mean"], r["swim_mean"], ratio, d and d["static_frac"],
                    r["static_frac"], None, outside, "alone"))
    order = {"896x512": 0, "1024x576": 1, "1056x608": 2}
    out.sort(key=lambda t: (t[0] != "turbo", -t[1], order[t[2]], list(CASES).index(t[3]), t[4]))
    L = ["t1048 low-res row: background stability (t990/bgstab.py), written %s"
         % time.strftime("%H:%M PST %m-%d", time.localtime()),
         "export: the row's one export (lossless frames, Lanczos to 1344 wide, x264 veryfast crf 17, no sharpen), the",
         "no-grain files. Attention: dense on every forward in every row and every control.",
         "Each row sets a low-res render beside the 1344x768 control of the same model, forwards, prompt and seed. A",
         "low-res render is its own picture of that prompt and seed, not the control's picture, so swim is read inside",
         "each clip's own static-background mask (px a frame pair, camera move taken out); 'overlap' says how alike the",
         "two masks are (1 = the same).",
         "Rule (the project's, as in the QKV confirm table): outside when the low-res clip swims more than 1.5x its",
         "control, or its static share is under 0.7x the control's.",
         "1024x576 exports are 1344x756 and cannot be paired with a 1344x768 control: scored alone, their own swim over",
         "the control's ('alone' in the last column).",
         "",
         "%-7s %-3s %-9s %-9s %-5s %8s %8s %6s %13s %8s %8s %s" % ("model", "fw", "size", "case", "seed", "ctl swim",
                                                                   "own swim", "ratio", "static c/own", "overlap",
                                                                   "outside", "how")]
    f = lambda v, n=3: "-" if v is None else ("%." + str(n) + "f") % v
    for mo, fw, sz, ca, sd, ds, as_, ra, dsf, asf, iou, outside, how in out:
        L.append("%-7s %-3d %-9s %-9s %-5d %8s %8s %6s %13s %8s %8s %s" % (
            mo, fw, sz, CASES[ca], sd, f(ds, 4), f(as_, 4), f(ra, 2), "%s/%s" % (f(dsf, 2), f(asf, 2)), f(iou, 2),
            "not valid" if outside is None else ("yes" if outside else "no"), how))
    L += ["", "Outside, per model and size (of the 5 clips each: hedgehog 42 and 43, owl 42 and 43, alley 6):"]
    for mo, fw in (("turbo", 8), ("turbo", 6), ("mystic", 8)):
        for sz in order:
            g = [t for t in out if t[0] == mo and t[1] == fw and t[2] == sz]
            bad = sum(1 for t in g if t[11])
            nv = sum(1 for t in g if t[11] is None)
            ra = [t[7] for t in g if t[7] is not None]
            L.append("  %-6s %df %-9s outside in %d of %d%s; ratio %s to %s, mean %s" % (
                mo, fw, sz, bad, len(g), (", %d not valid" % nv) if nv else "", f(min(ra), 2), f(max(ra), 2),
                f(sum(ra) / len(ra), 2)))
    tot = sum(1 for t in out if t[11])
    L.append("Total: outside in %d of %d rows (%d pairs, %d scored alone)." % (tot, len(out), len(rows), len(ones)))
    open(os.path.join(DEST, "bg.txt.tmp"), "w").write("\n".join(L) + "\n")
    os.replace(os.path.join(DEST, "bg.txt.tmp"), os.path.join(DEST, "bg.txt"))
    print("\n".join(L))


if __name__ == "__main__":
    os.environ["TZ"] = "America/Los_Angeles"; time.tzset()
    main()
