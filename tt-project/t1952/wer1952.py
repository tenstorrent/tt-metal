"""Word errors of task 1952's clips against the line each arm speaks (measure1735.py reads one line for a whole set).
wer1952.py <out dir>: reads <out dir>/*/measures-e1952-*.jsonl, prints one WER line per label and arm."""
import collections, glob, json, sys

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1735")
import measure1735 as m

LINE_M = "Stop it, you're gonna make me... no, I'm already blushing!"
LINE_W = "The quick delivery arrives on Tuesday morning before the market opens."
rows = collections.OrderedDict()
for f in sorted(glob.glob(sys.argv[1] + "/*/measures-e1952-*.jsonl")):
    for l in open(f):
        if l.strip():
            r = json.loads(l)
            rows.setdefault((f.split("/")[-2], r["name"].rsplit("-s", 1)[0]), []).append(r)
num = lambda v: "none" if v is None else "%.3f" % v
for (lab, arm), rs in rows.items():
    rs.sort(key=lambda r: r["name"])
    line = LINE_W if arm.startswith("wo") else LINE_M
    print(
        "WER",
        lab,
        arm,
        "seeds",
        "/".join(r["name"][-2:] for r in rs),
        "| wer",
        " / ".join(num(m.wer(line, r["text"])) for r in rs),
        "| words",
        " / ".join(str(r["words"]) for r in rs),
        "of",
        len(m.norm(line).split()),
        "| sB span",
        " / ".join(num(r.get("sB")) for r in rs),
        "| sA span",
        " / ".join(num(r.get("sA")) for r in rs),
        "| sB whole",
        " / ".join(num(r["sB_whole"]) for r in rs),
    )
    for r in rs:
        print("  TEXT", lab, r["name"], json.dumps(r["text"][:240]))
