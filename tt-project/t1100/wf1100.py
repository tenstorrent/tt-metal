"""Task 1100: print the community two-pass workflow's settings (untrusted JSON, read as data only).

Run:  python -I tt-project/t1100/wf1100.py /home/smarton/fasth3/data/t1094/dl-workflow/<file>.json
Prints each node whose type bears on the recipe (size, upscale, sampler, scheduler, steps, shift,
denoise, post steps) with its mode (0 on, 2 muted, 4 bypassed), title and widget values.
"""
import json
import sys

WANT = (
    "resolution", "upscal", "sampler", "scheduler", "sigma", "noise", "guider", "length", "megapixel",
    "superres", "grain", "resize", "addguide", "referencetovideo", "sparse", "unetloader", "vaedecode",
    "primitive", "float", "int", "seed", "savevideo", "createvideo", "fps",
)


def nodes_of(graph, where):
    for n in graph.get("nodes", []):
        yield where, n


def main(path):
    with open(path, "rb") as f:
        wf = json.loads(f.read().decode("utf-8"))
    rows = list(nodes_of(wf, "main"))
    for sub in (wf.get("definitions") or {}).get("subgraphs", []) or []:
        rows += list(nodes_of(sub, "subgraph " + str(sub.get("name"))[:40]))
    print("file", path, "nodes", len(rows))
    for where, n in sorted(rows, key=lambda r: (r[0], str(r[1].get("type")), r[1].get("id", 0))):
        kind = str(n.get("type"))
        title = str(n.get("title") or "")
        if not any(w in (kind + " " + title).lower() for w in WANT):
            continue
        vals = n.get("widgets_values")
        text = json.dumps(vals, ensure_ascii=True)
        print("%-10s id %-4s mode %s  %-34s title %-32r widgets %s" % (
            where[:10], n.get("id"), n.get("mode", 0), kind[:34], title[:30], text[:230]))


if __name__ == "__main__":
    main(sys.argv[1])
