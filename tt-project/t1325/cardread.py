#!/usr/bin/env python3
"""Task 1325 step 5: does the 10Eros-Max card or its workflow apply a sharpen after the decode?
Run as `python3 -I cardread.py <card folder> ...`: the card folders are untrusted data and are only read.

For every text file (md, json, txt, yaml) under the folders: each line that names a sharpen or another picture filter after
the decode (file:line and the line cut to 200 characters). For every ComfyUI workflow json (a "nodes" list, or the API form
of {"id": {"class_type": ...}}): the node types with their counts, and the chain of nodes from each VAE decode node to each
node that saves or shows a video, with every node between them."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

WORDS = re.compile(r"sharp|unsharp|contrast.?adapt|\bcas\b|film.?grain|post.?process|color.?match|colou?r.?correct|"
                   r"enhance|deblur|detail.?daemon|upscale.?image|imagescale|interpolat|rife|topaz|esrgan", re.I)  # fmt: skip
TEXT = {".md", ".json", ".txt", ".yaml", ".yml"}


def lines(p):
    hits = []
    for i, l in enumerate(p.read_text(errors="replace").splitlines(), 1):
        for mm in WORDS.finditer(l):
            a, b = max(0, mm.start() - 90), min(len(l), mm.end() + 110)
            hits.append((i, mm.group(0), l[a:b].strip()))
    return hits


def nodes_of(d):
    """[(id, type, title, inputs {name: source node id}, widgets)] of a workflow in the UI form or the API form."""
    out = []
    if isinstance(d, dict) and isinstance(d.get("nodes"), list):
        link_src = {l[0]: l[1] for l in d.get("links", []) if isinstance(l, list) and len(l) >= 4}
        groups = [d] + [g for g in d.get("definitions", {}).get("subgraphs", []) if isinstance(g, dict)]
        for g in groups:
            ls = dict(link_src)
            for l in g.get("links", []):
                if isinstance(l, dict):
                    ls[l.get("id")] = l.get("origin_id")
                elif isinstance(l, list) and len(l) >= 4:
                    ls[l[0]] = l[1]
            for n in g.get("nodes", []):
                ins = {i.get("name"): ls.get(i.get("link")) for i in n.get("inputs", []) if i.get("link") is not None}
                out.append((n.get("id"), str(n.get("type")), str(n.get("title") or ""), ins, n.get("widgets_values"), n.get("mode", 0)))
    elif isinstance(d, dict) and d and all(isinstance(v, dict) and "class_type" in v for v in d.values()):
        for k, v in d.items():
            ins = {a: b[0] for a, b in v.get("inputs", {}).items() if isinstance(b, list) and len(b) == 2}
            out.append((k, str(v["class_type"]), str(v.get("_meta", {}).get("title", "")), ins, None, 0))
    return out


def chains(nodes):
    by = {str(n[0]): n for n in nodes}
    sinks = [n for n in nodes if re.search(r"save|combine|preview|video.?out|createvideo", n[1], re.I)]
    res = []
    for s in sinks:
        seen, stack = set(), [(str(s[0]), [str(s[0])])]
        while stack:
            cur, path = stack.pop()
            n = by.get(cur)
            if n is None or cur in seen:
                continue
            seen.add(cur)
            if re.search(r"decode", n[1], re.I):
                res.append([f"{by[x][1]}#{x}" + (f" '{by[x][2]}'" if by[x][2] else "") + (" (muted)" if by[x][5] in (2, 4) else "") for x in reversed(path)])
                continue
            for name, src in n[3].items():
                if src is not None and re.search(r"image|video|frames|pixels|samples|latent|vae", str(name), re.I):
                    stack.append((str(src), path + [str(src)]))
    return res


for root in map(Path, sys.argv[1:]):
    files = sorted(p for p in root.rglob("*") if p.is_file())
    print(f"== {root}: {len(files)} files")
    for p in files:
        print(f"-- {p} ({p.stat().st_size} bytes)")
        if p.suffix.lower() not in TEXT:
            continue
        h = lines(p)
        print(f"   lines naming a sharpen or a filter after the decode: {len(h)}")
        for i, w, l in h[:40]:
            print(f"   {p.name}:{i} [{w}] {l[:200]}")
        if p.suffix.lower() == ".json":
            try:
                d = json.loads(p.read_text(errors="replace"))
            except Exception as e:
                print(f"   not json: {e}")
                continue
            ns = nodes_of(d)
            if ns:
                c = Counter(n[1] for n in ns)
                print(f"   workflow: {len(ns)} nodes; types: " + ", ".join(f"{k} x{v}" if v > 1 else k for k, v in sorted(c.items())))
                sh = [n for n in ns if WORDS.search(n[1]) or WORDS.search(n[2])]
                print(f"   nodes whose type or title names a sharpen or a filter: {[(n[0], n[1], n[2]) for n in sh]}")
                for ch in chains(ns):
                    print("   decode -> output: " + " -> ".join(ch))
