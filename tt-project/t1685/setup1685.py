#!/usr/bin/env python3
"""Task 1685: make the tree COPY read the pack value from env T1685_PACK_TILES (default 2).

Every `min_blocked_pack_tiles=2` literal under models/tt_dit of /home/smarton/fasth3/data/t1685/tree-a918af9bf47e
becomes `min_blocked_pack_tiles=int(os.environ.get("T1685_PACK_TILES", "2"))`, with `import os` added where it is
missing. The site the H3 dense op uses is models/transformers/minimax_h3/attention_minimax_h3.py (_sdpa_program_config).
Safe to run again (a patched file is left alone). Touches nothing outside the copy.
"""
import ast
import os
import re
import sys

W = "/home/smarton/fasth3/data/t1685/tree-a918af9bf47e"
NEW = 'min_blocked_pack_tiles=int(os.environ.get("T1685_PACK_TILES", "2"))'
PAT = re.compile(r"min_blocked_pack_tiles=2\b")
total = 0
for d, _, files in sorted(os.walk(os.path.join(W, "models", "tt_dit"))):
    for f in sorted(files):
        # tests/unit/test_sdpa_min_blocked_pack_tiles_callers.py holds the literal as text: it is not on the run path
        if not f.endswith(".py") or f == "test_sdpa_min_blocked_pack_tiles_callers.py":
            continue
        path = os.path.join(d, f)
        with open(path) as fh:
            src = fh.read()
        out, n = PAT.subn(NEW, src)
        if not n:
            continue
        if not re.search(r"^import os$", out, re.M):
            lines = out.split("\n")
            at = [i for i, s in enumerate(lines) if s.startswith("from __future__ ")]
            if not at:
                at = [i - 1 for i, s in enumerate(lines) if s.startswith(("import ", "from "))][:1]
            lines.insert(at[-1] + 1, "import os")
            out = "\n".join(lines)
        ast.parse(out, path)
        with open(path, "w") as fh:
            fh.write(out)
        total += n
        print("%2d  %s" % (n, os.path.relpath(path, W)))
left = 0
for d, _, files in os.walk(os.path.join(W, "models", "tt_dit")):
    for f in files:
        if f.endswith(".py") and f != "test_sdpa_min_blocked_pack_tiles_callers.py":
            with open(os.path.join(d, f)) as fh:
                left += len(re.findall(r"min_blocked_pack_tiles=\d", fh.read()))
print("setup1685: %d literal(s) changed, %d number literal(s) left" % (total, left))
sys.exit(0)
