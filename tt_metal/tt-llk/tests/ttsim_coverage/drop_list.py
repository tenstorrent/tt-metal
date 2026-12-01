#!/usr/bin/env python3
# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# Drop list for --drop-list: every test that has coverage (analyze.py output) and is not in the kept set.
#
#   drop_list.py items.jsonl.gz kept.txt perf_merge_gate_drop_<arch>.txt

import gzip
import hashlib
import json
import sys

items, keep, out = sys.argv[1:4]
kept = {l.strip() for l in open(keep) if l.strip()}
nodes = [json.loads(l)["node"] for l in gzip.open(items, "rt")]
# Same key as llk_pytest_plugin._select_drop_list: <file name>::<test id>.
h = {
    n: hashlib.sha1(
        n.split("::", 1)[0].rsplit("/", 1)[-1].encode()
        + b"::"
        + n.split("::", 1)[1].encode()
    ).hexdigest()[:8]
    for n in nodes
}
drop = sorted(h[n] for n in nodes if n not in kept)
assert not set(drop) & {h[n] for n in kept}, "a dropped hash matches a kept test"
open(out, "w").write("".join(d + "\n" for d in drop))
print(out, "covered", len(nodes), "kept", len(kept), "dropped", len(drop))
