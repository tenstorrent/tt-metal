import collections
import glob
import json
import os
import sys

out = sys.argv[1]
rc = collections.Counter(line.split()[1] for line in open(os.path.join(out, "results.txt")))
totals = collections.Counter()
failing = []
for path in glob.glob(os.path.join(out, "*.log")):
    for line in open(path):
        tag, _, body = line.partition(" ")
        if not tag.endswith("_RESULT"):
            continue
        r = json.loads(body)
        for stream, t in r.items():
            if isinstance(t, dict) and "checked" in t:
                totals[stream + ".checked"] += t["checked"]
                totals[stream + ".bad"] += t["bad"]
                if t["bad"]:
                    failing.append((r.get("index"), stream, t["mismatches"][:1]))
print(dict(rc))
print(dict(totals))
for f in sorted(failing)[:10]:
    print("  ", f)
