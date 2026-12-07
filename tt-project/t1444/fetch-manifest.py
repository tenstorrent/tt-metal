"""Print `sha256-or-dash  size  path` for the files of one folder of the Flash repo at a pinned revision.
Run with python3 -I; reads only the Hugging Face API (no token)."""
import json
import sys
import urllib.request

REPO, REV, SUB = sys.argv[1], sys.argv[2], sys.argv[3]
url = f"https://huggingface.co/api/models/{REPO}/tree/{REV}/{SUB}"
for f in json.load(urllib.request.urlopen(url, timeout=60)):
    name = f["path"].split("/")[-1]
    if f["type"] != "file" or "int8" in name:
        continue
    if not name.endswith((".safetensors", ".json", ".py")):
        continue
    print((f.get("lfs") or {}).get("oid", "-"), f["size"], f["path"])
