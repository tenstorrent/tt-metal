import json, glob, hashlib, os, sys

hfdir, sums = sys.argv[1], sys.argv[2]
ent = {}
for f in glob.glob(os.path.join(hfdir, "tree_*.json")):
    for e in json.load(open(f)):
        if e.get("type") == "file":
            ent.setdefault(os.path.basename(e["path"]), []).append((os.path.basename(f), e))
for line in open(sums):
    h, p = line.split(None, 1)
    p = p.strip()
    n = os.path.basename(p)
    sz = os.path.getsize(os.path.join("/home/smarton/fasth3/data", p))
    ptr = f"version https://git-lfs.github.com/spec/v1\noid sha256:{h}\nsize {sz}\n".encode()
    g = hashlib.sha1(b"blob %d\0" % len(ptr) + ptr).hexdigest()
    res = []
    for t, e in ent.get(n, []):
        if "lfs" in e:
            res.append(f"{t}:{'MATCH' if e['oid']==g else 'DIFF'} size={'ok' if e['size']==sz else 'BAD'}")
        else:
            res.append(f"{t}:nonlfs size={'ok' if e['size']==sz else 'BAD'}")
    print(h[:8], sz, p, res or "NOT IN TREE")
