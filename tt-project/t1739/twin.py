"""twin.py <results.jsonl> <label> <twins.txt>: each seed-44 twin of the label against task 1712's record.
twins.txt lines: <label> <clip> <latent_sha256> <frames_sha256 prefix>. Exit 1 when a twin with a row is not equal."""
import json, sys
rows = {}
try:
    for l in open(sys.argv[1]):
        try:
            x = json.loads(l)
        except ValueError:
            continue
        if x.get("clip") and not x.get("warm_up_clip") and x.get("call_s") is not None:
            rows[x["clip"]] = x
except OSError:
    pass
bad = 0
for l in open(sys.argv[3]):
    p = l.split()
    if len(p) != 4 or p[0] != sys.argv[2]:
        continue
    r = rows.get(p[1])
    if r is None:
        print("NO CLIP " + p[1])
        continue
    la, fr = str(r.get("latent_sha256")), str(r.get("frames_sha256"))
    ok = la == p[2] and fr.startswith(p[3])
    bad += not ok
    print(("MATCH" if ok else "NOT EQUAL") + f" {p[1]}: latent {la} (on record {p[2]}), frames {fr[:16]} (on record {p[3]}), {r.get('call_s')} s")
sys.exit(1 if bad else 0)
