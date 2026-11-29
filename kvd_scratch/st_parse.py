import re, sys, collections


def kv(s):
    return {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", s)}


for f in sys.argv[1:]:
    acc = collections.defaultdict(collections.Counter)
    n = collections.Counter()
    for l in open(f):
        m = re.search(r"(KVD3W|KVD3WC|KVD3O|KVD3T|KVD3R|KVDP) (.*)", l)
        if not m:
            continue
        tag = m.group(1)
        d = kv(m.group(2))
        if tag == "KVD3O":
            tag += "_r%d" % d.get("wpar", 0)
        if tag == "KVD3W":
            tag += "_" + ("BR" if ":BR:" in l else "NC")
        acc[tag].update(d)
        n[tag] += 1
    print("==", f.split("/")[-1])
    us = lambda c: c / 1350
    for tag in sorted(acc):
        a = acc[tag]
        k = n[tag]
        keys = [x for x in a if x not in ("f", "k", "d", "l", "lane", "wpar", "pi", "t", "planner")]
        out = []
        for x in keys:
            v = a[x] / k
            if x in (
                "rows",
                "slots",
                "blocked",
                "pkts",
                "batches",
                "ok",
                "nok",
                "nfail",
                "hol",
                "full",
                "empty",
                "nocredit",
                "words",
                "bits",
                "copies",
            ):
                out.append("%s=%.0f" % (x, v))
            else:
                out.append("%s=%.0fus" % (x, us(v)))
        print(" %-10s n=%-4d %s" % (tag, k, " ".join(out)))
