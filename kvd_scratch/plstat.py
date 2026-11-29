import re, sys, statistics as st, collections

# KVDPL lines -> per (grid, K) placement per chip: ports with tx and workers; distances in logical-grid Manhattan hops
pat = re.compile(
    r"KVDPL grid \{\[(\S+) - (\S+)\]\} chip MeshCoordinate\(\[(\d+), (\d+)\]\) d(\d) l(\d): eth \S+ closest worker \S+ \((\d+) hops\) \| tx (\d+)-(\d+) \((\d+) hops\)(.*)"
)
wp = re.compile(r"w\d (\d+)-(\d+) \((\d+)\)")
data = collections.OrderedDict()
for f in sys.argv[1:]:
    for l in open(f):
        m = pat.search(l)
        if not m:
            continue
        g = (m.group(1), m.group(2))
        chip = (int(m.group(3)), int(m.group(4)))
        port = (int(m.group(5)), int(m.group(6)))
        tx = (int(m.group(8)), int(m.group(9)))
        txh = int(m.group(10))
        ws = [((int(a), int(b)), int(h)) for a, b, h in wp.findall(m.group(11))]
        key = (g, len(ws), f.split("/")[-1])
        data.setdefault(key, {}).setdefault(chip, {})[port] = (tx, txh, ws)
man = lambda a, b: abs(a[0] - b[0]) + abs(a[1] - b[1])
for (g, K, fn), chips in data.items():
    txe = []
    pw = []
    pwmax = []
    wo = []
    womax = []
    for chip, ports in chips.items():
        txs = [v[0] for v in ports.values()]
        for port, (tx, txh, ws) in ports.items():
            txe.append(txh)
            d = [man(tx, w) for w, _ in ws]
            pw += d
            for w, _ in ws:
                dd = [man(w, t) for t in txs]
                wo.append(st.mean(dd))
                womax.append(max(dd))
    print(
        "grid %s-%s K=%d chips=%d | port<->eth hops mean %.1f max %d | port<->own unified mean %.1f max %d | unified<->all 8 ports mean %.1f max %d"
        % (g[0], g[1], K, len(chips), st.mean(txe), max(txe), st.mean(pw), max(pw), st.mean(wo), max(womax))
    )
