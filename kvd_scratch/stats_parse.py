import re, sys, collections


def kv(line):
    return {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", line)}


for f in sys.argv[1:]:
    W = collections.Counter()
    WC = collections.Counter()
    P = collections.Counter()
    PZ = collections.Counter()
    PQ = collections.Counter()
    nW = nP = 0
    for l in open(f):
        if "KVD3W " in l:
            d = kv(l.split("KVD3W", 1)[1])
            W.update(d)
            nW += 1
        elif "KVD3WC " in l:
            WC.update(kv(l.split("KVD3WC", 1)[1]))
        elif "KVDP " in l:
            d = kv(l.split("KVDP", 1)[1])
            P.update(d)
            nP += 1
        elif "KVDZ " in l:
            PZ.update(kv(l.split("KVDZ", 1)[1]))
        elif "KVDQ " in l:
            PQ.update(kv(l.split("KVDQ", 1)[1]))
    ns = lambda c: c / 1.35
    print(f.split("/")[-1], "worker lines", nW, "planner lines", nP)
    r = W["rows"]
    print(" worker rows/line %.0f slots/line %.0f  writes/row %.2f" % (r / nW, W["slots"] / nW, WC["writes"] / r))
    for k in ["total", "work"]:
        print("  W %-6s %7.1f ns/row" % (k, ns(W[k]) / r))
    for k in ["cap", "rows", "wbar", "sig"]:
        print("  W %-6s %7.1f ns/row" % (k, ns(WC[k]) / r))
    r = P["rows"]
    print(" planner rows/line %.0f words/line %.0f" % (r / nP, PQ["words"] / nP))
    for k in ["go", "read", "compute", "publish", "wait", "rdbar"]:
        print("  P %-8s %7.1f ns/row" % (k, ns(P[k]) / r))
    for k in ["load", "tree", "add"]:
        print("  P %-8s %7.1f ns/row" % (k, ns(PZ[k]) / r))
    print("  P copy     %7.1f ns/row (copies %d/line)" % (ns(PQ["copy"]) / r, PQ["copies"] / nP))
    print(
        "  per-line totals (us): W total %.0f work %.0f | P read %.0f compute %.0f publish %.0f wait %.0f"
        % (
            W["total"] / nW / 1350,
            W["work"] / nW / 1350,
            P["read"] / nP / 1350,
            P["compute"] / nP / 1350,
            P["publish"] / nP / 1350,
            P["wait"] / nP / 1350,
        )
    )
