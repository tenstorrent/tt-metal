# K-H e2e: compare scorer-off (S0) vs scorer-on (S1) cells: per-lane token ids, first divergence, AL, A (verify_ms) / loop_ms medians.  usage: python -I this <run dir>
import json, statistics, sys

d = sys.argv[1]
req = {c: [json.loads(l) for l in open(f"{d}/req/{c}.jsonl") if '"request"' in l] for c in ("S0", "S1")}
for u in range(4):
    a, b = req["S0"][u]["out_ids"], req["S1"][u]["out_ids"]
    n = min(len(a), len(b)); div = next((i for i in range(n) if a[i] != b[i]), None)
    print(f"lane {u}: n={n} equal={div is None} first_div={div} AL S0 {req['S0'][u].get('al')} S1 {req['S1'][u].get('al')}")
for c in ("S0", "S1"):
    R = [json.loads(l) for l in open(f"{d}/log/{c}_rounds.jsonl")]
    st = [r for r in R if r["loop_ms"] is not None][4:]
    med = lambda k: round(statistics.median(r[k] for r in st), 3)
    print(c, "rounds", len(R), "steady", len(st), "A verify_ms med", med("verify_ms"), "mean", round(statistics.mean(r["verify_ms"] for r in st), 3), "commit", med("commit_ms"), "draft", med("draft_ms"), "loop(P)", med("loop_ms"), "pos0", R[0]["pos"])
