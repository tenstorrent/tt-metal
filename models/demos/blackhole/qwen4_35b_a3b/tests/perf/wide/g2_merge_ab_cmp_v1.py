"""D-767 follow-up (K-E): compare two g2_window_v6 'main' cells (stock dev merge vs R1 devk) on the same quartets.
usage: g2_merge_ab_cmp_v1.py <dev main.jsonl> <devk main.jsonl>   (the ids json and rounds jsonl are the siblings g2v6_<stamp>_ids.json / _main_rounds.jsonl)
prints AL, loop_ms, draft_ms of both, tokens equal?, per-round adv/acc equal?;  rc 0 iff devk applied, no mismatch / trace error, AL equal and tokens equal."""
import json
import sys


def load(p):
    v = b = None
    for line in open(p):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        v = r if r.get("ev") == "verdict" else v
        b = r if r.get("ev") == "built" else b
    return b, v


def sib(p, tail):
    return p[: -len("_main.jsonl")] + tail


def rounds(p):
    out = []
    for line in open(p):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        out.append(tuple(str(r.get(k)) for k in ("batch", "round", "adv", "acc")))
    return out


(bh, vh), (bk, vk) = load(sys.argv[1]), load(sys.argv[2])
ph, pk = vh.get("pooled") or {}, vk.get("pooled") or {}
print(
    f"merge     dev={vh.get('draft_merge')} devk={vk.get('draft_merge')}  fused dev={bh.get('fused')} devk={bk.get('fused')}"
)
for k in ("al", "loop_ms", "round_ms", "draft_ms", "verify_ms", "commit_ms", "host_ms"):
    if k in ph or k in pk:
        print(f"pooled {k:10s} dev={ph.get(k)}  devk={pk.get(k)}")
print(
    f"tok/s keys: dev {[(k, x) for k, x in ph.items() if 'tok' in k]}  devk {[(k, x) for k, x in pk.items() if 'tok' in k]}"
)
ids_eq = json.load(open(sib(sys.argv[1], "_ids.json"))) == json.load(open(sib(sys.argv[2], "_ids.json")))
rd_eq = rounds(sib(sys.argv[1], "_main_rounds.jsonl")) == rounds(sib(sys.argv[2], "_main_rounds.jsonl"))
al_eq = ph.get("al") == pk.get("al")
print(f"tokens equal: {ids_eq}   per-round adv/acc equal: {rd_eq}   pooled AL equal: {al_eq}")
ok = vk.get("draft_merge") == "devk" and not vk.get("merge_mismatch") and not vk.get("trace_error") and ids_eq and al_eq
print("VERDICT " + ("OK" if ok else "FAIL"))
sys.exit(0 if ok else 3)
