#!/usr/bin/env python3
"""secs1777.py: seconds a clip per arm of task 1777 (as served, 3 small + 2 full, 2 small + 2 full), with the reconcile line.

Reads /home/smarton/fasth3/data/stream-2p2/out/<label>/results.jsonl (warm-up clips left out) and prints, per clip, the
whole call, the forwards (small and full apart), the stages and the residue: forwards + upscale + between forwards +
prompt and picture encode + decodes + rest = call. Seconds are device seconds of the call on yyz2-d30u08; the box's
1-minute load is beside each row.
"""
import json
import sys

D = "/home/smarton/fasth3/data/stream-2p2/out"
LABELS = {"em-b1777": "ErosMax first+last stream clip: one pass 4 as served, 3 small + 2 full, 2 small + 2 full (one job, one model load)"}


def f(v, n=2):
    return "-" if v is None else f"{v:.{n}f}"


def main():
    labels = LABELS
    if len(sys.argv) > 1:  # another label of the same plan (em-c1777: the calm-host timing job)
        labels = {sys.argv[1]: LABELS["em-b1777"] + ", timing job " + sys.argv[1]}
    for lab, title in labels.items():
        rows = [json.loads(x) for x in open(f"{D}/{lab}/results.jsonl")]
        rows = [r for r in rows if not r.get("warm_up_clip")]
        print(f"\n### Pair {title} (label {lab})\n")
        print("| clip | seed | call s | small forwards | full forwards | upscale | between | encodes | decodes | rest | sum | residue | load1 |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        by = {}
        for r in sorted(rows, key=lambda r: (r["clip"].rsplit("-s", 1)[0], r["seed"])):
            st = r["stages"]
            lo = st.get("lowres_forward_s") or []
            full = st.get("refine_forward_s") or (st["forward_s"] if not lo else [])
            enc = st["prompt_encode_s"] + st["picture_encode_s"]
            dec = st["vae_decode_s"] + st["audio_decode_s"]
            parts = sum(lo) + sum(full) + (st.get("upscale_s") or 0) + st["between_forwards_s"] + enc + dec + st["rest_s"]
            arm = r["clip"].rsplit("-s", 1)[0]
            by.setdefault(arm, []).append(r["call_s"])
            sm = f"{len(lo)} x {f(sum(lo) / len(lo), 3)} = {f(sum(lo))}" if lo else "-"
            fu = f"{len(full)} x {f(sum(full) / len(full), 3)} = {f(sum(full))}"
            print(f"| {r['clip']} | {r['seed']} | {f(r['call_s'])} | {sm} | {fu} | {f(st.get('upscale_s'))} | {f(st['between_forwards_s'])} | "
                  f"{f(enc)} | {f(dec)} | {f(st['rest_s'])} | {f(parts)} | {f(r['call_s'] - parts, 3)} | {f(r['load1'], 1)} |")  # fmt: skip
        arms = list(by)
        m = {a: sum(v) / len(v) for a, v in by.items()}
        print()
        for a in arms:
            print(f"- {a}: {' / '.join(f(x) for x in by[a])} s (seeds 42, 43, 44), mean {f(m[a])} s")
        for a in arms[1:]:
            print(f"- difference of the means ({a} minus {arms[0]}): {m[a] - m[arms[0]]:+.2f} s")
        for a in arms:
            print(f"- gap to the 8.0 s target, {a}: {m[a] - 8.0:+.2f} s")
        print(f"- tree {rows[0]['tree'][:12]} on build {rows[0]['build']}, job(s) {', '.join(sorted({r['job'] for r in rows}))}")


if __name__ == "__main__":
    sys.exit(main())
