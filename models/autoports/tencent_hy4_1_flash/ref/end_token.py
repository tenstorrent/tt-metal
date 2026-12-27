# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The token after a finished JSON reply: what fp32 gives it, against the boards. Measuring only: the text is an eval's, never for calibration.

  python end_token.py lists    fixes the two fp32 lists (end_token_list.json, by lengths and tasks only) and writes the texts for fp32 and the boards
  python end_token.py names    name=file arguments for make_goldens.py ids --share
  python end_token.py judge BOARDS.npz ...    E and paired differences against fp32, by the rule fixed in REPORT.md

Clean replies: valid JSON, no stray special token in the prompt. List 1: n + pos of the first table below 4,096. List 2: the others whose real length
is 4,096 to 16,383, whole tasks, those with the fewest new tokens per reply first; a task is added while that brings the sum nearer to 40,000, at
least two. New tokens: not in a common beginning with an earlier text. The rest follows by length, for the boards only."""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(f"{HERE}/../evals")
W = "/home/ttuser/bringup-hy41-opus56/work"
LOG, TABLE, OUT = f"{W}/evals/results/tb10_r1/proxy.jsonl.gz", f"{W}/ends/tb_ends.json", f"{W}/ends"
END, ARG, THINK, T = 120025, 120043, 120030, 0.9
SPECIAL = np.arange(120000, 120832)  # every added token of the tokenizer
OTHER = np.setdiff1d(SPECIAL, [END, ARG, THINK])


def lists():
    import proxy

    prompts, recs = proxy.prompt_ids(LOG), {r["uid"]: r for r in proxy.read_log(LOG)}
    clean = [q for q in json.load(open(TABLE)) if q["hist"] == 0 and q["good"]]
    ids = {q["uid"]: prompts[q["uid"]] + recs[q["uid"]]["reply"]["token_ids"][: q["pos"]] for q in clean}
    task = {q["uid"]: recs[q["uid"]]["first_user"] for q in clean}
    clean.sort(key=lambda q: (len(ids[q["uid"]]), q["uid"]))
    one = [q["uid"] for q in clean if q["n"] + q["pos"] < 4096]
    tasks = collections.defaultdict(list)
    for q in clean:
        if q["uid"] not in one and 4096 <= len(ids[q["uid"]]) < 16384:
            tasks[task[q["uid"]]].append(q["uid"])

    def new(us):
        done, n = [ids[u] for u in one], 0
        for u in us:
            n += len(ids[u]) - max(proxy.common_prefix(ids[u], d) for d in done)
            done.append(ids[u])
        return n

    cost = sorted((new(us) / len(us), new(us), us) for us in tasks.values())
    two, total = [], 0
    for i, (_, n, us) in enumerate(cost):
        if i >= 2 and abs(total + n - 40000) > abs(total - 40000):
            break
        two, total = two + us, total + n
    rest = [q["uid"] for q in clean if q["uid"] not in one + two]
    order, groups = one + two + rest, list(dict.fromkeys(task[u] for u in one + two + rest))
    span = {u: (r["t"], r["t"] + (r["seconds"] or 0)) for u, r in recs.items()}
    table, texts = {q["uid"]: q for q in clean}, []
    os.makedirs(OUT, exist_ok=True)
    for i, u in enumerate(order):
        a, b = span[u]
        texts.append({"name": f"end{i:03d}", "ids": ids[u], "prompt": len(prompts[u]), "next": recs[u]["reply"]["token_ids"][table[u]["pos"]],
                      "group": groups.index(task[u]), "turn": sum(m["role"] == "assistant" for m in recs[u]["request"]["messages"]) + 1,
                      "beside": sum(x < b and y > a for v, (x, y) in span.items() if v != u), "list": 1 if u in one else 2 if u in two else 0, "uid": u})  # fmt: skip
        if u in one + two:
            z = {"ids": ids[u], "mask": [int(k >= len(prompts[u])) for k in range(len(ids[u]))], "source": f"tb10_r1 {u}: measuring only"}
            json.dump(z, open(f"{OUT}/end{i:03d}.json", "w"))
    json.dump(texts, open(f"{OUT}/texts.json", "w"))
    fixed = [{k: t[k] for k in ("name", "list", "group", "turn", "uid")} | {"tokens": len(t["ids"])} for t in texts]
    with open(f"{HERE}/end_token_list.json", "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(x) for x in fixed) + "\n]\n")
    print(f"list 1: {len(one)}, list 2: {len(two)} replies, {total} new tokens in {len({task[u] for u in two})} tasks; the rest {len(rest)}; longest {max(map(len, ids.values()))}")


def probs(logits):
    """-> p(120025), p(120043), p(120030), all other special tokens; the whole vocabulary at T 0.9, no top-p or top-k"""
    z = np.asarray(logits, np.float64) / T
    p = np.exp(z - z.max())
    p /= p.sum()
    return np.array([p[END], p[ARG], p[THINK], p[OTHER].sum()])


def fp32(texts, variant=None):
    from goldens import ROOT

    return np.stack([probs(np.load(f"{ROOT}/{t['name']}/{f'quant_{variant}_' if variant else ''}logits.npy", mmap_mode="r")[-1]) for t in texts])


def judge(files):
    texts = json.load(open(f"{OUT}/texts.json"))
    pick = [t for t in texts if t["list"]]
    ref, stray = fp32(pick), lambda p: p[:, 1:].sum(1)
    print("E = expected number of replies whose next token is a special one other than 120025; count = seen in the eval")

    def row(what, ts, p, base=None):
        for part in ("all", 1, 2):
            m = np.array([part == "all" or t["list"] == part for t in ts])
            if part != "all" and not (m.any() and base is not None or p is ref):
                continue
            e, seen = stray(p[m]).sum(), sum(t["next"] in SPECIAL and t["next"] != END for t, k in zip(ts, m) if k)
            sd = np.sqrt((stray(p[m]) * (1 - stray(p[m]))).sum())
            s = f"{what:28s} list {part}: {m.sum():3d} replies  E {e:.4f} (</arg_value> {p[m, 1].sum():.4f}, </think> {p[m, 2].sum():.4f}, other {p[m, 3].sum():.4f})  count {seen}, chance {sd:.2f}"
            if base is not None:
                d = stray(p[m]) - stray(base[m])
                s += f"  | per reply {100 * d.mean():+.3f} % +- {100 * d.std(ddof=1) / np.sqrt(len(d)):.3f}"
                if part == "all":
                    fine = e <= 1.5 * stray(base[m]).sum() or d.mean() < 0.005
                    s += "  RULE: " + ("the original does this, no defect" if fine else "DEFECT of our build")
            print(s)

    row("fp32", pick, ref)
    off = {}
    for f in files:
        with np.load(f) as z:
            at = {str(n): i for i, n in enumerate(z["name"])}
            p = np.stack([z[k] for k in ("p_end", "p_arg", "p_think", "p_other")], 1).astype(np.float64)
        have = [t for t in pick if t["name"] in at]
        assert len(have) == len(pick), f"{f} lacks {len(pick) - len(have)} of the fixed replies"
        row(os.path.basename(f), pick, p[[at[t["name"]] for t in pick]], ref)
        with np.load(f) as z:
            kl, seen = zip(*(coarse_kl(t, {k: z[k][at[t["name"]]] for k in ("logits", "all", "top", "topv")}) for t in pick))
        off[f] = np.abs(p[[at[t["name"]] for t in pick], 0] - ref[:, 0])
        print(f"{'':28s} KL(fp32 || boards) at T 0.9: mean {np.mean(kl):.4f}, median {np.median(kl):.5f}, largest {max(kl):.3f} ({pick[int(np.argmax(kl))]['name']}); least mass on tokens known one by one {min(seen):.4f}"
              f"  |  mean absolute error of p(120025) {off[f].mean():.4f}")  # fmt: skip
        every = [t for t in texts if t["name"] in at]
        row(os.path.basename(f) + ", every text", every, p[[at[t["name"]] for t in every]])
    if len(files) > 1:
        for f in files[1:]:
            d = off[f] - off[files[0]]
            print(f"absolute error of p(120025), {os.path.basename(f)} - {os.path.basename(files[0])}: {d.mean():+.4f} +- {d.std(ddof=1) / np.sqrt(len(d)):.4f} per reply")


def coarse_kl(t, z):
    """The boards' files hold the special tokens, the five largest and the sum over all: every other token counts as one, so this is a lower bound of
    KL, close where fp32's own mass on the tokens known one by one (second value) is near 1."""
    from goldens import ROOT

    x = np.asarray(np.load(f"{ROOT}/{t['name']}/logits.npy", mmap_mode="r")[-1], np.float64) / T
    x -= x.max()
    x -= np.log(np.exp(x).sum())
    top = [int(i) for i in z["top"] if i < SPECIAL[0]]
    q = np.r_[z["logits"].astype(np.float64), [v for i, v in zip(z["top"], z["topv"]) if i < SPECIAL[0]]] / T - z["all"]
    p = x[np.r_[SPECIAL, top].astype(int)]
    rest_p, rest_q = (max(1e-12, 1 - np.exp(v).sum()) for v in (p, q))
    return (np.exp(p) * (p - q)).sum() + rest_p * np.log(rest_p / rest_q), 1 - rest_p


if __name__ == "__main__":
    if sys.argv[1] == "lists":
        lists()
    elif sys.argv[1] == "names":
        print(" ".join(f"{t['name']}={OUT}/{t['name']}.json" for t in json.load(open(f"{OUT}/texts.json")) if t["list"]))
    else:
        judge(sys.argv[2:])
