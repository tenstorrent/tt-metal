# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Acceptance length of the DFlash-2 drafter on text the target sampled itself (T 1.0, top_p 0.95, top_k 64).

draft_accept.py texts      collect the texts: reference/gen_texts.py's, GPQA replies and agent runs of the evals
draft_accept.py features [--feats bf8 --bits 7]    target features (5 layers) and the target's distribution per position
draft_accept.py draft [--feats fp32] [--bits 7]   draft at every position of random stretches
draft_accept.py report [--tag d_fp32]                   tables with 95% intervals (bootstrap over texts)
"""

import argparse
import glob
import json
import random
import sys
import time
from pathlib import Path

import bfp
import drafter as D
import model as ref
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

WORK = D.WORK
EVALS = Path("/home/ttuser/bringup-muse-opus56/work/evals")
HERE = Path(__file__).parent
KS = (3, 5, 7, 11, 15)
START, MSG, EOT, EOM = "<|start|>", "<|message|>", "<|eot|>", "<|eom|>"
CLASSES = ("reasoning", "code", "tool call", "answer")


def classes(tk, ids, model):
    """Per token: index into CLASSES for the model-written body of a message, else -1. By the message's recipient;
    in an answer, what lies inside ``` fences is code."""
    s0, m0, ends = tk.convert_tokens_to_ids(START), tk.convert_tokens_to_ids(MSG), tk.convert_tokens_to_ids([EOT, EOM])
    out, i = [-1] * len(ids), 0
    while i < len(ids):
        if ids[i] != s0:
            i += 1
            continue
        j = i
        while j < len(ids) and ids[j] != m0:
            j += 1
        head = tk.decode(ids[i + 1 : j])
        e = j + 1
        while e < len(ids) and ids[e] not in ends:
            e += 1
        if head.startswith("assistant"):
            to = head.split("to=")[-1].strip() if "to=" in head else "user"
            c = 0 if to == "self" else 3 if to in ("user", "commentary") else 2
            fence, text = False, ""
            for p in range(j + 1, min(e + 1, len(ids))):
                piece = tk.decode([ids[p]])
                text = (text + piece)[-8:]
                if c == 3 and "```" in piece or (c == 3 and text.endswith("```") and "`" in piece):
                    fence, text = not fence, ""
                if model[p]:
                    out[p] = 1 if fence else c
        i = e + 1
    return out


BASH = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "The bash command to execute"}},
            "required": ["command"],
        },
    },
}


def agent_run(tk, path, limit):
    """ids and model-written flags of a mini-swe-agent run, whole turns up to ``limit`` tokens. A turn counts only when its
    own token count is the server's and its prompt's is within 8 (odd characters of a tool output re-encode differently).
    """
    msgs, conv = json.loads(Path(path).read_text())["messages"], []
    ids, model, bad = [], [], 0

    def enc(c, gen):
        s = tk.apply_chat_template(c, tools=[BASH], tokenize=False, add_generation_prompt=gen, reasoning_effort="xhigh")
        return tk(s, add_special_tokens=False)["input_ids"]

    for m in msgs:
        if m["role"] == "assistant":
            m = dict(m)
            u = m["extra"]["response"]["usage"]
            for c in m.get("tool_calls") or []:
                if isinstance(c["function"]["arguments"], str):
                    c["function"]["arguments"] = json.loads(c["function"]["arguments"])
            x, y = enc(conv, True), enc(conv + [m], False)
            if len(y) > limit:
                break
            ok = x[: len(ids)] == ids and y[: len(x)] == x and abs(len(x) - u["prompt_tokens"]) <= 8
            ok &= abs(len(y) - len(x) - u["completion_tokens"]) <= 1
            bad += not ok
            print(
                f"  turn at {len(x)} (server {u['prompt_tokens']}) + {len(y) - len(x)} ({u['completion_tokens']}) {ok}"
            )
            model += [False] * (len(x) - len(ids)) + [ok] * (len(y) - len(x))
            ids = y
        conv.append({k: v for k, v in m.items() if k not in ("extra", "provider_specific_fields", "function_call")})
    return ids, model


def texts(a):
    tk = AutoTokenizer.from_pretrained(ref.snapshot_dir())
    rows = []
    for t in json.loads((WORK.parent / "texts_short.json").read_text()):
        rows.append(dict(name=t["name"], src="cpu", ids=t["ids"], model=[k == 2 for k in t["kinds"]]))
    sys.path.insert(0, str(HERE.parent / "evals"))
    import qa

    prompts = {q["id"]: q for q in qa.gpqa_questions(EVALS / "data")}
    for f in sorted(glob.glob(str(EVALS / "results/gpqa10/*/replies.jsonl"))):
        lab = f.split("/")[-2]
        for line in open(f):
            r = json.loads(line)
            u = r.get("response", {}).get("usage") if r.get("status") == 200 else None
            if not u or u["total_tokens"] > a.max_tokens:
                continue
            m = r["response"]["choices"][0]["message"]
            q = prompts[r["task"]]
            um = q["messages"]
            kw = dict(reasoning_effort=r["request"]["reasoning_effort"])
            pre = tk.apply_chat_template(um, tokenize=False, add_generation_prompt=True, **kw)
            body = f" to=self{MSG}{m['reasoning']}{EOM}{START}assistant to=user{MSG}{m['content']}{EOT}"
            x, y = (tk(s, add_special_tokens=False)["input_ids"] for s in (pre, pre + body))
            print(lab, r["task"], "prompt", len(x), u["prompt_tokens"], "total", len(y), u["total_tokens"])
            if len(x) != u["prompt_tokens"] or abs(len(y) - u["total_tokens"]) > 2:
                print("  token count differs: skipped")
                continue
            rows.append(dict(name=f"{lab}_{r['task']}", src="gpqa", ids=y, model=[i >= len(x) for i in range(len(y))]))
    for f in sorted(glob.glob(str(EVALS / "results/*/*/job/*/agent/mini-swe-agent.trajectory.json"))):
        name = f.split("/")[-5] + "_" + f.split("/")[-3][:40]
        print(name)
        ids, model = agent_run(tk, f, a.max_agent)
        rows.append(dict(name=name, src="agent", ids=ids, model=model, unit=f.split("/")[-3].rsplit("__", 1)[0]))
    for r in rows:
        r["cls"] = classes(tk, r["ids"], r["model"])
        n = [sum(c == i for c in r["cls"]) for i in range(4)]
        print(r["name"], len(r["ids"]), dict(zip(CLASSES, n)))
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / a.file).write_text(json.dumps(rows))


@torch.no_grad()
def features(a):
    T = json.loads((WORK / a.file).read_text())
    tag, transform = a.feats, None
    if a.bits:
        transform = lambda i, s, w: bfp.bfp(w, a.bits, axis=0)
    out = WORK / tag
    out.mkdir(parents=True, exist_ok=True)
    T = [t for t in T if not (out / f"{t['name']}.safetensors").exists()]
    W, taps = ref.Weights(), [[] for _ in T]

    def keep(i, j, x, y):
        if i in D.TARGET_LAYERS:
            taps[j].append(y.clone())

    hs = ref.run_layerwise(
        [t["ids"] for t in T], W, transform=transform, fold=bool(a.bits), on_layer=keep, verbose=True
    )
    nw, head = W.final_norm(), W.lm_head()
    if a.bits:
        head, nw = bfp.bfp(head * nw[None], a.bits, axis=0), torch.ones_like(nw)
    for t, h, f in zip(T, hs, taps):
        v, i = zip(
            *[ref.softcap(ref.raw_logits(c, nw, head)).float().log_softmax(-1).topk(64, -1) for c in h.split(512)]
        )
        d = dict(
            ids=torch.tensor(t["ids"]).int(), feats=torch.cat(f, -1), top_lp=torch.cat(v), top_id=torch.cat(i).int()
        )
        save_file(d, str(out / f"{t['name']}.safetensors"))


def stretches(t, n, length, rng):
    """Up to n disjoint stretches of ``length`` start positions. A start s is model-written, as are s+1..s+15, in one
    message body."""
    c = t["cls"]
    ok = [s for s in range(len(c) - 15) if c[s] >= 0 and all(x >= 0 for x in c[s : s + 16])]
    runs, prev = [], None
    for s in ok:
        if s - 1 != prev:
            runs.append([])
        runs[-1].append(s)
        prev = s
    blocks = [r[i : i + length] for r in runs for i in range(0, len(r), length)]
    rng.shuffle(blocks)
    return sorted(blocks[:n])


@torch.no_grad()
def draft(a):
    """Saves for every start and K: the greedy drafts, and for sampled drafts q(actual token | actual prefix)."""
    T = json.loads((WORK / a.file).read_text())
    W = ref.Weights()
    transform = (lambda n, w: bfp.bfp(w, a.bits, axis=0)) if a.bits else None
    dr = D.Drafter(W, transform)
    out = WORK / a.tag
    out.mkdir(parents=True, exist_ok=True)
    for t in T:
        dst = out / f"{t['name']}.safetensors"
        if dst.exists():
            continue
        t0 = time.time()
        f = load_file(str(WORK / a.feats / f"{t['name']}.safetensors"))
        ids, ctx = f["ids"].long(), dr.context(f["feats"].float())
        blocks = stretches(t, a.stretches, a.length, random.Random(t["name"]))
        S = torch.tensor([s for b in blocks for s in b])
        if not len(S):
            continue
        res = dict(starts=S, stretch=torch.tensor([i for i, b in enumerate(blocks) for _ in b]))
        for K in a.ks:
            parts = []
            for s in S.split(32):
                act = ids[s[:, None] + torch.arange(1, K + 1)]
                h = dr.block(ids[s], s, K + 1, ctx)
                c, raw, sc = dr.select(h, ids[s], scaled=None)
                hit = c == act[..., None]
                d = dict(rank=torch.where(hit.any(-1), hit.int().argmax(-1), -1), first=c[..., 0])
                for name, x in (("scaled", sc[True]), ("raw", sc[False])):
                    d[f"walk_{name}"] = D.walk(c, x)
                    prev = torch.cat((torch.zeros(len(s), 1).long(), d["rank"][:, :-1].clamp(min=0)), 1)
                    row = x.gather(2, prev[..., None, None].expand(-1, -1, 1, D.TOPK))[:, :, 0]
                    q = row.softmax(-1).gather(-1, d["rank"].clamp(min=0)[..., None])[..., 0]
                    d[f"q_{name}"] = torch.where(d["rank"] >= 0, q, 0)
                parts.append(d)
            for k in parts[0]:
                res[f"{k}_{K}"] = torch.cat([p[k] for p in parts]).contiguous()
        save_file(res, str(dst))
        g = (res[f"walk_raw_{a.ks[-1]}"] == ids[S[:, None] + torch.arange(1, a.ks[-1] + 1)]).cumprod(-1).sum(-1)
        print(
            f"{t['name']}: {len(S)} starts, {time.time() - t0:.0f} s, greedy tokens/step {1 + g.float().mean():.2f}",
            flush=True,
        )


def target_p(f):
    """p[t]: the target's sampling probability (T 1, top_k 64, then top_p 0.95) of token t given the text before it.
    A token outside the fp32 nucleus (the text came from bf16 or the device) keeps its unfiltered probability."""
    lp, ti, ids = f["top_lp"], f["top_id"].long(), f["ids"].long()
    raw = lp.exp()
    q = raw / raw.sum(-1, keepdim=True)
    q = q * (q.cumsum(-1) - q <= 0.95)
    q /= q.sum(-1, keepdim=True)
    hit = ti[:-1] == ids[1:, None]
    p, r = (q[:-1] * hit).sum(-1), (raw[:-1] * hit).sum(-1)
    return torch.cat((torch.ones(1), torch.where(p > 0, p, r.clamp(min=1e-9)))), 100 * (p == 0).float().mean()


def renewal(p_acc, stretch, burn=0):
    """(tokens, steps) when drafting starts at the first position of every stretch and goes on where each step ends.
    Steps that start in the first ``burn`` positions are left out: the first start is a random position, and random
    positions fall into easy text more often than steps do.
    p_acc [S, K]: probability that draft i is accepted given the ones before it were."""
    tok = steps = 0.0
    K = p_acc.shape[1]
    for b in stretch.unique():
        pa = p_acc[stretch == b].tolist()
        occ = [1.0] + [0.0] * (len(pa) - 1)
        for s, row in enumerate(pa):
            n = float(s >= burn)
            steps += n * occ[s]
            alive = occ[s]
            for i in range(K + 1):
                go = alive * (row[i] if i < K else 0)
                stop = alive - go
                tok += n * stop * (i + 1)
                if s + i + 1 < len(pa):
                    occ[s + i + 1] += stop
                alive = go
    return tok, steps


def report(a):
    """Tokens per step (accepted + 1). uniform: mean over all start positions; steps: over the steps of a run that goes on
    where the last step ended, which is what a server does. greedy: the argmax walk, a draft is accepted when it is the
    token the target sampled. sampled: drafts drawn from the walk at T 1 with rejection sampling, expected value."""
    T = [t for f in a.file.split(",") for t in json.loads((WORK / f).read_text())]
    g = torch.Generator().manual_seed(0)
    data = []
    for t in T:
        src = WORK / a.tag / f"{t['name']}.safetensors"
        if src.exists():
            f = load_file(str(WORK / a.feats / f"{t['name']}.safetensors"))
            p, out = target_p(f)
            data.append((t, load_file(str(src)), f["ids"].long(), p))
    groups = [("all", range(4))] + [(c, [i]) for i, c in enumerate(CLASSES)]
    for label, want in groups:
        rows, pos = {}, {}
        n = 0
        texts_ = set()
        for t, d, ids, p in data:
            first = t["model"].index(True) + a.skip
            m = torch.tensor([t["cls"][s] in want and s >= first for s in d["starts"].tolist()])
            if not m.any():
                continue
            unit = t.get("unit") or t["name"].removesuffix("_b").split("_gpqa-")[-1]
            texts_.add(t["name"])
            n += int(m.sum())
            S, st = d["starts"][m], d["stretch"][m]
            # a class change inside a stretch splits it
            st = torch.cumsum(torch.cat((torch.zeros(1), ((st[1:] != st[:-1]) | (S[1:] != S[:-1] + 1)).float())), 0)
            for K in a.ks:
                at = S[:, None] + torch.arange(1, K + 1)
                for v in a.variants:
                    ga = (d[f"walk_{v}_{K}"][m] == ids[at]).float()
                    sa = (d[f"q_{v}_{K}"][m] / p[at]).clamp(max=1)
                    for mode, x in (("greedy", ga), ("sampled", sa)):
                        c = x.cumprod(-1)
                        tok, steps = renewal(x, st, a.burn)
                        r = rows.setdefault((K, v, mode), {}).setdefault(unit, [0.0] * 4)
                        for i, z in enumerate((float((1 + c.sum(-1)).sum()), len(S), tok, steps)):
                            r[i] += z
                        q = pos.setdefault((K, v, mode), [torch.zeros(K), 0])
                        q[0] += c.sum(0)
                        q[1] += len(S)
                hit = (d[f"rank_{K}"][m] >= 0).float()
                q = pos.setdefault((K, "", "in top-16"), [torch.zeros(K), 0])
                q[0] += hit.cumprod(-1).sum(0)
                q[1] += len(S)
                c1 = (d[f"first_{K}"][m] == ids[at]).float().cumprod(-1)
                q = pos.setdefault((K, "", "no selector"), [torch.zeros(K), 0])
                q[0] += c1.sum(0)
                q[1] += len(S)
        if not n:
            continue
        print(
            f"\n## {label}: {n} start positions, {len(texts_)} texts, {len(rows[(a.ks[0], a.variants[0], 'greedy')])} prompts"
        )
        print("| K | logits | draft | uniform | steps |\n|---|---|---|---|---|")
        for (K, v, mode), u in rows.items():
            x = torch.tensor(list(u.values()), dtype=torch.float64)
            idx = torch.randint(0, len(x), (2000, len(x)), generator=g)
            cell = []
            for i in (0, 2):
                bs = x[idx].sum(1)
                lo, hi = (bs[:, i] / bs[:, i + 1]).quantile(torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
                cell.append(f"{x[:, i].sum() / x[:, i + 1].sum():.2f} [{lo:.2f}, {hi:.2f}]")
            print(f"| {K} | {v} | {mode} | {cell[0]} | {cell[1]} |")
        if label == "all" or a.positions:
            print("\nShare of starts with the first i drafts all accepted, i = 1..K")
            for (K, v, mode), (c, k) in pos.items():
                if K in (7, 15):
                    print(
                        f"K {K} {v} {mode}: {' '.join(f'{100 * y:.0f}' for y in (c / k).tolist())}  (tokens/step {1 + (c / k).sum():.2f})"
                    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["texts", "features", "draft", "report"])
    p.add_argument("--file", default="texts.json", help="report: comma list")
    p.add_argument("--feats", default="fp32")
    p.add_argument("--tag", default="d_fp32")
    p.add_argument("--bits", type=int, default=0, help="mantissa bits: 7 bfp8, 3 bfp4; 0: fp32")
    p.add_argument("--max-tokens", type=int, default=6000)
    p.add_argument("--max-agent", type=int, default=17000)
    p.add_argument("--stretches", type=int, default=4)
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--ks", type=int, nargs="+", default=KS)
    p.add_argument("--variants", nargs="+", default=["scaled", "raw"])
    p.add_argument("--burn", type=int, default=16)
    p.add_argument("--skip", type=int, default=0, help="leave out the first tokens the model wrote in a text")
    p.add_argument("--positions", action="store_true", help="per-position rates for every class")
    a = p.parse_args()
    torch.set_num_threads(ref.THREADS)
    globals()[a.cmd](a)


if __name__ == "__main__":
    main()
