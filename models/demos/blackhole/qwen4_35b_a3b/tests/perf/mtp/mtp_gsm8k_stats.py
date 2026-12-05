# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""GSM8K workload acceptance (b6-mtp-plan, CPU): the deep-speculation statistics of ``mtp_deep_stats.py`` on the GSM8K device chain dumps
(``acc_dev_gsm_<variant><i>.pt``: mtp_acceptance.py --chain 7 --prune 16384 on ``gsm_<variant><i>_28_40.pt``), split by region of the
teacher-forced text: question (prompt, origin slot i < plen-1) vs answer (the reference solution, i >= plen-1 = what decode generates).
Writes ``mtp_deep_<variant>.json`` (headline = answer region, same layout as ``mtp_deep.json`` so mtp_deep_model.py reads it) and prints
docs vs GSM8K.  CIs: bootstrap over users (96 per variant).

    nice -n 10 python mtp_gsm8k_stats.py gsm8k
"""

import json
import re
import sys
from pathlib import Path

import mtp_deep_stats as ds_
import torch

PROG = ds_.OUT
TOKENIZER_GLOB = ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*/tokenizer-compat/tokenizer.json"


def pruned_pr_e(ds, m, K=16384, depth=2):
    """E[tokens | chain depth] with the pruned-K draft head over the full head, answer region, TF, passes 1..depth."""
    full, pr = [], []
    for d in ds:
        mi = d["main_ids"][..., 0]
        i = torch.arange(ds_.FIRST, mi.shape[1] - ds_.D)
        full.append(
            torch.stack(
                [
                    (d["mtp_ids_stream"] if l == 1 else d[f"mtp{l}_ids_stream"])[:, i, 0] == mi[:, i + l]
                    for l in range(1, depth + 1)
                ],
                -1,
            )
        )
        pr.append(torch.stack([d[f"pr{K}_p{l}_stream"][:, i] == mi[:, i + l] for l in range(1, depth + 1)], -1))
    out = {}
    for name, h in (("full", torch.cat(full).float()), ("pruned", torch.cat(pr).float())):
        j = torch.stack([h[..., :d].prod(-1) for d in range(1, depth + 1)], -1)  # [U,P,depth]
        out[name] = 1 + sum((j[..., d] * m).sum() / m.sum() for d in range(depth)).item()
    out["PR_E"] = out["pruned"] / out["full"]
    return out


STOPS = ("Question:", "<|im_end|>", "<|endoftext|>")  # lm-eval gsm8k ``until`` + the chat / base EOS strings


def stop_index(tokens, plen, tk, solution=False):
    """token index (in ``tokens``) where the generated text first contains a stop string, else len(tokens); ``solution``: also the newline that
    ends the first solution (after 'answer is' / '####': the model continues with new questions in formats other than ``Question:``).
    """
    ids = tokens[plen:].tolist()
    text = tk.decode(ids, skip_special_tokens=False)
    cuts = [text.find(s_) for s_ in STOPS if s_ in text]
    if solution and (m := re.search(r"(?:answer is|####)[^\n]*\n", text)):
        cuts.append(m.end() - 1)
    cut = min(cuts, default=None)
    if cut is None:
        return len(tokens)
    lo, hi = 0, len(ids)
    while lo < hi:  # first k with len(decode(ids[:k])) > cut
        mid = (lo + hi) // 2
        if len(tk.decode(ids[:mid], skip_special_tokens=False)) > cut:
            hi = mid
        else:
            lo = mid + 1
    return plen + max(lo - 1, 0)


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "gsm8k"
    ds = ds_.load("gsm", [f"{variant}{i}" for i in range(3)])
    plen = torch.cat([torch.load(PROG / "gsm8k" / f"meta_{variant}{i}.pt") for i in range(3)])[
        : sum(d["tokens"].shape[0] for d in ds)
    ]
    rk, fed = ds_.ranks_fed(ds)
    U, P, _ = rk.shape
    i = (ds_.FIRST + torch.arange(P)).view(1, -1)
    m_ans = (i >= (plen.view(-1, 1) - 1)).float()
    regions = {"all": torch.ones_like(m_ans), "question": 1 - m_ans, "answer": m_ans}
    if variant.startswith(
        "loop"
    ):  # the model's own generation: origins whose fed token precedes the stop (lm-eval ``Question:`` / EOS)
        from tokenizers import Tokenizer

        tk = Tokenizer.from_file(str(next(Path.home().glob(TOKENIZER_GLOB))))
        toks = torch.cat([d["tokens"] for d in ds])
        for name, sol in (("answer", False), ("solution", True)):  # solution = only up to the end of the first solution
            stop = torch.tensor([stop_index(toks[u], int(plen[u]), tk, sol) for u in range(U)])
            regions[name] = m_ans * (i + 1 < stop.view(-1, 1)).float()
            print(f"generated length before the {name} stop: median {(stop - plen).float().median():.0f} tokens")
    head = (
        sys.argv[2] if len(sys.argv) > 2 else "answer"
    )  # headline region of the json (the one mtp_deep_model.py reads)
    m_ans = regions[head]
    res = dict(
        users=U,
        positions=int(m_ans.sum()),
        variant=variant,
        S=int(ds[0]["tokens"].shape[1]),
        prompt_len_median=float(plen.median()),
    )
    res["regions"] = {
        r: dict(
            chain=ds_.chain_stats(rk, fed, m),
            trees=ds_.tree_stats(rk, fed, m),
            n=int(m.sum()),
            main_agrees_with_reference=ds_.ratio_ci((fed[..., 0].float() * m).sum(1), m.sum(1)),
        )
        for r, m in regions.items()
    }
    res["chain"], res["trees"] = res["regions"][head]["chain"], res["regions"][head]["trees"]
    if "pr16384_p1_stream" in ds[0]:
        res["pruned16k_answer"] = {d: pruned_pr_e(ds, m_ans, depth=d) for d in (1, 2, 3)}
    (PROG / f"mtp_deep_{variant}{'sol' if head == 'solution' else ''}.json").write_text(
        json.dumps(res, indent=1, default=float)
    )
    docs = json.loads((PROG / "mtp_deep.json").read_text())
    print(
        f"{variant}: {U} users, S={res['S']}, plen median {res['prompt_len_median']:.0f}, answer-region origins {res['positions']}"
    )
    for r, v in res["regions"].items():
        a = v["main_agrees_with_reference"]
        print(f"[{r}] n={v['n']} main top-1 == reference next token {a['v']:.3f} ({a['ci'][0]:.3f}-{a['ci'][1]:.3f})")
        for d in range(1, ds_.D + 1):
            c = v["chain"][d]
            f = lambda x: f"{x['v']:.3f} ({x['ci'][0]:.3f}-{x['ci'][1]:.3f})"
            print(
                f"  d={d} a_tf {f(c['a_tf'])} a_loop {f(c['a_loop'])} n={c['a_loop']['n']}  joint_tf {c['joint_tf']['v']:.3f} joint_loop {c['joint_loop']['v']:.3f}"
            )
        print(
            "  E tf/loop k=1..7: "
            + " ".join(
                f"{k}:{v['trees'][f'chain{k}']['E']:.2f}/{v['trees'][f'chain{k}']['E_loop']:.2f}" for k in range(1, 8)
            )
        )
    print(
        "docs (all positions, 288 users) a_tf/a_loop d=1..7:",
        " ".join(
            f"{docs['chain'][str(d)]['a_tf']['v']:.3f}/{docs['chain'][str(d)]['a_loop']['v']:.3f}" for d in range(1, 8)
        ),
    )
    print(
        "docs E tf/loop k=1..7:",
        " ".join(
            f"{k}:{docs['trees'][f'chain{k}']['E']:.2f}/{docs['trees'][f'chain{k}']['E_loop']:.2f}"
            for k in (1, 2, 3, 4, 5, 7)
        ),
    )
    for nm in ("[2]", "[2]+c2", "[2,2]", "[3]+c2", "[4]+c3"):
        t = res["trees"][nm]
        print(
            f"answer tree {nm:7s} N={t['N']} E_tf {t['E']:.2f} ({t['ci'][0]:.2f}-{t['ci'][1]:.2f}) E_loop {t['E_loop']:.2f} ({t['ci_loop'][0]:.2f}-{t['ci_loop'][1]:.2f})"
        )
    if "pruned16k_answer" in res:
        print("pruned-16K head PR_E (answer, TF):", json.dumps(res["pruned16k_answer"], default=float))


if __name__ == "__main__":
    main()
