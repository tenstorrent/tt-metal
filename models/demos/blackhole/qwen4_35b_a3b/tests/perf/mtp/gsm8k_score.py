# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Exact-match GSM8K score of the loop-faithful ring dumps (b6-mtp-plan, CPU): the model's own greedy generations for the 96 questions of
``gsm8k_batches.py`` (prompt ``Question: {q}\\nAnswer:``, 0-shot, no chat template, 271 generated tokens per question) against the reference ``#### N``.

First solution = generated text up to the first stop: ``Question:`` / ``[Question]`` / ``Q:`` / EOS, or the newline after "answer is" / "####".
strict = the number after the first "answer is" / "####"; flexible = strict, else the last number of the first solution.
Terminated = a stop was found inside the 271 tokens; loop = a token 8-gram that occurs >= 3 times in the first solution.  Wilson 95 % CIs.

    env -u TT_VISIBLE_DEVICES python gsm8k_score.py          -> b6/gsm8k_score.json
"""

import json
import math
import re
from pathlib import Path

import torch
from gsm8k_batches import load_rows

PROG = Path("/home/ttuser/ssinghal/qwen4_program/b6")
STOPS = ("Question:", "[Question]", "\nQ:", "<|im_end|>", "<|endoftext|>")
NUM = r"-?\d{1,3}(?: \d{3})+(?:\.\d+)?|-?\d[\d,]*\.?\d*"  # also space-grouped thousands ("$118 000")
OPN = rf"\$?\s?({NUM})"
EQ = rf"(?<![\d.])({OPN}(?:\s*[-+*/x]\s*{OPN})+)\s*=\s*\$?\s?({NUM})"  # a whole expression chain "a op b op c = d"


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def to_float(s):
    try:
        return float(s.replace(",", "").replace(" ", "").rstrip("."))
    except ValueError:
        return None


def first_solution(text):
    """-> (solution text, terminated)."""
    cuts = [text.find(s) for s in STOPS if s in text]
    if m := re.search(r"(?:answer is|####)[^\n]*\n", text):
        cuts.append(m.end() - 1)
    return (text[: min(cuts)], True) if cuts else (text, False)


def extract(sol):
    """-> (strict, flexible) numbers (float or None)."""
    m = re.search(rf"(?:answer is|####|boxed\{{)\s*[:=]?\s*\$?\s*({NUM})", sol)
    strict = to_float(m.group(1)) if m else None
    nums = [m.group(0) for m in re.finditer(NUM, sol)]
    return strict, strict if strict is not None else (to_float(nums[-1]) if nums else None)


def arith_errors(sol):
    """(wrong, total) of the 'a op b [op c ...] = d' equations in the text (usual precedence, relative tolerance 1 % for rounded results)."""
    wrong = tot = 0
    for m in re.finditer(EQ, sol):
        expr = re.sub(NUM, lambda n: str(to_float(n.group(0))), m.group(1).replace("$", "")).replace("x", "*")
        try:
            v, c = eval(expr, {"__builtins__": {}}), to_float(
                m.group(m.lastindex)
            )  # noqa: S307  (digits and + - * / only)
        except (SyntaxError, ZeroDivisionError, TypeError):
            continue
        tot += 1
        wrong += abs(v - c) > 0.01 * max(abs(v), 1)
    return wrong, tot


def loops(ids, n=8, times=3):
    seen = {}
    for i in range(len(ids) - n + 1):
        g = tuple(ids[i : i + n])
        seen[g] = seen.get(g, 0) + 1
        if seen[g] >= times:
            return True
    return False


def main():
    rows, tk = load_rows(192, 3)
    recs = []
    for b in range(3):
        d = torch.load(PROG / "gsm8k" / "dev" / f"gsm_loop{b}_28_40.pt")
        for u in range(32):
            i, plen = 32 * b + u, int(d["plen"][u])
            ids = d["tokens"][u].tolist()
            assert ids[:plen] == tk.encode(rows[i][0]).ids, ("prompt mismatch", i)
            text = tk.decode(ids[plen:], skip_special_tokens=False)
            sol, term = first_solution(text)
            strict, flex = extract(sol)
            ref = to_float(re.search(r"####\s*(.+)", rows[i][1]).group(1))
            sol_ids = tk.encode(sol).ids
            recs.append(
                dict(user=i, ref=ref, strict=strict, flexible=flex, terminated=term, loop=loops(sol_ids),
                     no_number=not re.search(NUM, sol), no_marker=strict is None, arith=arith_errors(sol), solution=sol)
            )  # fmt: skip
    n = len(recs)
    ok = lambda key: [r for r in recs if r[key] is not None and abs(r[key] - r["ref"]) < 1e-6]  # noqa: E731
    res = dict(n=n, prompt="Question: {q}\\nAnswer: (0-shot, no chat template)", generated_tokens=271)
    for key in ("strict", "flexible"):
        k = len(ok(key))
        res[f"{key}_correct"], res[f"{key}_acc"], res[f"{key}_wilson95"] = k, round(k / n, 3), wilson(k, n)
    res.update(
        never_terminate=sum(not r["terminated"] for r in recs),
        loop=sum(r["loop"] for r in recs),
        no_number=sum(r["no_number"] for r in recs),
        no_answer_marker=sum(r["no_marker"] for r in recs),
        solution_tokens_median=sorted(len(tk.encode(r["solution"]).ids) for r in recs)[n // 2],
    )
    wrong = [r for r in recs if r not in ok("flexible")]
    good = [r for r in recs if r in ok("flexible")]
    for name, grp in (
        ("correct", good),
        ("wrong", wrong),
    ):  # numeric-corruption probe: wrong simple equations in the text
        res[f"arith_{name}"] = dict(
            solutions=len(grp),
            equations=sum(r["arith"][1] for r in grp),
            wrong_equations=sum(r["arith"][0] for r in grp),
        )
    res["unterminated_correct"] = sum(1 for r in good if not r["terminated"])
    res["wrong_users"] = [r["user"] for r in wrong]
    (PROG / "gsm8k_score.json").write_text(json.dumps(dict(summary=res, records=recs), indent=1))
    print(json.dumps(res))
    for r in wrong[:12]:
        print(
            f"--- user {r['user']} ref {r['ref']} strict {r['strict']} flex {r['flexible']} term {r['terminated']} loop {r['loop']}"
        )
        print(r["solution"][:700])


if __name__ == "__main__":
    main()
