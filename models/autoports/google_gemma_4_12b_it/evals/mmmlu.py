#!/usr/bin/env python3
"""MMMLU (openai/MMMLU: MMLU test set professionally translated into 14 languages), card sampling, thinking on.

  python mmmlu.py --endpoint http://127.0.0.1:8000/v1 --out DIR [--n 280 | --n 0 (all 14 x 14042)]

Data: openai/MMMLU @ 325a01dc, $EVALS_WORK/data/mmmlu_325a01dc/test/mmlu_<LANG>.csv (prep_data.py verifies them).
Subset: n/14 questions per language, stratified by subject: a seeded permutation of the 57 subjects is dealt out
across languages in turn (language i takes subjects i*m, i*m+1, ... modulo 57, m = n/14), so the 280 default
covers every subject about 5 times and each language 20 different subjects; within a (language, subject) the
question is drawn with a seed. Each language's own translated question is asked (no cross-language pairing).
Prompt and answer extraction: OpenAI simple-evals (the code the MMMLU README points to): English instruction
'... Answer: $LETTER ...' around the translated question; answer = the multilingual 'Answer:' patterns with
Arabic / Bengali / full-width letters mapped to A-D, taking the last match in the visible answer (simple-evals
takes the first match of the first pattern that hits), then gpqa.py's fallbacks. No answer = wrong. Score: mean
over items (equal items per language, so also the mean over languages) with a Wilson interval, per language.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import gpqa  # noqa: E402
import qa_runner  # noqa: E402

DATA_DIR = common.WORK / "data" / "mmmlu_325a01dc" / "test"
LANGS = [
    "AR-XY",
    "BN-BD",
    "DE-DE",
    "ES-LA",
    "FR-FR",
    "HI-IN",
    "ID-ID",
    "IT-IT",
    "JA-JP",
    "KO-KR",
    "PT-BR",
    "SW-KE",
    "YO-NG",
    "ZH-CN",
]
# simple-evals common.py QUERY_TEMPLATE_MULTICHOICE (also gpqa.py's prompt)
PROMPT = (
    "Answer the following multiple choice question. The last line of your response should be of the following "
    "format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before "
    "answering.\n\n{Question}\n\nA) {A}\nB) {B}\nC) {C}\nD) {D}"
)
# simple-evals common.py MULTILINGUAL_ANSWER_REGEXES / _PATTERN_TEMPLATE, verbatim (non-ASCII written as escapes)
ANSWER_REGEXES = [
    r"Answer\s*:",
    "Answer\\s*:\u200b\u200b\u200b\u200b\u200b\u200b",  # Korean invisible character
    "\u0989\u09a4\u09cd\u09a4\u09b0\\s*:",
    "\u0909\u0924\u094d\u0924\u0930\\s*:",
    "\u0989\u09a4\u09cd\u09a4\u09b0\u0983",
    "\u0989\u09a4\u09cd\u09a4\u09b0\\s*:",
    r"Antwort\s*:",
    "\ub2f5\ubcc0\\s*:",
    "\uc815\ub2f5\\s*:",
    "\ub2f5\\s*:",
    "\u7b54\u6848\\s*\uff1a",
    "\u7b54\u6848\\s*:",
    "\u7b54\\s*\uff1a",
    "\u7b54\\s*:",
    "\u7b54\u590d\\s*\uff1a",
    "\u7b54\u66f0\\s*\uff1a",
    "\u0627\u0644\u0625\u062c\u0627\u0628\u0629:",
    "\u0627\u0644\u062c\u0648\u0627\u0628:",
    "\u0625\u062c\u0627\u0628\u0629:",
    "\u0627\u0644\u0625\u062c\u0627\u0628\u0629 \u0627\u0644\u0646\u0647\u0627\u0626\u064a\u0629:",
    "\u0627\u0644\u0625\u062c\u0627\u0628\u0629 \u0627\u0644\u0635\u062d\u064a\u062d\u0629:",
    "\u0627\u0644\u0625\u062c\u0627\u0628\u0629 \u0627\u0644\u0635\u062d\u064a\u062d\u0629 \u0647\u064a:",
    "\u0627\u0644\u0625\u062c\u0627\u0628\u0629 \u0647\u064a:",
    "\u0627\u0644\u062c\u0648\u0627\u0628 \u0627\u0644\u0646\u0647\u0627\u0626\u064a:",
    r"Respuesta\s*:",
    r"Risposta\s*:",
    "\u7b54\u3048\\s*:",
    "\u7b54\u3048\\s*\uff1a",
    "\u56de\u7b54\\s*:",
    "\u56de\u7b54\\s*\uff1a",
    "\u89e3\u7b54\\s*:",
    r"Jawaban\s*:",
    "R\xe9ponse\\s*:",
    r"Resposta\s*:",
    r"Jibu\s*:",
    r"Idahun\s*:",
    "\xccd\xe1h\xf9n\\s*:",
    "Id\xe1h\xf9n\\s*:",
    "A\u0300m\u1ecd\u0300na\u0300\\s*:",
    "\xc0d\xe1h\xf9n\\s*:",
    "A\u0300nu\u0301go\u0323\\s*:",
    "\xc0\u1e63\xe0y\xe0n\\s*:",
]
PATTERN_TEMPLATE = (
    "(?i){}[ \t]*([A-D]|[\u0623-\u062f]|[\u0985]|[\u09ac]|[\u09a1]|[\u09a2]|[\uff21]|[\uff22]|[\uff23]|[\uff24])"
)
# ours: also '(B)', and the letter must not start a word ('Answer: Die ...' is not D; simple-evals would take D)
PATTERN_TEMPLATE = PATTERN_TEMPLATE.replace("[ \t]*(", "[ \t]*\\(?(") + "(?![A-Za-z\u0600-\u06ff])"
_COMPILED = [re.compile(PATTERN_TEMPLATE.format(r)) for r in ANSWER_REGEXES]


def normalize_response(response: str) -> str:
    """simple-evals normalize_response: drop markdown / LaTeX wrappers that hide the letter."""
    return (
        response.replace("**", "")
        .replace("$\\boxed{", "")
        .replace("}$", "")
        .replace("\\$", "")
        .replace("$\\text{", "")
        .replace("$", "")
        .replace("\\mathrm{", "")
        .replace("\\{", "")
        .replace("\\text", "")
        .replace("\\(", "")
        .replace("\\mathbf{", "")
        .replace("{", "")
        .replace("\\boxed", "")
    )


def normalize_extracted_answer(a: str) -> str:
    """simple-evals: Arabic, Bengali and full-width letters used for A-D (upper-cased here: (?i) lets 'a' match)."""
    return (
        a.replace("\u0623", " A")
        .replace("\u0628", " B")
        .replace("\u062c", " C")
        .replace("\u062f", " D")
        .replace("\u0985", " A")
        .replace("\u09ac", " B")
        .replace("\u09a1", " C")
        .replace("\u09a2", " D")
        .replace("\uff21", " A")
        .replace("\uff22", " B")
        .replace("\uff23", " C")
        .replace("\uff24", " D")
        .strip()
        .upper()
    )


def extract_answer(content: str) -> str | None:
    text, unterminated = gpqa.strip_thinking(content or "")
    if unterminated or not text.strip():
        return None
    norm = normalize_response(text)
    best = None  # (end position, letter): the last answer statement in the reply wins
    for pat in _COMPILED:
        for m in pat.finditer(norm):
            a = normalize_extracted_answer(m.group(1))
            if a in ("A", "B", "C", "D") and (best is None or m.end() > best[0]):
                best = (m.end(), a)
    if best:
        return best[1]
    return gpqa.extract_answer(text)


def grade(pred, gold) -> bool:
    return pred is not None and pred == gold


# --------------------------------------------------------------------------------------------- data
def load_lang(lang: str, data_dir: Path = DATA_DIR) -> list[dict]:
    with open(data_dir / f"mmlu_{lang}.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for i, r in enumerate(rows):
        r["idx"] = i
        # SW-KE and YO-NG label some rows 'college_mathematics_test.csv_sw-KE.csv' etc.: keep the MMLU subject name
        r["Subject"] = r["Subject"].split("_test")[0]
    return rows


def _rng(seed: int, key: str) -> random.Random:
    return random.Random(int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "big"))


def select(by_lang: dict[str, list[dict]], n: int, seed: int) -> list[tuple[str, dict]]:
    langs = sorted(by_lang)
    if n <= 0:
        return [(l, r) for l in langs for r in by_lang[l]]
    subjects = sorted({r["Subject"] for r in by_lang[langs[0]]})
    _rng(seed, "subjects").shuffle(subjects)
    per, rem = divmod(n, len(langs))
    out, pos = [], 0
    for li, l in enumerate(langs):
        m = per + (li < rem)
        by_sub = defaultdict(list)
        for r in by_lang[l]:
            by_sub[r["Subject"]].append(r)
        pools = {s: _rng(seed, f"{l}:{s}").sample(v, len(v)) for s, v in by_sub.items()}  # seeded order per subject
        taken = defaultdict(int)
        for j in range(m):
            s = subjects[(pos + j) % len(subjects)]
            out.append((l, pools[s][taken[s]]))
            taken[s] += 1
        pos += m
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    qa_runner.add_common_args(ap)
    ap.add_argument("--n", type=int, default=280, help="items, n/14 per language, stratified by subject (0 = all)")
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--langs", default=",".join(LANGS), help="comma-separated subset of the 14 languages")
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    args = ap.parse_args(argv)
    langs = args.langs.split(",")
    assert set(langs) <= set(LANGS), langs
    by_lang = {l: load_lang(l, Path(args.data_dir)) for l in langs}
    sel = select(by_lang, args.n, args.seed)
    if args.limit:
        sel = sel[: args.limit]
    items = [
        {
            "id": f"{l}:{r['idx']}",
            "prompt": PROMPT.format(**{k: r[k] for k in ("Question", "A", "B", "C", "D")}),
            "gold": r["Answer"],
            "language": l,
            "subject": r["Subject"],
        }
        for l, r in sel
    ]
    t0 = time.time()
    recs = qa_runner.run(args, items, lambda c, it: extract_answer(c), grade, meta_keys=("language", "subject"))
    n, k = len(recs), sum(int(r["correct"]) for r in recs)
    by_lang_res = qa_runner.group_wilson(recs, "language")
    res = {
        "eval": "mmmlu",
        "card": {"score": 0.834, "name": "MMMLU"},
        "score": k / n if n else None,
        "ci95": list(common.wilson(k, n)),
        "ci_method": "Wilson, mean over items",
        "text": common.fmt_ci(k, n),
        "n": n,
        "k": k,
        "by_language": by_lang_res,
        "macro_over_languages": sum(v["acc"] for v in by_lang_res.values()) / len(by_lang_res) if by_lang_res else None,
        "subjects_covered": len({r["subject"] for r in recs}),
    }
    res.update(qa_runner.base_summary(recs, args, time.time() - t0))
    res["dataset"] = {"repo": "openai/MMMLU", "revision": "325a01dc3e173cac1578df94120499aaca2e2504"}
    res["subset"] = {"n": args.n, "seed": args.seed, "ids": [it["id"] for it in items]}
    qa_runner.write_result(args, res)
    for name, v in by_lang_res.items():
        print(f"  {name:6s} {v['text']}")
    return 1 if args._errors else 0


if __name__ == "__main__":
    sys.exit(main())
