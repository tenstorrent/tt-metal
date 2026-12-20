#!/usr/bin/env python
"""MMMLU runner (openai/MMMLU: MMLU test translated into 14 languages) against an OpenAI-compatible chat endpoint.
python mmmlu.py --base-url http://host:8000/v1 --model NAME [--per-lang 50] [--seed 2026] [--concurrency 16]
A fixed subset (per language an independent seeded sample of rows, so the questions differ across languages) is
written once to data/mmmlu/tasks_p<N>_seed<S>.json and reused. Prompt = simple-evals' MMMLU template (English
instruction, question and options in the target language, last line 'Answer: $LETTER'); extraction = simple-evals'
multilingual answer markers with its letter normalization (Arabic, Bengali, Japanese full-width), after the thinking
block. Score = mean over languages of per-language accuracy (equal to the overall accuracy with equal sizes).
Card setup: t=1.0 top_p=0.95 top_k=64, thinking on; card "MMMLU" 83.4 (column Gemma 4 12B Unified).
"""
import argparse
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from common import *
from openai import OpenAI

REPO, REV = "openai/MMMLU", "325a01dc3e173cac1578df94120499aaca2e2504"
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
ROOT = f"{DATA}/data/mmmlu"
PROMPT = (
    "Answer the following multiple choice question. The last line of your response should be of the following "
    "format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.\n\n"
    "{q}\n\nA) {a}\nB) {b}\nC) {c}\nD) {d}"
)
# simple-evals (openai/simple-evals common.py): answer markers in the 14 languages and letter normalization
MARKERS = [
    "Answer\\s*:",
    "Answer\\s*:​​​​​​",
    "উত্তর\\s*:",
    "उत्तर\\s*:",
    "উত্তরঃ",
    "উত্তর\\s*:",
    "Antwort\\s*:",
    "답변\\s*:",
    "정답\\s*:",
    "답\\s*:",
    "答案\\s*：",
    "答案\\s*:",
    "答\\s*：",
    "答\\s*:",
    "答复\\s*：",
    "答曰\\s*：",
    "الإجابة:",
    "الجواب:",
    "إجابة:",
    "الإجابة النهائية:",
    "الإجابة الصحيحة:",
    "الإجابة الصحيحة هي:",
    "الإجابة هي:",
    "الجواب النهائي:",
    "Respuesta\\s*:",
    "Risposta\\s*:",
    "答え\\s*:",
    "答え\\s*：",
    "回答\\s*:",
    "回答\\s*：",
    "解答\\s*:",
    "Jawaban\\s*:",
    "Réponse\\s*:",
    "Resposta\\s*:",
    "Jibu\\s*:",
    "Idahun\\s*:",
    "Ìdáhùn\\s*:",
    "Idáhùn\\s*:",
    "Àmọ̀nà\\s*:",
    "Àdáhùn\\s*:",
    "Ànúgọ\\s*:",
    "Àṣàyàn\\s*:",
]
TEMPLATE = r"(?i){}[ \t]*([A-D]|[أ-د]|[অ]|[ব]|[ড]|[ঢ]|[Ａ]|[Ｂ]|[Ｃ]|[Ｄ])"
NORM = {
    "أ": "A",
    "ب": "B",
    "ج": "C",
    "د": "D",
    "অ": "A",
    "ব": "B",
    "ড": "C",
    "ঢ": "D",
    "Ａ": "A",
    "Ｂ": "B",
    "Ｃ": "C",
    "Ｄ": "D",
}


def fetch():
    from huggingface_hub import hf_hub_download

    for l in LANGS:
        if not os.path.exists(f"{ROOT}/test/mmlu_{l}.csv"):
            hf_hub_download(REPO, f"test/mmlu_{l}.csv", repo_type="dataset", revision=REV, local_dir=ROOT)


def task_list(per_lang, seed):
    path = f"{ROOT}/tasks_p{per_lang}_seed{seed}.json"
    if os.path.exists(path):
        return json.load(open(path))["rows"], path
    import pandas as pd

    rows = {}
    for l in LANGS:
        n = len(pd.read_csv(f"{ROOT}/test/mmlu_{l}.csv"))
        rows[l] = sorted(random.Random(f"{seed}-{l}").sample(range(n), per_lang))
    json.dump(dict(dataset=REPO, revision=REV, per_lang=per_lang, seed=seed, rows=rows), open(path, "w"), indent=1)
    print("wrote task list", path)
    return rows, path


def load(per_lang, seed):
    import pandas as pd

    fetch()
    rows, path = task_list(per_lang, seed)
    out = []
    for l in LANGS:
        df = pd.read_csv(f"{ROOT}/test/mmlu_{l}.csv")
        for i in rows[l]:
            r = df.iloc[i]
            out.append(
                dict(
                    id=f"{l}:{i}",
                    lang=l,
                    subject=r["Subject"],
                    gold=str(r["Answer"]).strip(),
                    prompt=PROMPT.format(q=str(r["Question"]).strip(), a=r["A"], b=r["B"], c=r["C"], d=r["D"]),
                )
            )
    return out, path


def extract(text, strip_dollar=True):
    """simple-evals' extraction; strip_dollar also reads 'Answer: $C' (the template's $LETTER copied literally),
    which simple-evals scores as no answer."""
    if not text:
        return None
    text = text.replace("**", "")
    if strip_dollar:
        text = text.replace("$", "")
    for m in MARKERS:
        found = re.findall(TEMPLATE.format(m), text)
        if found:
            return NORM.get(found[-1], found[-1]).upper()
    m = re.findall(r"\\boxed\{\(?([A-D])\)?\}", text)
    return m[-1] if m else None


def rescore(path):
    """Scores of a replies log under both extractions (strict simple-evals, and with '$' stripped), per language."""
    recs = [json.loads(l) for l in open(path)]
    out = {}
    for mode in (False, True):
        k = sum(extract(r["content"], mode) == r["gold"] for r in recs)
        by = {}
        for r in recs:
            b = by.setdefault(r["lang"], [0, 0])
            b[0] += extract(r["content"], mode) == r["gold"]
            b[1] += 1
        out["dollar_stripped" if mode else "strict_simple_evals"] = dict(
            score=100 * k / len(recs),
            correct=k,
            n=len(recs),
            ci95=list(wilson(k, len(recs))),
            no_answer=sum(extract(r["content"], mode) is None for r in recs),
            by_lang={l: round(100 * v[0] / v[1], 1) for l, v in sorted(by.items())},
        )
    return out


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--rescore":
        print(json.dumps(rescore(sys.argv[2]), indent=1))
        return
    ap = argparse.ArgumentParser()
    sampling_args(ap, max_tokens=32768, concurrency=16)
    ap.add_argument("--per-lang", type=int, default=50)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--eval-name", default=None)
    a = ap.parse_args()
    name = a.eval_name or f"mmmlu_p{a.per_lang}"
    qs, task_path = load(a.per_lang, a.seed)
    tag = a.out or f"{DATA}/results/{name}_{time.strftime('%Y%m%dT%H%M%S')}"
    os.makedirs(os.path.dirname(tag), exist_ok=True)
    done = done_replies(tag + ".replies.jsonl", lambda d: d["id"]) if a.resume else {}
    log = open(tag + ".replies.jsonl", "a")
    lock = threading.Lock()
    cl = OpenAI(base_url=a.base_url, api_key=os.environ.get("OPENAI_API_KEY", "x"), timeout=a.timeout, max_retries=0)

    def one(q):
        if q["id"] in done:
            return done[q["id"]]
        t0 = time.time()
        rec = dict(id=q["id"], lang=q["lang"], subject=q["subject"], gold=q["gold"])
        rec.update(chat_call(cl, a, [{"role": "user", "content": q["prompt"]}]))
        rec["wall"] = time.time() - t0
        rec["pred"] = extract(rec["content"])
        rec["correct"] = rec["pred"] == q["gold"]
        with lock:
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(
                f"{rec['id']} pred={rec['pred']} gold={q['gold']} fin={rec['finish']} tok={rec['completion_tokens']} "
                f"{rec['wall']:.0f}s",
                flush=True,
            )
        return rec

    random.Random(0).shuffle(qs)  # mix languages over the run
    t0 = time.time()
    with ThreadPoolExecutor(a.concurrency) as ex:
        recs = list(ex.map(one, qs))
    wall = time.time() - t0
    k = sum(r["correct"] for r in recs)
    n = len(recs)
    lo, hi = wilson(k, n)
    by = {}
    for r in recs:
        b = by.setdefault(f"lang:{r['lang']}", [0, 0])
        b[0] += r["correct"]
        b[1] += 1
    res = dict(
        eval=name,
        score=100 * k / n,
        correct=k,
        n=n,
        ci95=[lo, hi],
        ci_method="wilson",
        card_reference=83.4,
        wall_seconds=wall,
        **token_stats(recs),
        no_answer=sum(r["pred"] is None for r in recs),
        by_group={
            k_: dict(correct=v[0], n=v[1], score=100 * v[0] / v[1], ci95=list(wilson(v[0], v[1])))
            for k_, v in sorted(by.items())
        },
        setup=dict(
            base_url=a.base_url,
            model=a.model,
            thinking=a.thinking,
            max_tokens=a.max_tokens,
            sampling=dict(temperature=a.temperature, top_p=a.top_p, top_k=a.top_k),
            concurrency=a.concurrency,
            dataset=dict(id=REPO, revision=REV, split="test", languages=LANGS, rows_per_language=14042),
            subset=dict(
                per_lang=a.per_lang, seed=a.seed, method="independent seeded sample per language", task_list=task_path
            ),
            prompt="simple-evals MMMLU template (English instruction, 0-shot CoT, 'Answer: $LETTER'); extraction = "
            "simple-evals multilingual markers + letter normalization, after the thinking block",
            replies=tag + ".replies.jsonl",
            resumed=len(done),
        ),
    )
    write_result(tag + ".json", res)
    print(json.dumps({k_: res[k_] for k_ in ("score", "ci95", "n", "wall_seconds", "hit_cap", "no_answer")}))


if __name__ == "__main__":
    main()
