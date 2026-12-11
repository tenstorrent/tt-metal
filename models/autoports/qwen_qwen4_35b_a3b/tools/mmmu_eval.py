# SPDX-License-Identifier: Apache-2.0
"""MMMU validation against an OpenAI-compatible server (workstream V, image input; no lmms-eval on the hosts).

Prompt format as lmms-eval mmmu_val (images first in order of first reference, then the question with its "<image k>"
tags, the lettered options, and "Answer with the option's letter from the given choices directly." / "Answer the
question using a single word or phrase."); answer parsing = the official MMMU eval_utils (parse_multi_choice_response,
parse_open_response, eval_open), except that an unparsable multiple-choice answer counts as wrong (the official code
draws a random letter) and is reported.

  python tools/mmmu_eval.py --data ~/qwen4_work/vision/data/MMMU --url http://127.0.0.1:8000 --n 45 --out mmmu45.jsonl
--n 45: every 20th question of the 900 (sorted by id: all 30 subjects); --n 0: all 900. --conc: parallel requests.
"""

import argparse
import base64
import concurrent.futures as cf
import glob
import json
import os
import re
import time
import urllib.request

import pandas as pd


def load(data):
    rows = []
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(data), "*", "validation-*.parquet"))):
        rows += pd.read_parquet(f).to_dict("records")
    rows.sort(key=lambda r: r["id"])
    return rows


def options_of(r):
    import ast

    opts = r["options"]
    return ast.literal_eval(opts) if isinstance(opts, str) else list(opts)


PRO_CFG = {"pro10": "standard (10 options)", "pro4": "standard (4 options)", "provision": "vision"}
POST = {"direct": "Answer with the option's letter from the given choices directly.",
        "cot": "Answer the preceding multiple choice question. The last line of your response should be of the following "
               "format: 'Answer: $LETTER' (without quotes) where LETTER is one of options. Think step by step before "
               "answering.",
        # C's release task (tt-inference-server e8f5a543f, lmms-eval mmmu_pro_standard_cot_shuffled): "following"
        "cot_c": "Answer the following multiple choice question. The last line of your response should be of the "
                 "following format: 'Answer: $LETTER' (without quotes) where LETTER is one of options. Think step by "
                 "step before answering."}  # fmt: skip
PROMPT = "direct"
TEXT_FIRST = False  # the TT lmms client sends the text part first, then the images
# C's Answer-line parser (card_vision/utils.py), read before the MMMU letter heuristics
ANSWER_LINE_RE = re.compile(r"Answer\s*:\s*[*_]*\s*\$?\s*\(?([A-Z])\)?(?![A-Za-z])")


def load_pro(root, cfg, sort=True):
    """MMMU-Pro (MMMU/MMMU_Pro parquet) as MMMU-style rows; vision: the question is the image itself.
    sort=False keeps the HF dataset order (parquet shards in name order), which the seeded shuffle needs"""
    rows = []
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(root), PRO_CFG[cfg], "*.parquet"))):
        rows += pd.read_parquet(f).to_dict("records")
    for r in rows:
        r["question_type"] = "multiple-choice"
        if cfg == "provision":
            r["question"], r["image_1"], r["vision"] = "<image 1>", r.pop("image"), True
    if sort:
        rows.sort(key=lambda r: r["id"])
    return rows


def build(r):
    opts = options_of(r)
    q = r["question"]
    if r.get("vision"):  # MMMU-Pro vision: question + options are in the image
        q += "\n\n" + (POST[PROMPT] if PROMPT.startswith("cot") else "Answer with the option letter from the given choices directly.")
    elif r["question_type"] == "multiple-choice" and opts:
        q += "\n" + "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(opts))
        q += "\n\n" + POST[PROMPT]
    else:
        q += "\n\nAnswer the question using a single word or phrase."
    refs = []
    for m in re.findall(r"<image (\d+)>", q):
        if int(m) not in refs:
            refs.append(int(m))
    content = []
    for k in refs:
        im = r.get(f"image_{k}")
        if im is None:
            continue
        b = im["bytes"] if isinstance(im, dict) else im
        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}})
    if TEXT_FIRST:
        content.insert(0, {"type": "text", "text": q})
    else:
        content.append({"type": "text", "text": q})
    return content, opts


# ---- official MMMU answer parsing (eval_utils.py), random fallback removed
def parse_mc(response, all_choices, index2ans):
    for ch in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(ch)
    response = " " + response + " "
    index_ans, ans_with_brack, cands = True, False, []
    for c in all_choices:
        if f"({c})" in response:
            cands.append(c)
            ans_with_brack = True
    if not cands:
        for c in all_choices:
            if f"{c} " in response:
                cands.append(c)
    if not cands and len(response.split()) > 5:
        for i, a in index2ans.items():
            if a.lower() in response.lower():
                cands.append(i)
                index_ans = False
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    if index_ans:
        pos = [response.rfind(f"({c})" if ans_with_brack else f" {c} ") for c in cands]
    else:
        pos = [response.lower().rfind(index2ans[c].lower()) for c in cands]
    return cands[max(range(len(cands)), key=lambda i: pos[i])]


def _num(s):
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def _norm_str(s):
    s = s.strip()
    n = _num(s)
    if n is not None:
        return [round(n, 2)]
    s = s.lower()
    return [" " + s, s + " "] if len(s) == 1 else [s]


def parse_open(response):
    def key_responses(resp):
        resp = resp.strip().strip(".").lower()
        subs = re.split(r"\.\s(?=[A-Z])|\n", resp)
        indicators = ["could be ", "so ", "is ", "thus ", "therefore ", "final ", "answer ", "result "]
        keys = []
        for i, s in enumerate(subs):
            cur = None
            for ind in indicators + (["="] if i == len(subs) - 1 else []):
                if ind in s:
                    t = s.split(ind)[-1].strip()
                    if cur is None or len(t) < len(cur):
                        cur = t
            if cur and cur not in [":", ",", ".", "!", "?", ";", "'"]:
                keys.append(cur)
        return keys or [resp]

    preds = []
    for k in key_responses(response):
        preds.append(k)
        preds += re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", k)
    out = []
    for p in preds:
        out += _norm_str(p) if isinstance(p, str) else [p]
    return list(dict.fromkeys(out))


def eval_open(gold, preds):
    golds = gold if isinstance(gold, list) else [gold]
    norm = []
    for g in golds:
        norm += _norm_str(str(g))
    for p in preds:
        if isinstance(p, str):
            if any(isinstance(g, str) and g in p for g in norm):
                return True
        elif p in norm:
            return True
    return False


def ask(url, model, content, max_tokens, thinking, timeout, effort=None, temperature=0.0, top_p=None, top_k=None):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": temperature}  # fmt: skip
    if top_p is not None:
        body["top_p"] = top_p
    if top_k is not None:
        body["top_k"] = top_k
    if thinking and effort:
        body["chat_template_kwargs"] = {"reasoning_effort": effort}
    if not thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "off"}  # servers may default reasoning_effort (RC1: high)
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})  # fmt: skip
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as f:
        r = json.load(f)
    msg = r["choices"][0]["message"]
    usage = dict(r.get("usage") or {}, finish_reason=r["choices"][0].get("finish_reason"))
    return (msg.get("content") or ""), usage, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("QWEN4_VIS_HOME", "/home/ubuntu/qwen4_work/vision") + "/data/MMMU")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default=None, help="default: the server's first model")
    ap.add_argument("--n", type=int, default=45)
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=1024, help="thinking off still reasons first on most questions")
    ap.add_argument("--ref", default=None, help="reference/mmmu_ref.py JSON: first-token agreement where the fp32 top-1 p > 0.9")
    ap.add_argument("--dataset", default="mmmu", choices=["mmmu", "pro10", "pro4", "provision"])
    ap.add_argument("--pro-root", default=os.environ.get("QWEN4_VIS_HOME", "") + "/datasets/MMMU_Pro")
    ap.add_argument("--prompt", default="direct", choices=sorted(POST))
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--effort", default=None, help="with --thinking: chat_template_kwargs reasoning_effort (Shield: high)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--order", default="stride", choices=["stride", "shuffle1234"],
                    help="--n subset: every len/n-th row (id order), or the first n of C's seed-1234 shuffle of the HF order")
    ap.add_argument("--text-first", action="store_true", help="text part before the images (the TT lmms client)")
    ap.add_argument("--card", action="store_true",
                    help="Shield/card sampling: thinking, effort high, T 1.0, top_p 0.95, top_k 20, text first")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.card:
        a.thinking, a.effort, a.temperature, a.top_p, a.top_k, a.text_first = True, a.effort or "high", 1.0, 0.95, 20, True
    global PROMPT, TEXT_FIRST
    PROMPT, TEXT_FIRST = a.prompt, a.text_first
    shuffled = a.order == "shuffle1234"
    rows = load(a.data) if a.dataset == "mmmu" else load_pro(a.pro_root, a.dataset, sort=not shuffled)
    if shuffled:
        import random

        order = list(range(len(rows)))
        random.Random(1234).shuffle(order)
        rows = [rows[i] for i in order]
        if a.n:
            rows = rows[: a.n]
    elif a.n:
        rows = rows[:: max(1, len(rows) // a.n)][: a.n]
    model = a.model or json.load(urllib.request.urlopen(a.url + "/v1/models"))["data"][0]["id"]

    def one(r):
        content, opts = build(r)
        try:
            resp, usage, dt = ask(a.url, model, content, a.max_tokens, a.thinking, a.timeout, a.effort, a.temperature,
                                   a.top_p, a.top_k)  # fmt: skip
            err = None
        except Exception as e:  # noqa: BLE001  (recorded per question, counted wrong)
            resp, usage, dt, err = "", {}, 0.0, repr(e)
        rec = dict(id=r["id"], type=r["question_type"], answer=r["answer"], response=resp, usage=usage, s=dt, err=err)
        if r["question_type"] == "multiple-choice" and opts:
            choices = [chr(65 + i) for i in range(len(opts))]
            pred = None
            if PROMPT.startswith("cot"):  # C: the last "Answer:" line, if its letter is an option
                m = ANSWER_LINE_RE.findall(resp)
                pred = m[-1] if m and m[-1] in choices else None
            if pred is None:
                pred = parse_mc(resp, choices, dict(zip(choices, opts)))
            rec.update(pred=pred, correct=pred == r["answer"], unparsed=pred is None)
        else:
            gold = r["answer"]
            try:
                import ast

                gold = ast.literal_eval(gold) if gold.startswith("[") else gold
            except (ValueError, SyntaxError):
                pass
            preds = parse_open(resp)
            rec.update(pred=preds, correct=eval_open(gold, preds), unparsed=False)
        return rec

    t0 = time.time()
    recs = []
    with cf.ThreadPoolExecutor(a.conc) as ex, open(a.out, "w") as f:
        for rec in ex.map(one, rows):
            recs.append(rec)
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()
            print(f"{rec['id']}: {'OK ' if rec['correct'] else 'BAD'} {rec['answer']!r} <- {rec['response'][:60]!r}"
                  f" {rec['s']:.1f}s {rec['err'] or ''}", flush=True)  # fmt: skip
    n = len(recs)
    acc = sum(r["correct"] for r in recs) / max(n, 1)
    summ = dict(n=n, acc=acc, unparsed=sum(r["unparsed"] for r in recs), errors=sum(r["err"] is not None for r in recs),
                wall_s=time.time() - t0, model=model, thinking=a.thinking, effort=a.effort,
                max_tokens=a.max_tokens, conc=a.conc, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k,
                prompt=a.prompt, order=a.order, text_first=a.text_first, dataset=a.dataset,
                truncated=sum((r["usage"] or {}).get("finish_reason") == "length" for r in recs),
                completion_tokens_mean=sum((r["usage"] or {}).get("completion_tokens", 0) for r in recs) / max(len(recs), 1))  # fmt: skip
    subj = {}
    for r in recs:
        s = r["id"].split("_", 1)[1].rsplit("_", 1)[0]
        subj.setdefault(s, []).append(r["correct"])
    summ["by_subject"] = {s: [sum(v), len(v)] for s, v in sorted(subj.items())}
    if a.ref:  # per-question port check: the served answer starts with the fp32 reference's confident first token
        ref = json.load(open(os.path.expanduser(a.ref)))
        agree, n_conf, bad = 0, 0, []
        for r in recs:
            t = ref.get(r["id"])
            if not t or t["top10"][0][1] < -0.10536:  # p(top-1) <= 0.9: not judged
                continue
            n_conf += 1
            tok0 = t["top10"][0][0]
            if r["response"].startswith(tok0) or (tok0.strip() and r["response"].lstrip().startswith(tok0.strip())):
                agree += 1
            else:
                bad.append((r["id"], tok0, r["response"][:20]))
        summ["ref_first_token"] = dict(confident=n_conf, agree=agree, mismatches=bad)
    json.dump(summ, open(a.out + ".summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "by_subject"}, default=str))


if __name__ == "__main__":
    main()
