#!/usr/bin/env python
"""OpenAI MRCR runner (openai/mrcr, 8-needle) against an OpenAI-compatible chat endpoint: the closest public data to the
card's "MRCR v2 8 needle 128k (average)" (Google's MRCR v2 data is not public).
python mrcr.py --base-url http://host:8000/v1 --model NAME [--bin 64k-128k|upto128k] [--n N] [--concurrency 2]
Samples are binned by the Gemma tokenizer's count of prompt (chat template applied, thinking on) + answer, with the
dataset's bin edges (openai bins by o200k tokens of prompt + answer). Token counts are computed once with the local
tokenizer and saved to data/mrcr/tokens_8needle.json. Grading = the dataset card's code: 0 unless the reply starts with
the random hash, else difflib SequenceMatcher ratio of reply and answer with the hash removed.
"""
import argparse
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher

from common import *
from openai import OpenAI

REPO, REV = "openai/mrcr", "f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d"
FILES = ["8needle/8needle_0.parquet", "8needle/8needle_1.parquet"]
MDIR = f"{DATA}/data/mrcr"
TOKFILE = f"{MDIR}/tokens_8needle.json"
TOKENIZER = "google/gemma-4-12B-it"
EDGES = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
CHAR_LIMIT = 800_000  # ~4.6 chars/token: every sample of <= 128K tokens is below this; longer ones are not counted


def bin_name(t):
    if t is None:
        return ">128K (not counted)"
    for lo, hi in zip(EDGES, EDGES[1:]):
        if t <= hi:
            return f"({lo // 1024}K,{hi // 1024}K]" if lo > 4096 else "[4K,8K]"
    return ">1M"


def frames():
    import pandas as pd

    out = []
    for f in FILES:
        p = f"{MDIR}/{f}"
        if not os.path.exists(p):
            from huggingface_hub import hf_hub_download

            hf_hub_download(REPO, f, repo_type="dataset", revision=REV, local_dir=MDIR)
        out.append((f, pd.read_parquet(p)))
    return out


def token_table(dfs):
    """Gemma token counts per sample (created once)."""
    if os.path.exists(TOKFILE):
        return json.load(open(TOKFILE))
    os.environ.setdefault("HF_HOME", "/home/ttuser/bringup-gemma4-12b-p300/hf")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    rows = []
    for f, df in dfs:
        for i, r in enumerate(df.itertuples()):
            d = dict(id=f"{f.split('/')[-1].split('.')[0]}:{i}", file=f, row=i, n_chars=int(r.n_chars))
            if r.n_chars < CHAR_LIMIT:
                s = tok.apply_chat_template(
                    json.loads(r.prompt), tokenize=False, add_generation_prompt=True, enable_thinking=True
                )
                d["prompt_tokens"] = len(tok(s, add_special_tokens=False)["input_ids"])
                d["answer_tokens"] = len(tok(r.answer, add_special_tokens=False)["input_ids"])
                d["tokens"] = d["prompt_tokens"] + d["answer_tokens"]
            else:
                d["prompt_tokens"] = d["answer_tokens"] = d["tokens"] = None
            d["bin"] = bin_name(d["tokens"])
            rows.append(d)
    t = dict(
        dataset=REPO,
        revision=REV,
        tokenizer=TOKENIZER,
        counted="prompt with the chat template (add_generation_prompt, enable_thinking=True) + answer",
        char_limit=CHAR_LIMIT,
        samples=rows,
    )
    json.dump(t, open(TOKFILE, "w"), indent=0)
    print("wrote", TOKFILE)
    return t


def grade(response, answer, prefix):
    """The dataset card's grader."""
    if not response.startswith(prefix):
        return 0.0
    return float(SequenceMatcher(None, response.removeprefix(prefix), answer.removeprefix(prefix)).ratio())


def main():
    ap = argparse.ArgumentParser()
    sampling_args(ap, max_tokens=32768, concurrency=2)
    ap.add_argument(
        "--bin",
        default="64k-128k",
        choices=["64k-128k", "upto128k", "upto64k"],
        help="64k-128k: the (64K,128K] bin only; upto128k: every bin up to 128K (cumulative average); upto64k: the "
        "bins up to 64K (with a 64k-128k run: the upto128k set in two parts, merged by mrcr_merge.py)",
    )
    ap.add_argument("--n", type=int, default=None, help="seeded random subset of the selected samples")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--eval-name", default=None)
    a = ap.parse_args()
    name = a.eval_name or f"mrcr8_{a.bin.replace('-', '_')}" + (f"_n{a.n}" if a.n else "")
    dfs = frames()
    table = token_table(dfs)
    hi = 65536 if a.bin == "upto64k" else 131072
    lo = 65536 if a.bin == "64k-128k" else 0
    sel = [s for s in table["samples"] if s["tokens"] is not None and lo < s["tokens"] <= hi]
    if a.n is not None and a.n < len(sel):
        sel = sorted(random.Random(a.seed).sample(sel, a.n), key=lambda s: (s["file"], s["row"]))
    data = {f: df for f, df in dfs}
    tag = a.out or f"{DATA}/results/{name}_{time.strftime('%Y%m%dT%H%M%S')}"
    os.makedirs(os.path.dirname(tag), exist_ok=True)
    done = done_replies(tag + ".replies.jsonl", lambda d: d["id"]) if a.resume else {}
    log = open(tag + ".replies.jsonl", "a")
    lock = threading.Lock()
    cl = OpenAI(base_url=a.base_url, api_key=os.environ.get("OPENAI_API_KEY", "x"), timeout=a.timeout, max_retries=0)
    print(f"{name}: {len(sel)} samples, Gemma tokens {min(s['tokens'] for s in sel)}..{max(s['tokens'] for s in sel)}")

    def one(s):
        if s["id"] in done:
            return done[s["id"]]
        r = data[s["file"]].iloc[s["row"]]
        t0 = time.time()
        rec = dict(
            id=s["id"],
            bin=s["bin"],
            tokens=s["tokens"],
            counted_prompt_tokens=s["prompt_tokens"],
            desired_msg_index=int(r.desired_msg_index),
            total_messages=int(r.total_messages),
            date_added=r.date_added,
            answer_chars=len(r.answer),
        )
        rec.update(chat_call(cl, a, json.loads(r.prompt)))
        rec["wall"] = time.time() - t0
        content = rec["content"] or ""
        rec["score"] = grade(content.strip(), r.answer, r.random_string_to_prepend)
        rec["score_raw"] = grade(content, r.answer, r.random_string_to_prepend)  # no whitespace strip (card code)
        rec["hash_ok"] = content.strip().startswith(r.random_string_to_prepend)
        rec["pred"] = content.strip()[:60] or None
        rec["correct"] = rec["score"]
        with lock:
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(
                f"{s['id']} {s['bin']} tok_in={rec['prompt_tokens']} score={rec['score']:.3f} hash={rec['hash_ok']} "
                f"fin={rec['finish']} tok={rec['completion_tokens']} {rec['wall']:.0f}s",
                flush=True,
            )
        return rec

    t0 = time.time()
    with ThreadPoolExecutor(a.concurrency) as ex:
        recs = list(ex.map(one, sel))
    wall = time.time() - t0
    sc = [r["score"] for r in recs]
    n = len(sc)
    mean = sum(sc) / n
    sd = (sum((x - mean) ** 2 for x in sc) / (n - 1)) ** 0.5 if n > 1 else 0.0
    half = 1.96 * sd / n**0.5
    by = {}
    for r in recs:
        by.setdefault(f"bin:{r['bin']}", []).append(r["score"])
    by_group = {k: dict(n=len(v), score=100 * sum(v) / len(v)) for k, v in sorted(by.items())}
    res = dict(
        eval=name,
        score=100 * mean,
        n=n,
        ci95=[100 * (mean - half), 100 * (mean + half)],
        ci_method="normal approximation over samples (mean +- 1.96 sd/sqrt(n))",
        ci95_bootstrap=list(bootstrap_ci(sc)),
        score_bin_average=sum(v["score"] for v in by_group.values()) / len(by_group),
        score_raw=100 * sum(r["score_raw"] for r in recs) / n,
        card_reference=43.4,
        wall_seconds=wall,
        hash_ok=sum(r["hash_ok"] for r in recs),
        **token_stats(recs),
        no_answer=sum(r["pred"] is None for r in recs),
        by_group=by_group,
        setup=dict(
            base_url=a.base_url,
            model=a.model,
            thinking=a.thinking,
            max_tokens=a.max_tokens,
            sampling=dict(temperature=a.temperature, top_p=a.top_p, top_k=a.top_k),
            concurrency=a.concurrency,
            dataset=dict(id=REPO, revision=REV, files=FILES, needles=8),
            selection=dict(
                bin=a.bin,
                tokens_range=[lo, hi],
                binned_by=f"{TOKENIZER} tokens of {table['counted']} (dataset bins use o200k tokens)",
                n=a.n,
                seed=a.seed,
                ids=[s["id"] for s in sel],
            ),
            grading="dataset card grade(): hash prefix required, then difflib SequenceMatcher ratio; the reply is "
            "whitespace-stripped first (score_raw = without the strip); the thinking block is not part of the reply",
            replies=tag + ".replies.jsonl",
            resumed=len(done),
        ),
    )
    write_result(tag + ".json", res)
    print(json.dumps({k_: res[k_] for k_ in ("score", "ci95", "n", "hash_ok", "wall_seconds", "hit_cap")}))


if __name__ == "__main__":
    main()
