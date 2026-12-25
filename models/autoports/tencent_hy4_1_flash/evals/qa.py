# SPDX-License-Identifier: Apache-2.0
"""GPQA Diamond and MMLU-Pro: zero-shot chat, one request per question, the server's default thinking."""

import asyncio
import json
import random
import re
import time

import openai

import common as C

GPQA_PROMPT = (
    "What is the correct answer to this multiple-choice question?\n\n{question}\n\nChoices:\n{choices}\n\n"
    "Think carefully, then end your reply with a single line of the form \"Answer: X\", "
    "where X is one of A, B, C, D."
)
MMLU_PROMPT = (
    "The following is a multiple-choice question about {category}.\n\nQuestion: {question}\n\nOptions:\n{choices}\n\n"
    "Think it through, then end your reply with a single line of the form \"Answer: X\", "
    "where X is one of the letters A to {last}."
)

def gpqa_level(row):
    """Mean of the two expert validators' difficulty ratings (1 to 4), bucketed as in the evals skill's task list."""
    ranks = []
    for key in ("Question Difficulty_EV_1", "Question Difficulty_EV_2"):
        for rank, word in enumerate(("easy undergraduate", "hard undergraduate", "hard graduate", "post-graduate"), 1):
            if str(row.get(key) or "").lower().startswith(word):
                ranks.append(rank)
    if not ranks:
        return "unrated"
    mean = sum(ranks) / len(ranks)
    if mean < 2:
        return "easy undergraduate"
    if mean == 2:
        return "hard undergraduate"
    return "hard graduate" if mean <= 3.5 else "post-graduate"


def items(name, lists):
    if name in ("gpqa", "gpqa10"):
        rows = {r["Record ID"]: r for r in C.read_jsonl(C.DATA / "gpqa.jsonl")}
        for rid in lists[name]:
            r = rows[rid]
            opts = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
            order = list(range(4))
            random.Random(f"{C.SEED}-{rid}").shuffle(order)
            choices = "\n".join(f"({L}) {opts[i].strip()}" for L, i in zip("ABCD", order))
            yield {
                "item": rid,
                "gold": "ABCD"[order.index(0)],
                "letters": "ABCD",
                "level": gpqa_level(r),
                "group": r.get("High-level domain"),
                "prompt": GPQA_PROMPT.format(question=r["Question"].strip(), choices=choices),
            }
    else:
        rows = {r["question_id"]: r for r in C.read_jsonl(C.DATA / "mmlu_pro.jsonl")}
        for qid in lists["mmlu_pro"]:
            r = rows[qid]
            letters = "ABCDEFGHIJ"[: len(r["options"])]
            choices = "\n".join(f"{L}. {o}" for L, o in zip(letters, r["options"]))
            yield {
                "item": str(qid),
                "gold": r["answer"],
                "letters": letters,
                "level": r["category"],
                "group": r["category"],
                "prompt": MMLU_PROMPT.format(category=r["category"], question=r["question"], choices=choices, last=letters[-1]),
            }


def extract(text, letters):
    """The last "Answer: X" (or "answer is (X)", or \\boxed{X}); None if the reply states none."""
    patterns = (
        r"(?i:answer)\s*(?:(?i:is)\s*)?[:：]?\s*(?:\*\*|\$)?\s*(?:\\boxed\{|\\text\{)*\(?([A-J])\b",
        r"\\boxed\{\s*(?:\\text\{)?\(?([A-J])\)?\}",
    )
    for pattern in patterns:
        found = [m for m in re.findall(pattern, text or "") if m in letters]
        if found:
            return found[-1]
    return None


async def ask(client, model, item, cfg):
    t0 = time.monotonic()
    out = {"content": "", "reasoning": "", "finish_reason": None, "usage": None, "id": None, "ttft": None}
    stream = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": item["prompt"]}],
        temperature=cfg["temperature"],
        top_p=cfg["top_p"],
        max_tokens=cfg["max_tokens"],
        stream=True,
        stream_options={"include_usage": True},
        extra_headers={"x-eval-item": item["item"]},
    )
    async for chunk in stream:
        out["id"] = chunk.id or out["id"]
        if chunk.usage:
            out["usage"] = chunk.usage.model_dump(exclude_none=True)
        for ch in chunk.choices:
            d = ch.delta.model_dump(exclude_none=True)
            piece_r = d.get("reasoning") or d.get("reasoning_content") or ""
            if out["ttft"] is None and (piece_r or d.get("content")):
                out["ttft"] = round(time.monotonic() - t0, 3)
            out["reasoning"] += piece_r
            out["content"] += d.get("content") or ""
            out["finish_reason"] = ch.finish_reason or out["finish_reason"]
    if out["finish_reason"] is None:
        raise RuntimeError("stream ended without a finish reason")
    out["seconds"] = round(time.monotonic() - t0, 3)
    return out


async def run(name, lists, base_url, model, run_dir, cfg, concurrency, limit=None):
    path = run_dir / "results.jsonl"
    done = {r["item"] for r in C.read_jsonl(path) if "error" not in r}
    todo = [i for i in items(name, lists) if i["item"] not in done][:limit]
    print(f"{name}: {len(done)} done, {len(todo)} to run, concurrency {concurrency}", flush=True)
    client = openai.AsyncOpenAI(base_url=base_url, api_key="EMPTY", max_retries=0, timeout=cfg["idle_timeout_sec"])
    sem = asyncio.Semaphore(concurrency)

    async def one(item):
        async with sem:
            record = {k: item[k] for k in ("item", "gold", "level", "group")}
            for attempt in range(3):
                try:
                    record.update(await ask(client, model, item, cfg))
                    record["answer"] = extract(record["content"], item["letters"])
                    record["correct"] = record["answer"] == item["gold"]
                    record.pop("error", None)
                    break
                except Exception as e:  # an infrastructure error is never scored; it is retried, then left to a resume
                    record["error"] = repr(e)[:2000]
                    await asyncio.sleep(10 * (attempt + 1))
            with open(path, "a") as f:
                f.write(json.dumps(record) + "\n")
            print(f"  {item['item']}: {record.get('answer')} (gold {item['gold']}) {record.get('finish_reason')} {record.get('seconds')}s {record.get('error', '')[:200]}", flush=True)

    await asyncio.gather(*(one(i) for i in todo))


def summarize(name, lists, run_dir):
    total = [i["item"] for i in items(name, lists)]
    got = {r["item"]: r for r in C.read_jsonl(run_dir / "results.jsonl") if "error" not in r}
    rows = [got[i] for i in total if i in got]
    k = sum(r["correct"] for r in rows)
    s = {
        "eval": name,
        "complete": len(rows) == len(total),
        "scored": len(rows),
        "of": len(total),
        "correct": k,
        "score": C.fmt_score(k, len(rows)),
        "capped": sum(r["finish_reason"] == "length" for r in rows),
        "no_answer_line": sum(r["answer"] is None for r in rows),
        "output_tokens": sum((r.get("usage") or {}).get("completion_tokens", 0) for r in rows),
    }
    for key in ("level", "group"):
        groups = {}
        for r in rows:
            groups.setdefault(str(r[key]), []).append(r["correct"])
        s["by_" + key] = {g: C.fmt_score(sum(v), len(v)) for g, v in sorted(groups.items())}
    return s
