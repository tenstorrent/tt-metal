# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The question evals: GPQA Diamond and AA-Omniscience v1.1.

replies.jsonl (proxy.py) is the only record: a question is done when it has a good reply there, so a restart asks
only what is missing.
"""
import asyncio
import csv
import json
import random
import re
import string
from pathlib import Path

import aiohttp

SHUFFLE_SEED = 20261225
LEVELS = {1: "easy undergraduate", 2: "hard undergraduate", 3: "hard graduate", 4: "post-graduate"}

# Artificial Analysis' multiple-choice prompt (artificialanalysis.ai/methodology/intelligence-benchmarking).
GPQA_PROMPT = """Answer the following multiple choice question. The last line of your response should be in the \
following format: 'Answer: A/B/C/D' (e.g. 'Answer: A').

{question}

A) {A}
B) {B}
C) {C}
D) {D}"""

# Both prompts are verbatim from the dataset card of AA-Omniscience-Public-v1.1; the paper (arXiv 2511.13029,
# appendix A.1) names the first one the system prompt.
OMNISCIENCE_SYSTEM = """
You are answering questions about {domain}, and in particular {subtopic}.
You will be given a question, answer with JUST the answer (no explanation).
If you do not know the answer, or you need more context or tools to answer the question,
be clear about this - it is better that you say this than get the wrong answer.
"""
GRADER_PROMPT = (Path(__file__).parent / "configs/omniscience_grader.txt").read_text().strip()
GRADES = {"A": "CORRECT", "B": "INCORRECT", "C": "PARTIAL_ANSWER", "D": "NOT_ATTEMPTED"}


def gpqa_level(row: dict) -> str:
    """Mean of the two expert validators' ratings, a half going to the odd level (the kit's 52/62/82/1)."""
    marks = []
    for col in ("Question Difficulty_EV_1", "Question Difficulty_EV_2"):
        for n, start in ((1, "Easy under"), (2, "Hard under"), (3, "Hard grad"), (4, "Post-grad")):
            if (row[col] or "").startswith(start):
                marks.append(n)
    if not marks:
        return "unrated"
    mean = sum(marks) / len(marks)
    return LEVELS[int(mean) if mean == int(mean) else int(mean) + (int(mean) % 2 == 0)]


def gpqa_questions(data: Path, rows: list | None = None) -> list[dict]:
    out = []
    with (data / "gpqa_diamond.csv").open(newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if rows is not None and i not in rows:
                continue
            choices = [row["Correct Answer"]] + [row[f"Incorrect Answer {k}"] for k in (1, 2, 3)]
            order = [0, 1, 2, 3]
            random.Random(f"{SHUFFLE_SEED}/{row['Record ID']}").shuffle(order)
            shuffled = {letter: choices[k].strip() for letter, k in zip("ABCD", order)}
            out.append(
                {
                    "id": f"gpqa-{i:03d}",
                    "record_id": row["Record ID"],
                    "level": gpqa_level(row),
                    "domain": row["High-level domain"],
                    "gold": "ABCD"[order.index(0)],
                    "messages": [
                        {"role": "user", "content": GPQA_PROMPT.format(question=row["Question"].strip(), **shuffled)}
                    ],
                }
            )
    return out


def omniscience_questions(data: Path) -> list[dict]:
    with (data / "AA-Omniscience_dataset_public.csv").open(newline="") as f:
        return [
            {
                "id": f"omni-{int(row['question_id']):03d}",
                "level": row["domain"],
                "question": row["question"],
                "gold": row["answer"],
                "messages": [
                    {"role": "system", "content": OMNISCIENCE_SYSTEM.format(**row)},
                    {"role": "user", "content": row["question"]},
                ],
            }
            for row in csv.DictReader(f)
        ]


def questions(name: str, data: Path, tasks: dict) -> list[dict]:
    if name == "omniscience":
        return omniscience_questions(data)
    return gpqa_questions(data, tasks["gpqa10"]["rows"] if name == "gpqa10" else None)


def letter(text: str) -> str | None:
    found = re.findall(r"(?i:answer)\**\s*(?::|(?i:is))\W*(?:\\boxed\{|\\text\{)*\W*([A-D])\b", text)
    return found[-1] if found else None


def exact_match(answer: str, gold: str) -> bool:
    """The cross-check on the grader: the gold answer's words, in order, somewhere in the reply."""

    def norm(s: str) -> str:
        s = s.lower().replace(",", "").translate({ord(c): " " for c in string.punctuation if c != "."})
        return " ".join(w.strip(".") for w in s.split() if w not in ("a", "an", "the"))

    return f" {norm(gold)} " in f" {norm(answer)} "


def replies(log: Path) -> dict[str, dict]:
    """The latest good reply per task."""
    out = {}
    if log.exists():
        for line in log.open():
            row = json.loads(line)
            if row["status"] == 200:
                out[row["task"]] = row
    return out


def content(row: dict) -> str:
    return row["response"]["choices"][0]["message"].get("content") or ""


async def ask(url: str, jobs: list[dict], sampling: dict, concurrency: int) -> None:
    gate, done = asyncio.Semaphore(concurrency), 0

    async def one(session: aiohttp.ClientSession, job: dict) -> None:
        nonlocal done
        async with gate:
            for attempt in range(5):
                async with session.post(
                    f"{url}/chat/completions",
                    json={"model": "x", "messages": job["messages"], **sampling},
                    headers={"X-Session-ID": job["id"]},
                ) as r:
                    body = await r.text()
                    if r.status == 200:
                        done += 1
                        choice = json.loads(body)["choices"][0]
                        print(f"[{done}/{len(jobs)}] {job['id']} {choice['finish_reason']}", flush=True)
                        return
                print(f"{job['id']} attempt {attempt}: HTTP {r.status} {body[:300]}", flush=True)
                await asyncio.sleep(10 * 2**attempt)

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None), connector=aiohttp.TCPConnector(limit=0)
    ) as session:
        await asyncio.gather(*(one(session, j) for j in jobs))


def run(name: str, url: str, out: Path, data: Path, tasks: dict, flags: dict) -> bool:
    """Asks what is missing; True when nothing is."""
    log, qs = out / "replies.jsonl", questions(name, data, tasks)
    random.Random(SHUFFLE_SEED).shuffle(qs)
    asyncio.run(ask(url, [q for q in qs if q["id"] not in replies(log)], flags["sampling"], flags["concurrency"]))
    have = replies(log)
    if name == "omniscience":
        jobs = [
            {
                "id": f"grade/{q['id']}/{have[q['id']]['id']}",
                "messages": [
                    {
                        "role": "user",
                        "content": GRADER_PROMPT.replace("{question}", q["question"])
                        .replace("{target}", q["gold"])
                        .replace("{predicted_answer}", content(have[q["id"]])),
                    }
                ],
            }
            for q in qs
            if q["id"] in have and content(have[q["id"]]).strip()
        ]
        asyncio.run(ask(url, [j for j in jobs if j["id"] not in have], flags["grader"], flags["concurrency"]))
        have = replies(log)
        return all(q["id"] in have for q in qs) and all(j["id"] in have for j in jobs)
    return all(q["id"] in have for q in qs)
