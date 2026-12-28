# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Fetch public needle-in-a-haystack samples of 32k to 128k tokens with one-word answers.

BABILong qa1 hides short facts about where people are in book text. InfiniteBench passkey hides one number in filler.
Only the head of each file is downloaded, up to the last sample used.
"""

import json
import sys
from pathlib import Path

import requests

BABILONG = "RMT-team/babilong/resolve/ee0d588794c7ac098062ee0d247c733d62e94fe2/data/qa1"
INFINITE_BENCH = "xinrongzhang2022/InfiniteBench/resolve/90f0394333616266d9fe85824ceaf505093cbaa5"
FACTS = (
    "The text below hides facts about where different people are. Answer the question at the end from those facts "
    "only. If a person was in several places, use the latest one."
)


def first_samples(path: str, count: int, limit: int) -> list[dict]:
    """The first `count` JSON objects of a list or JSON-lines file, which must fit in its first `limit` bytes."""
    url = f"https://huggingface.co/datasets/{path}"
    response = requests.get(url, headers={"Range": f"bytes=0-{limit - 1}"}, timeout=120)
    response.raise_for_status()
    assert response.status_code == 206 and len(response.content) <= limit
    text = response.content.decode("utf-8", errors="ignore").lstrip("[")
    samples, position = [], 0
    for _ in range(count):
        position += len(text[position:]) - len(text[position:].lstrip(", \r\n"))
        sample, position = json.JSONDecoder().raw_decode(text, position)
        samples.append(sample)
    return samples


needles = []
for length in ("32k", "64k", "128k"):
    for i, s in enumerate(first_samples(f"{BABILONG}/{length}.json", count=2, limit=2_000_000)):
        question = f"{FACTS}\n\n{s['input']}\n\n{s['question'].strip()} Answer in one word."
        needles.append(dict(name=f"babilong-qa1-{length}-{i}", question=question, answer=s["target"]))
(s,) = first_samples(f"{INFINITE_BENCH}/passkey.jsonl", count=1, limit=1_000_000)
question = f"{s['context']}\n\n{s['input']} Answer with the number only."
needles.append(dict(name=f"infinitebench-passkey-{s['id']}", question=question, answer=s["answer"][0]))
assert all(n["answer"] in n["question"] for n in needles)
(Path(sys.argv[1]) / "needles.json").write_text(json.dumps(needles, ensure_ascii=False, indent=1) + "\n")
print("Fetched", *(n["name"] for n in needles))
