# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Does the served model still read its context far beyond the longest fp32 reference? A prompt of --tokens tokens of this repository's
documentation and sources, nothing repeated, with 24 facts of one form set in from 1 % to 99.9 % of its depth; one question per fact, and
4 about items that are not in the text. Every question is a request of its own behind the same prefix, at the card's sampling, thinking on.

  python serve/recall_long.py [--port N] [--tokens 1036000] [--seed 0] [--out FILE.json]
"""
import argparse
import json
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from client import MODEL, RECIPE

ROOT = Path(__file__).resolve().parents[4]
COLOURS = "amber azure bronze copper crimson emerald golden indigo ivory lilac maroon olive pearl ruby scarlet silver teal violet".split()
THINGS = "anchor basket compass drum engine flute globe hammer kettle ladder mirror needle organ piano quilt rudder saddle trumpet".split()


def post(base, path, body):
    r = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=3000) as f:
        return json.load(f)


def chunks():
    """Text of the repository in pieces of about 6000 characters, ends of lines kept."""
    files = [f for p in ("tech_reports/**/*.md", "docs/**/*.rst", "docs/**/*.md", "models/**/*.md", "ttnn/**/*.py", "tests/ttnn/**/*.py") for f in sorted(ROOT.glob(p))]
    for f in dict.fromkeys(files):
        if "autoports" in f.parts or not f.is_file():
            continue
        piece = f"\n\n===== {f.relative_to(ROOT)} =====\n"
        for line in f.read_text(errors="ignore").splitlines(True):
            if len(line) > 2000:  # tables of numbers, embedded data
                continue
            piece += line
            if len(piece) > 6000:
                yield piece
                piece = ""
        yield piece


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--tokens", type=int, default=1036000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    base, rng = f"http://127.0.0.1:{a.port}", random.Random(a.seed)
    names = [f"{c} {t}" for c in COLOURS for t in THINGS]
    rng.shuffle(names)
    facts = [(n, str(rng.randrange(10**6, 10**7))) for n in names[:24]]
    depth = [0.01 + (0.999 - 0.01) * i / 23 for i in range(24)]
    count = lambda s: post(base, "/tokenize", dict(model=MODEL, prompt=s, add_special_tokens=False))["count"]  # noqa: E731
    text, used, at, todo = [], 0, {}, list(zip(depth, facts))
    room = a.tokens - 40 * 24 - 400
    with ThreadPoolExecutor(8) as pool:
        src = list(chunks())
        for piece, n in zip(src, pool.map(count, src)):
            if used + n > room:
                break
            while todo and used >= todo[0][0] * (room - 3000):
                _, (name, code) = todo.pop(0)
                text.append(f"\nArchive note: the storage code of the {name} is {code}.\n")
                at[name] = used
            text.append(piece)
            used += n
    while todo:
        _, (name, code) = todo.pop(0)
        text.append(f"\nArchive note: the storage code of the {name} is {code}.\n")
        at[name] = used
    assert used > 0.98 * room, f"the repository's text gives {used} tokens only"
    body = "".join(text)

    def ask(name):
        q = f"\n\n=====\nThe text above contains archive notes that give storage codes. What is the storage code of the {name}? Answer with the code alone, or with 'not in the text' if no note names it."
        t = time.time()
        r = post(base, "/v1/chat/completions", dict(model=MODEL, messages=[dict(role="user", content=body + q)], max_tokens=2500, **RECIPE))
        return r["choices"][0]["message"]["content"] or "", r["usage"], time.time() - t, r["choices"][0]["finish_reason"]

    jobs = [(n, c) for n, c in facts] + [(n, None) for n in names[24:28]]
    first = [ask(jobs[0][0])]  # fills the prefix cache
    with ThreadPoolExecutor(3) as pool:
        res = first + list(pool.map(lambda j: ask(j[0]), jobs[1:]))
    rows, good = [], 0
    for (name, code), (ans, use, sec, fin) in zip(jobs, res):
        ok = re.findall(r"\b\d{7}\b", ans) == [code] if code else "not in the text" in ans.lower() and not re.search(r"\b\d{7}\b", ans)
        good += ok
        rows.append(dict(name=name, depth=at.get(name), code=code, answer=ans[-200:], ok=ok, finish=fin, seconds=round(sec, 1), prompt_tokens=use["prompt_tokens"], completion_tokens=use["completion_tokens"]))
        print("ok  " if ok else "MISS", f"{name:18s} at {at.get(name, '-'):>8} code {code or '-':>7}  answer {ans[-60:]!r}  {fin} {sec:.1f} s, {use['completion_tokens']} tokens", flush=True)
    print(f"RECALL {good} of {len(rows)} right, prompt {rows[0]['prompt_tokens']} tokens; facts {sum(r['ok'] for r in rows[:24])} of 24, absent items {sum(r['ok'] for r in rows[24:])} of 4")
    if a.out:
        a.out.write_text(json.dumps(dict(tokens=a.tokens, seed=a.seed, rows=rows), indent=1))
