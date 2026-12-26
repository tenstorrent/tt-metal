# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""logit_bias and min_p against a live server with speculation on (such requests take no drafts and are sampled on the host):
``python serve/host_params.py --port 8000``. Each does what it says, repeats with a seed, and leaves its neighbours' text alone."""
import argparse
import asyncio
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import client as C  # noqa: E402

PROMPT = "The lighthouse keeper's diary, first entry. "
ASKS = ["A letter from the harbour master. ", "How a pendulum clock works, step by step. ", "def quicksort(items):\n"]


async def main(base):
    bad = 0

    def check(name, ok, note=""):
        nonlocal bad
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name} {note}", flush=True)

    async with C.session() as http:
        run = lambda p, n, **k: C.complete(http, base, p, n, **k)  # noqa: E731
        plain = await run(PROMPT, 200, **C.GREEDY)
        same = await run(PROMPT, 200, **C.GREEDY)
        check("greedy repeats", plain.ids == same.ids, f"{plain.rate:.1f} tok/s")
        top = [t for t, _ in Counter(plain.ids).most_common(5)]
        ban = await run(PROMPT, 200, logit_bias={str(t): -100 for t in top}, **C.GREEDY)
        check("logit_bias -100 bans tokens", len(ban.ids) == 200 and not set(top) & set(ban.ids), f"{ban.rate:.1f} tok/s")
        force = await run(PROMPT, 12, logit_bias={"5000": 100}, **C.GREEDY)
        check("logit_bias +100 forces a token", force.ids == [5000] * 12)
        one = await run(PROMPT, 200, temperature=1.0, min_p=1.0)
        first = next((i for i, (a, b) in enumerate(zip(one.ids, plain.ids)) if a != b), None)
        check("min_p 1 is greedy", one.ids == plain.ids, f"first difference at {first}" if first is not None else "")
        a, b = [await run(PROMPT, 120, temperature=1.0, min_p=0.1, seed=7) for _ in range(2)]
        c = await run(PROMPT, 120, temperature=1.0, min_p=0.1, seed=8)
        check("min_p 0.1 with a seed repeats, another seed differs", a.ids == b.ids and a.ids != c.ids)
        solo = [await run(p, 500, **C.GREEDY) for p in ASKS]

        async def late():
            await asyncio.sleep(random.Random(0).uniform(0.5, 1.0))
            return await run(PROMPT, 100, logit_bias={str(t): -100 for t in top}, **C.GREEDY)

        *near, odd = await asyncio.gather(*(run(p, 500, **C.GREEDY) for p in ASKS), late())
        check("greedy neighbours keep their text", [r.ids for r in near] == [r.ids for r in solo])
        check("the request beside them too", odd.ids == ban.ids[:100])
        after = await run(PROMPT, 200, **C.GREEDY)
        check("speculation is back afterwards", after.ids == plain.ids and after.rate > 0.8 * plain.rate, f"{after.rate:.1f} tok/s")
    print("HOST PARAMS", "PASS" if not bad else f"FAIL ({bad})")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    sys.exit(bool(asyncio.run(main(f"http://127.0.0.1:{ap.parse_args().port}"))))
