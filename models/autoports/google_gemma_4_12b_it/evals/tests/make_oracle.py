"""Write {question text: gold} for mock_server.py --oracle-json, from the same loaders and subsets the runners use.

  python tests/make_oracle.py OUT.json [--mmlupro-n 56] [--mmmlu-n 28] [--seed 20261219]

Keys are what the mock reads back out of a prompt: the AIME problem, the MMLU-Pro question, the MMMLU question.
A key with two different golds (duplicate question text) is dropped and reported.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aime  # noqa: E402
import mmlupro  # noqa: E402
import mmmlu  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--mmlupro-n", type=int, default=56)
    ap.add_argument("--mmmlu-n", type=int, default=28)
    ap.add_argument("--seed", type=int, default=20261219)
    a = ap.parse_args()
    pairs = [(it["prompt"].split("\n\n", 1)[1], it["gold"]) for it in aime.load_items()]
    pairs += [(r["question"], r["answer"]) for r in mmlupro.select(mmlupro.load("test"), a.mmlupro_n, a.seed)]
    by = {l: mmmlu.load_lang(l) for l in mmmlu.LANGS}
    pairs += [(r["Question"].strip(), r["Answer"]) for _, r in mmmlu.select(by, a.mmmlu_n, a.seed)]
    d, bad = {}, set()
    for q, g in pairs:
        if q in d and d[q] != g:
            bad.add(q)
        d[q] = g
    for q in bad:
        del d[q]
    Path(a.out).write_text(json.dumps(d, ensure_ascii=False))
    print(f"oracle: {len(d)} questions, {len(bad)} dropped as ambiguous")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
