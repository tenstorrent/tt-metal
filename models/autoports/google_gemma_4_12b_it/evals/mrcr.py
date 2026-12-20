"""MRCR 8-needle up to 128K (card: "MRCR v2 8 needle 128k (average)" 43.4%), on the public openai/mrcr data.

The card's MRCR v2 is Google's internal set (Michelangelo, arXiv:2409.12640); openai/mrcr is the public set built in
its image (multi-turn conversation with 8 identical asks, "Prepend <hash> to the i-th (1 indexed) <ask>"), so the
comparison is approximate. Data: openai/mrcr @ f4c69fae, 8needle/8needle_{0,1}.parquet (100 samples per bin), in
$EVALS_WORK/data/mrcr_f4c69fae/. Bins as the dataset defines them, by o200k tokens of prompt + answer:
[4096, 8192], (8192, 16384], (16384, 32768], (32768, 65536], (65536, 131072]; "128k (average)" = the mean over these
five bins (equal weight). Grader: the official one from the dataset README (prefix hash required, then difflib
SequenceMatcher ratio against the answer, both with the hash removed); a lenient diagnostic strips leading
whitespace first. The conversation is sent as the chat messages it is; thinking on, card sampling.

  python3 evals/mrcr.py --endpoint http://127.0.0.1:8000/v1 --out DIR [--per-bin 10] [--concurrency 16]
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import qa_runner  # noqa: E402

REVISION = "f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d"
DATA_DIR = common.WORK / "data" / "mrcr_f4c69fae"
BINS = [(4096, 8192), (8192, 16384), (16384, 32768), (32768, 65536), (65536, 131072)]
CARD = {
    "score": 0.434,
    "name": "MRCR v2 8 needle 128k (average)",
    "note": "Google's internal MRCR v2; ours: openai/mrcr",
}


def grade_official(response: str, answer: str, random_string_to_prepend: str) -> float:
    """Verbatim from the openai/mrcr README."""
    if not response.startswith(random_string_to_prepend):
        return 0
    response = response.removeprefix(random_string_to_prepend)
    answer = answer.removeprefix(random_string_to_prepend)
    return float(SequenceMatcher(None, response, answer).ratio())


def bin_of(n_tok: int) -> int | None:
    for i, (lo, hi) in enumerate(BINS):
        if (lo <= n_tok if i == 0 else lo < n_tok) and n_tok <= hi:
            return i
    return None


def load_rows(data_dir: Path) -> list[dict]:
    import pyarrow.parquet as pq
    import tiktoken

    enc = tiktoken.get_encoding("o200k_base")
    rows = []
    for part in (0, 1):
        t = pq.read_table(data_dir / "8needle" / f"8needle_{part}.parquet")
        for i, r in enumerate(t.to_pylist()):
            if r["n_chars"] > 1_000_000:  # far above 131072 tokens; skip tokenizing
                continue
            msgs = json.loads(r["prompt"])
            n = sum(len(enc.encode(m["content"])) for m in msgs) + len(enc.encode(r["answer"]))
            b = bin_of(n)
            if b is not None:
                rows.append({**r, "part": part, "row": i, "n_tokens": n, "bin": b, "messages": msgs})
    return rows


def select(rows: list[dict], per_bin: int, seed: int) -> list[dict]:
    out = []
    for b in range(len(BINS)):
        pool = sorted((r for r in rows if r["bin"] == b), key=lambda r: (r["part"], r["row"]))
        out += pool if per_bin <= 0 or per_bin >= len(pool) else random.Random(f"{seed}:{b}").sample(pool, per_bin)
    return out


def bootstrap_bin_mean(by_bin: dict[int, list[float]], reps: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        means = [statistics.fmean(rng.choices(v, k=len(v))) for v in by_bin.values() if v]
        vals.append(statistics.fmean(means))
    vals.sort()
    return [vals[int(0.025 * reps)], vals[int(0.975 * reps) - 1]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    qa_runner.add_common_args(ap, max_tokens=32768)
    ap.add_argument("--per-bin", type=int, default=10, help="samples per bin (0 = all 100)")
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    args = ap.parse_args(argv)
    rows = select(load_rows(Path(args.data_dir)), args.per_bin, args.seed)
    if args.limit:
        rows = rows[: args.limit]
    items = [
        {
            "id": f"b{r['bin']}_p{r['part']}_{r['row']:03d}",
            "prompt": f"<openai/mrcr 8needle part {r['part']} row {r['row']}: {len(r['messages'])} messages>",
            "messages": r["messages"],
            "gold": r["answer"],
            "hash": r["random_string_to_prepend"],
            "bin": r["bin"],
            "n_tokens": r["n_tokens"],
        }
        for r in rows
    ]
    by_id = {it["id"]: it for it in items}
    t0 = time.time()
    recs = qa_runner.run(
        args,
        items,
        lambda c, it: c,
        lambda pred, gold: False,  # the score is a ratio, computed below; "correct" is unused
        meta_keys=("bin", "n_tokens"),
    )
    by_bin: dict[int, list[float]] = {b: [] for b in range(len(BINS))}
    lenient: dict[int, list[float]] = {b: [] for b in range(len(BINS))}
    no_hash = 0
    for r in recs:
        it = by_id[r["task_id"]]
        c = r.get("content") or ""
        s = grade_official(c, it["gold"], it["hash"])
        r["ratio"] = s
        by_bin[it["bin"]].append(s)
        lenient[it["bin"]].append(grade_official(c.lstrip(), it["gold"], it["hash"]))
        no_hash += not c.startswith(it["hash"])
    filled = {b: v for b, v in by_bin.items() if v}
    score = statistics.fmean(statistics.fmean(v) for v in filled.values()) if filled else float("nan")
    res = {"eval": "mrcr8_128k", "card": CARD}
    res.update(
        {
            "score": score,
            "ci95": bootstrap_bin_mean(filled, args.bootstrap, args.seed) if filled else None,
            "ci_method": "percentile bootstrap within bins, mean of bin means",
            "text": f"{100 * score:.1f}% mean over {len(filled)} bins ({len(recs)} samples)",
            "per_bin": {
                f"{BINS[b][0]}-{BINS[b][1]}": {"n": len(v), "mean": statistics.fmean(v)} for b, v in filled.items()
            },
            "lenient_lstrip": statistics.fmean(statistics.fmean(v) for v in lenient.values() if v) if filled else None,
            "missing_hash_prefix": no_hash,
        }
    )
    res.update(qa_runner.base_summary(recs, args, time.time() - t0))
    res["dataset"] = {"repo": "https://huggingface.co/datasets/openai/mrcr", "revision": REVISION, "needles": 8}
    res["subset"] = {"per_bin": args.per_bin, "seed": args.seed, "ids": [it["id"] for it in items]}
    qa_runner.write_result(args, res)
    for k, v in res["per_bin"].items():
        print(f"  {k:>13s} n={v['n']:3d} mean ratio {100 * v['mean']:.1f}")
    print(f"  {res['text']} {res['ci95']} lenient {res['lenient_lstrip']} missing hash {no_hash}")
    return 1 if args._errors else 0


if __name__ == "__main__":
    sys.exit(main())
