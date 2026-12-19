#!/usr/bin/env python3
"""Fetch (if missing), verify and convert the AIME 2026, MMLU-Pro and MMMLU datasets for aime.py / mmlupro.py / mmmlu.py.

  $EVALS_WORK/venvs/swe/bin/python -I evals/prep_data.py [--data DIR] [--only aime|mmlupro|mmmlu]

Needs pyarrow (the swe venv has it) for the two parquet files; the runners themselves read only the JSONL/CSV this
writes (stdlib). Files are downloaded from huggingface.co at pinned revisions into one new directory per dataset,
and treated as data only (parsed, never executed). Each directory gets SOURCE.json: repo, revision, URLs, sha256
of every file, row counts and the checks that passed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import urllib.request
from collections import Counter
from pathlib import Path

WORK = Path(os.environ.get("EVALS_WORK", "/home/ttuser/bringup-gemma4-12b-p150/work/evals"))
UA = {"User-Agent": "eval-client/1.0"}
MMMLU_LANGS = [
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
DATASETS = {
    "aime": {
        "repo": "MathArena/aime_2026",
        "revision": "d61f486805306e6e6b5913504c07763a99e1b112",
        "dir": "aime_2026_d61f4868",
        "files": ["README.md", "eval.yaml", "data/train-00000-of-00001.parquet"],
    },
    "mmlupro": {
        "repo": "TIGER-Lab/MMLU-Pro",
        "revision": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        "dir": "mmlu_pro_b189ec76",
        "files": [
            "README.md",
            "eval.yaml",
            "data/test-00000-of-00001.parquet",
            "data/validation-00000-of-00001.parquet",
        ],
    },
    "mmmlu": {
        "repo": "openai/MMMLU",
        "revision": "325a01dc3e173cac1578df94120499aaca2e2504",
        "dir": "mmmlu_325a01dc",
        "files": ["README.md"] + [f"test/mmlu_{l}.csv" for l in MMMLU_LANGS],
    },
}


def url(repo, rev, f):
    return f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{f}"


def fetch(spec: dict, root: Path) -> dict:
    d = root / spec["dir"]
    sums = {}
    for f in spec["files"]:
        p = d / f
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(url(spec["repo"], spec["revision"], f), headers=UA)
            with urllib.request.urlopen(req, timeout=120) as r:
                p.write_bytes(r.read())
        sums[f] = hashlib.sha256(p.read_bytes()).hexdigest()
    return sums


def parquet_rows(p: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(p).to_pylist()


def write_jsonl(p: Path, rows: list[dict]):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def prep_aime(d: Path) -> dict:
    rows = parquet_rows(d / "data/train-00000-of-00001.parquet")
    out = []
    for r in rows:
        a = r["answer"]
        assert isinstance(a, int) and 0 <= a <= 999, r
        out.append({"problem_idx": int(r["problem_idx"]), "answer": int(a), "problem": r["problem"].strip()})
    assert len(out) == 30, len(out)
    assert sorted(r["problem_idx"] for r in out) == list(range(1, 31))
    write_jsonl(d / "aime_2026.jsonl", out)
    return {
        "rows": len(out),
        "checks": "30 problems, problem_idx 1..30 (1-15 AIME I, 16-30 AIME II), answers int in 0..999",
        "converted": "aime_2026.jsonl",
    }


def prep_mmlupro(d: Path) -> dict:
    info = {}
    for split in ("test", "validation"):
        rows = parquet_rows(d / f"data/{split}-00000-of-00001.parquet")
        for r in rows:
            assert 3 <= len(r["options"]) <= 10 and r["answer"] == "ABCDEFGHIJ"[r["answer_index"]], r["question_id"]
        write_jsonl(d / f"{split}.jsonl", rows)
        info[split] = {
            "rows": len(rows),
            "categories": dict(sorted(Counter(r["category"] for r in rows).items())),
            "n_options": dict(sorted(Counter(len(r["options"]) for r in rows).items())),
        }
    assert info["test"]["rows"] == 12032 and len(info["test"]["categories"]) == 14
    assert info["validation"]["rows"] == 70
    return {"splits": info, "checks": "test 12032 rows, 14 categories; answer == letter of answer_index"}


def prep_mmmlu(d: Path) -> dict:
    info = {}
    for l in MMMLU_LANGS:
        with open(d / f"test/mmlu_{l}.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert all(r["Answer"] in ("A", "B", "C", "D") for r in rows), l
        info[l] = {"rows": len(rows), "subjects": len({r["Subject"] for r in rows})}
    assert all(v["rows"] == 14042 and v["subjects"] == 57 for v in info.values()), info
    return {"languages": info, "checks": "14 languages x 14042 rows x 57 subjects; Answer in ABCD"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(WORK / "data"))
    ap.add_argument("--only", choices=list(DATASETS))
    a = ap.parse_args(argv)
    root = Path(a.data)
    for name, spec in DATASETS.items():
        if a.only and name != a.only:
            continue
        sums = fetch(spec, root)
        d = root / spec["dir"]
        res = {"aime": prep_aime, "mmlupro": prep_mmlupro, "mmmlu": prep_mmmlu}[name](d)
        src = {
            "repo": f"https://huggingface.co/datasets/{spec['repo']}",
            "revision": spec["revision"],
            "files": {f: {"url": url(spec["repo"], spec["revision"], f), "sha256": s} for f, s in sums.items()},
            **res,
        }
        (d / "SOURCE.json").write_text(json.dumps(src, indent=1, ensure_ascii=False))
        print(f"{name}: {d} ok {json.dumps({k: v for k, v in res.items() if k != 'splits'})[:300]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
