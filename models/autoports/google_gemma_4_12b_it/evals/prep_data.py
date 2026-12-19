#!/usr/bin/env python3
"""Fetch (if missing), verify and convert the AIME 2026, MMLU-Pro, MMMLU and LiveCodeBench datasets for aime.py /
mmlupro.py / mmmlu.py / lcb.py.

  $EVALS_WORK/venvs/swe/bin/python -I evals/prep_data.py [--data DIR] [--only aime|mmlupro|mmmlu|lcb]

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
    "lcb": {
        "repo": "livecodebench/code_generation_lite",
        "revision": "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
        "dir": "lcb_code_generation_lite_0fe84c39",
        "files": ["README.md", "code_generation_lite.py"] + [f"test{i}.jsonl" for i in ("", 2, 3, 4, 5, 6)],
        # LFS sha256 from the HF API (datasets/livecodebench/code_generation_lite?blobs=true at this revision)
        "lfs_sha256": {
            "test.jsonl": "2bd02b38beb48e8c46b5b9987095d999ff38cd8efc255ea5d58974317c48f63f",
            "test2.jsonl": "095df7c5daf15f882c51a9deb84085cff1e073495a5dbcf95015a564d485f3a3",
            "test3.jsonl": "28ed26cc83363ce3f1fe2d5fad9f8393077beb1907b167a31bd3b32f80801b79",
            "test4.jsonl": "d711138ddaebfcf5f8ec6a4283ee677298c0f5c5d374a235af92aaf0584510da",
            "test5.jsonl": "7f77571c2a6df0c2a72a3277650309f67e01e0008e18117e624633df53f81214",
            "test6.jsonl": "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5",
        },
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
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        sums[f] = h.hexdigest()
        want = spec.get("lfs_sha256", {}).get(f)
        assert want is None or want == sums[f], (f, sums[f], want)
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


def prep_lcb(d: Path) -> dict:
    """index.jsonl: every release_v6 problem without its tests (+ file, line, test counts); tests/<question_id>.json:
    decoded public + private tests of the problems dated on or after 2024-08-01 (covers the default window and the
    wider 2408-2505 one). Every problem's private tests are decoded once to check them (str-only pickle allowlist,
    no globals: lcb.safe_unpickle_str)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import lcb

    tdir = d / "tests"
    tdir.mkdir(exist_ok=True)
    index, per_file, n_tests, written = [], {}, 0, 0
    for f in lcb.RELEASE_V6_FILES:
        n = 0
        with open(d / f, encoding="utf-8") as fh:
            for line_no, line in enumerate(fh):
                r = json.loads(line)
                t = lcb.decode_tests(r)
                n += 1
                n_tests += len(t["inputs"])
                assert r["difficulty"] in lcb.DIFFS and r["platform"] in ("leetcode", "atcoder", "codeforces"), r[
                    "question_id"
                ]
                assert bool(r["starter_code"]) == (t["testtype"] == "functional"), r["question_id"]
                row = {k: v for k, v in r.items() if k not in ("public_test_cases", "private_test_cases")}
                row.update(
                    file=f,
                    line=line_no,
                    testtype=t["testtype"],
                    fn_name=t["fn_name"],
                    n_public=t["n_public"],
                    n_tests=len(t["inputs"]),
                    tests_bytes=sum(len(x) for x in t["inputs"]) + sum(len(x) for x in t["outputs"]),
                )
                index.append(row)
                if r["contest_date"] >= "2024-08-01":
                    (tdir / f"{r['question_id']}.json").write_text(json.dumps(t, ensure_ascii=False), encoding="utf-8")
                    written += 1
        per_file[f] = n
    ids = [r["question_id"] for r in index]
    assert len(index) == 1055 and len(set(ids)) == 1055, (len(index), len(set(ids)))
    write_jsonl(d / "index.jsonl", index)
    win = [r for r in index if lcb.in_window(r, *lcb.WINDOW)]
    wc = dict(sorted(Counter(r["difficulty"] for r in win).items()))
    assert len(win) == 131 and wc == {"easy": 31, "hard": 61, "medium": 39}, (len(win), wc)
    return {
        "rows": len(index),
        "per_file": per_file,
        "release_v6": "test.jsonl..test6.jsonl (code_generation_lite.py ALLOWED_FILES['release_v6']), 1055 problems",
        "tests_decoded": n_tests,
        "tests_files_written": written,
        "default_window": {
            "start": lcb.WINDOW[0],
            "end": lcb.WINDOW[1],
            "n": len(win),
            "by_difficulty": wc,
            "by_platform": dict(Counter(r["platform"] for r in win)),
            "by_testtype": dict(Counter(r["testtype"] for r in win)),
            "tests": sum(r["n_tests"] for r in win),
        },
        "checks": "sha256 of the six jsonl == the HF LFS sha256 (asserted at fetch); 1055 unique question_ids; every problem's public + private tests decode (private: base64 -> zlib "
        "-> pickle of one str, opcodes in a str-only allowlist, no globals -> JSON); one testtype per problem; "
        "functional iff starter code and metadata func_name; default window 131 = 31 easy / 39 medium / 61 hard",
        "converted": "index.jsonl, tests/<question_id>.json (contest_date >= 2024-08-01)",
    }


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
        res = {"aime": prep_aime, "mmlupro": prep_mmlupro, "mmmlu": prep_mmmlu, "lcb": prep_lcb}[name](d)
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
