# SPDX-License-Identifier: Apache-2.0
"""Export the datasets to work/evals/data and draw every task list into tasklists.json (ids only).

Draws are random with common.SEED, never hand-picked, and deterministic given drops.json. drops.json holds the
tasks removed by the only two allowed filters (no x86-64 image / does not build or run here; reference solution
fails its own tests here), each with its evidence. A dropped task is replaced by the next candidate in the seeded
order of the same stratum.

  python tasklists.py export    # datasets -> work/evals/data (needs the HF cache / network)
  python tasklists.py draw      # -> tasklists.json
"""

import ast
import collections
import os
import random
import sys
import tomllib

import common as C


def export():
    # GPQA and MMLU-Pro come from the user's HF cache (the hub library handles the gated login itself).
    os.environ["HF_HOME"] = os.path.expanduser("~/.cache/huggingface")
    os.environ["HF_DATASETS_CACHE"] = os.path.expanduser("~/.cache/huggingface/datasets")
    from datasets import load_dataset

    C.DATA.mkdir(parents=True, exist_ok=True)
    specs = [
        ("gpqa", "Idavidrein/gpqa", "gpqa_diamond", "train"),
        ("mmlu_pro", "TIGER-Lab/MMLU-Pro", "default", "test"),
    ]
    for name, repo, cfg, split in specs:
        ds = load_dataset(repo, cfg, split=split, revision=C.REVISIONS[repo])
        ds.to_json(str(C.DATA / f"{name}.jsonl"))
        print(name, len(ds))
    ds = load_dataset(
        "ScaleAI/SWE-bench_Pro",
        "v1",
        split="test",
        revision=C.REVISIONS["ScaleAI/SWE-bench_Pro"],
        cache_dir=str(C.WORK / "hf-datasets"),
    )
    ds.to_json(str(C.DATA / "swe_pro_v1.jsonl"))
    print("swe_pro_v1", len(ds))


def largest_remainder(sizes, n):
    total = sum(sizes.values())
    quota = {k: n * v / total for k, v in sizes.items()}
    out = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: (-(quota[k] - out[k]), str(k)))[: n - sum(out.values())]:
        out[k] += 1
    return out


def spread(items, n, stratum_of, rng):
    """n strata labels drawn proportionally by systematic sampling over the strata laid end to end."""
    sizes = collections.Counter(stratum_of(i) for i in items)
    line = [s for s in sorted(sizes, key=str) for _ in range(sizes[s])]
    step = len(line) / n
    start = rng.random() * step
    return [line[int(start + i * step)] for i in range(n)]


def draw_from(pool, strata, stratum_of, dropped, taken, rng):
    order = {}
    for s in sorted({stratum_of(i) for i in pool}, key=str):
        ids = sorted(i for i in pool if stratum_of(i) == s)
        rng.shuffle(ids)
        order[s] = ids
    out = []
    for s in strata:
        pick = next(i for i in order[s] if i not in dropped and i not in taken)
        taken.add(pick)
        out.append(pick)
    return out


def patch_lines(patch):
    return sum(
        1 for l in patch.splitlines() if l[:1] in "+-" and not l.startswith("+++") and not l.startswith("---")
    )


def draw_swe(dropped):
    rows = {r["instance_id"]: r for r in C.read_jsonl(C.DATA / "swe_pro_v1.jsonl")}
    repo_of = lambda i: (rows[i]["repo_language"], rows[i]["repo"])
    rng = random.Random(f"{C.SEED}-swe10")
    # 10 tasks: languages by largest remainder, repos within a language by systematic sampling.
    langs = largest_remainder(collections.Counter(r["repo_language"] for r in rows.values()), 10)
    strata = []
    for lang in sorted(langs):
        if langs[lang]:
            pool = [i for i in sorted(rows) if rows[i]["repo_language"] == lang]
            strata += spread(pool, langs[lang], repo_of, rng)
    taken = set()
    main = draw_from(sorted(rows), strata, repo_of, dropped, taken, rng)

    # Short tasks: V1 has no difficulty field; size of the reference patch is the proxy
    # (easy: bottom quartile of changed lines, harder: top quartile). Disjoint from the 10.
    sizes = sorted(patch_lines(r["patch"]) for r in rows.values())
    q1, q3 = sizes[len(sizes) // 4], sizes[3 * len(sizes) // 4]
    band = lambda i: (
        "easy" if patch_lines(rows[i]["patch"]) <= q1 else "harder" if patch_lines(rows[i]["patch"]) >= q3 else "mid"
    )
    rng2 = random.Random(f"{C.SEED}-swe-short")
    short = draw_from(sorted(rows), ["easy", "harder"], band, dropped, taken, rng2)

    def info(i, role=None):
        r = rows[i]
        d = {"id": i, "repo": r["repo"], "language": r["repo_language"], "patch_lines": patch_lines(r["patch"])}
        d["image"] = "jefzda/sweap-images:" + r["dockerhub_tag"]
        d["task_hash"] = C.dir_hash(C.DATASET_DIRS["swe"] / i)
        if role:
            d["role"] = role
        return d

    return {
        "main": [info(i) for i in main],
        "short": [info(i, role) for i, role in zip(short, ["easy", "harder"])],
        "language_allocation": langs,
        "short_quartiles_changed_lines": [q1, q3],
    }


def draw_tb(dropped):
    meta = {}
    for d in sorted(C.DATASET_DIRS["tb"].iterdir()):
        t = tomllib.loads((d / "task.toml").read_text())
        meta[d.name] = t
    diff = lambda i: meta[i]["metadata"]["difficulty"]
    cat = lambda i: meta[i]["metadata"]["category"]
    rng = random.Random(f"{C.SEED}-tb10")
    alloc = largest_remainder(collections.Counter(diff(i) for i in meta), 10)
    strata = []
    for d in sorted(alloc):
        if alloc[d]:
            pool = [i for i in sorted(meta) if diff(i) == d]
            strata += [(d, c) for c in spread(pool, alloc[d], cat, rng)]
    main = draw_from(sorted(meta), strata, lambda i: (diff(i), cat(i)), dropped, set(), rng)
    return {
        "main": [
            {
                "id": i,
                "difficulty": diff(i),
                "category": cat(i),
                "image": meta[i]["environment"]["docker_image"],
                "agent_timeout_sec": meta[i]["agent"]["timeout_sec"],
                "task_hash": C.dir_hash(C.DATASET_DIRS["tb"] / i),
            }
            for i in main
        ],
        "difficulty_allocation": alloc,
    }


def draw_qa():
    gpqa = C.read_jsonl(C.DATA / "gpqa.jsonl")
    kit = C.load_json(C.ROOT / "runs/hy41-opus56/kit/skills/evals/tasks.json")["gpqa"]
    gpqa10 = []
    for t in kit["gpqa10"]:
        assert gpqa[t["row"]]["Record ID"] == t["record_id"], ("GPQA-10 row mismatch", t)
        gpqa10.append(t["record_id"])
    mm = C.read_jsonl(C.DATA / "mmlu_pro.jsonl")
    cats = sorted({r["category"] for r in mm})
    rng = random.Random(f"{C.SEED}-mmlu")
    base, extra = divmod(500, len(cats))
    more = set(rng.sample(cats, extra))
    picked = []
    for c in cats:
        ids = sorted(r["question_id"] for r in mm if r["category"] == c)
        picked += rng.sample(ids, base + (c in more))
    rng.shuffle(picked)  # so that a partial run covers all categories
    return {
        "gpqa10": gpqa10,
        "gpqa": [r["Record ID"] for r in gpqa],
        "mmlu_pro": picked,
        "mmlu_pro_per_category": {c: base + (c in more) for c in cats},
    }


def draw():
    drops = C.load_json(C.DROPS, {"swe": {}, "tb": {}})
    out = {
        "seed": C.SEED,
        "revisions": C.REVISIONS,
        "harbor_datasets": C.HARBOR_DATASETS,
        "method": "random with the seed (python random.Random), not hand-picked; filters only as in drops.json",
        "swe": draw_swe(set(drops["swe"])),
        "tb": draw_tb(set(drops["tb"])),
        **draw_qa(),
    }
    C.write_json(C.TASKLISTS, out)
    for k in ("main", "short"):
        for t in out["swe"][k]:
            print("swe", k, t["language"], t["repo"], t["patch_lines"], t["id"][:70])
    for t in out["tb"]["main"]:
        print("tb", t["difficulty"], t["category"], t["agent_timeout_sec"], t["id"])
    print("gpqa10", len(out["gpqa10"]), "gpqa", len(out["gpqa"]), "mmlu_pro", len(out["mmlu_pro"]))


if __name__ == "__main__":
    {"export": export, "draw": draw}[sys.argv[1]]()
