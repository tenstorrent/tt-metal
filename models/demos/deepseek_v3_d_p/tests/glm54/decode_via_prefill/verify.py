# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check layer coverage, gate weights, checkpoint provenance and greedy token feedback."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

from prompts import expected, prompt, questions, stop, tok

j = Path(sys.argv[1])
PINGPONG = os.environ["GLM54_LAYOUT"] == "pingpong"
RANKS, CHUNK = (12, 2560) if PINGPONG else (4, 5120)
orig = j / "reference"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
manifest = json.loads((j / "hf-manifest.json").read_text())
hf = manifest["sha"]
cache = Path(os.environ["GLM54_STAGE_CACHE"])
ck = Path(os.environ["GLM54_HF_MODEL"])
raw = (j / "run.log").read_text(errors="replace").splitlines()
ev = [[json.loads(s) for s in (j / f"evidence-{i}.jsonl").read_text().splitlines()] for i in range(RANKS)]


def rows(i, key):
    return [v for v in ev[i] if v["event"] == key]


summary = dict(
    commit=(j / "commit").read_text().strip(),
    revision=hf,
    checkpoint=str(ck),
    cache=str(cache),
    manifest_sha256=sha(cache / "source.json"),
    stages=[],
)


def block_range(i):
    """The physical layers a rank must load: its stage's visits, or its share of the unrolled schedule."""
    if not PINGPONG:
        return [(0, 26), (26, 54), (26, 54), (54, 78)][i]
    start = rows(i, "start")[0]
    layers = [LAYERS[p] for stage, lo, hi in start["plan"] if stage == start["stage"] for p in range(lo, hi)]
    return min(layers), max(layers) + 1


# Global layer of each of the 106 passes: 0-53, then 26-53 again, then 54-77.
LAYERS = [*range(54), *range(26, 78)]
for i in range(RANKS):
    a, b = block_range(i)
    assert not rows(i, "SYNTHETIC_FORBIDDEN")
    assert rows(i, "checkpoint")
    for v in rows(i, "checkpoint"):
        assert (
            v["guard"]
            and v["path"] == str(ck)
            and v["cache"] == str(cache)
            and v["manifest_sha256"] == summary["manifest_sha256"]
        )
    assert [t["gate"] for t in rows(i, "gate_source")] == [1, 2]
    for t in rows(i, "gate_source"):
        assert t["hf_byte_match"]
        for k in ("weight", "bias"):
            assert t["sha256"][k] == sha(orig / f"loop_region_gate_1_{t['gate']-1}.{k}")
    paths = [Path(t["path"]) for t in rows(i, "file")]
    assert all(p.parent == cache for p in paths)
    assert {int(m[1]) for p in paths if (m := re.match(r"layer_(\d+)", p.name))} == set(range(a, b))
    moe = sorted(t["layer"] for t in rows(i, "moe"))
    assert moe == list(range(max(3, a), b))
    expert = [s for s in raw if f"[1,{i}]" in s and "tensorbins to DRAM" in s]
    assert all(str(cache) in s for s in expert)
    assert sorted(int(re.search(r"MoE block layer (\d+): \d+ tensorbins", s)[1]) for s in expert) == moe
    summary["stages"].append(
        dict(rank=i, host=ev[i][0]["host"], layers=[a, b - 1], cache_files=len(paths), moe_layers=len(moe))
    )
assert summary["manifest_sha256"] == manifest["cache_manifest_sha256"] and manifest["matched_shards"] == 282
steps = [json.loads(f.read_text()) for f in sorted(j.glob("step-*.json"))]
answers = [json.loads((j / f"answer-{q}.json").read_text()) for q in range(len(questions))]
timings = rows(0, "prefill")
assert len(timings) == len(steps)
for k, (record, step) in enumerate(zip(timings, steps)):
    assert record["request"] == k and record["chunk_size"] == CHUNK
    assert record["valid_tokens"] == step["position"] + 1 and record["seconds"] > 0
pos = 0
for q, answer in enumerate(answers):
    expected_text, inputs = prompt(questions[q])
    saved = rows(0, "prompt")[q]
    assert saved["text"] == expected_text and saved["ids"] == inputs
    first = pos
    ids = answer["ids"]
    assert answer["ended"] and answer["answer"] == tok.decode(ids, skip_special_tokens=False)
    assert answer["prompt"] == questions[q]
    for k in range(len(ids) + 1):
        s = steps[pos]
        assert (s["question"], s["step"], s["position"]) == (q, k, len(inputs) + k - 1)
        assert s["id"] == s["top"][0] and s["logits"] == sorted(s["logits"], reverse=True)
        if k < len(ids):
            assert s["id"] == ids[k]
        else:
            assert s["id"] in stop
        pos += 1
    said = answer["answer"].strip().rstrip(".").lower()
    answer["prompt_tokens"], answer["expected"] = len(inputs), expected[q]
    answer["correct"] = "france" in said if expected[q] is None else said == expected[q].lower()
    answer["stop_id"] = s["id"]
    answer["output_prefill_s"] = sum(t["seconds"] for t in timings[first : pos - 1])
    answer["stop_prefill_s"] = timings[pos - 1]["seconds"]
    answer["total_prefill_s"] = answer["output_prefill_s"] + answer["stop_prefill_s"]
    assert 0 < answer["total_prefill_s"] <= answer["generation_s"]
assert pos == len(steps)
summary.update(
    answers=answers,
    forwards=pos,
    final_norm_top1_matches=sum(s["id"] == s["cpu_norm_id"] for s in steps),
    max_final_norm_relative_l2=max(s["norm_rel_l2"] for s in steps),
    head=rows(RANKS - 1, "output_source")[0],
)
for i in range(RANKS):
    assert len(rows(i, "layer")) == pos == rows(i, "done")[0]["forwards"] and rows(i, "clean_shutdown")
if PINGPONG:
    starts = [rows(i, "start")[0] for i in range(RANKS)]
    plan = starts[0]["plan"]
    assert all(s["plan"] == plan for s in starts) and [p for _, lo, hi in plan for p in range(lo, hi)] == list(
        range(106)
    )
    # The loop returns once, to a stage it already visited, through host memory.
    assert starts[0]["host_visit"] is not None
    leaders = [i for i in range(RANKS) if starts[i]["leader"]]
    summary["plan"], summary["host_visit"] = plan, starts[0]["host_visit"]
else:
    leaders = list(range(RANKS))
    assert [rows(i, "start")[0]["gate_ids"] for i in range(RANKS)] == [[], [1], [2], []]
# Every chunk of every prefix runs all 106 passes exactly once.
for k in range(pos):
    assert all(rows(i, "layer")[k]["request"] == k for i in range(RANKS))
    chunks = [(a, min(a + CHUNK, timings[k]["valid_tokens"])) for a in range(0, timings[k]["valid_tokens"], CHUNK)]
    if PINGPONG:
        done = [(a, b, p) for i in leaders for lo, hi, a, b in rows(i, "layer")[k]["completed"] for p in range(lo, hi)]
        assert sorted(done) == sorted((a, b, p) for a, b in chunks for p in range(106))
        for i in range(RANKS):
            mine = [v for v, (stage, _, _) in enumerate(plan) if stage == starts[i]["stage"]]
            assert sorted(map(tuple, rows(i, "layer")[k]["visits"])) == sorted(
                (v, a, b) for v in mine for a, b in chunks
            )
    else:
        assert sorted(p for i in leaders for p in rows(i, "layer")[k]["ack_ids"]) == sorted([*range(106)] * len(chunks))
summary["passes_per_forward"] = 106
summary["gates"] = [dict(gate=t["gate"], hashes=t["sha256"], eps=t["eps"]) for t in rows(0, "gate_source")]
(j / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
print(
    f"GLM-5.4 ({os.environ['GLM54_LAYOUT']}) used prefill as decode by rerunning the full prefix in {CHUNK:,}-token "
    "chunks per step and selecting the highest-scoring token with the CPU LM head."
)
for a in answers:
    question = a["prompt"] if len(a["prompt"]) < 200 else "..." + a["prompt"][-90:]
    print(f"\nQ ({a['prompt_tokens']:,} tokens): {question}\nA: {a['answer']}")
    if not a["correct"]:
        print(f"WRONG, expected {a['expected'] or 'a mention of France'}")
    print(f"\nSummed prefill time for {len(a['ids'])} answer tokens = {a['output_prefill_s']:.3f} s")
    print(f"Including the extra stop-token pass = {a['total_prefill_s']:.3f} s")
    print(f"Generation including host work = {a['generation_s']:.3f} s")
sys.stdout.flush()
wrong = sum(not a["correct"] for a in answers)
if wrong:
    sys.exit(f"FAIL  {wrong} of {len(answers)} answers are wrong. Evidence in {j}/summary.json")
print(f"PASS  {pos} forwards with 106 layer passes each. Evidence in {j}/summary.json", file=sys.stderr)
