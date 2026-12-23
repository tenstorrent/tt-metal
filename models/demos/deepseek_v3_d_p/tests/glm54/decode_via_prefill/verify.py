# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check layer coverage, gate measurements, checkpoint provenance and greedy token feedback."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

from prompts import prompt, questions, stop, tok

j = Path(sys.argv[1])
orig = j / "reference"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
manifest = json.loads((j / "hf-manifest.json").read_text())
hf = manifest["sha"]
cache = Path(os.environ["PREFILL_TTNN_CACHE"]) / "glm_5_4_bh_32dev/8x4"
ck = Path(os.environ["GLM54_HF_MODEL"])
raw = (j / "run.log").read_text(errors="replace").splitlines()
ev = [[json.loads(s) for s in (j / f"evidence-{i}.jsonl").read_text().splitlines()] for i in range(4)]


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
for i, (a, b) in enumerate([(0, 26), (26, 54), (26, 54), (54, 78)]):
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
    assert sorted(int(re.search(r"MoE block layer (\d+): 24 tensorbins", s)[1]) for s in expert) == moe
    st = rows(i, "compiled")[0]
    assert st["layers"] == b - a and st["mesh"] == [8, 4]
    summary["stages"].append(
        dict(
            rank=i,
            host=st["host"],
            layers=[a, b - 1],
            cache_files=len(paths),
            moe_layers=len(moe),
            expert_files=24 * len(moe),
        )
    )
assert summary["manifest_sha256"] == manifest["cache_manifest_sha256"] and manifest["matched_shards"] == 282
steps = [json.loads(f.read_text()) for f in sorted(j.glob("step-*.json"))]
answers = [json.loads((j / f"answer-{q}.json").read_text()) for q in range(len(questions))]
# Check the two unambiguous one-word answers. Preserve the free-form correction verbatim.
if len(questions) == 3:
    assert [a["answer"].strip().rstrip(".") for a in answers[:2]] == ["Paris", "Tokyo"]
assert "france" in answers[-1]["answer"].lower()
timings = rows(0, "prefill")
assert len(timings) == len(steps)
for k, (record, step) in enumerate(zip(timings, steps)):
    assert record["request"] == k and record["chunk_size"] == 5120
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
    head=rows(3, "output_source")[0],
)
for i in range(4):
    assert len(rows(i, "layer")) == pos == rows(i, "done")[0]["forwards"] and rows(i, "clean_shutdown")
    assert rows(i, "start")[0]["gate_ids"] == ([i] if i in (1, 2) else [])
for k in range(pos):
    assert all(rows(i, "layer")[k]["request"] == k for i in range(4))
    assert sum((rows(i, "layer")[k]["ack_ids"] for i in range(4)), []) == list(range(106))
summary["passes_per_forward"] = 106
control = json.loads((j / "control.json").read_text())
summary["gates"] = []
for i in (1, 2):
    live = rows(i, "gate_forward")
    assert len(live) == pos
    for s, g in zip(steps, live):
        assert (g["gate"], g["question"], g["token"], g["n"]) == (i, s["question"], s["step"], s["position"] + 1)
        assert g["copies_equal"] and g["max_abs"] < 0.01
    init = [v for v in control if v["gate"] == i]
    assert len(init) == len(questions)
    assert all(v["real_max"] < v["old_max"] and v["real_mae"] < v["old_mae"] for v in init)
    summary["gates"].append(
        dict(
            gate=i,
            rank=i,
            hashes=rows(i, "gate_source")[i - 1]["sha256"],
            eps=rows(i, "gate_source")[i - 1]["eps"],
            positions=sum(g["n"] for g in live),
            all_max_abs=max(g["max_abs"] for g in live),
            copies_equal=True,
            prompt_only_positions=sum(v["n"] for v in init),
            prompt_only_real_max=max(v["real_max"] for v in init),
            prompt_only_synthetic_max=max(v["old_max"] for v in init),
        )
    )
(j / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
print(
    "GLM-5.4 used SC4 prefill as decode by rerunning the full prefix in one padded 5,120-token chunk per step and selecting the highest-scoring token with the CPU LM head."
)
for a in answers:
    print(f"\nQ: {a['prompt']}\nA: {a['answer']}")
    print(f"\nSummed prefill time for {len(a['ids'])} answer tokens = {a['output_prefill_s']:.3f} s")
    print(f"Including the extra stop-token pass = {a['total_prefill_s']:.3f} s")
    print(f"Generation including host work = {a['generation_s']:.3f} s")
sys.stdout.flush()
print(f"PASS  {pos} forwards with 106 layer passes each. Evidence in {j}/summary.json", file=sys.stderr)
