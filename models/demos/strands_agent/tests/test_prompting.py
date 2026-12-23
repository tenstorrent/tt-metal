# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only: prompt encoding and answer building match the reference JSON; batch planning."""

import json
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

from models.demos.blackhole.qwen36.tt.model import Qwen36Model
from models.demos.strands_agent.tests.common import CharTokenizer, ids_sha256, load_example_state
from models.demos.strands_agent.tt.answers import build_answer
from models.demos.strands_agent.tt.head import load_config
from models.demos.strands_agent.tt.model import TRACED_P, plan_batches
from models.demos.strands_agent.tt.prompting import encode_request, validate_questions
from models.demos.strands_agent.tt.weight_mapping import resolve_checkpoint

TESTS_DIR = Path(__file__).parent
REFERENCE_PATH = TESTS_DIR / "reference" / "decider_reference.json"
EXAMPLES_PATH = TESTS_DIR / "examples.json"


@pytest.mark.skipif(not REFERENCE_PATH.exists(), reason=f"{REFERENCE_PATH} is missing")
def test_prompting_matches_reference():
    ckpt = resolve_checkpoint()
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    cfg = load_config(ckpt)
    refs = {e["name"]: e["questions"] for e in json.loads(REFERENCE_PATH.read_text())["examples"]}
    for example in json.loads(EXAMPLES_PATH.read_text()):
        state = load_example_state(example, ckpt)
        encoded = encode_request(tokenizer, state, example["questions"], cfg.max_length)
        assert [q.name for q in encoded] == list(refs[example["name"]])
        for q in encoded:
            ref = refs[example["name"]][q.name]
            tag = f"{example['name']}/{q.name}"
            assert ids_sha256(q.input_ids) == ref["input_ids_sha256"], tag
            assert q.query_position == ref["query_position"], tag
            assert q.option_positions == ref["option_positions"], tag
            assert q.labels == ref["labels"], tag
            assert q.kind == ref["kind"], tag
            answer = build_answer(
                q,
                torch.tensor(ref["logits"], dtype=torch.float32),
                cfg.temperature_by_kind,
                cfg.temperature,
                cfg.ordinal_smoothing,
            )
            assert answer == ref["answer"], tag


def test_strict_window_refuses_instead_of_cutting(expect_error):
    tok = CharTokenizer()
    questions = {"q": {"type": "noul", "instructions": "Is it raining?"}}
    fits = encode_request(tok, "x" * 100, questions)[0]
    window = len(fits.input_ids)
    assert encode_request(tok, "x" * 100, questions, window, strict=True) == [fits]
    assert len(encode_request(tok, "x" * 101, questions, window)[0].input_ids) == window  # default: cut
    with expect_error(ValueError, f"prompt of {window + 1} tokens .* context window of {window} tokens"):
        encode_request(tok, "x" * 101, questions, window, strict=True)


def test_strict_window_keeps_a_long_question_whole(expect_error):
    tok = CharTokenizer()
    questions = {"q": {"type": "noul", "instructions": "word " * 100}}
    full = encode_request(tok, "x", questions)[0]
    window = len(full.input_ids)  # the question alone is above MAX_QUESTION_FRACTION of this window
    assert encode_request(tok, "x", questions, window, strict=True) == [full]
    assert encode_request(tok, "x", questions, window)[0].input_ids != full.input_ids  # default: cut
    with expect_error(ValueError, "exceeds the context window"):
        encode_request(tok, "x", questions, window - 1, strict=True)


@pytest.mark.parametrize(
    "kind, spec",
    [
        ("noul", {"instructions": "Is it raining?"}),
        ("noul", {"instructions": "Is it raining?", "criteria": {"true": "wet", "false": "dry"}}),
        ("choice", {"instructions": "Pick.", "criteria": {"a": "first", "b": None, "c": "third"}}),
        ("score", {"instructions": "Rate.", "criteria": ["low", "mid", "high"]}),
    ],
)
def test_missing_type_resolves_like_upstream_union(kind, spec):
    from models.demos.strands_agent.tt.prompting import render_question, resolve_kind

    assert resolve_kind(spec) == kind
    assert render_question("q", spec) == render_question("q", {"type": kind, **spec})


@pytest.mark.parametrize(
    "lengths",
    [[114, 120, 112, 417, 393, 407, 176, 140, 458, 2787, 2801], [100] * 40, [4096, 90, 3000, 700, 95], [5000], []],
)
def test_plan_batches(lengths):
    max_batch, max_tokens = 32, 8192
    groups = plan_batches(lengths, max_batch, max_tokens)
    assert sorted(i for g in groups for i in g) == list(range(len(lengths)))
    for g in groups:
        bucket = Qwen36Model._mask_bucket_for(max(lengths[i] for i in g))
        assert len(g) == 1 or (len(g) <= max_batch and len(g) * bucket <= max_tokens)
    if lengths[:3] == [114, 120, 112]:  # the example questions: one forward per bucket
        assert [sorted(lengths[i] for i in g) for g in groups] == [
            [112, 114, 120],
            [140, 176],
            [393, 407, 417, 458],
            [2787, 2801],
        ]


def test_plan_batches_counts_trace_padding():
    assert sorted(map(len, plan_batches([128] * 17, traced=True))) == [1, 16]
    assert sorted(map(len, plan_batches([128] * 17, traced=False))) == [17]
    assert sorted(map(len, plan_batches([128] * 32, traced=True))) == [32]


def test_plan_batches_bucket_override():
    assert plan_batches([3000], bucket=lambda n: 4096) == [[0]]
    # Two 3000-token prompts fit 7000 padded tokens at bucket 3072 but not at the overridden bucket 4096.
    assert len(plan_batches([3000, 3000], max_tokens=7000)) == 1
    assert len(plan_batches([3000, 3000], max_tokens=7000, bucket=lambda n: 4096)) == 2


def test_plan_batches_eager_groups_skip_trace_padding():
    # Three traced prompts pad to four rows, so two forwards (2 + 1) cost less ...
    assert sorted(map(len, plan_batches([1024] * 3, traced=True, counts=[TRACED_P] * 3))) == [1, 2]
    # ... but a group with more than TRACED_P selected positions runs eagerly, unpadded: one forward is cheapest.
    assert plan_batches([1024] * 3, traced=True, counts=[TRACED_P + 1] * 3) == [[0, 1, 2]]


@pytest.mark.parametrize(
    "spec, message",
    [
        ({"type": [], "instructions": "x"}, "unknown type"),
        ({"type": {"a": 1}, "instructions": "x"}, "unknown type"),
        ({"type": "score", "instructions": "x", "criteria": [1, 2]}, "score levels must be strings"),
        ({"type": "noul", "instructions": "x", "criteria": [["true"]]}, "noul criteria"),
        ({"type": "noul", "instructions": "x", "criteria": 5}, "noul criteria"),
        ("not an object", "must be an object"),
    ],
)
def test_validate_rejects_malformed_nested_fields(spec, message, expect_error):
    # A ValueError is what the server turns into a 422; these used to raise TypeError / AttributeError (a 500).
    with expect_error(ValueError, message):
        validate_questions({"q": spec})


def test_validate_keeps_inference_and_structured_content():
    validate_questions(
        {
            "choice": {"instructions": {"rule": "pick one"}, "criteria": {"a": {"detail": 1}, "b": None}},
            "score": {"instructions": ["rate", "it"], "criteria": ["low", None, "high"]},
            "noul": {"instructions": "x", "criteria": {"true": {"why": "wet"}}},
        }
    )
