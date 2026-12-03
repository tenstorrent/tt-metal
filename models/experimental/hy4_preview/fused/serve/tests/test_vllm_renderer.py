# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""serve/vllm_renderer.py: vLLM's renderer with the host's incremental tokenising (``--tokenizer-mode
hy4_incremental``). Needs vLLM and the checkpoint's tokenizer files (HY4_HF_MODEL); skipped without them. No device.

The ids of ``Hy4IncrementalRenderer._tokenize_prompt`` against vLLM's own ``HfRenderer._tokenize_prompt`` (the
tokenizer called on the whole text) for the consecutive turns of conversations: captured AgentX request bodies where
they are on this host (serve_runs/capture1/bodies), and a made-up conversation everywhere. A turn is tokenised from
the stored turn before it; the ids must be equal turn by turn, whatever was reused."""

from __future__ import annotations

import glob
import json
import os
import time
from types import SimpleNamespace

import pytest

MODEL = os.environ.get("HY4_HF_MODEL", "/path/to/Hy4-preview")
BODIES = os.environ.get("HY4_AGENTX_BODIES", "generated/hy4_preview/serve_runs/capture1/bodies")

pytest.importorskip("vllm")
if not os.path.isfile(os.path.join(MODEL, "tokenizer.json")):
    pytest.skip(f"no tokenizer in {MODEL}", allow_module_level=True)


@pytest.fixture(scope="module")
def renderers():
    """(the incremental renderer, vLLM's own) over one tokenizer object, built without a vLLM configuration: only
    what ``_tokenize_prompt`` reads."""
    from vllm.renderers.hf import HfRenderer
    from vllm.tokenizers.hf import CachedHfTokenizer

    from models.experimental.hy4_preview.fused.serve import vllm_renderer as VR
    from models.experimental.hy4_preview.fused.serve.prompt import PromptEncoder

    assert VR.register()
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry

    cls = RENDERER_REGISTRY.load_renderer_cls(VR.MODE)
    assert cls is VR.Hy4IncrementalRenderer and issubclass(cls, HfRenderer)
    assert TokenizerRegistry.load_tokenizer_cls(VR.MODE) is CachedHfTokenizer
    tokenizer = CachedHfTokenizer.from_pretrained(MODEL)

    def bare(kind):
        r = kind.__new__(kind)
        r.tokenizer = tokenizer
        r.model_config = SimpleNamespace()
        return r

    ours, theirs = bare(cls), bare(HfRenderer)
    ours.hy4_encoder = PromptEncoder(MODEL, incremental=True)
    ours.hy4_calls = {"incremental": 0, "base": 0}
    return ours, theirs


def params(**kw):
    from vllm.renderers.params import TokenizeParams

    return TokenizeParams(**{**dict(max_total_tokens=None, add_special_tokens=False), **kw})


def conversations():
    """[(name, [rendered text of every consecutive turn])]."""
    from models.experimental.hy4_preview.fused.serve.prompt import PromptEncoder

    enc = PromptEncoder(MODEL, incremental=False)
    made = [{"role": "system", "content": "You are a careful assistant. " * 40}]
    turns = []
    for k in range(6):
        made.append(
            {
                "role": "user",
                "content": f"Question {k}: " + "explain the tide tables of a harbour in detail. " * (60 + 25 * k),
            }
        )
        turns.append(enc.render({"messages": list(made)}))
        made.append(
            {
                "role": "assistant",
                "content": f"Answer {k}: " + "the tide follows the moon and the shape of the coast. " * (30 + 10 * k),
            }
        )
    out = [("made up", turns)]
    by_head = {}
    for path in sorted(glob.glob(f"{BODIES}/*.json"))[:400]:
        if os.path.getsize(path) > 600_000:
            continue
        body = json.load(open(path))
        m = body["messages"]
        by_head.setdefault(str(m[0]["content"])[:40] + str(m[1]["content"] if len(m) > 1 else "")[:40], []).append(body)
    for head, bodies in sorted(by_head.items(), key=lambda kv: -len(kv[1]))[:3]:
        bodies.sort(key=lambda b: len(b["messages"]))
        out.append((f"AgentX {len(bodies)} turns", [enc.render(b) for b in bodies[:8]]))
    return out


def test_the_ids_are_the_tokenizers_own_turn_by_turn(renderers):
    ours, theirs = renderers
    p = params()
    report = []
    for name, turns in conversations():
        t_inc = t_whole = 0.0
        reused0 = ours.hy4_encoder.stats["reused_tokens"]
        for text in turns:
            t0 = time.perf_counter()
            got = ours._tokenize_prompt({"prompt": text}, p)
            t1 = time.perf_counter()
            want = theirs._tokenize_prompt({"prompt": text}, p)
            t2 = time.perf_counter()
            t_inc, t_whole = t_inc + t1 - t0, t_whole + t2 - t1
            assert got["prompt_token_ids"] == want["prompt_token_ids"], f"{name}: the ids differ"
            assert got.get("prompt") == want.get("prompt")
        n = len(want["prompt_token_ids"])
        report.append(f"{name}: {len(turns)} turns, the last {n} tokens; incremental {1e3 * t_inc / len(turns):.1f} ms a turn, whole "
                      f"{1e3 * t_whole / len(turns):.1f} ms; reused {ours.hy4_encoder.stats['reused_tokens'] - reused0} tokens")  # fmt: skip
    assert ours.hy4_calls["base"] == 0 and ours.hy4_encoder.stats["incremental"] >= 5
    print("\nHY4_RENDER " + "\nHY4_RENDER ".join(report))


def test_every_other_call_is_vllms_own(renderers):
    ours, theirs = renderers
    text = "The harbour's tide table lists high and low water for every day of the month. " * 200
    before = dict(ours.hy4_calls)
    # special tokens asked for, a short text, and a truncation that cuts: the base class's result, through it
    for prompt, p in (
        ({"prompt": text}, params(add_special_tokens=True)),
        ({"prompt": "short"}, params()),
        ({"prompt": text}, params(truncate_prompt_tokens=64, max_total_tokens=4096)),
    ):
        assert ours._tokenize_prompt(dict(prompt), p) == theirs._tokenize_prompt(dict(prompt), p)
    assert ours.hy4_calls["base"] - before["base"] == 3
    # a limit the text stays within is the incremental path, and the same ids
    p = params(max_total_tokens=1 << 20)
    assert ours._tokenize_prompt({"prompt": text}, p) == theirs._tokenize_prompt({"prompt": text}, p)
    assert ours.hy4_calls["incremental"] - before["incremental"] == 1


def test_a_stream_primed_with_the_prompts_end_reads_the_same(renderers):
    """vLLM's stream detokenizer primed with the prompt's last tokens (vllm_renderer.prime_with_the_prompts_end)
    against the same class primed with the whole prompt, as vLLM builds it: the same text piece for every output
    token, for outputs that begin inside a multi-byte character, with special tokens, and behind real prompts; and
    the first piece no longer costs the prompt's decode."""
    import numpy as np
    from vllm.sampling_params import SamplingParams
    from vllm.v1.engine import detokenizer as D

    from models.experimental.hy4_preview.fused.serve import vllm_renderer as VR

    ours, _ = renderers
    tokenizer = ours.tokenizer
    assert VR.prime_with_the_prompts_end() and D.FastIncrementalDetokenizer.__init__.hy4_prime_tokens == VR.PRIME_TOKENS
    trimmed, whole = D.FastIncrementalDetokenizer.__init__, D.FastIncrementalDetokenizer.__init__.hy4_original
    enc = ours.hy4_encoder
    rng = np.random.default_rng(5)
    texts = ["The tide table of the harbour: 潮汐表は毎日の満潮と干潮を示す。 Ünïcödé, emoji 🌊🌙, and numbers 1234567.",
             "def tide(t):\n    return 2.1 * math.sin(t / 12.42 * 2 * math.pi)  # metres\n"]  # fmt: skip
    outputs = [enc.encode_whole(t).tolist() for t in texts]
    outputs.append(outputs[0][3:40])  # (begins inside the text: a split character is possible)
    outputs.append(
        [enc.tokenizer.token_to_id("<think:opensource>")]
        + outputs[1][:20]
        + [enc.tokenizer.token_to_id("</think:opensource>")]
        + outputs[0][:30]
    )
    outputs.append([int(t) for t in rng.integers(1000, 110000, 300)])
    prompts = [turns[-1] for _, turns in conversations()]
    cost = []
    for prompt_text in prompts:
        prompt_ids = enc.encode_whole(prompt_text).tolist()
        for skip in (True, False):
            for out in outputs:
                request = SimpleNamespace(
                    request_id="r",
                    sampling_params=SamplingParams(max_tokens=8, skip_special_tokens=skip),
                    prompt_token_ids=prompt_ids,
                )
                pieces = []
                for init in (trimmed, whole):
                    d = D.FastIncrementalDetokenizer.__new__(D.FastIncrementalDetokenizer)
                    init(d, tokenizer, request)
                    t0 = time.perf_counter()
                    first = d.decode_next(out[0])
                    t1 = time.perf_counter()
                    pieces.append([first] + [d.decode_next(t) for t in out[1:]])
                    cost.append((init is trimmed, len(prompt_ids), t1 - t0))
                assert pieces[0] == pieces[1], (len(prompt_ids), skip, out[:6])
    n = max(c[1] for c in cost)
    first = lambda own: 1e3 * max(t for o, m, t in cost if o == own and m == n)
    print(
        f"\nHY4_RENDER the first piece behind a {n}-token prompt: primed with the last {VR.PRIME_TOKENS} tokens {first(True):.2f} ms, with the whole prompt {first(False):.1f} ms"
    )
    assert first(True) < first(False)
