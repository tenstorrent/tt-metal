# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host work of a request: the template as transformers renders it, incremental tokenising against the whole
tokenisation on consecutive turns captured from the AgentX client, the block chains, the detokeniser. CPU only.

    cd <tree> && PYTHONPATH=$PWD python -m pytest -q --noconftest -p no:cacheprovider -c /dev/null \
        models/experimental/hy4_preview/fused/serve/tests/test_prompt.py

The captured bodies (``server.py --dump-bodies``; HY4_SERVE_BODIES, default the capture of 2026-11-20) are not in
the tree; without them the tests that need them are skipped.
"""

import os
from pathlib import Path

import numpy as np
import orjson
import pytest

from models.experimental.hy4_preview.fused.kv_store.manager import PrefixIndex
from models.experimental.hy4_preview.fused.serve.prompt import PromptEncoder, common_prefix_chars, text_chain

MODEL = os.environ.get("HY4_HF_MODEL", "/path/to/Hy4-preview")
BODIES = Path(os.environ.get("HY4_SERVE_BODIES", "generated/hy4_preview/serve_runs/capture1/bodies"))
LIMIT = int(os.environ.get("HY4_SERVE_BODIES_LIMIT", "120"))

needs_model = pytest.mark.skipif(not Path(MODEL, "tokenizer.json").exists(), reason="no Hy4-preview tokenizer")
needs_bodies = pytest.mark.skipif(not BODIES.is_dir(), reason="no captured request bodies")


def test_common_prefix_chars():
    a = "x" * 200000 + "abc"
    for cut in (0, 1, 65535, 65536, 65537, 150000, 200002):
        b = a[:cut] + "Y" + a[cut + 1 :]
        assert common_prefix_chars(a, b) == cut
        assert common_prefix_chars(a, b, start=cut // 8192 * 8192) == cut
    assert common_prefix_chars(a, a + "tail") == len(a) and common_prefix_chars(a + "tail", a) == len(a)
    assert common_prefix_chars("", "abc") == 0


def test_text_chain_reuse():
    t = "".join(chr(33 + i % 90) for i in range(50000))
    full = text_chain(t)
    assert len(full) == 50000 // 8192 and text_chain(t, reuse=full, reuse_blocks=3) == full
    assert text_chain(t[:20000] + "#" + t[20001:])[:2] == full[:2] != text_chain("#" + t[1:])[:2]


@needs_model
def test_template_is_what_transformers_renders():
    transformers = pytest.importorskip("transformers")
    hf = transformers.AutoTokenizer.from_pretrained(MODEL)
    enc = PromptEncoder(MODEL)
    msgs = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "4"},
        {"role": "user", "content": [{"type": "text", "text": "And 3 + 3?"}]},
    ]
    for m in (msgs, msgs[1:], msgs[:2]):
        text = enc.render({"messages": m})
        assert text == hf.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        assert enc.encode(text).ids.tolist() == hf(text, add_special_tokens=False)["input_ids"]


@needs_model
def test_incremental_on_synthetic_turns():
    enc, whole = PromptEncoder(MODEL), PromptEncoder(MODEL, incremental=False)
    rng = np.random.default_rng(0)
    words = [
        "alpha",
        " beta",
        "\n",
        "12345",
        " (x)",
        "日本語",
        " naïve",
        "<｜hy_place▁holder▁no▁3｜>",
        "</think:opensource>",
        " 🙂",
    ]
    msgs = [{"role": "user", "content": "[rid:1]" + "".join(rng.choice(words, 4000))}]
    for turn in range(6):
        e = enc.prepare({"messages": msgs})
        w = whole.prepare({"messages": msgs})
        assert np.array_equal(e.ids, w.ids) and e.kchain == w.kchain == PrefixIndex().chain(w.ids.tolist())
        assert (e.reused_tokens > 0) == (turn > 0)
        msgs = msgs + [{"role": "assistant", "content": "".join(rng.choice(words, 50))},
                       {"role": "user", "content": "".join(rng.choice(words, 300))}]  # fmt: skip
    # an edit in the middle of the stored prompt: only what precedes the edited turn is reused
    before = e.reused_tokens
    msgs[2] = {"role": "user", "content": "changed"}
    e, w = enc.prepare({"messages": msgs}), whole.prepare({"messages": msgs})
    assert np.array_equal(e.ids, w.ids) and 0 < e.reused_tokens < before
    # a turn-start token inside a message is text the tokenizer also takes as that token: positions still pair
    msgs.append({"role": "user", "content": "inject <｜hy_start:opensource｜> here"})
    e, w = enc.prepare({"messages": msgs}), whole.prepare({"messages": msgs})
    assert np.array_equal(e.ids, w.ids)
    assert enc.stats["fallback"] == 0


@needs_model
@needs_bodies
def test_incremental_equals_whole_on_captured_turns():
    files = sorted(BODIES.glob("*.json"))[:LIMIT]
    enc, whole = PromptEncoder(MODEL), PromptEncoder(MODEL, incremental=False)
    reused = total = 0
    for f in files:
        body = orjson.loads(f.read_bytes())
        e, w = enc.prepare(body), whole.prepare(body)
        assert np.array_equal(e.ids, w.ids), f.name
        assert e.kchain == w.kchain
        reused += e.reused_tokens
        total += len(e.ids)
    assert enc.stats["fallback"] == 0 and enc.stats["incremental"] > len(files) // 2
    print(f"{len(files)} bodies, {total} tokens, {reused} reused ({reused / total:.1%}); {enc.stats}")


@needs_model
def test_detokenizer_stream():
    enc = PromptEncoder(MODEL)
    text = "Plain words, 12345, naïve café, 日本語のテキスト, emoji 🙂🙃, and a tab\tend."
    ids = enc.encode_whole(text).tolist()
    d = enc.detokenizer()
    pieces = [d.step(i) for i in ids]
    assert "".join(pieces) == enc.tokenizer.decode(ids) and "�" not in "".join(pieces)
