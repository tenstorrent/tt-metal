# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only exact controls for the optional rendered-chat tokenizer cache."""

import inspect
import json
import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from unittest.mock import patch


def check(reference, cached):
    from . import prompt_tokenizer

    defaults = dict(
        tokenize=True,
        return_dict=False,
        chat_template=reference.chat_template,
        enable_thinking=True,
        truncate_history_thinking=False,
        add_generation_prompt=True,
        continue_final_message=False,
    )

    def exact(chat, **options):
        opts = dict(defaults, **options)
        try:
            expected = reference.apply_chat_template(conversation=chat, **opts)
        except TypeError as error:
            # HF supplies truncation, length and special-token handling
            # internally. A duplicate tokenizer_kwarg must still be rejected.
            assert "multiple values for keyword argument" in str(error)
            try:
                cached.apply_chat_template(conversation=chat, **opts)
            except TypeError as actual:
                assert str(actual).split(" got ")[-1] == str(error).split(" got ")[-1]
                return None
            raise AssertionError("A duplicate argument unexpectedly succeeded") from error
        got = cached.apply_chat_template(conversation=chat, **opts)
        assert got == expected
        return got

    def info():
        return cached.cascade_cache_info()

    assert inspect.signature(cached.apply_chat_template) == inspect.signature(reference.apply_chat_template)
    first = [dict(role="user", content="First   \n\u00a0 café 道 🏔\\<think>\t<|im_start|>")]
    reply = [dict(role="assistant", reasoning_content="x", content="y"), dict(role="user", content="続 😸")]
    parent = exact(first)
    assert parent[-1] == 12
    parent[0] += 1
    exact(first + reply)
    assert info()["hits"] == 1
    fresh = [dict(role="user", content="A different question")]
    exact(fresh)
    assert info()["hits"] == 1
    for option in (
        dict(truncation=True, max_length=8),
        dict(tokenizer_kwargs={"truncation": True, "max_length": 9}),
        dict(add_special_tokens=False),
        dict(add_special_tokens=True),
        dict(add_generation_prompt=False),
        dict(tokenize=False),
        dict(enable_thinking=False),
        dict(truncate_history_thinking=True),
        dict(chat_template="{{ messages[0].content }}"),
    ):
        before = info()
        exact(first + reply, **option)
        assert info() == before
    tools = [dict(type="function", function=dict(name="example", parameters=dict(type="object", properties={})))]
    changed = [dict(type="function", function=dict(name="other", parameters=dict(type="object", properties={})))]
    before = info()
    exact(first, tools=tools)
    exact(first, tools=changed)
    assert info()["hits"] == before["hits"]
    exact(first + reply, tools=changed)
    assert info()["hits"] == before["hits"] + 1

    prior = cached.model_max_length
    cached.model_max_length = prior - 1
    before = info()
    exact(first + reply, tools=changed)
    assert info() == before
    cached.model_max_length = prior

    for i in range(17):
        exact([dict(role="user", content=f"replacement {i}")])
    assert info()["entries"] == 16
    before = info()
    exact(first)
    assert info()["hits"] == before["hits"]
    with patch.object(prompt_tokenizer, "monotonic", return_value=1e11):
        exact(first)
        assert info()["entries"] == 1 and info()["hits"] == before["hits"]

    expected = reference.apply_chat_template(first + reply, **defaults)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: cached.apply_chat_template(first + reply, **defaults), range(12)))
    assert all(r == expected for r in results)
    results[0][0] += 1
    assert results[1] == expected
    restored = pickle.loads(pickle.dumps(cached))
    assert restored.cascade_cache_info()["entries"] == 0
    assert restored.apply_chat_template(first + reply, **defaults) == expected
    before = restored.cascade_cache_info()
    restored.add_tokens(["<cascade-test-only>"])
    assert restored.apply_chat_template(first + reply, **defaults) == expected
    assert restored.cascade_cache_info() == before
    print("Exact marker, whitespace, tools, flags, settings, expiration, concurrency and isolation checks passed")


def check_renderer(reference, cached, checkpoint):
    from vllm.config import ModelConfig
    from vllm.renderers.hf import safe_apply_chat_template

    config = ModelConfig(model=str(checkpoint), tokenizer_mode="cascade", trust_remote_code=True, dtype="bfloat16")
    assert config.tokenizer_mode == "cascade"
    conversation = [dict(role="user", content="Check BPE boundaries in our existing chat template.")]
    before = cached.cascade_cache_info()
    for _ in range(2):
        options = dict(
            add_generation_prompt=True, enable_thinking=True, truncate_history_thinking=False, return_dict=False
        )
        expected = safe_apply_chat_template(config, reference, conversation, **options)
        actual = safe_apply_chat_template(config, cached, conversation, **options)
        assert expected == actual
    assert cached.cascade_cache_info()["hits"] == before["hits"] + 1
    print("Original renderer, registered tokenizer and request options passed")


def swe(reference, cached, source):
    from .replay import messages

    cases = []
    for line in source.read_text().splitlines():
        row = json.loads(line)
        if row["task"] != "probe":
            request = row["request"]
            options = dict(
                conversation=messages(request["messages"]),
                tools=request["tools"],
                tokenize=True,
                return_dict=False,
                chat_template=reference.chat_template,
                add_generation_prompt=True,
                enable_thinking=True,
                truncate_history_thinking=False,
            )
            cases.append(options)
    start = perf_counter()
    baseline = [reference.apply_chat_template(**case) for case in cases]
    middle = perf_counter()
    trial = [cached.apply_chat_template(**case) for case in cases]
    end = perf_counter()
    assert baseline == trial
    print(
        len(cases),
        "exact chats, baseline and cached seconds",
        middle - start,
        end - middle,
        cached.cascade_cache_info(),
    )


def main():
    sys.modules["ttnn"] = None
    sys.modules["tt_metal"] = None
    os.environ.update(VLLM_PLUGINS="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")

    import vllm.platforms
    from vllm.platforms.cpu import CpuPlatform

    vllm.platforms.current_platform = CpuPlatform()
    from vllm.tokenizers.registry import get_tokenizer

    from . import cached_server

    registry = cached_server.RENDERER_REGISTRY
    assert registry.load_renderer_cls("cascade") is registry.load_renderer_cls("hf")
    checkpoint = Path(os.environ.get("TT_METAL_HOME") or Path(__file__).resolve().parents[4]).parent / (
        "hf/hub/models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B/snapshots/382ac0c782af4bf77e1648df08cbfd219b99dcf1"
    )
    reference = get_tokenizer(checkpoint, tokenizer_mode="hf", trust_remote_code=True)
    cached = get_tokenizer(checkpoint, tokenizer_mode="cascade", trust_remote_code=True)
    check(reference, cached)
    check_renderer(reference, cached, checkpoint)
    if len(sys.argv) > 1:
        swe(reference, cached, Path(sys.argv[1]))


if __name__ == "__main__":
    main()
