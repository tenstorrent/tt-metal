# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of the pinned vLLM online chat and deferred tokenization path."""

import asyncio
import json
import pickle
from time import perf_counter


async def check_online(checkpoint, source=None):
    import msgspec
    from vllm.config import DeviceConfig, ModelConfig, VllmConfig
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.renderers.online_renderer import OnlineRenderer
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import get_tokenizer

    from ..evals.relay import read_replay

    def make(mode):
        model = ModelConfig(model=str(checkpoint), tokenizer_mode=mode, dtype="bfloat16", trust_remote_code=True)
        config = VllmConfig(model_config=model, device_config=DeviceConfig(device="cpu"))
        tokenizer = get_tokenizer(checkpoint, tokenizer_mode=mode, trust_remote_code=True)
        renderer = RENDERER_REGISTRY.load_renderer(mode, config, tokenizer)
        return OnlineRenderer(
            model, renderer, request_logger=None, chat_template=None, chat_template_content_format="auto"
        )

    async def render(online, payload):
        req = ChatCompletionRequest.model_validate(payload)
        conversation, (prompt,) = await online.preprocess_chat(
            req,
            req.messages,
            None,
            "auto",
            dict(enable_thinking=True, truncate_history_thinking=False),
            [tool.model_dump() for tool in req.tools] if req.tools else None,
        )
        prompt.pop("arrival_time")
        msgspec.msgpack.encode(prompt)
        return conversation, prompt

    control, trial = make("hf"), make("cascade_chat")
    try:
        cache = trial.renderer.get_tokenizer()
        chat = dict(
            model="nemotron-cascade-3", messages=[dict(role="user", content="a \\<think>\u00a0😸")], max_tokens=8
        )
        expected = await render(control, chat)
        for _ in range(2):
            actual = await render(trial, chat)
            assert actual == expected
        assert cache.cascade_cache_info()["hits"] == 1
        assert pickle.loads(pickle.dumps(cache)).cascade_cache_info()["entries"] == 0
        before = cache.cascade_cache_info()
        for extra in (
            dict(chat_template_kwargs={"enable_thinking": False}),
            dict(add_special_tokens=True),
            dict(truncate_prompt_tokens=8),
            dict(truncate_prompt_tokens=8, truncation_side="left"),
            dict(return_token_offsets=True, return_token_ids=True),
            dict(add_generation_prompt=False),
            dict(chat_template="{{ messages[0].content }}<think>"),
        ):
            request = dict(chat, **extra)
            assert await render(trial, request) == await render(control, request)
            assert cache.cascade_cache_info() == before
        raw = expected[1]["prompt"]
        request = ChatCompletionRequest.model_validate(chat)
        tok_params = request.build_tok_params(trial.model_config)
        raw_output = await trial.renderer.tokenize_prompt_async(dict(prompt=raw), tok_params)
        assert raw_output["prompt_token_ids"] == expected[1]["prompt_token_ids"]
        assert cache.cascade_cache_info() == before
        mixed = [dict(chat, cache_salt=f"request-{i}") for i in range(16)]
        controls = await asyncio.gather(*[render(control, row) for row in mixed])
        outputs = await asyncio.gather(*[render(trial, row) for row in mixed])
        assert outputs == controls
        assert cache.cascade_cache_info()["hits"] == before["hits"] + 16
        print("Async chat, raw prompt, truncation, token offsets, thinking switch and 16 simultaneous requests passed")
        if source:
            if any("prompt_suffix_ids" in json.loads(line) for line in source.read_text().splitlines()):
                elapsed = 0
                count = 0
                for row, ids, _ in read_replay(source):
                    start = perf_counter()
                    _, result = await render(trial, row["request"])
                    elapsed += perf_counter() - start
                    assert result["prompt_token_ids"] == ids
                    count += len(ids)
                print("Online captured IDs", count, elapsed, "seconds", cache.cascade_cache_info())
    finally:
        trial.renderer.shutdown()
        control.renderer.shutdown()
