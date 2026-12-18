# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU-only adapter, parser and scheduling metadata checks. Run as a module."""

import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from ..tt.generator_vllm import VOCAB, Inkling2ForCausalLM
from .launch import ARCH, CHECKPOINT, metadata
from .standin import RandomGenerator


class CPUProjection(RandomGenerator):
    def __init__(self):
        rng = torch.Generator().manual_seed(1337)
        self.embeddings = torch.randn(1024, 8, generator=rng)
        self.weight = torch.randn(32, 128, generator=rng) * 0.25

    def _project(self, features):
        return features @ self.weight


def check_paging():
    runner = Inkling2ForCausalLM(CPUProjection())
    cache = runner.allocate_kv_cache((20, 2, 128, 128), torch.bfloat16, 48)
    table = torch.tensor([[3, 9], [11, 6]])
    prompt = torch.arange(2 * 134).view(2, -1)

    def prefill(tokens, starts, ends, pages):
        return runner.prefill_forward(
            tokens=tokens, start_pos=starts, prompt_lens=ends, page_table=pages, kv_cache=cache
        )

    full = prefill(prompt, [0, 0], [134, 130], table)
    assert full.shape == (2, 1, VOCAB)
    # Reverse batch, reuse a shared 128-token prefix. Unaligned starts must
    # read prior state from the table even if the cached tokens are absent.
    replay = prompt.flip(0).clone()
    replay[:, :128] = 0
    reversed_table = table.flip(0)
    recovered = prefill(replay, [128, 133], [130, 134], reversed_table)
    torch.testing.assert_close(recovered, full.flip(0))
    # Remove the prefix and check that a missing history is observable.
    control = prefill(replay[:1], [0], [130], torch.tensor([[4, 5]]))
    assert not torch.equal(control, recovered[:1])
    before = cache.clone()
    result = runner.decode_forward(
        tokens=prompt[:, 129:130].flip(0),
        start_pos=torch.tensor([129, -1]),
        page_table=reversed_table,
        slot_remap=[1, 0],
        kv_cache=cache,
        read_from_device=False,
    )
    torch.testing.assert_close(result[:1], recovered[:1])
    torch.testing.assert_close(cache, before)


def check_frontend():
    os.environ.update(VLLM_PLUGINS="none", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    from vllm.config import ModelConfig
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.parser.inkling import InklingParser
    from vllm.tokenizers import get_tokenizer
    from vllm.transformers_utils.config import get_config

    with tempfile.TemporaryDirectory() as tmp:
        dest = str(metadata(CHECKPOINT, Path(tmp), False))
        cfg = get_config(dest, trust_remote_code=False)
        assert cfg.architectures == [ARCH] and cfg.num_hidden_layers == 48 and cfg.vocab_size == VOCAB
        model = SimpleNamespace(hf_text_config=cfg)
        assert ModelConfig.get_sliding_window(model) == cfg.sliding_window_size == 1024
        assert cfg.local_layer_ids == [i for i in range(48) if i % 6 != 5]
        tok = get_tokenizer(dest)
        assert len(tok) == VOCAB and tok.eos_token_id == cfg.eos_token_id
        messages = [dict(role="user", content="What time is it?")]
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, reasoning_effort="none")
        assert prompt.endswith("What time is it?<|end_message|>") and "Thinking effort level: 0<" in prompt
        tools = [dict(type="function", function=dict(name="clock", parameters={"type": "object"}))]
        template = (Path(dest) / "visible.jinja").read_text()

        def render(template=None, **options):
            return tok.apply_chat_template(
                messages,
                chat_template=template,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort="none",
                **options,
            )

        assert render(template) == render(template, enable_thinking=True) == prompt
        assert render(template, enable_thinking=False) == prompt + "<|message_model|><|content_text|>"
        assert render(template, enable_thinking=False, tools=tools) == render(tools=tools)
        req = ChatCompletionRequest(model="test", messages=messages, tools=tools)
        answer = (
            "<|message_model|><|content_thinking|>check<|end_message|>"
            "<|message_model|>clock<|content_invoke_tool_json|>"
            '{"name":"clock","args":{"zone":"UTC"}}<|end_message|><|content_model_end_sampling|>'
        )
        reasoning, content, calls = InklingParser(tok, tools=req.tools).parse(answer, req, True, tok.encode(answer))
        assert reasoning == "check" and not content and calls[0].name == "clock"
        assert json.loads(calls[0].arguments) == {"zone": "UTC"}


if __name__ == "__main__":
    check_paging()
    check_frontend()
    print("Paging, tokenizer, template and tool parser passed")
