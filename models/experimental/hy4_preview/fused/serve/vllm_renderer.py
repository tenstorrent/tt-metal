# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The host's incremental tokenising (``prompt.py`` ``PromptEncoder``) inside vLLM's API server:

    vllm serve ... --tokenizer-mode hy4_incremental

vLLM renders a chat with the checkpoint's template and tokenises the WHOLE text of every request (about 2 us a token:
190 ms at the 94K tokens of the AgentX median, on the request's way to its first token). A prompt is 97 % the previous
prompt of its conversation, and ``PromptEncoder.encode`` tokenises only what follows the last turn start inside the
text the two share (server.py's host path: 3 ms of lookup and the new turns). ``Hy4IncrementalRenderer`` is vLLM's
own ``HfRenderer`` (its template handling, its message parsing, its parameters, its tokenizer object for everything
else) with ONE method replaced: the tokenising of a rendered text goes through a PromptEncoder when the call is the
plain one (no special tokens added, no offsets wanted, and the ids within the truncation the call asks for); every
other call is the base class's. The ids are the tokenizer's own for the same text (``tests/test_prompt.py`` on consecutive turns
captured from the AgentX client; ``tests/test_vllm_renderer.py`` through this class).

Beside it, ``prime_with_the_prompts_end``: vLLM's stream detokenizer decodes the whole prompt before a request's first
text (0.5 us a prompt token); it is given the prompt's last tokens instead.

The mode is registered with vLLM's two registries when this module is imported (``register``); the model class's
module imports it, and vLLM imports that module, in the API server's process, when it resolves the model class: before
it builds its renderer. No ttnn here, and nothing of vLLM at import.
"""

from __future__ import annotations

import os

MODE = "hy4_incremental"
MIN_CHARS = 2048  # below this the whole tokenisation costs less than the lookup
PRIME_TOKENS = 16  # prompt tokens a stream's detokenizer is primed with (see prime_with_the_prompts_end)


def register() -> bool:
    """``--tokenizer-mode hy4_incremental``: the checkpoint's tokenizer as vLLM loads it for mode "hf", and this
    module's renderer. False where vLLM is not installed (host tests of the serving loop)."""
    try:
        from vllm.renderers.registry import RENDERER_REGISTRY
        from vllm.tokenizers.registry import TokenizerRegistry
    except Exception:  # (no vLLM: nothing to register with)
        return False
    if MODE not in TokenizerRegistry.tokenizers:
        TokenizerRegistry.register(MODE, "vllm.tokenizers.hf", "CachedHfTokenizer")
    if MODE not in RENDERER_REGISTRY.renderers:
        RENDERER_REGISTRY.register(MODE, __name__, "Hy4IncrementalRenderer")
    prime_with_the_prompts_end()
    return True


def prime_with_the_prompts_end(keep: int = PRIME_TOKENS) -> bool:
    """vLLM's stream detokenizer (``FastIncrementalDetokenizer``) hands the tokenizers library's DecodeStream the
    WHOLE prompt as its prefix, and the stream's first step decodes that prefix: 0.5 us a prompt token between the
    model's first token and the client's first text (60 ms behind a 120K-token prompt; measured through vllm serve:
    goal50/vllm2/front_time.py). The prefix is there so that the first output token is decoded in its context. This
    checkpoint's decoder is ByteLevel: a token's text depends on the tokens before it only through a character whose
    bytes are split between tokens, so the prompt's last ``keep`` tokens are context enough (server.py's own
    detokenizer starts with none). Here the detokenizer is given a view of the request with only those: the text of
    every stream is the same (tests/test_vllm_renderer.py), the first chunk no longer waits for the prompt's decode.
    Called by ``register``; once a process. False where vLLM is not installed."""
    try:
        from vllm.v1.engine import detokenizer as D
    except Exception:
        return False
    original = D.FastIncrementalDetokenizer.__init__
    if getattr(original, "hy4_prime_tokens", None) is not None:
        return True

    def __init__(self, tokenizer, request):
        ids = request.prompt_token_ids
        if ids is not None and len(ids) > keep:
            from types import SimpleNamespace

            # (what the detokenizer's constructors read of a request, and nothing else)
            request = SimpleNamespace(
                request_id=request.request_id, sampling_params=request.sampling_params, prompt_token_ids=list(ids[-keep:])
            )
        original(self, tokenizer, request)

    __init__.hy4_prime_tokens = keep
    __init__.hy4_original = original
    D.FastIncrementalDetokenizer.__init__ = __init__
    return True


def _renderer_class():
    from vllm.renderers.hf import HfRenderer

    class Hy4IncrementalRenderer(HfRenderer):
        def __init__(self, config, tokenizer):
            from models.experimental.hy4_preview.fused.serve.prompt import PromptEncoder

            model_dir = os.environ.get("HY4_HF_MODEL") or str(config.model_config.model)
            # (before the base class binds the tokenising method to its worker pool)
            self.hy4_encoder = PromptEncoder(model_dir, incremental=True)
            self.hy4_calls = {"incremental": 0, "base": 0}
            super().__init__(config, tokenizer)

        def _tokenize_prompt(self, prompt, params):
            text = prompt.get("prompt")
            kwargs = params.get_encode_kwargs()
            plain = (
                isinstance(text, str)
                and len(text) >= MIN_CHARS
                and not kwargs.get("add_special_tokens", True)
                and not self._wants_offsets(prompt, params)
            )
            if plain:
                ids = self.hy4_encoder.encode(text).ids
                # (a truncation the tokenizer would have applied: the base class does it, as it always did)
                limit = kwargs.get("max_length") if kwargs.get("truncation") else None
                if limit is None or len(ids) <= limit:
                    self.hy4_calls["incremental"] += 1
                    return self._build_tokens_prompt(ids.tolist(), prompt, offset_mapping=None)
            self.hy4_calls["base"] += 1
            return super()._tokenize_prompt(prompt, params)

    return Hy4IncrementalRenderer


def __getattr__(name):  # (the class exists once vLLM asks for it: this module imports without vLLM)
    if name == "Hy4IncrementalRenderer":
        cls = _renderer_class()
        globals()[name] = cls
        return cls
    raise AttributeError(name)
