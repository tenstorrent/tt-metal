# SPDX-License-Identifier: Apache-2.0
"""NemoChonk-local bridge for vLLM 0.32.0 and the installed mistral-common."""

import inspect
from functools import wraps


def patch_parser(parser, chat_request, factory):
    """Keep Mistral extraction for unconstrained chats without forcing a grammar sampler."""
    if getattr(parser.adjust_request, "_nemochonk", False):
        return
    adjust = parser.adjust_request
    render = factory.get_lark_from_jinja
    force = inspect.signature(render).parameters.get("force_tool_names")
    if force and force.default is inspect.Parameter.empty:

        @wraps(render)
        def with_names(
            self, template, mode, tools, json_schema, parallel_tool_calls, json_only, force_tool_names=False
        ):
            # New mistral-common moved named choices into its higher-level
            # request helper. Resolve the same one-tool list here.
            if hasattr(mode, "function"):
                tools = [t for t in tools or () if t.function.name == mode.function.name]
                if not tools:
                    raise ValueError("Named tool choice is missing from the request")
                mode, force_tool_names = "required", True
            return render(self, template, mode, tools, json_schema, parallel_tool_calls, json_only, force_tool_names)

        factory.get_lark_from_jinja = with_names

    @wraps(adjust)
    def adjusted(self, request):
        if isinstance(request, chat_request) and unconstrained(request):
            if request.tools and request.tool_choice != "none":
                request.skip_special_tokens = False
            return request
        return adjust(self, request)

    adjusted._nemochonk = True
    parser.adjust_request = adjusted


def unconstrained(request):
    return (
        request.structured_outputs is None
        and (request.response_format is None or request.response_format.type == "text")
        and request.tool_choice in (None, "none", "auto")
        and not any(getattr(t.function, "strict", False) for t in request.tools or ())
        and not (request.tools and (not request.parallel_tool_calls or request.tool_choice == "none"))
    )


def cache_drop_info(engine, mistral_config, tokenizer_type):
    """Reuse only the fixed token map and immutable lexer shape of the pinned Mistral parser."""
    build = engine._build_drop_info
    if getattr(build, "_nemochonk", False):
        return
    cached = None

    @wraps(build)
    def lookup(config, tokenizer):
        nonlocal cached
        if config is not mistral_config or not isinstance(tokenizer, tokenizer_type):
            return build(config, tokenizer)
        # The pinned tokenizer has fixed special strings and IDs. Replacing the
        # tokenizer must cause a miss even when its underlying model is the same.
        entry = cached
        if entry is None or entry[0] is not tokenizer:
            entry = tokenizer, build(config, tokenizer)
            cached = entry
        return entry[1]

    lookup._nemochonk = True
    engine._build_drop_info = lookup


def preserve_tekken_bytes(tokenizer_type, convert):
    """Use vLLM's Tekken byte fallback even when retaining tool delimiters."""
    original = tokenizer_type.convert_ids_to_tokens
    if getattr(original, "_nemochonk", False):
        return

    @wraps(original)
    def pieces(self, ids, skip_special_tokens=False):
        # The pinned non-skipping branch decodes each id independently.
        # Keep the bytes until the incremental decoder has the whole code point.
        if not skip_special_tokens and self.is_tekken:
            return convert(self.tokenizer, ids)
        return original(self, ids, skip_special_tokens=skip_special_tokens)

    pieces._nemochonk = True
    tokenizer_type.convert_ids_to_tokens = pieces


def direct_answer_prompt(tokenizer_type):
    """Start plain chat in the answer channel when the caller omitted effort."""
    original = tokenizer_type.apply_chat_template
    if getattr(original, "_nemochonk", False):
        return

    @wraps(original)
    def render(self, messages, tools=None, **kwargs):
        prompt = original(self, messages, tools=tools, **kwargs)
        # vLLM sets enable_thinking=True for every explicit Mistral effort.
        # Prefill an empty reasoning block on new turns only. Doing this
        # before scheduling charges the prompt, keeps stop matching and RNG
        # on generated tokens and leaves the reasoning parser intact.
        if (
            kwargs.get("enable_thinking") is False
            and kwargs.get("add_generation_prompt")
            and not kwargs.get("continue_final_message")
            and kwargs.get("tokenize", True)
            and not tools
        ):
            vocab = self.get_vocab()
            return [*prompt, vocab["[THINK]"], vocab["[/THINK]"]]
        return prompt

    render._nemochonk = True
    tokenizer_type.apply_chat_template = render


def install(*, parser_cache=True):
    # Only this launcher process changes. No on-disk package edits.
    from mistral_common.guidance.grammar_factory import GrammarFactory
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.parser.mistral import MistralParser
    from vllm.tokenizers.mistral import MistralTokenizer, tekken_convert_ids_to_tokens

    direct_answer_prompt(MistralTokenizer)
    preserve_tekken_bytes(MistralTokenizer, tekken_convert_ids_to_tokens)
    patch_parser(MistralParser, ChatCompletionRequest, GrammarFactory)
    if parser_cache:
        from vllm.parser.engine import streaming_parser_engine
        from vllm.parser.mistral import mistral_config

        cache_drop_info(streaming_parser_engine, mistral_config(reasoning_encoding="special_token"), MistralTokenizer)
