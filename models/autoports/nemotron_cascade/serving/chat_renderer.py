# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Use cached IDs at the separate tokenization stage of vLLM online chat."""

from vllm.renderers.hf import HfRenderer

from .prompt_tokenizer import cacheable


class _RenderedChat(dict):
    """Internal provenance, removed when the normal TokensPrompt is constructed."""


class CascadeChatRenderer(HfRenderer):
    """Keep the pinned HF parser, template, text and validation behavior."""

    def _tag_chat(self, rendered, params):
        conversation, prompt = rendered
        tokenizer = self.get_tokenizer()
        # Only tag the unmodified output of our own chat renderer. A
        # /completions request cannot opt in by including a marker in text.
        if (
            prompt.keys() == {"prompt"}
            and hasattr(tokenizer, "cascade_rendered_ids")
            and cacheable(params.get_apply_chat_template_kwargs(), tokenizer.chat_template, tokenized=False)
        ):
            return conversation, _RenderedChat(prompt)
        return rendered

    def render_messages(self, messages, params):
        return self._tag_chat(super().render_messages(messages, params), params)

    async def render_messages_async(self, messages, params):
        return self._tag_chat(await super().render_messages_async(messages, params), params)

    def _tokenize_prompt(self, prompt, params):
        # The normal text length checks have already run. Leave user
        # truncation, offsets, special tokens and all raw text to HF.
        if (
            type(prompt) is _RenderedChat
            and not params.add_special_tokens
            and not params.return_token_offsets
            and params.truncate_prompt_tokens is None
            and params.truncation_side is None
            and not params.do_lower_case
        ):
            encoded = self.get_tokenizer().cascade_rendered_ids(prompt["prompt"])
            if encoded is not None:
                # vLLM supplies a safety cap of max_input_tokens + 1 even
                # for untruncated prompts. Preserve its ordinary error path.
                limit = params.get_encode_kwargs().get("max_length")
                if limit is None or len(encoded) < limit:
                    return self._build_tokens_prompt(encoded, prompt)
        return super()._tokenize_prompt(prompt, params)
