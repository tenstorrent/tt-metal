# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Cascade tokenizer mode for the pinned vLLM application."""

from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.tokenizers.registry import TokenizerRegistry

# The direct template mode retains vLLM's plain HF renderer. Online
# rendering has a separate tokenization stage and uses the adapter below.
TokenizerRegistry.register("cascade", "models.autoports.nemotron_cascade.serving.prompt_tokenizer", "CascadeTokenizer")
RENDERER_REGISTRY.register("cascade", *RENDERER_REGISTRY.renderers["hf"])

TokenizerRegistry.register(
    "cascade_chat", "models.autoports.nemotron_cascade.serving.prompt_tokenizer", "CascadeTokenizer"
)
RENDERER_REGISTRY.register(
    "cascade_chat", "models.autoports.nemotron_cascade.serving.chat_renderer", "CascadeChatRenderer"
)

if __name__ == "__main__":
    from vllm.entrypoints.launchers.api_server.entry import main

    main()
