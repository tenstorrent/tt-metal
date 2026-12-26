# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in Cascade tokenizer mode for the pinned vLLM application."""

from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.tokenizers.registry import TokenizerRegistry

# Register in both the CLI process and spawned workers. Keep the ordinary
# Hugging Face renderer and expose a model-specific tokenizer factory.
TokenizerRegistry.register("cascade", "models.autoports.nemotron_cascade.serving.prompt_tokenizer", "CascadeTokenizer")
RENDERER_REGISTRY.register("cascade", *RENDERER_REGISTRY.renderers["hf"])

if __name__ == "__main__":
    from vllm.entrypoints.launchers.api_server.entry import main

    main()
