# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import json
import os

from loguru import logger

PROCESSOR_CONFIG_FILES = ("processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json")


def has_processor_config(tokenizer_path):
    """True when the checkpoint carries a processor config of its own."""
    for name in PROCESSOR_CONFIG_FILES:
        if os.path.exists(os.path.join(tokenizer_path, name)):
            return True
    tokenizer_config_path = os.path.join(tokenizer_path, "tokenizer_config.json")
    try:
        with open(tokenizer_config_path, encoding="utf-8") as tokenizer_config_file:
            tokenizer_config = json.load(tokenizer_config_file)
    except (OSError, ValueError):
        return True
    if not isinstance(tokenizer_config, dict):
        return True
    auto_map = tokenizer_config.get("auto_map")
    if auto_map is not None and not isinstance(auto_map, dict):
        return True
    return bool(tokenizer_config.get("processor_class") or "AutoProcessor" in (auto_map or {}))


def load_processor(tokenizer_path, tokenizer):
    """Load the checkpoint's processor, or reuse its tokenizer for a text-only checkpoint.

    AutoProcessor falls back to the tokenizer class when a checkpoint has no processor
    config, which parses the tokenizer files a second time for the same result.
    """
    from transformers import AutoProcessor

    if not has_processor_config(tokenizer_path):
        return tokenizer

    processor = None
    try:
        processor = AutoProcessor.from_pretrained(tokenizer_path, local_files_only=os.getenv("CI") == "true")
        logger.info(f"Successfully loaded processor from {tokenizer_path}")
    except Exception as e:
        logger.warning(f"Failed to load processor from {tokenizer_path}: {e}")

    return processor
