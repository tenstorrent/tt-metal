# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Opt in to a direct visible-text continuation with chat_template_kwargs.enable_thinking=false."""

from pathlib import Path

DIRECT = """
{%- if add_generation_prompt and enable_thinking is defined and enable_thinking is false and not tools -%}
    {{- "<|message_model|><|content_text|>" -}}
{%- endif -%}
"""


def text_template(checkpoint: Path) -> str:
    # The model's minimum effort still permits internal reasoning. Seed a visible answer
    # only for text continuations. Tool selection needs the full assistant grammar.
    return (checkpoint / "chat_template.jinja").read_text() + DIRECT
