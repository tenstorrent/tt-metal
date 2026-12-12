# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU coverage for preserving decoded whitespace in mixed timestamp batches."""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import List

import pytest
import torch


@pytest.fixture(scope="module")
def extract_segments():
    source = Path(__file__).resolve().parents[1] / "tt/whisper_generator.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    method = next(
        method
        for cls in tree.body
        if isinstance(cls, ast.ClassDef)
        for method in cls.body
        if isinstance(method, ast.FunctionDef) and method.name == "_extract_timestamps_from_tokens"
    )
    method.decorator_list = []
    namespace = dict(torch=torch, List=List, EOS_TOKEN_ID=9999, TIMESTAMP_TOKEN_START=100, TIMESTAMP_TOKEN_END=200)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    return namespace[method.name]


@pytest.mark.parametrize(
    "chunks",
    [
        ["Hello", " 世界"],
        ["Ｈｅｌｌｏ ", "ｗｏｒｌｄ"],
        ["こんにちは", "世界"],
        ["สวัสดี", " ", "ทุกคน"],
    ],
)
def test_timestamp_extraction_can_preserve_boundary_spaces(extract_segments, chunks):
    processor = SimpleNamespace(batch_decode=lambda tokens, **_: [chunks[tokens.item()]])
    tokens = torch.tensor([token for index in range(len(chunks)) for token in (index, 101 + index)])
    plain_segments = extract_segments(tokens, processor, strip_text=False)
    assert [segment["text"] for segment in plain_segments] == chunks
    timestamp_segments = extract_segments(tokens, processor)
    assert [segment["text"] for segment in timestamp_segments] == [part.strip() for part in chunks if part.strip()]
