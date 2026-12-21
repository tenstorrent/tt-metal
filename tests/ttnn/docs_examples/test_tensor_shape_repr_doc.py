# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import doctest
from pathlib import Path

import ttnn


def test_tensor_shape_repr_doc_example():
    doc_path = Path(__file__).resolve().parents[3] / "docs/source/ttnn/ttnn/tensor.rst"
    prefix, start, remaining = doc_path.read_text(encoding="utf-8").partition(".. begin-shape-repr-example")
    shape_block, end, _ = remaining.partition(".. end-shape-repr-example")
    assert start and end, "Missing the Shape print example markers"
    example = doctest.DocTestParser().get_doctest(
        shape_block, {"ttnn": ttnn}, "tensor shape", str(doc_path), prefix.count("\n")
    )

    failures, attempted = doctest.DocTestRunner().run(example)

    assert attempted == 1
    assert failures == 0
