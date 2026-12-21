# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import doctest
from pathlib import Path

import ttnn


def test_tensor_shape_repr_doc_example():
    doc_path = Path(__file__).resolve().parents[3] / "docs/source/ttnn/ttnn/tensor.rst"
    shape_section = doc_path.read_text(encoding="utf-8").split(".. _ttnn.Layout:", 1)[0]
    example = doctest.DocTestParser().get_doctest(shape_section, {"ttnn": ttnn}, "tensor shape", str(doc_path), 0)

    failures, attempted = doctest.DocTestRunner().run(example)

    assert attempted > 0
    assert failures == 0
