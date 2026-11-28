# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""The op's golden suite (eval/golden_tests/g6_embedding/test_golden.py) re-collected with the
descriptor builder swapped for dng_descriptor (env DNG_MODE). Correctness gate for the variants."""
import sys
from pathlib import Path

import pytest

from eval.golden_tests.g6_embedding import test_golden as _golden

sys.path.insert(0, str(Path(__file__).parent))
import dng_descriptor  # noqa: E402

pytestmark = [pytest.mark.use_module_device({"trace_region_size": 2 * 1024 * 1024})]


@pytest.fixture(autouse=True)
def _install_variant():
    dng_descriptor.install()
    yield


test_op = _golden.test_op
test_op_loose = _golden.test_op_loose
