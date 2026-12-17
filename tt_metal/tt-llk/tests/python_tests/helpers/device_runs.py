# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import contextlib

import pytest

from .test_config import BuildMode, TestConfig


def run_each(*runs):
    """Call each device run in turn and return their results as a list.

    Under --compile-producer a run builds its ELFs and then skips, which would leave
    every later run unbuilt for the consumer session. There each later run is still
    called, to build its ELFs, before the skip is raised.
    """
    results = []
    for index, run in enumerate(runs):
        try:
            results.append(run())
        except pytest.skip.Exception:
            if TestConfig.BUILD_MODE != BuildMode.PRODUCE:
                raise
            for later in runs[index + 1 :]:
                with contextlib.suppress(pytest.skip.Exception):
                    later()
            raise
    return results
