# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The repository's expect_error fixture for this directory's CPU tests, which run with --noconftest (the root
conftest opens the device); models may not import tests/perf/unit/expect.py."""

import contextlib

import pytest


@pytest.fixture
def expect_error():
    @contextlib.contextmanager
    def expect_error_(error, message=None):
        with pytest.raises(error, match=message) as exc_info:  # allow-pytest.raises: fixture implementation
            yield exc_info

    return expect_error_
