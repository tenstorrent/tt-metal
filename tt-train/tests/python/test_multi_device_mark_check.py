# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The ``skip_if_host_too_small`` fixture fails a test that needs more than one device but is not marked
``multi_device``; no device needed, since the check comes before the fixture asks how many devices there are."""

import pytest


# Deliberately not marked multi_device. Without the check this test would pass on a host with enough devices and skip
# on one without. strict=True turns the pass into a failure, and the test turns the skip into one, so it fails on every
# host if the check stops firing. raises= keeps any other error from counting as the expected one.
@pytest.mark.xfail(
    raises=pytest.fail.Exception,
    strict=True,
    reason="skip_if_host_too_small must fail a multi-device test that is not marked multi_device",
)
def test_unmarked_multi_device_test_fails(skip_if_host_too_small):
    try:
        skip_if_host_too_small((1, 2), "an unmarked 1x2 test")
    except pytest.skip.Exception as e:
        raise AssertionError(f"skip_if_host_too_small skipped an unmarked 1x2 test instead of failing it: {e}") from e
