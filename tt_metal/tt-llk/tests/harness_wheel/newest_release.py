#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Print the newest release of the harness on TestPyPI, ``MAJOR.MINOR.PATCH``, and nothing when there is none yet.

    tests/harness_wheel/newest_release.py

The release workflow passes it to ``make_wheel.py --after``, so a release, and
a pull request that changes ``VERSION``, is refused unless its number is greater
than every one published. An
answer that is neither the project nor "no such project" is an error: a release
must not go ahead on a lookup that failed.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from typing import Optional

PROJECT = "tt-llk-test-harness"
PROJECT_URL = f"https://test.pypi.org/pypi/{PROJECT}/json"
TIMEOUT_SECONDS = 30


def newest_release(versions) -> Optional[tuple[int, ...]]:
    """The greatest ``MAJOR.MINOR.PATCH`` among ``versions``; any other spelling is not a release of the harness."""
    releases = []
    for version in versions:
        numbers = version.split(".")
        if len(numbers) == 3 and all(number.isdecimal() for number in numbers):
            releases.append(tuple(int(number) for number in numbers))
    return max(releases, default=None)


def published_versions(url: str = PROJECT_URL) -> list[str]:
    """Every version TestPyPI has of the project, yanked ones included; none when the project does not exist."""
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
            return list(json.load(response)["releases"])
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return []
        raise


def main() -> int:
    newest = newest_release(published_versions())
    if newest is not None:
        print(".".join(str(number) for number in newest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
