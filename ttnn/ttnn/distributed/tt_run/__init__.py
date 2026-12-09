# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Private helpers for the tt-run command."""

TT_RUN_PREFIX = "[tt-run]"
_LOGGED_ONCE: set = set()


def log_once(log, message: str) -> None:
    """Log a message once per tt-run run: Phase 1 and Phase 2 make the same choice and would say it twice."""
    if message not in _LOGGED_ONCE:
        _LOGGED_ONCE.add(message)
        log(message)
