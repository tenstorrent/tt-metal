# SPDX-License-Identifier: Apache-2.0
"""Capture FP32 teacher histories through vLLM with the diagnostic sampler."""

import argparse
from pathlib import Path

from ..tt.cache_size import prefix_features, service_pool
from .check_teacher import capture_http
from .profiles import PROFILES
from .sweep import settings
from .teacher_inputs import records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gold", type=Path)
    p.add_argument("--profile", choices=PROFILES, required=True)
    settings(p)
    prefix_features(p, served=True)
    p.add_argument("--prefix-slots", type=int, default=0)
    a = p.parse_args()
    profile = PROFILES[a.profile]
    if (a.context, a.users, a.prefix_slots, a.kv_tokens) != (
        profile.context,
        profile.users,
        profile.snapshots,
        profile.kv,
    ):
        p.error("HTTP teachers require release geometry")
    if a.prefix_slots:
        service_pool(a).check_prefix(a.prefix_slots, a.chunk)
    counts, replies = capture_http(a, records(a.gold, profile))
    if counts["restored_prompt_tokens"] != sum(r["cached"] for r in replies):
        raise AssertionError("Server and adapter disagree on restored tokens")
    if not profile.snapshots and counts["restored_prompt_tokens"]:
        raise AssertionError("Unexpected restoration in a cold run")


if __name__ == "__main__":
    main()
