# SPDX-License-Identifier: Apache-2.0
"""Serve the pinned checkpoint or run a measurement with the same settings.

Start via job.py serving.release. All paths to caches, inputs and harness
dependencies refer to local data outside the immutable source snapshot.
"""

import argparse
import os
import runpy
import shlex
import sys
from dataclasses import replace
from pathlib import Path

from .profiles import DECODE_AUX, EXTENDED, MILLION, POOL_REPLAYS, PROFILES, STANDARD

DEFAULT_ROOT = Path(os.environ.get("TT_METAL_HOME", Path(__file__).resolve().parents[4])) / "models/autoports/nemochonk"
GPQA = ("gpqa10", "gpqa198")
SWE = ("swe-short", "swe100")
SESSIONS = ("conversation", "extended")
ACTIONS = {
    "serve": tuple(PROFILES),
    "http": ("standard", "million"),
    "http-queue": ("million",),
    "routes": ("standard",),
    "layers": ("standard", "million"),
    "decode": ("standard", "million"),
    "decode-one": ("standard",),
    **dict.fromkeys(DECODE_AUX, ("standard",)),
    **dict.fromkeys(POOL_REPLAYS, ("standard",)),
    "prompt": ("standard", "million"),
    "accuracy": tuple(PROFILES),
    "http-accuracy": tuple(PROFILES),
    "carry": ("million",),
    "tool-replay": SESSIONS,
    "horizon": ("extended",),
    "horizon-tail": ("extended",),
    "api": ("standard",),
    "probe": ("standard",),
    "stagger": SESSIONS,
    "turns": SESSIONS,
    "teacher": SESSIONS,
    **{key: SESSIONS for key in SWE},
    **{key: ("standard", "conversation") for key in GPQA},
}


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=ACTIONS, nargs="?", default="serve")
    p.add_argument(
        "--profile",
        choices=PROFILES,
        help="Default standard, conversation for GPQA and sessions, extended for SWE, million for carry",
    )
    p.add_argument(
        "--verify-ids",
        action="store_true",
        help="Return token IDs on HTTP sweeps for an independent correctness comparison",
    )
    p.add_argument("--port", type=int)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Model data directory in the checkout")
    p.add_argument("--cache", type=Path, help="Override the packed weight cache location")
    p.add_argument("--load-log", type=Path, help="Saved SWE job for trajectory and teacher session replay")
    p.add_argument("--concurrent", type=Path, help="For standard accuracy, compare 16 users against this solo job")
    p.add_argument("--task-id", default="pydata__xarray-3993")
    schedules = p.add_mutually_exclusive_group()
    schedules.add_argument("--baseline", action="store_true", help="Replay the original worker before schedule tuning")
    schedules.add_argument("--candidate", action="store_true", help="Replay the first combined schedule")
    schedules.add_argument("--tuned", action="store_true", help="Validate the updated schedules at each physical size")
    p.add_argument("--dry-run", action="store_true", help="Show resolved arguments without importing the device stack")
    a = p.parse_args(argv)
    allowed = ACTIONS[a.action]
    if a.profile is None:
        a.profile = allowed[0]
        if not (a.baseline or a.candidate or a.tuned):
            if a.action in GPQA:
                a.profile = "conversation"
            elif a.action in SWE:
                a.profile = "extended"
    if a.profile not in allowed:
        p.error(f"{a.action} requires one of {', '.join(allowed)}")
    if a.concurrent and (a.action != "accuracy" or a.profile != "standard"):
        p.error("--concurrent needs standard accuracy and a previous solo job")
    if a.verify_ids and a.action != "http":
        p.error("--verify-ids is for HTTP correctness sweeps only")
    if a.port is not None and a.action != "serve":
        p.error("--port applies to serve")
    if a.action in ("teacher", "turns") and not a.load_log:
        p.error(f"{a.action} needs --load-log from an SWE job")
    if a.load_log and (a.action not in ("accuracy", "turns", "stagger", "teacher") or a.profile not in SESSIONS):
        p.error("--load-log needs a conversation replay")
    return a


def command(a):
    action, profile = a.action, PROFILES[a.profile]
    schedule = dict(candidate=a.candidate, tuned=a.tuned, baseline=a.baseline)
    root = a.root.resolve()
    cache = ["--cache", str((a.cache or root / ".work/cache").resolve())]
    gold = root / "reference/_local"
    harness = root / "eval/_local"
    replay = []
    if a.load_log:
        replay = ["--load-log", str(a.load_log.resolve()), "--task-id", a.task_id, "--turn-count", "5"]
    if action == "serve":
        return "launch", profile.server(**schedule) + cache + (["--port", str(a.port)] if a.port is not None else [])
    if action in ("http", "http-queue"):
        return "spec_sweep", [
            str(gold / "short"),
            "--profile",
            a.profile,
            "--release-pool",
            *(["--record-routes"] if profile.users > 1 else []),
            *(["--queued-clients"] if action == "http-queue" else []),
            *(["--verify-ids"] if a.verify_ids else []),
            *profile.model(**schedule),
            *cache,
        ]
    if action == "api":
        return "check_api", [str(harness), *profile.server(**schedule), *cache, "--diagnostics"]
    if action == "http-accuracy":
        return "check_distributions", [str(gold), "--profile", a.profile, *profile.server(**schedule), *cache]
    if action == "teacher":
        return "check_teacher", [*profile.server(**schedule), *cache, "--load-log", str(a.load_log.resolve())]
    if action in ("turns", "stagger"):
        tests = [*profile.server(**schedule), *cache, *replay]
        if action == "turns":
            return "check_turns", [*tests, "--generate", "48"]
        return "check_long", [str(gold / "long_32768"), *tests]
    if action in ("probe", *SWE, *GPQA):
        args = [action, *profile.server(**schedule), *cache]
        if action in SWE:
            args += ["--swe-python", str(harness / "swe-venv/bin/python")]
            if action == "swe100":
                args += [
                    "--capture-turns",
                    "--swe-workers",
                    "13" if profile == EXTENDED else "12",
                    "--swe-images",
                    str(harness / "repair-r2" / "swe100-astra-r2.json"),
                ]
        return "evaluate", args

    kind = action
    if action in DECODE_AUX:
        # Keep the B16 worker settings for every physical sub-batch.
        # Caller can compare these unmarked replays to eval intervals.
        measurement = [str(gold / "short"), "--contexts", "4096", "32768", "65536", "--steps", "16", "--trials", "7"]
    elif action in ("decode", "decode-one") or action in POOL_REPLAYS:
        kind = action if action in POOL_REPLAYS else "decode"
        if action == "decode-one":
            # Select the physical one-row trace, excluding prompt packing.
            profile = replace(STANDARD, users=1, kv=STANDARD.context)
        contexts = ["1048576"] if profile == MILLION else ["4096", "32768"]
        measurement = [
            str(gold / "short"),
            "--contexts",
            *contexts,
            "--profile",
            "80",
            "--steps",
            "16",
            "--trials",
            "7",
            "--compare-schedules",
            "instrumentation",
        ]
    elif action == "layers":
        kind = "prompt"
        measurement = [str(gold / "fp4096"), "--layer-check", "--lengths", "128", "4096"]
    elif action == "routes":
        # Reproduce only the B1 points whose TTFT floor depends on the
        # number of distinct expert weights. Verify logits on every replay.
        measurement = [str(gold / "short"), "--lengths", "128", "2048", "--repeats", "3"]
    elif action == "prompt":
        if profile == MILLION:
            measurement = [str(gold / "long_1048064"), "--lengths", "1048576", "--progress", "16384", "--trials", "1"]
        else:
            measurement = [str(gold / "long_32768"), "--lengths", "128", "4096", "32768", "--trials", "3"]
        measurement += ["--parts", "--suffix", "128", "512", "2048", "4096"]
    elif action == "tool-replay":
        kind = "session"
        names = ("tool-reply", "tool-control", "stagger-0", "short", "long_32768", "agent_33811")
        measurement = [str(gold / name) for name in names] + ["--limit", "720"]
    elif action in ("horizon", "horizon-tail"):
        kind = "session"
        measurement = [str(gold / "long_245248"), "--check-buckets"]
        if action == "horizon-tail":
            measurement.append("--horizon-tail")
    elif action == "carry":
        kind = "accuracy"
        measurement = [str(gold / "long_1048064"), "--carry-dir", str(gold / "long_carry")]
    else:
        assert action == "accuracy"
        if profile.snapshots:
            kind = "session"
        measurement = [str(gold / name) for name in ("short", "long_32768", "agent_33811")] + replay
    if a.concurrent:
        measurement.extend(["--concurrent", str(a.concurrent.resolve())])
    return "offline", [kind, *profile.server(**schedule), *cache, "--", *measurement]


def main():
    a = options()
    module, args = command(a)
    target = f"{__package__}.{module}"
    print(shlex.join([sys.executable, "-m", target, *args]), flush=True)
    if not a.dry_run:
        sys.argv = [target, *args]
        runpy.run_module(target, run_name="__main__")


if __name__ == "__main__":
    main()
