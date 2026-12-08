#!/usr/bin/env python3
"""State store client for CI-only branches (DSCI-150, requirement R9).

Each ci-only/pr-<N> branch has exactly one record:

    {"pr": 123, "ref": "ci-only/pr-123", "author": "<login>",
     "sha": "<40-hex snapshot SHA>", "added_at": "2026-12-08T12:00:00Z",
     "updated_at": "2026-12-09T09:00:00Z" or null,
     "run_url": "<run that added or last updated it>"}

/ci-only update changes sha, updated_at and run_url only. added_at never
changes, so the 7-day expiry counts from the add.

Records live in an external store kept by an agent, never in PR comments, so
nobody can forge or reset one by posting a comment. Which store and which
agent is still an open item in DSCI-150. Until a backend is configured every
command fails closed: an add creates nothing that outlives the run, and the
expiry sweep deletes nothing it cannot account for.

Usage:
    state.py put --pr N --author LOGIN --sha SHA --run-url URL
    state.py update --pr N --sha SHA --run-url URL
                                exit 1 if there is no record to update
    state.py get --pr N         print the record; exit 1 if there is none
    state.py delete --pr N      exit 0 whether or not a record existed
    state.py expired --days 7   print the PR number of each expired record

Exit status 2 means the store could not be read or written.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone

BRANCH_PREFIX = "ci-only/pr-"
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


class StoreError(Exception):
    """The state store could not be used."""


class UnconfiguredStore:
    """Placeholder until the DSCI-150 state store and its agent exist."""

    def _refuse(self, *_args, **_kwargs):
        raise StoreError(
            "the CI-only state store is not configured "
            "(CI_ONLY_STATE_BACKEND is unset; open item in DSCI-150)"
        )

    put = get = delete = records = _refuse


# A backend implements:
#   put(record: dict) -> None
#   get(pr: int) -> dict | None
#   delete(pr: int) -> None          (no error if absent)
#   records() -> list[dict]
BACKENDS = {"": UnconfiguredStore}


def open_store():
    name = os.environ.get("CI_ONLY_STATE_BACKEND", "")
    backend = BACKENDS.get(name)
    if backend is None:
        raise StoreError(f"unknown CI_ONLY_STATE_BACKEND {name!r}")
    return backend()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    put = commands.add_parser("put")
    put.add_argument("--pr", type=int, required=True)
    put.add_argument("--author", required=True)
    put.add_argument("--sha", required=True)
    put.add_argument("--run-url", required=True)

    update = commands.add_parser("update")
    update.add_argument("--pr", type=int, required=True)
    update.add_argument("--sha", required=True)
    update.add_argument("--run-url", required=True)

    for name in ("get", "delete"):
        commands.add_parser(name).add_argument("--pr", type=int, required=True)

    expired = commands.add_parser("expired")
    expired.add_argument("--days", type=int, default=7)

    args = parser.parse_args(argv)

    try:
        if args.command in ("put", "update") and not re.fullmatch(r"[0-9a-f]{40}", args.sha):
            raise StoreError(f"not a full commit SHA: {args.sha!r}")
        store = open_store()
        now = datetime.now(timezone.utc).strftime(TIME_FORMAT)
        if args.command == "put":
            store.put(
                {
                    "pr": args.pr,
                    "ref": f"{BRANCH_PREFIX}{args.pr}",
                    "author": args.author,
                    "sha": args.sha,
                    "added_at": now,
                    "updated_at": None,
                    "run_url": args.run_url,
                }
            )
        elif args.command == "update":
            record = store.get(args.pr)
            if record is None:
                return 1
            record.update({"sha": args.sha, "updated_at": now, "run_url": args.run_url})
            store.put(record)
        elif args.command == "get":
            record = store.get(args.pr)
            if record is None:
                return 1
            print(json.dumps(record))
        elif args.command == "delete":
            store.delete(args.pr)
        elif args.command == "expired":
            cutoff = datetime.now(timezone.utc) - timedelta(days=args.days)
            for record in store.records():
                added = datetime.strptime(record["added_at"], TIME_FORMAT).replace(tzinfo=timezone.utc)
                if added <= cutoff:
                    print(record["pr"])
    except StoreError as error:
        print(f"::error::{error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
