#!/usr/bin/env python3
"""State store client for ci-only/pr-<N> branches (DSCI-150). Fails closed (exit 2) until a backend is set.

Record: {pr, ref, author, sha, added_at, updated_at, run_url}. update never changes added_at.

    state.py put --pr N --author LOGIN --sha SHA --run-url URL
    state.py update --pr N --sha SHA --run-url URL   exit 1 if no record
    state.py get --pr N                              exit 1 if no record
    state.py delete --pr N
    state.py expired --days 7                        prints expired PR numbers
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
    pass


class UnconfiguredStore:
    def _refuse(self, *_args, **_kwargs):
        raise StoreError("CI_ONLY_STATE_BACKEND is not set")

    put = get = delete = records = _refuse


# A backend implements put(record), get(pr) -> dict | None, delete(pr) and records() -> list[dict].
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
