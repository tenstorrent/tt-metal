#!/usr/bin/env python3
"""State of ci-only/pr-<N> branches (DSCI-150), kept in protected tags ci-only-state/pr-<N>.

Each tag is an annotated tag pointing at a JSON blob {pr, ref, author, sha, added_at, updated_at, run_url}.
Only the CI-only app can write these tags (ruleset on refs/tags/ci-only-state/**). update never changes added_at.
Needs APP_TOKEN and GITHUB_REPOSITORY. Exit 2 on any API error.

    state.py put --pr N --author LOGIN --sha SHA --run-url URL
    state.py update --pr N --sha SHA --run-url URL   exit 1 if no record
    state.py get --pr N                              exit 1 if no record
    state.py delete --pr N
    state.py expired --days 7                        prints expired PR numbers
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

BRANCH_PREFIX = "ci-only/pr-"
TAG_PREFIX = "ci-only-state/pr-"
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


class StoreError(Exception):
    pass


class TagStore:
    def __init__(self):
        self.token = os.environ.get("APP_TOKEN", "")
        self.repo = os.environ.get("GITHUB_REPOSITORY", "")
        self.api = os.environ.get("GITHUB_API_URL", "https://api.github.com")
        if not self.token or not self.repo:
            raise StoreError("APP_TOKEN and GITHUB_REPOSITORY must be set")

    def request(self, method, path, body=None, ok=(200, 201, 204)):
        """Returns (status, json, next page URL). A status not in ok raises StoreError."""
        url = path if path.startswith(self.api) else f"{self.api}/repos/{self.repo}/{path}"
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", f"Bearer {self.token}")
        req.add_header("Accept", "application/vnd.github+json")
        req.add_header("X-GitHub-Api-Version", "2022-11-28")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                status, raw, link = resp.status, resp.read(), resp.headers.get("Link", "")
        except urllib.error.HTTPError as error:
            status, raw, link = error.code, error.read(), ""
        except urllib.error.URLError as error:
            raise StoreError(f"{method} {path}: {error.reason}") from None
        if status not in ok:
            raise StoreError(f"{method} {path}: HTTP {status}")
        next_url = re.search(r'<([^>]+)>;\s*rel="next"', link or "")
        return status, json.loads(raw) if raw else None, next_url and next_url.group(1)

    def put(self, record):
        name = f"{TAG_PREFIX}{record['pr']}"
        content = json.dumps(record, sort_keys=True)
        _, blob, _ = self.request("POST", "git/blobs", {"content": content, "encoding": "utf-8"})
        # A blob target keeps the tag out of `git describe` (setuptools_scm).
        tag_body = {
            "tag": name,
            "message": f"CI-only state for PR #{record['pr']}",
            "object": blob["sha"],
            "type": "blob",
        }
        _, tag, _ = self.request("POST", "git/tags", tag_body)
        status, _, _ = self.request("POST", "git/refs", {"ref": f"refs/tags/{name}", "sha": tag["sha"]}, ok=(201, 422))
        if status == 422:
            self.request("PATCH", f"git/refs/tags/{name}", {"sha": tag["sha"], "force": True})

    def get(self, pr):
        # git/ref/ matches the exact name; matching-refs would also match pr-<N>0.
        status, ref, _ = self.request("GET", f"git/ref/tags/{TAG_PREFIX}{pr}", ok=(200, 404))
        if status == 404:
            return None
        if ref["object"]["type"] != "tag":
            raise StoreError(f"{TAG_PREFIX}{pr} is not an annotated tag")
        _, tag, _ = self.request("GET", f"git/tags/{ref['object']['sha']}")
        if tag["object"]["type"] != "blob":
            raise StoreError(f"{TAG_PREFIX}{pr} does not point at a blob")
        _, blob, _ = self.request("GET", f"git/blobs/{tag['object']['sha']}")
        try:
            record = json.loads(base64.b64decode(blob["content"]))
        except ValueError:
            raise StoreError(f"{TAG_PREFIX}{pr} holds invalid JSON") from None
        if not isinstance(record, dict) or record.get("pr") != pr:
            raise StoreError(f"{TAG_PREFIX}{pr} does not hold the record of PR {pr}")
        return record

    def delete(self, pr):
        self.request("DELETE", f"git/refs/tags/{TAG_PREFIX}{pr}", ok=(204, 404, 422))

    def records(self):
        prs, page = [], f"git/matching-refs/tags/{TAG_PREFIX}?per_page=100"
        while page:
            _, refs, page = self.request("GET", page)
            for ref in refs:
                match = re.fullmatch(rf"refs/tags/{re.escape(TAG_PREFIX)}([0-9]+)", ref["ref"])
                if match:
                    prs.append(int(match.group(1)))
        return [record for record in map(self.get, prs) if record is not None]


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
        store = TagStore()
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
