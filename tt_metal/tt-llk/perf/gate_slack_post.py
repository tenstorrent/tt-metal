# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Post a gate payload with ``chat.postMessage``; its ``thread`` text goes in a reply under the post."""

import json
import os
import sys
import urllib.request


def _post(body):
    req = urllib.request.Request(
        "https://slack.com/api/chat.postMessage",
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['SLACK_BOT_TOKEN']}",
            "Content-type": "application/json; charset=utf-8",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.load(r)
    if not out.get("ok"):
        raise SystemExit(f"Slack rejected the gate notification: {out.get('error')}")
    return out["ts"]


def main(path):
    with open(path) as fh:
        body = json.load(fh)
    thread = body.pop("thread", "")
    ts = _post(body)
    if thread:
        _post({"channel": body["channel"], "text": thread, "thread_ts": ts})
    print("Posted the gate verdict to Slack.")


if __name__ == "__main__":
    main(sys.argv[1])
