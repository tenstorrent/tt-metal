#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Send the Quasar perf gate report to Slack: a private channel, and the PR author by DM.

The report holds simulator numbers that must not be public, so it goes only here, never to the PR
or the CI log. The author gets a DM only if quasar_gate_slack_users.json (reviewed in this repo)
maps their GitHub login to a Slack user who is a full member, not a guest. Needs SLACK_BOT_TOKEN
with chat:write, files:write, im:write and users:read.
"""

import argparse
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://slack.com/api/"
USERS = Path(__file__).with_name("quasar_gate_slack_users.json")


def call(method, token, **fields):
    data = urllib.parse.urlencode(fields).encode()
    req = urllib.request.Request(
        API + method, data=data, headers={"Authorization": f"Bearer {token}"}
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.load(r)
    if not out.get("ok"):
        raise RuntimeError(f"{method}: {out.get('error')}")
    return out


def member(token, user):
    u = call("users.info", token, user=user)["user"]
    return not (
        u.get("deleted")
        or u.get("is_bot")
        or u.get("is_restricted")
        or u.get("is_ultra_restricted")
    )


def send(token, channel, text, report):
    up = call(
        "files.getUploadURLExternal",
        token,
        filename="quasar-perf-gate.md",
        length=len(report),
    )
    urllib.request.urlopen(
        urllib.request.Request(up["upload_url"], data=report), timeout=60
    ).read()
    call(
        "files.completeUploadExternal",
        token,
        files=json.dumps([{"id": up["file_id"], "title": "Quasar perf gate report"}]),
        channel_id=channel,
        initial_comment=text,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="the gate's output dir")
    ap.add_argument("--verdict", required=True, choices=["pass", "fail"])
    ap.add_argument("--pr", required=True)
    ap.add_argument("--pr-url", required=True)
    ap.add_argument("--run-url", required=True)
    ap.add_argument("--login", required=True)
    ap.add_argument("--channel", required=True)
    a = ap.parse_args()
    token = os.environ["SLACK_BOT_TOKEN"]

    sel = json.loads(Path(a.out, "selection.json").read_text())
    simulated = int(sel["simulate"])
    if a.verdict == "pass" and simulated == 0:
        print("Nothing simulated; nothing to report.")
        return
    report = Path(a.out, "report.md").read_bytes()
    user = json.loads(USERS.read_text()).get(a.login)
    text = (
        f"*Quasar perf gate (report-only): {a.verdict}* for <{a.pr_url}|PR #{a.pr}>"
        f"{f' by <@{user}>' if user else ''}, {simulated} tests simulated on base and PR. "
        f"<{a.run_url}|CI run>. Simulator numbers: keep them inside Tenstorrent."
    )
    send(token, a.channel, text, report)
    if user and member(token, user):
        send(
            token,
            call("conversations.open", token, users=user)["channel"]["id"],
            text,
            report,
        )
        print("Sent to the channel and to the author.")
    else:
        print(
            "Sent to the channel. The author has no Slack mapping in quasar_gate_slack_users.json."
        )


if __name__ == "__main__":
    main()
