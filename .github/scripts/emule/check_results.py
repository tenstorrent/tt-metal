#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Judge one emule test group against the allowlist (.github/emule-l2-allowlist.tsv).

Every test is expected to pass. A failure passes the check only if the allowlist names
it, and every allowlist line names the tt-emule-blaze issue that tracks it. Exit 1 on
any failure the allowlist does not name. An allowlisted test that now passes is only
reported, so its line can be removed.

Besides test ids, three entry-level ids stand for a whole group:
  (timed out)     the group hit its time limit; tests after the cut never ran
  (no results)    the cmd exited nonzero and left no test report
  (exit code)     the cmd exited nonzero although every reported test passed
                  (a crash between or after tests, or a binary whose report is missing)

Allowlist line: arch<TAB>group<TAB>test id<TAB>issue URL. A test id ending in `*`
covers every id it prefixes. `#` starts a comment.

Writes a one-line-per-test markdown summary (test ids and one-line messages only)
and a JSON of the counts and ids for the run summary.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

E_LINE = re.compile(r"^E\s+(\S.*)$", re.M)
MSG_CHARS = 200


def load_allowlist(path: Path):
    """{(arch, group): [(test id, issue, prefix?)]}"""
    out = {}
    for n, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        f = raw.split("\t")
        if len(f) != 4 or not f[3].startswith("https://github.com/tenstorrent/tt-emule-blaze/issues/"):
            sys.exit(f"{path}:{n}: expected arch<TAB>group<TAB>test id<TAB>tt-emule-blaze issue URL")
        test = f[2]
        out.setdefault((f[0], f[1]), []).append((test.rstrip("*"), f[3], test.endswith("*")))
    return out


def nodeid(classname: str, name: str) -> str:
    """pytest's node id from a JUnit testcase (gtest: Suite::Test)."""
    parts = classname.split(".")
    for j in range(len(parts) - 1, -1, -1):
        if parts[j].startswith("test_"):
            return "::".join(["/".join(parts[: j + 1]) + ".py", *parts[j + 1 :], name])
    return "::".join([classname, name]) if classname else name


def one_line(el) -> str:
    msg = (el.get("message") or "").strip()
    text = el.text or ""
    m = E_LINE.search(msg) or E_LINE.search(text)
    if m:
        msg = m.group(1)
    msg = msg.splitlines()[0] if msg else (text.strip().splitlines() or [""])[0]
    return msg[:MSG_CHARS]


def read_results(results: Path):
    """(passed ids, {failed id: message}) from every JUnit XML under results."""
    passed, failed = set(), {}
    for xml in sorted(results.rglob("*.xml")):
        try:
            root = ET.parse(xml).getroot()
        except ET.ParseError as exc:
            failed[f"(unreadable report {xml.name})"] = str(exc)[:MSG_CHARS]
            continue
        for tc in root.iter("testcase"):
            tid = nodeid(tc.get("classname", ""), tc.get("name", ""))
            bad = tc.find("failure")
            if bad is None:
                bad = tc.find("error")
            if bad is not None:
                failed[tid] = one_line(bad)
                passed.discard(tid)
            elif tc.find("skipped") is None and tid not in failed:
                passed.add(tid)
    return passed, failed


def allowed(entries, tid):
    for test, issue, prefix in entries:
        if tid == test or (prefix and tid.startswith(test)):
            return issue
    return None


def judge(results: Path, allow, arch: str, group: str):
    meta = json.loads((results / "exit.json").read_text())
    passed, failed = read_results(results)
    rc = meta["exit_code"]
    if meta["timed_out"]:
        failed["(timed out)"] = f"stopped at the {meta['limit_min']}-min limit; later tests never ran"
    elif rc != 0 and not passed and not failed:
        failed["(no results)"] = f"exit code {rc}, no test report"
    elif rc != 0 and not failed:
        failed["(exit code)"] = f"exit code {rc} with every reported test passing"
    entries = allow.get((arch, group), [])
    unexpected, allowlisted = {}, {}
    for tid, msg in sorted(failed.items()):
        issue = allowed(entries, tid)
        if issue:
            allowlisted[tid] = issue
        else:
            unexpected[tid] = msg
    now_passing = sorted(t for t, _, prefix in entries if not prefix and t in passed)
    return {
        "arch": arch,
        "group": group,
        "passed": len(passed),
        "failed": len(failed),
        "allowlisted": len(allowlisted),
        "unexpected": len(unexpected),
        "seconds": meta["seconds"],
        "exit_code": rc,
        "timed_out": meta["timed_out"],
        "unexpected_ids": unexpected,
        "now_passing": now_passing,
    }


def markdown(res) -> str:
    def cell(s):
        return s.replace("|", "\\|").replace("`", "'")

    head = (
        f"### {res['group']} [{res['arch']}]: "
        + ("all expected" if not res["unexpected"] else f"**{res['unexpected']} unexpected failure(s)**")
        + "\n\n"
        f"{res['passed']} passed, {res['failed']} failed ({res['allowlisted']} allowlisted), "
        f"{res['seconds'] // 60} min\n"
    )
    lines = [head]
    if res["unexpected_ids"]:
        lines += ["\n| Unexpected failure | Message |", "|---|---|"]
        lines += [f"| `{cell(t)}` | {cell(m)} |" for t, m in list(res["unexpected_ids"].items())[:200]]
        if len(res["unexpected_ids"]) > 200:
            lines.append(f"| ... {len(res['unexpected_ids']) - 200} more | |")
    if res["now_passing"]:
        lines += ["", f"Allowlisted but passing now (remove the line): {len(res['now_passing'])}", ""]
        lines += [f"- `{cell(t)}`" for t in res["now_passing"][:50]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--allowlist", required=True, type=Path)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--group", required=True)
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--md-out", type=Path)
    args = ap.parse_args(argv)
    res = judge(args.results, load_allowlist(args.allowlist), args.arch, args.group)
    if args.json_out:
        args.json_out.write_text(json.dumps(res, indent=1) + "\n")
    md = markdown(res)
    if args.md_out:
        with args.md_out.open("a") as f:
            f.write(md)
    print(md)
    return 1 if res["unexpected"] else 0


if __name__ == "__main__":
    sys.exit(main())
