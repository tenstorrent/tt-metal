# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# CI-ONLY (LLK 2.0 rtexp, not for merge). Copy guard for an entry dispatched as N identical copies, the pattern of the
# LLK 2.0 regen's dac9e54559: runner qb2-120-p03t03 fails every job before its first step, and labels cannot exclude
# it, so a run carries N copies of the entry and the first copy that starts on a healthy runner does the work.
# usage: ci_copy_guard.py "<entry base name>" <k> <n>
#   exit 3: decoy (an earlier-started sibling copy of the same entry holds a healthy runner); exit 0: run the job.
# A sibling is a job of this workflow run whose name, without its " / " prefix, " [sku]" suffix and ", copy k" /
# " (copy k)" marker, equals the base name. Fails open: if the jobs API cannot be read, the copy runs.
import json
import os
import re
import sys
import time
import urllib.request

base, k, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
time.sleep(45)
try:
    url = (
        "https://api.github.com/repos/"
        + os.environ["GITHUB_REPOSITORY"]
        + "/actions/runs/"
        + os.environ["GITHUB_RUN_ID"]
        + "/jobs?per_page=100"
    )
    jobs = json.load(urllib.request.urlopen(url, timeout=30))["jobs"]
except Exception as e:  # fail open
    print("REGEN_COPY", k, "guard: jobs API unreadable (%s); running" % e)
    sys.exit(0)


def idx(job):
    nm = job["name"].split(" / ")[-1]
    nm = re.sub(r"\s*\[[^\]]*\]\s*$", "", nm)
    m = re.search(r" \(copy (\d+)\)$", nm)
    c = 1
    if m:
        c, nm = int(m.group(1)), nm[: m.start()]
    return c if nm == base and 1 <= c <= n else None


def secs(t):
    return time.mktime(time.strptime(t, "%Y-%m-%dT%H:%M:%SZ"))


mine = [j for j in jobs if idx(j) == k and j["status"] == "in_progress"]
t0 = secs(mine[0]["started_at"]) if mine else time.time()
for j in jobs:
    c = idx(j)
    if c is None or c == k or not j.get("started_at"):
        continue
    held = j["status"] == "in_progress" or (
        j["status"] == "completed" and j.get("completed_at") and secs(j["completed_at"]) - secs(j["started_at"]) > 600
    )
    early = secs(j["started_at"]) < t0 or (secs(j["started_at"]) == t0 and c < k)
    if held and early and "p03t03" not in (j.get("runner_name") or ""):
        print("REGEN_COPY", k, "decoy: copy", c, "holds", j.get("runner_name"))
        sys.exit(3)
print("REGEN_COPY", k, "runs the job", base)
