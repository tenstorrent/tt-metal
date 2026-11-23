#!/usr/bin/env python3
"""PR 66680 CI read: one anonymous GET (no token) of the check runs on its head f87fe5300e4b.

ci-read.py           exit 0 once no run is queued or in progress, else 1 (a wait probe)
ci-read.py --passed  exit 0 only when every run also ended success, skipped or neutral, and then
                     copy the done hand-off beside this script (done.json) to $TTP_RESULT;
                     else print each other run and exit 1

GitHub allows 60 anonymous calls an hour per address, shared by every project on this box, so an
answer is reused for 10 minutes.
"""
import json
import os
import shutil
import sys
import time
import urllib.request

SHA = "f87fe5300e4b79c8b0a36882fc7979ec427e960a"
URL = f"https://api.github.com/repos/tenstorrent/tt-metal/commits/{SHA}/check-runs?per_page=100"
CACHE = "/home/smarton/fasth3/data/t757/check-runs.json"


def read():
    if os.path.exists(CACHE) and time.time() - os.path.getmtime(CACHE) < 600:
        return json.load(open(CACHE))
    req = urllib.request.Request(URL, headers={"Accept": "application/vnd.github+json"})
    answer = json.load(urllib.request.urlopen(req, timeout=30))
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE + ".tmp", "w") as f:
        json.dump(answer, f)
    os.replace(CACHE + ".tmp", CACHE)
    return answer


try:
    answer = read()
except Exception as e:  # rate limit, network: not yet
    sys.exit(f"ci-read: no answer from GitHub: {e}")
runs = answer.get("check_runs", [])
if not runs or answer.get("total_count") != len(runs):
    sys.exit(f"ci-read: listing incomplete ({len(runs)} of {answer.get('total_count')} runs)")
pending = [r for r in runs if r["status"] != "completed"]
failed = [r for r in runs if r["status"] == "completed" and r["conclusion"] not in ("success", "skipped", "neutral")]
for r in pending + failed:
    print(f"{r['status']} {r['conclusion']} {r['name']} {r['html_url']}")
print(f"ci-read: {len(runs)} runs on {SHA[:12]}: {len(pending)} pending, {len(failed)} not passing")
if pending or ("--passed" in sys.argv and failed):
    sys.exit(1)
if "--passed" in sys.argv and os.environ.get("TTP_RESULT"):
    shutil.copyfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "done.json"), os.environ["TTP_RESULT"])
