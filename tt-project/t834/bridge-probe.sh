#!/bin/bash
# t834 retry_when. Passes once the user's workstation answers the GitHub route on a tt-project
# release that takes `gh workflow run` with inputs (0.2.1643 or newer). Each answer in the gh
# outbox carries the bridge's version (`bridge_version`; an old bridge reports none).
# Read-only on GitHub: at most one `gh pr view` every 15 minutes, so that a fresh answer exists.
set -u
ROOT=/home/smarton/fasth3/tt-metal
TTP=$ROOT/tt-project/harness/bin/ttp
OUT=$HOME/.tt-project/gh-outbox
STAMP=$ROOT/tt-project/t834/.bridge-probe.stamp
NEED=0.2.1643

seen=$(python3 - "$OUT" "$NEED" <<'EOF'
import glob, json, os, re, sys, time
out, need = sys.argv[1], tuple(int(x) for x in sys.argv[2].split("."))
best, n, blank = None, 0, 0
for f in glob.glob(os.path.join(out, "*.done")):
    try:
        if time.time() - os.path.getmtime(f) > 2400:
            continue
        n += 1
        v = str(json.load(open(f)).get("bridge_version") or "")
    except Exception:
        continue
    m = re.match(r"(\d+)\.(\d+)\.(\d+)", v)
    if not m:
        blank += 1
        continue
    t = tuple(int(x) for x in m.groups())
    if best is None or t > best[0]:
        best = (t, v)
ok = best is not None and best[0] >= need
print(("OK " if ok else "NO ") + (best[1] if best else "none") + f" answers={n} unversioned={blank}")
EOF
)
case "$seen" in
  OK\ *) echo "t834: the workstation's gh bridge answers on ${seen#OK } (needs $NEED): CI dispatch can go"; exit 0;;
esac

now=$(date +%s)
last=$(stat -c %Y "$STAMP" 2>/dev/null || echo 0)
if [ $((now - last)) -ge 900 ]; then
  touch "$STAMP"
  # the first call queues the read (rc 75); a call that returns an old answer is repeated once
  timeout 40 "$TTP" gh-queue run -- pr view 66680 --repo tenstorrent/tt-metal --json headRefOid >/dev/null 2>&1
  [ $? -eq 75 ] || timeout 40 "$TTP" gh-queue run -- pr view 66680 --repo tenstorrent/tt-metal --json headRefOid >/dev/null 2>&1
fi
echo "t834: waiting for the user's workstation to run a tt-project gh bridge >= $NEED (newest version seen in the last 40 min: ${seen#NO })"
exit 1
