#!/bin/bash
# t716: the hand-off once chain716.sh has ended, without a model. Writes $TTP_RESULT and exits 0 only on a
# complete job with a PASS or STOP verdict; anything else exits 1 so a worker reads it.
# usage: onpass716.sh <job key> [task dir]
J=${1:?job key}; D=${2:-/home/smarton/fasth3/tt-metal/tt-project/t716}
C=$D/compare_$J.txt
row=$(grep " $J: blx06 job " "$D/chain716.results" 2>/dev/null | tail -1)
v=$(tail -1 "$C" 2>/dev/null)
case "$row" in *"complete=yes chips_after=32 tree=restored"*) ;; *) echo "t716 $J: job not complete: ${row:-no result row}"; exit 1 ;; esac
case "$v" in "VERDICT: PASS "* | "VERDICT: STOP "*) ;; *) echo "t716 $J: no verdict: $v"; exit 1 ;; esac
K=/home/smarton/fasth3/tt-metal/tt-project/state/runs/2781
[ -n "$2" ] || /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp checks --result $K --passed >/dev/null 2>&1 ||
  { echo "t716 $J: ttp checks on 2aa2c934a83 have not passed (see $K/checks.out)"; exit 1; }
python3 - "$C" "$row" "${TTP_RESULT:?}" "$J" <<'EOF'
import json, re, sys

cmp_path, row, out, key = sys.argv[1:5]
lines = open(cmp_path).read().splitlines()
verdict = lines[-1]
stop = next(l for l in lines if l.startswith("stop checks:"))
modes = [re.sub(r"\s+", " ", l).strip() for l in lines if "control mean" in l]
f = dict(kv.split("=", 1) for kv in verdict.split()[2:])
job = re.search(r"blx06 job (\d+)", row).group(1)
commit = "2aa2c934a839fc61d1d5f48c92c10f2f0fa50c55"
passed = verdict.startswith("VERDICT: PASS ")
saving = f"preamble {f['saving_preamble_s']} s per clip, wall {f['saving_wall_s']} s per clip ({f['pairs']} pairs)"
evidence = (
    f"blx06 broker job {job} (key {key}) ran control (32 torch threads) and fix (8) on {f['pairs']} (shape, seed) "
    f"pairs with shapes alternating. {stop}. Per mode: {'; '.join(modes)}."
)
r = {
    "status": "done",
    "artifacts": [cmp_path, f"/home/smarton/fasth3/data/t701/out_t716_{key}/", "/home/smarton/fasth3/tt-metal/tt-project/t716/NOTES.md"],
    "metrics": {"saving_preamble_s": f["saving_preamble_s"], "saving_wall_s": f["saving_wall_s"], "bitid": f["bitid"], "pairs": f["pairs"], "blx06_job": job},
    "self_check": "ticked: change + 18 CPU tests (step 1), one completed blx06 A/B job (step 2), stop checks by "
    "compare716.py (bit-identity of every pair and against out_base, saving >= 0.05 s, wall not worse); the job put "
    "the staged tree back (tree=restored) and blx06 shows 32 chips; this hand-off was written without a model "
    "from compare716.py's verdict",
}
if passed:
    r["outcome"] = "kept"
    r["conclusion"] = f"The 8-thread cap is ready to land: output bit-identical, saving {saving}."
    r["summary"] = (
        f"Commit {commit[:11]} on ttp/t716-10eros-h3-run-the-request-s-host-torch-w (one commit on origin/ltx-rt "
        f"e6de7f07de2) caps torch at 8 threads during MiniMaxH3Pipeline.__call__. {evidence} All stop checks pass, "
        "so it is ready for the review to run its e2e and land it; not pushed, no PR. " + r["conclusion"]
    )
    r["cells"] = {"saving": saving, "fix": f"commit {commit[:11]}, ready to land", "bitid": f"bitid={f['bitid']}: control = fix on every pair and = out_base a0, a1, a2, b2"}
else:
    r["outcome"] = "rejected"
    r["no_push"] = f"a stop check failed, so the cap does not land: {stop}"
    r["conclusion"] = f"Stopped, no landing: a stop check failed (bit-identical {f['bitid']}, saving {saving})."
    r["summary"] = (
        f"Stopped with no landing. Commit {commit[:11]} (cap torch at 8 threads during MiniMaxH3Pipeline.__call__) "
        f"stays on its task branch only. {evidence} " + r["conclusion"]
    )
    r["cells"] = {"saving": saving, "bitid": f"bitid={f['bitid']}"}
    r["tried"] = [{"title": "fix: cap torch at 8 threads in MiniMaxH3Pipeline.__call__", "outcome": "rejected", "result": stop}]
json.dump(r, open(out, "w"), indent=1)
print(r["conclusion"])
EOF
