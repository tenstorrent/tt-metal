#!/bin/bash
# Task #1386: the on_pass_cmd of the wait on the six dynamic_degree scores of the served Mystic pair (detached dd1386).
# Posts ROWS mystic-motion and the one note to sulphur (motion1386.sh --post), records progress on o497, then writes
# this task's hand-off to $TTP_RESULT from handoff-onpass.json: done when both notes are out, needs_review when a
# score is missing or a note failed. Exits 0 once the hand-off is written. DRY=1 posts nothing; VB=<dir> as there.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1386; M=/home/smarton/fasth3/private/blur-textonly/mystic
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
export PATH=$T/harness/bin:$PATH
[ -n "${TTP_RESULT:-}" ] || { echo "onpass1386: TTP_RESULT is not set" >&2; exit 2; }
if [ "${DRY:-0}" = 1 ]; then bash $D/motion1386.sh > $M/onpass.out 2>&1; rc=$?
else bash $D/motion1386.sh --post > $M/onpass.out 2>&1; rc=$?; fi
notes=$(bash $D/motion1386.sh 2>/dev/null | head -c 2500)
if [ $rc = 0 ] && [ "${DRY:-0}" != 1 ]; then
  ttp obligation progress o497 "task #1386: ROWS mystic-motion posted and sent to sulphur; table $M/TABLE.txt" >> $M/onpass.out 2>&1 || true
fi
"$PY" -I - "$rc" "$D/handoff-onpass.json" "$notes" "$M/onpass.out" "$(cut -d' ' -f1 $M/sulphur-note.posted 2>/dev/null)" > "$TTP_RESULT.tmp" <<'PYEOF' || exit 1
import json, sys
rc, tpl, notes, log = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
sid = (sys.argv[5] if len(sys.argv) > 5 else "") or "id not recorded"
d = json.load(open(tpl))
n1 = notes.split("\n---\n")[0].strip()
rows = n1.split("). ", 1)[-1].split(" Table: ")[0] if n1 else ""
if rc == 0 and rows:
    d["status"] = "done"; motion = rows
    sent = "The notes ROWS mystic-textonly and ROWS mystic-motion are out, and the motion rows went to sulphur (note " + sid + ", a reply to its note 225e7f3275c94fe1) with the key MINIMAX_H3_PROMPT_KEYFRAMES=0 (https://github.com/tenstorrent/tt-metal/commit/3170ed33b25739852fdc01e2ad2d18bf046d89a6)."
else:
    why = {3: "a dynamic_degree score is missing in the score logs", 4: "the note ROWS mystic-motion could not be posted",
           5: "ROWS mystic-motion is out but the note to sulphur could not be sent"}.get(rc, f"motion1386.sh ended with exit {rc}")
    d["status"] = "needs_review"; motion = f"NOT COMPLETE: {why} (log: {log})." + (" Rows as computed: " + rows if rows else "")
    sent = "The note ROWS mystic-textonly is out; the motion note or the note to sulphur is not (see the motion line): to finish, run tt-project/t1386/motion1386.sh --post once the six scores are in."
for k in ("message", "summary"):
    d[k] = d[k].replace("{MOTION}", motion).replace("{NOTES}", sent)
json.dump(d, sys.stdout, indent=1)
PYEOF
mv "$TTP_RESULT.tmp" "$TTP_RESULT" || exit 1
exit 0
