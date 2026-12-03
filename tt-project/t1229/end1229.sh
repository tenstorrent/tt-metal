#!/bin/bash
# t1229: on_pass_cmd of the watch: the daemon runs it model-free when wake1229.sh passes.
# At or after 12:00 PST 12-03 it reads /home and the data folder, adds an "End of the watch" section to
# NOTES.md, commits it and writes the task's done hand-off to $TTP_RESULT (exit 0).
# Before that time the probe passed for a look a model run must do ("repeat step 2" or "under 330 G"):
# it changes nothing and exits 3, which wakes that run with the lines printed here.
# Deletes nothing. Safe to run twice.
R=/home/smarton/fasth3/tt-metal; T=$R/tt-project/t1229
cd "$R" || exit 1
if [ "$(date +%s)" -lt 1796328000 ]; then
  echo "t1229: not the end of the watch: a run must do the look in NOTES.md 'The watch'. The probe says:"
  bash "$T/wake1229.sh"
  exit 3
fi
f=$(df -BM --output=avail /home | tail -1 | tr -dc 0-9)
d=$(tt-project/harness/bin/fasth3-cpu timeout 240 du -sxBM /home/smarton/fasth3/data 2>/dev/null | cut -f1 | tr -dc 0-9)
[ -n "$f" ] && [ -n "$d" ] || { echo "t1229 end: a reading failed (/home '$f' M, data folder '$d' M): read them by hand"; exit 5; }
c=$(tt-project/harness/bin/fasth3-blx04-disk 2>&1); rc=$?
g() { awk -v m="$1" 'BEGIN{ printf "%.1f", m/1024 }'; }
fg=$(g "$f"); dg=$(g "$d")
t=$(TZ=America/Los_Angeles date '+%H:%M %Z %m-%d')
freed=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["freed_line"])' "$T/handoff-base.json") || exit 6
if ! grep -q '^## End of the watch' "$T/NOTES.md"; then
  { cat "$T/NOTES.md"
    printf '\n## End of the watch (%s)\n\n' "$t"
    printf -- '- /home free: %s G. Data folder: %s G.\n' "$fg" "$dg"
    printf -- '- Submit check `fasth3-blx04-disk`: exit %s%s.\n' "$rc" "${c:+ ($c)}"
    printf -- '- A new leaf needs 372 G free before its build; submits are refused under 300 G free or over 1300 G in the data folder.\n'
    printf -- '- Freed by this task: %s (rows in `tt-project/t1147/deleted.log`).\n' "$freed"
  } > "$T/NOTES.md.new" && mv "$T/NOTES.md.new" "$T/NOTES.md" || exit 6
fi
if ! git diff --quiet HEAD -- "$T/NOTES.md"; then
  tt-project/harness/bin/tp-commit "tt-project: t1229 end of the watch: /home $fg G free, data folder $dg G" "$T/NOTES.md" || exit 6
fi
left=$(tt-project/harness/bin/tp-commit --check 2>&1 | grep -E 'tt-project/(t1229|t1147)/')
[ -z "$left" ] || { echo "t1229 end: uncommitted files of this task:"; echo "$left"; exit 4; }
[ -n "$TTP_RESULT" ] || { echo "t1229 end: TTP_RESULT is not set; the notes are written, the hand-off is not"; exit 7; }
python3 -I - "$T/handoff-base.json" "$TTP_RESULT" "$f" "$d" "$rc" "$t" <<'PY' || exit 8
import json, os, sys
base, out, f, d, rc, t = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
h = json.load(open(base))
free, data = round(f / 1024, 1), round(d / 1024, 1)
if rc != 0:
    room = "the submit check refuses jobs now (it refuses under 300 G free or over 1300 G in the data folder), so the resumed builds have no room"
elif free < 372:
    room = "submits pass, but a new weight leaf (needs 372 G free) has no room"
elif free < 434:
    room = "one new weight leaf (needs 372 G free) has room; task #1197's two leaves (about 434 G free needed) do not both fit"
else:
    room = "the resumed builds have room, task #1197's two leaves (about 434 G free needed) included"
freed = h.pop("freed_line"); h.pop("_what", None)
h["status"] = "done"
h["summary"] = (
    f"The watch ended at {t}. Freed by this task: {freed}; the 130 G goal was not reached, because nothing more of ended "
    f"tasks may go under the spec's rules (the rest is on the never-touch list or read by open tasks). "
    f"At the end /home on blx04 has {free} G free and the data folder holds {data} G; the submit check exits {rc}. "
    f"Room for the resumed builds: {room}. The holders over 20 G outside the rules are listed in proposal_over_20g "
    f"for the coordinator to decide. No pull request, no device job, no process stopped, nothing outside "
    f"/home/smarton/fasth3/data removed. Notes: tt-project/t1229/NOTES.md.")
h["metrics"].update(home_free_g_end=free, data_folder_g_end=data, submit_check_exit_end=rc)
json.dump(h, open(out + ".new", "w"), indent=1)
os.replace(out + ".new", out)
print("t1229 end: hand-off written:", h["summary"])
PY
/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp note "task #1229 end of the watch ($t): /home on blx04 $fg G free, data folder $dg G, submit check exit $rc; freed by the task: $freed" >/dev/null 2>&1 || true
exit 0
