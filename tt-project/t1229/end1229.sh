#!/bin/bash
# t1229: on_pass_cmd of the watch (run model-free when wake1229.sh passes). At or after 12:00 PST 12-03 it
# reads /home and the data folder, appends an "End of the watch" section to NOTES.md and commits it.
# Before that time it changes nothing: the woken run does the look. Deletes nothing.
R=/home/smarton/fasth3/tt-metal; T=$R/tt-project/t1229
[ "$(date +%s)" -ge 1796328000 ] || { echo "t1229 end: not 12:00 PST 12-03 yet; nothing written"; exit 0; }
grep -q '^## End of the watch' "$T/NOTES.md" && { echo "t1229 end: already written"; exit 0; }
cd "$R" || exit 1
g() { awk -v m="$1" 'BEGIN{ if (m == "") print "not read"; else printf "%.1f G", m/1024 }'; }
t=$(TZ=America/Los_Angeles date '+%H:%M %Z %m-%d')
f=$(df -BM --output=avail /home | tail -1 | tr -dc 0-9)
d=$(tt-project/harness/bin/fasth3-cpu timeout 170 du -sxBM /home/smarton/fasth3/data 2>/dev/null | cut -f1 | tr -dc 0-9)
c=$(tt-project/harness/bin/fasth3-blx04-disk 2>&1); rc=$?
{ cat "$T/NOTES.md"
  printf '\n## End of the watch (%s)\n\n' "$t"
  printf -- '- /home free: %s. Data folder: %s.\n' "$(g "$f")" "$(g "$d")"
  printf -- '- Submit check `fasth3-blx04-disk`: exit %s%s.\n' "$rc" "${c:+ ($c)}"
  printf -- '- A new leaf needs 372 G free before its build; submits are refused under 300 G free or over 1300 G in the data folder.\n'
  printf -- '- Freed by this task: 72.8 G by du, about 49.2 G real, in 9 deletes (rows in `tt-project/t1147/deleted.log`), unless a later section above says more.\n'
} > "$T/NOTES.md.new" && mv "$T/NOTES.md.new" "$T/NOTES.md"
tt-project/harness/bin/tp-commit "tt-project: t1229 end of the watch: /home $(g "$f") free, data folder $(g "$d")" "$T/NOTES.md"
echo "t1229 end: /home $(g "$f") free, data folder $(g "$d"), submit check exit $rc"
