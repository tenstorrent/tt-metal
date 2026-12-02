#!/bin/bash
# t1141: delete regenerable caches of finished tasks. Each folder is re-checked (check1141.sh: look,
# size, last write over 24 h ago, no open task names it, no symlink resolves into it, no open file)
# directly before its rm. Every rm carries a literal absolute path. Niced, on cores 16-31.
T=/home/smarton/fasth3/tt-metal/tt-project/t1141
N="nice -n 19 taskset -c 16-31"
ok() {
  "$T/check1141.sh" "$1" > "$T/last-check.txt" 2>&1
  cat "$T/last-check.txt" >> "$T/checks-at-delete.log"
  s=$(awk '/^OK /{print $3}' "$T/last-check.txt")
  [ -n "$s" ] || echo "$(TZ=America/Los_Angeles date '+%F %T %Z') kept $1: $(grep -E '^SKIP' "$T/last-check.txt" | cut -c1-200)" >> "$T/deleted.log"
  [ -n "$s" ]
}
logit() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') deleted $1 size $s rm-rc $2" >> "$T/deleted.log"; }

ok /home/smarton/fasth3/data/t1003/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t1003/jit; logit /home/smarton/fasth3/data/t1003/jit $?; }
ok /home/smarton/fasth3/data/t974/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t974/jit; logit /home/smarton/fasth3/data/t974/jit $?; }
ok /home/smarton/fasth3/data/t1006/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t1006/jit; logit /home/smarton/fasth3/data/t1006/jit $?; }
ok /home/smarton/fasth3/data/t1001/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t1001/jit; logit /home/smarton/fasth3/data/t1001/jit $?; }
ok /home/smarton/fasth3/data/t962/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t962/jit; logit /home/smarton/fasth3/data/t962/jit $?; }
ok /home/smarton/fasth3/data/t1065/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t1065/jit; logit /home/smarton/fasth3/data/t1065/jit $?; }
ok /home/smarton/fasth3/data/t1007/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t1007/jit; logit /home/smarton/fasth3/data/t1007/jit $?; }
ok /home/smarton/fasth3/data/t1013/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t1013/jit; logit /home/smarton/fasth3/data/t1013/jit $?; }
ok /home/smarton/fasth3/data/t1059/dit_cache && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t1059/dit_cache; logit /home/smarton/fasth3/data/t1059/dit_cache $?; }
ok /home/smarton/fasth3/data/t1045/dit_cache && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t1045/dit_cache; logit /home/smarton/fasth3/data/t1045/dit_cache $?; }
ok /home/smarton/fasth3/data/t1039/dit_cache && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t1039/dit_cache; logit /home/smarton/fasth3/data/t1039/dit_cache $?; }
ok /home/smarton/fasth3/data/t1037/dit_cache && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t1037/dit_cache; logit /home/smarton/fasth3/data/t1037/dit_cache $?; }
ok /home/smarton/fasth3/data/t1036/dit_cache && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t1036/dit_cache; logit /home/smarton/fasth3/data/t1036/dit_cache $?; }
ok /home/smarton/fasth3/data/t1030/dit_cache && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t1030/dit_cache; logit /home/smarton/fasth3/data/t1030/dit_cache $?; }
ok /home/smarton/fasth3/data/t927/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t927/jit; logit /home/smarton/fasth3/data/t927/jit $?; }
ok /home/smarton/fasth3/data/t900/jit_base && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t900/jit_base; logit /home/smarton/fasth3/data/t900/jit_base $?; }
ok /home/smarton/fasth3/data/t857/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t857/jit; logit /home/smarton/fasth3/data/t857/jit $?; }
ok /home/smarton/fasth3/data/t962/dit_cache && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t962/dit_cache; logit /home/smarton/fasth3/data/t962/dit_cache $?; }
echo "figure-after $(TZ=America/Los_Angeles date '+%F %T %Z'): $($N timeout 600 du -sxBG /home/smarton/fasth3/data 2>/dev/null | cut -f1) df-free $(df -BG --output=avail /home | tail -1)" >> "$T/deleted.log"
echo "del-end"
