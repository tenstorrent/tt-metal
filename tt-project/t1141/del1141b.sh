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

ok /home/smarton/fasth3/data/t974/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t974/jit; logit /home/smarton/fasth3/data/t974/jit $?; }
ok /home/smarton/fasth3/data/t916/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t916/jit; logit /home/smarton/fasth3/data/t916/jit $?; }
ok /home/smarton/fasth3/data/t1001/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t1001/jit; logit /home/smarton/fasth3/data/t1001/jit $?; }
ok /home/smarton/fasth3/data/t985/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t985/jit; logit /home/smarton/fasth3/data/t985/jit $?; }
ok /home/smarton/fasth3/data/t977/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t977/jit; logit /home/smarton/fasth3/data/t977/jit $?; }
ok /home/smarton/fasth3/data/t962/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t962/jit; logit /home/smarton/fasth3/data/t962/jit $?; }
ok /home/smarton/fasth3/data/t960/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t960/jit; logit /home/smarton/fasth3/data/t960/jit $?; }
ok /home/smarton/fasth3/data/t990/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t990/jit; logit /home/smarton/fasth3/data/t990/jit $?; }
ok /home/smarton/fasth3/data/t932/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t932/jit; logit /home/smarton/fasth3/data/t932/jit $?; }
ok /home/smarton/fasth3/data/t979/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t979/jit; logit /home/smarton/fasth3/data/t979/jit $?; }
ok /home/smarton/fasth3/data/t946/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t946/jit; logit /home/smarton/fasth3/data/t946/jit $?; }
ok /home/smarton/fasth3/data/t959/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t959/jit; logit /home/smarton/fasth3/data/t959/jit $?; }
ok /home/smarton/fasth3/data/t889/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t889/jit; logit /home/smarton/fasth3/data/t889/jit $?; }
ok /home/smarton/fasth3/data/t791/jit && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t791/jit; logit /home/smarton/fasth3/data/t791/jit $?; }
ok /home/smarton/fasth3/data/t871/jit_c1 && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t871/jit_c1; logit /home/smarton/fasth3/data/t871/jit_c1 $?; }
ok /home/smarton/fasth3/data/t871/jit_c2 && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t871/jit_c2; logit /home/smarton/fasth3/data/t871/jit_c2 $?; }
ok /home/smarton/fasth3/data/t871/jit_rt && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t871/jit_rt; logit /home/smarton/fasth3/data/t871/jit_rt $?; }
ok /home/smarton/fasth3/data/t900/jit_c1 && { $N rm -rf --one-file-system /home/smarton/fasth3/data/t900/jit_c1; logit /home/smarton/fasth3/data/t900/jit_c1 $?; }
echo "figure-after-2 (scan started $(TZ=America/Los_Angeles date '+%F %T %Z')): $($N timeout 600 du -sxBG /home/smarton/fasth3/data 2>/dev/null | cut -f1) df-free $(df -BG --output=avail /home | tail -1) (scan ended $(TZ=America/Los_Angeles date '+%T %Z'))" >> "$T/deleted.log"
echo "del-end"
