#!/bin/bash
# Runs ON the box (fed over ssh stdin by rm1800.sh). Guarded removal by the rule of message id 5106:
# the paths hold only our own files, nothing inside is a symlink or mount point to another place
# (find -xdev, links not followed), no process of anyone uses them; removes only those paths.
# args: MODE(check|remove) BASE ALLOW_REGEX PATTERN...   (patterns relative to BASE, globs allowed)
set -u
MODE=$1; BASE=$2; ALLOW=$3; shift 3
ME=$(id -un); bad=0
case "$BASE" in /mnt/raid/smarton/fasth3-*) ;; *) echo "REFUSE base $BASE is not a FastH3 folder"; exit 2;; esac
cd "$BASE" || exit 2
[ "$(pwd -P)" = "$BASE" ] || { echo "REFUSE base is not its own real path"; exit 2; }
shopt -s nullglob
paths=()
for pat in "$@"; do
  case "$pat" in /*|*..*|"") echo "REFUSE pattern $pat"; exit 2;; esac
  for p in $pat; do paths+=("$p"); done
done
echo "host $(hostname) base $BASE mode $MODE paths ${#paths[@]}: ${paths[*]:-none}"
[ ${#paths[@]} -gt 0 ] || { echo "NOTHING to remove (already gone)"; df -h /mnt/raid | tail -1; exit 0; }
basedev=$(stat -c %d "$BASE")
for p in "${paths[@]}"; do
  P=$BASE/$p
  [ -L "$P" ] && { echo "BAD $p is itself a symlink"; bad=1; continue; }
  n=$(find "$P" -xdev ! -user "$ME" 2>/dev/null | wc -l); [ "$n" = 0 ] || { echo "BAD $p: $n entries not owned by $ME"; bad=1; }
  n=$(find "$P" -xdev ! -type f ! -type d ! -type l 2>/dev/null | wc -l); [ "$n" = 0 ] || { echo "BAD $p: $n special files"; bad=1; }
  n=$(find "$P" -xdev -type d ! -readable 2>/dev/null | wc -l); [ "$n" = 0 ] || { echo "BAD $p: $n unreadable dirs"; bad=1; }
  devs=$(find "$P" -xdev -type d -exec stat -c %d {} + 2>/dev/null | sort -u | tr '\n' ' '); [ "$devs" = "$basedev " ] || [ ! -d "$P" ] || { echo "BAD $p: devices $devs"; bad=1; }
  n=$(awk -v P="$P" '$2==P || index($2,P"/")==1' /proc/mounts | wc -l); [ "$n" = 0 ] || { echo "BAD $p: $n mount points"; bad=1; }
  nl=0; out=0
  while IFS= read -r l; do nl=$((nl+1)); t=$(realpath -m -s "$(dirname "$l")/$(readlink "$l")")
    case "$t" in "$P"/*|"$P") ;; *) out=$((out+1)); echo "BAD link $l -> $t";; esac
  done < <(find "$P" -xdev -type l 2>/dev/null)
  [ "$out" = 0 ] || bad=1
  b=$(basename "$p")
  hits=$(ps -eo pid,ppid,user,args | awk -v s=$$ '$1!=s && $2!=s' | grep -F -e "$P" -e "/$b" -e " $b" | grep -v "grep -F" | cut -c1-200)
  [ -z "$hits" ] || { echo "BAD $p named by a process:"; echo "$hits" | head -5; bad=1; }
  for q in /proc/[0-9]*; do c=$(readlink "$q/cwd" 2>/dev/null) || continue; case "$c" in "$P"|"$P"/*) echo "BAD $p is cwd of ${q#/proc/}"; bad=1;; esac; done
  for q in /proc/[0-9]*; do [ -O "$q" ] || continue; (ls -l $q/fd 2>/dev/null; cat $q/maps 2>/dev/null) | grep -qF "$P" && { echo "BAD $p open in our process ${q#/proc/}"; bad=1; }; done
  # files of the lane that still name it (job scripts, env files, drivers), outside the removal set
  refs=$(timeout 60 find "$BASE" -xdev -maxdepth 3 \( -path "$BASE/tree-*" -o -path "$BASE/build-*" -o -path "$BASE/venv" -o -path "$BASE/models" -o -path "$BASE/cache" -o -path "$BASE/hf-home" -o -path "$BASE/uv-cache" \) -prune -o -type f -size -600k \( -name '*.sh' -o -name '*.env' -o -name '*.py' -o -name '*.procs' -o -name '*.json' \) -print0 2>/dev/null | xargs -0 -r grep -lsF -e "$b" 2>/dev/null | sed "s|^$BASE/||")
  for r in $refs; do
    skip=0; for x in "${paths[@]}"; do case "$r" in "$x"|"$x"/*) skip=1;; esac; done
    [ $skip = 1 ] && continue
    if [ -n "$ALLOW" ] && echo "$r" | grep -qE "$ALLOW"; then echo "ref (finished task, allowed) $r names $b"; else echo "BAD $r names $b"; bad=1; fi
  done
  echo "checked $p: links=$nl outside=$out size=$(timeout 60 du -xsh "$P" 2>/dev/null | cut -f1)"
done
echo "df before: $(df -h /mnt/raid | tail -1)"; a0=$(df -k --output=avail /mnt/raid | tail -1)
[ $bad = 0 ] || { echo "REFUSED: nothing removed"; exit 3; }
[ "$MODE" = remove ] || { echo "CHECK passed: nothing removed"; exit 0; }
nice -n 19 ionice -c3 rm -rf --one-file-system -- "${paths[@]}"; rc=$?
left=0; for p in "${paths[@]}"; do [ -e "$p" ] || [ -L "$p" ] && { echo "STILL THERE $p"; left=1; }; done
a1=$(df -k --output=avail /mnt/raid | tail -1)
echo "df after: $(df -h /mnt/raid | tail -1)"
echo "freed_kib $((a1-a0)) rm_rc $rc left $left at $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
[ $rc = 0 ] && [ $left = 0 ] && echo "REMOVED ok" || exit 4
