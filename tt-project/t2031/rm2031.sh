#!/bin/bash
# task 2031, on yyz2-c21u08 (piped to `ssh yyz2-c21u08 bash -s`, first line `set -- <check|go> <target MiB>`).
# Two fixed lists, nothing else is ever touched:
#  A. /mnt/raid/smarton/fasth3-t1932 (what done task 1932 left; ledger 10791), removed whole.
#  B. the language-model shards model-00013 .. model-00001 of the lane's raw text encoder, newest number first,
#     one file at a time, only while /mnt/raid has less than the target free. No job path of the lane opens them
#     (the text encoder loads from its device cache; NOTES.md); sha256 of each equals the project host's copy.
#     Kept always: model-00014 (the vision tower; its size and mtime key the vision tower's device cache),
#     the index, every config, tokenizer and processor file.
# Before each removal the check of message id 5106 runs again: own files only, no symlink or mount point inside,
# no process of anyone has a file open in the folder or names it, no file written in the last 30 minutes.
# `check` prints the same lines and removes nothing.
main() {
  local me L TE X mode want T a z F n s rc removed=""
  me=$(id -un)
  L=/mnt/raid/smarton/fasth3-c21u08
  TE=$L/models/minimax-h3/text_encoder
  X=/mnt/raid/smarton/fasth3-t1932
  mode=$1; want=$2
  case "$mode" in check|go) ;; *) echo "RM REFUSE mode"; exit 2;; esac
  [[ "$want" =~ ^[0-9]+$ ]] && [ "$want" -le 300000 ] || { echo "RM REFUSE target"; exit 2; }
  avail() { df -B1M --output=avail /mnt/raid | tail -1 | tr -dc 0-9; }
  T=$(mktemp -d -p "$L/tmp" rm2031.XXXXXX) || exit 3
  trap 'rm -rf -- "$T"' EXIT
  folder() {  # the 5106 check of one folder: prints its counts, returns 0 when all are zero
    local P=$1 notours links mounts open procs fresh
    [ -d "$P" ] && [ ! -L "$P" ] || { echo "  5106 $P not-a-plain-folder"; return 1; }
    notours=$(find "$P" -xdev ! -user "$me" | wc -l)
    find "$P" -xdev -type l -print0 | while IFS= read -r -d '' l; do
      t=$(readlink -m -- "$l"); case "$t" in "$P"|"$P"/*) ;; *) echo "$l -> $t";; esac; done > "$T/out"
    links=$(wc -l < "$T/out")
    mounts=$(findmnt -rn -o TARGET | grep -c -e "^$P/" -e "^$P\$")
    timeout 120 lsof -Fn 2> /dev/null | grep -e "^n$P/" -e "^n$P\$" > "$T/open"; open=$(wc -l < "$T/open")
    ps -eo pid=,user=,args= | P="$P" awk 'i = index($0, ENVIRON["P"]) { r = substr($0, i + length(ENVIRON["P"]), 1); if (r !~ /[A-Za-z0-9._-]/) print }' > "$T/procs"
    procs=$(wc -l < "$T/procs")
    fresh=$(find "$P" -xdev -type f -mmin -30 ! -name SHARDS-REMOVED-t2031.txt | wc -l)
    echo "  5106 $P notours=$notours outlinks=$links mounts=$mounts open=$open procs=$procs fresh30=$fresh"
    head -3 "$T/out" | sed 's/^/    outlink: /'; head -3 "$T/open" | sed 's/^/    open: /'; head -3 "$T/procs" | cut -c1-200 | sed 's/^/    proc: /'
    [ "$notours" -eq 0 ] && [ "$links" -eq 0 ] && [ "$mounts" -eq 0 ] && [ "$open" -eq 0 ] && [ "$procs" -eq 0 ] && [ "$fresh" -eq 0 ]
  }
  echo "RM START mode=$mode want_mib=$want free_mib=$(avail) $(date '+%F %T %Z') load=$(cut -d' ' -f1-3 /proc/loadavg)"
  ps -eo pid=,etimes=,args= | grep -F "$L" | grep -v -e 'grep -F' | cut -c1-150 | head -4 | sed 's/^/  lane-proc: /'
  # A. what task 1932 left
  if [ -e "$X" ] || [ -L "$X" ]; then
    a=$(avail)
    echo "  A $X mib=$(find "$X" -xdev -printf '%b\n' | awk '{s+=$1} END {printf "%d", s*512/1048576}') entries=$(find "$X" -xdev | wc -l)"
    find /mnt/raid/smarton/fasth3-* -xdev -maxdepth 4 -type f \( -name '*.env' -o -name '*.sh' -o -name '*.py' -o -name '*.list' -o -name 'job*.txt' \) -size -1024k \
      -not -path "$X/*" 2> /dev/null | xargs -r -d '\n' grep -l -F -- 'fasth3-t1932' 2> /dev/null | head -5 | sed 's/^/    by: /'
    if folder "$X"; then
      if [ "$mode" = go ]; then
        nice -n 19 ionice -c3 rm -rf --one-file-system -- "$X"; rc=$?
        z=$(avail); echo "RM DONE $X rc=$rc free_mib_after=$z freed_mib=$(( z - a )) gone=$([ -e "$X" ] && echo no || echo yes)"
      else echo "RM WOULD $X"; fi
    else echo "RM REFUSE $X"; fi
  else echo "RM GONE $X"; fi
  # B. language-model shards, until the target is free
  for n in 13:4875990584 12:4875990584 11:4875990584 10:4875990584 09:4875990584 08:4875990584 07:4875990584 \
           06:4875990584 05:4875990584 04:4875990584 03:4875990552 02:4875990528 01:4932328944; do
    s=${n#*:}; F=$TE/model-000${n%%:*}-of-00014.safetensors
    a=$(avail)
    [ "$a" -ge "$want" ] && { echo "RM STOP reached free_mib=$a want_mib=$want (kept: ${F##*/} and lower)"; break; }
    [ -e "$F" ] || { echo "RM GONE $F"; continue; }
    if [ -L "$F" ] || [ ! -f "$F" ] || [ "$(stat -c '%U %h %s' "$F")" != "$me 1 $s" ]; then
      echo "RM REFUSE $F not-the-file-of-the-list ($(stat -c '%U %h %s' "$F" 2>&1))"; break
    fi
    [ -f "$TE/model-00014-of-00014.safetensors" ] && [ -f "$TE/model.safetensors.index.json" ] && [ -f "$TE/config.json" ] || { echo "RM REFUSE kept files missing"; break; }
    folder "$TE" || { echo "RM REFUSE $F"; break; }
    if [ "$mode" = go ]; then
      nice -n 19 ionice -c3 rm -f -- "$F"; rc=$?
      z=$(avail); removed="$removed ${F##*/}"
      echo "RM DONE $F rc=$rc free_mib_before=$a free_mib_after=$z freed_mib=$(( z - a )) gone=$([ -e "$F" ] && echo no || echo yes)"
    else echo "RM WOULD $F free_mib=$a (one check shown; go repeats it before each file)"; break; fi
  done
  if [ -n "$removed" ]; then
    { echo "FastH3 task 2031, $(date '+%F %T %Z'): removed here for room on /mnt/raid (floor 200 G free):$removed"
      echo "No lane job opens these language-model shards: the text encoder loads from the device cache"
      echo "$L/cache/dit/minimax-h3/text_encoder. They are needed only to rebuild that cache."
      echo "Way back: copy them from the project host g15blx04:/home/smarton/models/minimax-h3/text_encoder/ (same sha256,"
      echo "list in tt-metal tt-project/t2031/sha-host.txt) into this folder. Keep model-00014 as it is: its size and mtime"
      echo "key the vision tower's device cache."; } >> "$TE/SHARDS-REMOVED-t2031.txt"
  fi
  echo "RM_END mode=$mode free_mib=$(avail) shards_left=$(find "$TE" -xdev -maxdepth 1 -name 'model-000*.safetensors' | wc -l) te_mib=$(find "$TE" -xdev -type f -printf '%b\n' | awk '{s+=$1} END {printf "%d", s*512/1048576}') $(date '+%F %T %Z')"
  df -h /mnt/raid | tail -1 | sed 's/^/DFH /'
}
main "$@" < /dev/null
