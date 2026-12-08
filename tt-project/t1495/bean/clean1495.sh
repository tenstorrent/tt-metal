#!/bin/bash
# Task 1495, by hand on blx04 once an arm's files are checked: removes our folder on the arm's box (after task 1446's
# clean-d30u08.sh).
#   clean1495.sh W|N [BOX]     without BOX: every box of the arm's go.state whose change record is not cleaned yet
# Safe to run twice. Touches only the literal path /mnt/raid/smarton/fasth3-t1495 on the box, at nice 19, idle I/O.
# It removes nothing unless (1) the arm's CLIP marker is on blx04 (FORCE=1 skips this: an arm given up), (2) no chain
# of the arm runs, (3) Quad's row for the box is free and was made with the box answering ssh, and (4) a read on the
# box itself finds no tray soak (unit tray-reliability.service inactive, no reliability.sh process) and no process of
# ours in the folder. Then it checks the folder is gone, closes the machine change, tells Quad and puts
# cleaned.<box> in go.state (which also gives the box back to the other arm).
# Exit 0: removed (or already gone), change closed, Quad told. Exit 3: not done, the reason is printed.
ARM=${1:-}
case "$ARM" in W | N) ;; *) echo "usage: clean1495.sh W|N [BOX]"; exit 3 ;; esac
R=/home/smarton/fasth3/tt-metal; TTP=$R/tt-project/harness/bin/ttp
D=/home/smarton/fasth3/data/t1495/$ARM; ST=$D/go.state; P=/mnt/raid/smarton/fasth3-t1495
TSV=/home/smarton/quad/results/yyz2-803/box-status.tsv
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
cd "$R" || exit 3
[ -f "$ST" ] || { echo "not done: no $ST"; exit 3; }
[ -e "$D/CLIP" ] || [ "${FORCE:-0}" = 1 ] || { echo "not done: the clip of arm $ARM is not on blx04 (no $D/CLIP); FORCE=1 removes the folder all the same"; exit 3; }
pid=$(head -n 1 "$D/chain.pid" 2> /dev/null | tr -dc 0-9)
if [ -n "$pid" ] && tr '\0' ' ' < "/proc/$pid/cmdline" 2> /dev/null | grep -q "go1495.sh $ARM"; then echo "not done: the chain of arm $ARM still runs (pid $pid)"; exit 3; fi
boxes=${2:-$(sed -n 's/^change\.\([^=]*\)=.*/\1/p' "$ST" | sort -u)}
[ -n "$boxes" ] || { echo "nothing to do: no change record in $ST"; exit 0; }
bad=0
for b in $boxes; do
  case "$b" in
    yyz2-c28u02 | yyz2-c28u08 | yyz2-b20u20 | yyz2-d26u08) echo "not done: $b is a serving or closed box"; bad=3; continue ;;
    yyz2-*) ;;
    *) echo "not done: $b is not a Beanfield host"; bad=3; continue ;;
  esac
  [ -e "$D/clean-$b.done" ] && { echo "already done: $(head -c 300 "$D/clean-$b.done")"; continue; }
  q=$(awk -F'\t' -v b="$b" '$1 == b || "yyz2-" $1 == b {print $2 " | " $3 " | " $6; exit}' "$TSV" 2> /dev/null)
  case "$q" in free*) ;; *) echo "not done: Quad's row for $b is not free ($q)"; bad=3; continue ;; esac
  case "$q" in *"did not answer ssh"*) echo "not done: Quad's row for $b was made without the box answering ssh ($q)"; bad=3; continue ;; esac
  out=$(timeout 1800 $SSH "$b" bash -s 2>&1 << 'EOF'
P=/mnt/raid/smarton/fasth3-t1495
soak=""
if systemctl is-active --quiet tray-reliability.service 2> /dev/null; then soak="unit tray-reliability.service is active"; fi
for d in /proc/[0-9]*; do
  if tr "\0" " " 2> /dev/null < "$d/cmdline" | grep -q "reliabilit[y]\.sh"; then soak="$soak pid ${d#/proc/} runs reliability.sh"; break; fi
done
if [ -n "$soak" ]; then echo "STATE soak ($soak)"; exit 0; fi
ours=""
for d in /proc/[0-9]*; do
  [ -O "$d" ] || continue
  c=$(readlink "$d/cwd" 2> /dev/null); e=$(readlink "$d/exe" 2> /dev/null); a=$(tr "\0" " " 2> /dev/null < "$d/cmdline")
  case "$c $e $a" in *"$P"*) ours="$ours ${d#/proc/}" ;; esac
done
if [ -n "$ours" ]; then for p in $ours; do ps -o pid=,args= -p "$p" | cut -c1-120; done; echo "STATE busy"; exit 0; fi
if [ -e "$P" ]; then nice -n 19 ionice -c 3 rm -rf /mnt/raid/smarton/fasth3-t1495; fi
if [ -e "$P" ]; then echo "STATE left"; else echo "STATE gone"; fi
hostname -s; df -h /mnt/raid/smarton | tail -n 1
EOF
  ); rc=$?
  case "$out" in
    *"STATE gone"*) ;;
    *) echo "not done on $b (ssh rc $rc): $(echo "$out" | tail -c 400 | tr '\n' ' ')"; bad=3; continue ;;
  esac
  now=$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')
  id=$("$TTP" machines change list 2> /dev/null | sed -n "s/^#\([0-9]*\) $b: task 1495: .*(arm $ARM,.*/\1/p" | tail -n 1)
  [ -n "$id" ] || id=$(grep -o '#[0-9][0-9]*' "$D/change-$b.txt" 2> /dev/null | head -n 1 | tr -d '#')
  [ -n "$id" ] || { echo "not done: $P is gone on $b, but its change record was not found (ttp machines change list): close it by hand, then run this again with the id in $D/change-$b.txt as '#<id>'"; bad=3; continue; }
  "$TTP" machines change close "$id" --why "folder removed by clean1495.sh at $now, checked gone on the box" > "$D/clean-$b.close.log" 2>&1 \
    || { echo "not done: $P is gone on $b but change $id did not close: $(tail -c 200 "$D/clean-$b.close.log" | tr '\n' ' ')"; bad=3; continue; }
  "$TTP" note --to Quad "FastH3 task 1495 (arm $ARM) is off $b: at $now, with your row for the box free and no tray soak running there, our idle folder $P was removed (nice 19; nothing else touched) and change entry $id is closed. Nothing of task 1495 runs or starts on that box. No answer needed. [Authored by AI]" > "$D/clean-$b.note.log" 2>&1
  printf '%s: %s removed on %s, change %s closed, Quad told (note rc %s). %s\n' "$now" "$P" "$b" "$id" "$?" "$(echo "$out" | tail -n 2 | tr '\n' ' ')" > "$D/clean-$b.done"
  echo "cleaned.$b=$now" >> "$ST"
  cat "$D/clean-$b.done"
done
exit $bad
