#!/bin/bash
# Task 1940, on blx04: carries the recipe run of the authors' code (bean/rec1940.sh) from box to box and keeps it going.
#  1. conditioning on yyz2-c31u02 (text encoder, VAE): when rec/<name>/ has its cond files at two looks they are pulled
#     to blx04 and pushed to yyz2-c21u08; a dead conditioning of s42 that is not made is started again (at most 3).
#     When both are home (or tiny's is dead) the 48 G text encoder on yyz2-c31u02 is removed (both hard links).
#  2. the two passes on yyz2-c21u08: started as rec-<name>-r<n> when the rig's upscaler part is made and the cond files
#     are there; started again when it is not alive and not done at two looks (a host restart, tt-buddy's broker
#     upgrade after 22:00 PST): it goes on from its own saves; at most 8 starts (tiny: 2).
#  3. each change pulls the saved small files (per-forward latents, json, logs; not the block states) to blx04.
# Names: tiny (small size, own noise, 4 threads on cores 36-39: the try-out of the whole path) and s42 (the real run).
#   ttp detach t1940-rec --step none --idle-ok "waits on the CPU boxes" -- bash tt-project/t1940/watchrec1940.sh
# State: /home/smarton/fasth3/data/t1940/rec/{<name>/,STARTS-<name>,CSTARTS,PUSHED-<name>,TE-REMOVED,watchrec.stop}
set -uo pipefail
A=yyz2-c31u02; B=yyz2-c21u08; ROOT=/home/smarton/fasth3/tt-metal; TTP=$ROOT/tt-project/harness/bin/ttp
T=/mnt/raid/smarton/fasth3-t1940; L=/home/smarton/fasth3/data/t1940/rec
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
say() { echo "$(TZ=America/Los_Angeles date +'%m-%d %H:%M:%S PST') $*"; }
rsh() { local h=$1; shift; timeout 200 "$TTP" lock --cpu $h -- $SSH $h "$@" < /dev/null; }
get() { echo "$1" | sed -n "s/.* $2=\([^ ]*\).*/\1/p"; }
pull() { # box name
  mkdir -p "$L/$2"
  timeout 1700 "$TTP" lock --cpu $1 -- "$TTP" copy -- rsync -a --partial --exclude '*-blk.pt' --exclude '*-blk.json' --exclude '*.part' --exclude '*.part.*' -e "$SSH" "$1:$T/rec/$2/" "$L/$2/" < /dev/null > "$L/pull-$2.log" 2>&1
}
logs() { mkdir -p "$L/detach-$1"; timeout 300 "$TTP" lock --cpu $1 -- "$TTP" copy -- rsync -a --partial --include '*.log' --include '*.rc' --exclude '*' -e "$SSH" "$1:$T/detach/" "$L/detach-$1/" < /dev/null > /dev/null 2>&1; }
home() { [ -s "$L/$1/cond-p1.pt" ] && [ -s "$L/$1/cond-p2.pt" ] && [ -s "$L/$1/guides.json" ]; }
report() { "$TTP" progress report result --key "$1" "$2" > /dev/null 2>&1 || true; }
mkdir -p "$L"; touch "$L/CSTARTS" "$L/STARTS-tiny" "$L/STARTS-s42"; cd "$ROOT" || exit 4
declare -A none=([tiny]=0 [s42]=0) seen=() cseen=() told=()
cnone=0; t0=$(date +%s)
while :; do
  [ -e "$L/watchrec.stop" ] && { say "watchrec.stop: leaving"; exit 0; }
  [ $(($(date +%s) - t0)) -lt 172800 ] || { say "48 h: leaving"; exit 7; }
  # 1. the conditioning on A
  need=""; for n in s42 tiny; do home $n || need="$need $n"; done
  calive=x
  if [ -n "$need" ]; then
    a=$(rsh $A "for n in $need; do echo \$n \$(bash $T/bin/rec1940.sh look \$n); done" 2> /dev/null | grep ' LOOK ')
    for n in $need; do
      l=$(echo "$a" | grep "^$n LOOK " | tail -n 1); [ -n "$l" ] || continue
      c=$(get "$l" cond); al=$(get "$l" alive); [ $n = s42 ] && calive=$al
      [ "${told[c$n]:-}" = "$c $al" ] || { say "$A $l"; told[c$n]="$c $al"; }
      if [ "$c" = 1 ]; then
        cseen[$n]=$((${cseen[$n]:-0} + 1))
        if [ ${cseen[$n]} -ge 2 ]; then
          if pull $A $n && home $n; then say "cond $n pulled: $(ls "$L/$n" | tr '\n' ' ' | cut -c1-300)"; logs $A; report "cond-$n" "t1940 conditioning $n made on $A and pulled to blx04"
          else say "cond $n: pull failed: $(tail -n 1 "$L/pull-$n.log" | cut -c1-200)"; fi
        fi
      elif [ $n = s42 ]; then
        [ "$al" -gt 0 ] && cnone=0 || cnone=$((cnone + 1))
        if [ $cnone -ge 2 ]; then
          k=$(($(wc -l < "$L/CSTARTS") + 2))
          if [ $k -le 4 ]; then
            logs $A
            out=$(timeout 290 "$TTP" lock --cpu $A -- "$TTP" detach --remote $A --dir $T/detach cond-r$k -- env CPUS=21-31,0,3 THREADS=13 bash -c "bash $T/bin/rec1940.sh cond s42 ; SIZE=tiny bash $T/bin/rec1940.sh cond tiny " < /dev/null 2>&1 | tr '\n' ' ' | cut -c1-200)
            echo "$(TZ=America/Los_Angeles date +'%m-%d %H:%M:%S PST') cond-r$k: $out" >> "$L/CSTARTS"; say "conditioning started again as cond-r$k: $out"; cnone=0
          else [ -n "${told[cstop]:-}" ] || { say "STOP: the conditioning's starts are used up"; report cond-stop "t1940 conditioning on $A: 4 starts used up, not made"; told[cstop]=1; }; fi
        fi
      fi
    done
  fi
  # the text encoder on A is no longer needed once both conditionings are home (or tiny's will not come)
  if [ ! -e "$L/TE-REMOVED" ] && home s42 && { home tiny || [ "$calive" = x ]; }; then
    if home tiny || [ "$(rsh $A "bash $T/bin/rec1940.sh look tiny" 2> /dev/null | sed -n 's/.* alive=\([0-9]*\).*/\1/p' | tail -n 1)" = 0 ]; then
      r=$(rsh $A "cd $T && b=0; f=models/qwen3vl_32b_minimax_h3_bf16.safetensors; for p in /proc/[0-9]*; do { ls -l \$p/fd; cat \$p/maps; } 2> /dev/null | grep -q qwen3vl_32b && b=1; done; [ \$b = 0 ] && [ -f \$f ] && find models dl/te -xdev -type f -samefile \$f -delete; echo TE busy=\$b left=\$(find models dl/te -xdev -type f -size +1G -name '*qwen3vl*' | wc -l) free=\$(df -BG --output=avail /mnt/raid | tail -n 1 | tr -d ' ')" 2> /dev/null | grep '^TE ' | tail -n 1)
      say "text encoder on $A: ${r:-no answer}"
      case "$r" in *"busy=0 left=0 "*) echo "$r" > "$L/TE-REMOVED"; report te-removed "t1940: the 48 G text encoder removed on $A after the conditioning; $r" ;; esac
    fi
  fi
  # 2. the cond files to B
  for n in tiny s42; do
    home $n && [ ! -e "$L/PUSHED-$n" ] || continue
    if rsh $B "mkdir -p $T/rec/$n" && timeout 900 "$TTP" lock --cpu $B -- "$TTP" copy -- rsync -a --partial -e "$SSH" "$L/$n/" "$B:$T/rec/$n/" < /dev/null > "$L/push-$n.log" 2>&1; then
      touch "$L/PUSHED-$n"; say "cond $n pushed to $B"
    else say "cond $n: push to $B failed: $(tail -n 1 "$L/push-$n.log" | cut -c1-200)"; fi
  done
  # 3. the passes on B
  names=""; for n in tiny s42; do [ -e "$L/PUSHED-$n" ] && [ ! -s "$L/$n/done-latents.json" ] && names="$names $n"; done
  if [ -n "$names" ]; then
    b=$(rsh $B "echo SETUP \$(head -n 1 $T/setup/rc.up 2> /dev/null); for n in $names; do echo \$n \$(bash $T/bin/rec1940.sh look \$n); done" 2> /dev/null)
    setup=$(echo "$b" | sed -n 's/^SETUP \(.*\)/\1/p' | tail -n 1)
    for n in $names; do
      l=$(echo "$b" | grep "^$n LOOK " | tail -n 1); [ -n "$l" ] || continue
      al=$(get "$l" alive); dn=$(get "$l" done); fwd=$(get "$l" fwd); key="$al $dn $fwd"
      if [ "${seen[$n]:-}" != "$key" ]; then
        say "$B $l"; seen[$n]=$key
        if [ "$fwd" != none ] || [ "$dn" = 1 ]; then
          pull $B $n && say "pulled $n: $(ls "$L/$n" | grep -c fwd) fwd files" || say "pull $n failed: $(tail -n 1 "$L/pull-$n.log" | cut -c1-200)"
          logs $B; report "rec-$n-d$dn-f$(echo "$fwd" | tr ',' '\n' | grep -c fwd)" "t1940 recipe $n on $B: $l; last log line: $(tail -n 1 "$(ls -t "$L/detach-$B"/rec-$n-r*.log 2> /dev/null | head -n 1)" 2> /dev/null | cut -c1-240)"
        fi
      fi
      if [ "$dn" = 1 ]; then
        [ -s "$L/$n/done-latents.json" ] || pull $B $n
        [ -s "$L/$n/done-latents.json" ] && { say "DONE $n: latents pulled"; logs $B; }
        continue
      fi
      [ "$al" -gt 0 ] && { none[$n]=0; continue; }
      none[$n]=$((${none[$n]} + 1))
      [ "$setup" = 0 ] || { [ -n "${told[setup]:-}" ] || { say "the rig's upscaler part on $B is not made yet (rc.up: ${setup:-none})"; told[setup]=1; }; continue; }
      [ ${none[$n]} -ge 2 ] || continue
      k=$(($(wc -l < "$L/STARTS-$n") + 1)); max=8; [ $n = tiny ] && max=2
      if [ $k -gt $max ]; then [ -n "${told[stop$n]:-}" ] || { say "STOP $n: $max starts used up"; logs $B; report "rec-$n-stop" "t1940 recipe $n on $B: $max starts used up, not done"; told[stop$n]=1; }; continue; fi
      if [ $n = tiny ]; then envs="CPUS=36-39 THREADS=4 SIZE=tiny"; else envs="CPUS=${CPUS:-4-31} THREADS=${THREADS:-28}"; fi
      logs $B
      out=$(timeout 290 "$TTP" lock --cpu $B -- "$TTP" detach --remote $B --dir $T/detach rec-$n-r$k -- env $envs bash $T/bin/rec1940.sh rec $n < /dev/null 2>&1 | tr '\n' ' ' | cut -c1-200)
      echo "$(TZ=America/Los_Angeles date +'%m-%d %H:%M:%S PST') rec-$n-r$k ($envs; box up since $(get "$l" up)): $out" >> "$L/STARTS-$n"
      say "start $k of $n as rec-$n-r$k ($envs): $out"; none[$n]=0
    done
  fi
  [ -s "$L/s42/done-latents.json" ] && { say "s42 is done and home: leaving"; exit 0; }
  sleep 150
done
