#!/bin/bash
# t1735: ErosMax jobs on yyz2-d35u02, in order, each resent on exit 7 / 75 / 255 until done (state in data/t1735/chaind.state).
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1735; ST=$D/chaind.state; touch $ST
P1=wanc-s42,wvw-s42
P2=va-s42,vb-s42,anc-s42,nva-s43,nvb-s43,anc-s43,va-s43,vb-s43,nva-s44,nvb-s44,anc-s44,va-s44,vb-s44
P3=wfl-s42,fl-s42,fl-s43,fl-s44
step() { # name label mode plan
  grep -qx "$1" $ST && return 0
  local i=0 rc
  while [ $i -lt 14 ]; do
    i=$((i+1)); bash $P/t1735/send1735d.sh "$1-$i" 570 "$2" "$3" "$4" > /dev/null 2>&1; rc=$?
    echo "$(date '+%F %T') $1-$i rc $rc" >> $D/chaind.log
    [ $rc = 0 ] && { echo "$1" >> $ST; return 0; }
    case $rc in 7|75|255) sleep 60 ;; *) return $rc ;; esac
  done; return 1
}
step warm eros-ref ref $P1 && step ref eros-ref ref $P2 && step fl eros-fl fl $P3
echo "$(date '+%F %T') chain done/stop" >> $D/chaind.log
