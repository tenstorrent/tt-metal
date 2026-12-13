#!/bin/bash
# t1735: ErosMax scene W (woman pictures) then the tag-prompt arm (man pictures) on yyz2-d35u02, each step resent on exit 7 / 75 / 255
# until done (state in data/t1735/chaing.state). Pictures and prompt go to the box by send1735d.sh under the lock hold.
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1735; ST=$D/chaing.state; touch $ST
V=/home/smarton/fasth3/private/voice-ref
PW=wanc-s42,wvw-s42
P1=anc-s42,vb-s42,va-s42,anc-s43,vb-s43,va-s43,anc-s44,vb-s44,va-s44
P2=wanc-s42,anc-s42,va-s42,vb-s42,anc-s43,va-s43,vb-s43,anc-s44,va-s44,vb-s44
step() { # name label mode plan [promptfile-on-box]
  grep -qx "$1" $ST && return 0
  local i=0 rc
  while [ $i -lt 30 ]; do
    i=$((i+1)); bash $P/t1735/send1735d.sh "$1-$i" 570 "$2" "$3" "$4" $5 > /dev/null 2>&1; rc=$?
    echo "$(date '+%F %T') $1-$i rc $rc" >> $D/chaing.log
    [ $rc = 0 ] && { echo "$1" >> $ST; return 0; }
    case $rc in 7|75|255) sleep 90 ;; *) return $rc ;; esac
  done; return 1
}
export T1735_PICS_LOCAL=$V/set-woman
step gwarm eros-w ref $PW && step gw eros-w ref $P1
unset T1735_PICS_LOCAL
export T1735_PROMPT_LOCAL=$P/t1735/prompt-tag.txt
step gtag eros-tag ref $P2 /mnt/raid/smarton/fasth3-d35u02/t1735/prompt-tag.txt
echo "$(date '+%F %T') chain-g done/stop" >> $D/chaing.log
