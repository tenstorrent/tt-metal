# t1589 read-only: node states, our node records, build stamps (one ssh over the shared connection)
F=/data/smarton/fasth3
date -u +"read at %Y-%m-%dT%H:%M:%SZ"
N=bh-glx-120-b02u02,bh-glx-120-b02u08,bh-glx-120-b03u02,bh-glx-120-b03u08,bh-glx-120-b04u02,bh-glx-120-b04u08,bh-glx-120-b05u02,bh-glx-120-b05u08
echo "== check --mode build"; bash $F/bin/fh-submit.sh --check --mode build --node $N 2>&1
echo "== sinfo"; sinfo -h -p bh_wan_machines -N -o '%N %T %E' 2>/dev/null | grep -vi topology
echo "== squeue partition"; squeue -h -p bh_wan_machines -o '%i %u %T %j %N %R %L %V' 2>/dev/null | grep -vi topology
echo "== nodes records"; ls -l --time-style=+%Y-%m-%dT%H:%M:%S%z $F/nodes/ 2>/dev/null | grep -E 'b0[2-5]u0[28]' 
echo "== bad tails"; for f in $F/nodes/bh-glx-120-b0*.bad; do [ -e "$f" ] && { echo "$f:"; tail -2 "$f" | cut -c1-400; }; done
echo "== built stamps"; for f in $F/trees/.*.built; do echo "$f $(sed -n 's/^build_key=//p' $f | cut -c1-12) $(stat -c %y $f | cut -c1-19)"; done
echo "== trees"; ls -d $F/trees/*/ 2>/dev/null
echo "== df"; df -BG --output=avail /data | tail -1
