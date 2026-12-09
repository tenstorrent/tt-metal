#!/bin/bash
# rowstable.sh [ROWS.txt]: one short line per clip for the report: frames, colour over the start picture with the
# trims on and off (3 decimals), and line 1's verdict.
awk '{n=$1; sub(/^ex4s-/,"",n); for(i=2;i<=NF;i++){k=$i; sub(/=.*/,"",k); x=$i; sub(/^[^=]*=/,"",x); v[k]=x}
  m=split(v["on"],a,"/"); split(v["off"],b,"/"); so=""; sf="";
  for(i=1;i<=m;i++){so=so sprintf(" %.3f",a[i]); sf=sf sprintf(" %.3f",b[i])}
  printf "%-16s f %-16s on%s | off%s | line 1 %s\n", n, v["F"], so, sf, (v["line1"]==1?"pass":"miss")}' "${1:-/home/smarton/fasth3/private/erosmax-colour/t1552/ROWS.txt}"
