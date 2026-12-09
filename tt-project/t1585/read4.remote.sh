# task 1585: read-only (one ssh): why b05u08 got its .bad at 05:21:59 UTC
F=/data/smarton/fasth3; N=bh-glx-120-b05u08
echo "---TIME $(date -u '+%F %T') UTC"
echo ---STATE; sinfo -h -p bh_wan_machines -N -n $N -o '%N %T %E' | sort -u; squeue -h -w $N -o '%i %u %j %T %M %l'
echo ---BAD; cut -c1-400 $F/nodes/$N.bad
echo ---TXT; cut -c1-300 $F/nodes/$N.txt | head -12
echo ---MARKS; ls -la --time-style=+%FT%T $F/nodes/ | grep b05u08 | cut -c20-150
echo ---SACCT; sacct -n -X -j 266829,266833,266835 -o JobID,JobName%34,State,ExitCode,Start,End,NodeList 2>&1 | cut -c1-170
echo ---RUNS; ls -dt $F/runs/*b05u08* 2>/dev/null | head -4
R=$(ls -dt $F/runs/stage*b05u08* 2>/dev/null | head -1); echo "---RUNLOG $R"; tail -12 $R/run.log 2>/dev/null | cut -c1-300; cat $R/run.rc 2>/dev/null | cut -c1-200
echo ---END
