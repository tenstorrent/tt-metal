#!/bin/bash
# fin1064.sh: the last mechanical steps of task 1064 (CPU only). While emu1064, zoom1064 and page1064 run it sends the
# 'result: ABSENT <arm>' note of RULE.txt once per arm, as soon as both seeds of the arm are scored; when all three
# have ended it adds the playable copies of the zoom clips and writes the tables and the page.
set -u
R=/home/smarton/fasth3/tt-metal; PY=$R/python_env/bin/python; D=/home/smarton/fasth3/data/t1064; T=$R/tt-project/t1064
C=$R/tt-project/harness/bin/fasth3-cpu; RUN=$R/tt-project/state/runs/3869
absent() {
    nice -n 19 "$PY" -I "$T/report1064.py" absent | while IFS='|' read -r arm text; do
        grep -qx "$arm" "$D/absent-noted.txt" 2>/dev/null && continue
        ttp note "$text" && echo "$arm" >> "$D/absent-noted.txt" && echo "noted ABSENT $arm"
    done
}
while :; do
    absent
    [ -e "$RUN/emu1064.rc" ] && [ -e "$RUN/zoom1064.rc" ] && [ -e "$RUN/page1064.rc" ] && break
    sleep 60
done
absent
echo "rc: emu $(cat $RUN/emu1064.rc) zoom $(cat $RUN/zoom1064.rc) page $(cat $RUN/page1064.rc)"
"$C" "$T/page1064.sh" copies || echo COPIES-FAILED
nice -n 19 "$PY" -I "$T/report1064.py" emu > "$D/table-emu.txt" 2>&1 || echo EMU-TABLE-FAILED
nice -n 19 "$PY" -I "$T/report1064.py" pop > "$D/table-pop.txt" 2>&1 || echo POP-TABLE-FAILED
nice -n 19 "$PY" -I "$T/report1064.py" page || echo PAGE-FAILED
ttp progress report result --key t1064-fin "tables of step 2 and the page written: $D/table-emu.txt, /home/smarton/fasth3/private/fine-noise/chili-pipeline/index.html" || true
echo FIN-DONE
