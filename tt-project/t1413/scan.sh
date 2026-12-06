#!/bin/bash
cd /home/smarton/fasth3/data || exit 1
out=/home/smarton/fasth3/tt-metal/tt-project/t1413/scan.tsv
: > $out
for id in 1299 1302 1303 1304 1305 1306 1307 1315 1316 1317 1318 1320 1321 1324 1327 1328 1329 1332 1334 1340 1345 1351 1352 1356 1357 1360 1361 1365 1367 1369 1372 1377 1380 1385 1386 1388 1391 1392 1400 1402 1405 1407 1409; do
  d=t$id
  [ -d $d ] || continue
  sz=$(timeout 120 du -sh $d 2>/dev/null | cut -f1)
  timeout 120 find $d -type f \( -name '*.yuv' -o -name '*.y4m' -o -name '*.rgb' -o -name '*.raw' \) -mmin +360 -printf '%s\t%p\n' 2>/dev/null > /home/smarton/fasth3/tt-metal/tt-project/t1413/cand.$id.tsv
  n=$(wc -l < /home/smarton/fasth3/tt-metal/tt-project/t1413/cand.$id.tsv)
  b=$(awk '{s+=$1}END{printf "%.1f", s/1e9}' /home/smarton/fasth3/tt-metal/tt-project/t1413/cand.$id.tsv)
  echo -e "$id\t$sz\t$n\t${b}G" >> $out
done
echo DONE >> $out
