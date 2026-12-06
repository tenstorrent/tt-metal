#!/bin/bash
cd /home/smarton/fasth3/data || exit 1
T=/home/smarton/fasth3/tt-metal/tt-project/t1413
: > $T/pngdirs.tsv
for id in 1299 1302 1303 1304 1305 1306 1307 1315 1316 1317 1318 1320 1321 1324 1327 1328 1329 1332 1334 1340 1345 1351 1352 1356 1357 1360 1361 1365 1367 1369 1372 1377 1380 1385 1386 1388 1391 1392 1400 1402 1405 1407 1409; do
  timeout 200 find t$id -type f \( -name '*.png' -o -name '*.npy' \) -mmin +360 -printf '%h\t%s\n' 2>/dev/null | awk -F'\t' -v id=$id '{c[$1]++; s[$1]+=$2} END{for(d in c) printf "%s\t%d\t%.2f\n", d, c[d], s[d]/1e9}' >> $T/pngdirs.tsv
done
echo DONE >> $T/pngdirs.tsv
