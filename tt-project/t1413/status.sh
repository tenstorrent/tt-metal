#!/bin/bash
cd /home/smarton/fasth3/tt-metal
for id in 1299 1302 1303 1304 1305 1306 1307 1315 1316 1317 1318 1320 1321 1324 1327 1328 1329 1332 1334 1340 1345 1351 1352 1356 1357 1360 1361 1365 1367 1369 1372 1377 1380 1385 1386 1388 1391 1392 1400 1402 1405 1407 1409; do
  echo -e "$id\t$(tt-project/harness/bin/ttp task FastH3 show $id 2>&1 | sed -n 2p | cut -c1-80)"
done > tt-project/t1413/status.tsv
echo DONE >> tt-project/t1413/status.tsv
