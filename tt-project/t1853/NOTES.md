# Task 1853: reboot gaps and render checkpoints for Quad (owner's message 5658, 22:18 PST 12-13)

Notes and reads only (no_push). Box clocks are UTC: PST = UTC - 8 h.

## Done, run 7231 (22:29-22:40 PST 12-13)
- Note 1 to Quad: id 614cf5804c6c0269, sent 22:33:47 PST, 947 characters, text in `quad-note-1.txt`.
- Every FastH3 CPU render found saves each forward (`forwardNN.pt`, written as .tmp then renamed) and goes on from the
  last saved forward when its driver is started again (ref1770.py, ref1517.py, ref1841.py; `--replay-only` for a run
  that died in its decode). Nothing restarts by itself after a reboot: a FastH3 worker must relaunch the driver.
- No render lost. yyz2-c21u08 did not go down (up since 12-09 14:14 PST).

| box | FastH3 render at 22:32 PST | CPUs | started PST | ends about PST | a forward | can resume |
|---|---|---|---|---|---|---|
| yyz2-d35u02 | fold check of task 1825 (ref1770.py r3, 4 forwards), pid 1423027 | 8-31 | 20:14 | 23:45 | 47 min | yes |
| yyz2-d35u02 | task 1792 authors' Flash 4-step first+last fp32 (ref1517.py), pid 1432159 | 32-55 | 20:19 | 00:05 | 45-52 min | yes |
| yyz2-c21u08 | task 1792 authors' Flash 4-step text bf16 control, pid 2875882 | 8-31 | 22:14 | 23:45 (cap 00:30) | 21 min | yes |
| yyz2-c21u08 | after it mid1792.sh starts the 6-step first+last fp32 render itself, unless task 1792 moves it to yyz2-c31u02 | 8-31 | 23:45-00:30 | 04:30 | about 45 min | yes |
| yyz2-d30u08 | task 1841 chain: arm B (one forward), then arm A (authors' voice render, 6 forwards + decode); pid 2020457 | 32-55 | 22:32 | 14:00 12-14 | about 3 h (not measured) | yes |
| yyz2-d30u08 | FastH3 broker device jobs (at most 10 min each, tt-buddy's broker) | - | - | - | - | rerun |
| yyz2-c31u02 | none (box rebooted 22:00:47 PST 12-13); task 1792's 6-step render may start there; nothing of ours past 08:30 PST 12-14 | - | - | - | - | - |

Told Quad: d35u02 zero cost from about 00:15 PST (least before: 23:45 PST, about 20 min lost); c21u08 zero cost about
23:45 PST if the 6-step render moves to c31u02, else about 04:30 PST (least: after a forward lands, about 25 min lost);
d30u08 zero cost about 14:00 PST 12-14, least-cost times "not known yet, follow by 00:45 PST"; c31u02 free now until
our note that a render started, 50 min of warning before a crash on purpose.

## Next step (the wake at 00:30 PST 12-14): note 2 to Quad by 00:45 PST
1. `bash tt-project/t1853/read1853.sh > /tmp/t1853-read2.txt 2>&1` (read-only, one ssh a box), read it.
2. From it: (a) yyz2-d30u08: minutes a forward of arm A (the `forward N: X min` lines, or the block lines: 50 blocks a
   forward) and so the PST times at which forwards 1-6 land, and the end; (b) yyz2-d35u02: both renders ended (no
   ref1770/ref1517 process, DONE files)? then it is free now; (c) yyz2-c21u08: did the control end, and did the 6-step
   render start there (`ref-fl-s42-f6`, a ref1517 process) or on yyz2-c31u02; its forward times; (d) yyz2-c31u02: a
   render of ours there or not; (e) uptime: a reboot since note 1?
3. Send ONE note: `ttp note --to Quad "<text>"`, at most 1000 characters, times in PST, last line `[Authored by AI]`:
   per box the zero-cost time and the next times a forward lands (the least-cost moments, with minutes lost), and
   what changed since note 614cf5804c6c0269. If yyz2-d35u02's window is later than about 01:00 PST or a third render
   runs there, say so (the coordinator's note 86de883d6effe901 named about 01:00 PST).
4. `ttp note` the note id, `tp-commit` these notes, result.json `done` with `message` (both note ids and texts, the
   table, no render lost), `no_push`.
Never stop, pause or restart a render; no device job; nothing written on a box.
