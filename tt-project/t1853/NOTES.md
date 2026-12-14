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

## 22:34 PST update (coordinator, turn 7230.3) and note 2
- Note 2 to Quad: id ed945057b8dea05c, sent 22:36:05 PST as `ttp note --reply 22a185526ed30bad` (Quad task 15922's
  ask for 20-minute gaps on yyz2-c21u08 and yyz2-d30u08); text in `quad-note-2.txt`. It replaces note 1: gaps as
  'after render X ends' for when the rollout resumes (Quad's note 342290b58bc6169a: the reboots of d35u02, c21u08 and
  d30u08 are off until its c31u02 proof is done), the device-side line (a window note 15 minutes ahead lets FastH3
  stop new sends; free when the broker shows no FastH3 job), and for yyz2-c31u02 only: nothing of FastH3 starts there
  until Quad's free note.
- yyz2-c31u02: Quad has it from 22:40 PST for about 2.5 h (held machine-wide until about 01:15 PST). NO ssh there;
  it is out of read1853.sh.
- Task 1792's 6-step first + last render does not go to yyz2-c31u02: it runs on yyz2-c21u08 or yyz2-d30u08 (its
  hand-off: it stays in the queue on yyz2-c21u08, rows about 03:30 PST). Count it where it runs.
- Obligation o919: progress filed 22:37 PST; the receipt is due after note 3.

## Next step (the wake at 00:30 PST 12-14): note 3 to Quad by 00:45 PST
1. Read /tmp/t1853-read2.txt if the wake wrote it, else `bash tt-project/t1853/read1853.sh > /tmp/t1853-read2.txt 2>&1`
   (read-only, one ssh each to d35u02, c21u08, d30u08; never to c31u02).
2. From it: (a) yyz2-d30u08: minutes a forward of task 1841's arm A (`forward N: X min` lines, or the block lines: 50
   blocks a forward), so the PST times at which its forwards land and its end; (b) where task 1792's 6-step render
   runs (a ref1517 process with `--steps 6`, folder ref-fl-s42-f6 on c21u08 or d30u08), its forward times and end;
   (c) yyz2-c21u08: did the bf16 control end; (d) yyz2-d35u02: both renders ended (no ref1770/ref1517 process)?
   (e) `uptime -s`: a reboot since 22:36 PST? then say which render died and that it resumes on relaunch.
3. Send ONE note `ttp note --reply 22a185526ed30bad "<text>"` (file under 1000 characters, PST, last line
   `[Authored by AI]`): per box 'after render X ends, about HH:MM PST', the times forwards land on d30u08 and on the
   6-step render's box, d35u02 free or not. Keep the text in `quad-note-3.txt`.
4. `ttp note` the id; `ttp obligation receipt o919 "<note ids, files>"`; `tp-commit` the files; result.json `done`
   with `message` (note ids and texts, the table, no render lost), `no_push`.
Never stop, pause or restart a render; no device job; nothing written on a box.
