# Task 1857 notes (LightX2V + reference sheet: arm s7 with first + last and on a second scene)

Measure and notes only. no_push. Rule: RULE-fl.txt (committed before any clip).

## State (run 7250, 23:40 PST 12-13)
- Box: yyz2-d30u08, through its broker with the kit (templates/broker-box/send.sh, job.sh).
  Reason: yyz2-c21u08 has 48 G free on /mnt/raid (floor 150 GB) and neither reference device weights, ref2v adapter
  files nor tree b5fe2096ada7; yyz2-d35u02 cannot build a device-weight entry in 600 s and its serving worker is busy;
  yyz2-d30u08 has both arms' device weights (4-step x1.0, 8-step x0.7), both adapter files, the tree and the inputs.
  Picker at 23:34 PST: c21u08 0 s, d35u02 660 s, d30u08 878 s. d30u08 at 23:36 PST: load 68, 18840 G free, READY, no HOLD.
- Scene A inputs: /home/smarton/fasth3/data/ref-cells-base/in-novel/ (first.png, last.png, prompt.txt, sheet.png);
  the same four files are on the box at /mnt/raid/smarton/fasth3-d30u08/t1789/in and t1810/in.
- Design: one broker job per cell (A-fl, B-start, B-fl), both arms in the job (tw first, then s7), each arm one pytest
  process: load, warm clip seed 41 (not kept), seeds 42-44. Budget 570 s. Resumes from per-clip done files.
- Nothing submitted yet. No files on the box yet.

## Next step
1. drive1857.py (from t1831/drive1831.py) + box1857.sh (from t1831/jobb1831.sh, under kit job.sh); ttp killscan.
2. Stage /mnt/raid/smarton/fasth3-d30u08/t1857 (job.env, scripts, in-A).
3. Send cell A-fl: ttp detach a1857 --idle-ok "waits on the yyz2-d30u08 broker" -- send.sh run yyz2-d30u08 1857 afl 570 ...
4. Read cell A, apply the stop rule, then cell B.

## State at 23:45 PST 12-13 (after the reads; nothing sent yet)
- Box: yyz2-d30u08 (lane T=/mnt/raid/smarton/fasth3-d30u08). Both arms' device weights are there (4-step x1.0, 8-step x0.7),
  both adapter files in $T/models/lightx2v-h3-turbo, scene A inputs in $T/t1810/in (first.png last.png prompt.txt sheet.png).
- Driver plan: tt-project/t1857/drive1857.py = drive1831.py patched (env T1857_*, T1857_CELL = A-fl / B-start / B-fl,
  arms tw and s7, last picture anchored 'last' with N_ANCHOR 2 on -fl cells, event times, chip clock from
  /sys/class/tenstorrent/*/tt_aiclk, per-frame d(n), look frames 218/226/234/240 added).
- Box script plan: tt-project/t1857/box1857.sh <cell> = jobb1831.sh's env block run twice (tw, then s7) in one broker job
  under the kit's job.sh (templates/broker-box/send.sh run yyz2-d30u08 1857 <tag> 570 ...), no lock of its own.
- Clips stay on the box (raw copies run 1 MB/s): a CPU post step on the box encodes colour + difference videos with PyAV
  (venv has av 17.1.0) and computes still-area flicker (h3_clip_measures.still_flicker in the tree there); only small
  files come back.
- Scene B candidate: old-town street, /home/smarton/fasth3/data/t1070/fixture/{first,last}.png, prompt = video_prompt of
  case.json there. No sheet of its own exists: build one in sheet1789.py's form (ginger cat panels + street panels).
- Next: write the two scripts, killscan, `ttp machines change list yyz2-d30u08`, stage $T/t1857 (job.env, scripts, in-A),
  send cell A-fl (tag afl) detached, then hand off waiting on `send.sh probe yyz2-d30u08 1857 afl`.

## State at 23:52 PST 12-13 (5th compaction of run 7250)

- Update of 23:45 PST taken (owner's agent message id 5688): besides cells A-fl / B-start / B-fl this task adds (1) a
  clean time (both arms in one job, 1-minute host load and chip clock beside each row; over load 20 = "not clean"),
  (2) still-area flicker beside the TT Console LightX2V clip of the scene on equal encodes + one 2x crop pair in motion
  (s7 beside the twin, real speed), (3) only if s7 passes A-fl: arm `s6` (same file, strength 0.7, 6 forwards,
  shifts 12 / 3), read by the same rule (s6 is not named in RULE-fl.txt; the rule file is not rewritten).
  Order 5689 (Flash work to ltx-rt-mac) changes nothing here.
- Scripts written: `mk1857.py` (patches t1831/drive1831.py into `drive1857.py`: arms tw / s7 / s6, cell by T1857_CELL,
  last picture anchored 'last' on -fl cells, chip clock, event times `ev`, per-frame d(n)), `box1857.sh <cell> [arms]`
  (the broker job's body on yyz2-d30u08; exit 7 = stopped on time, send again; resumable per clip).
- The picker is tt-buddy's `/home/smarton/tt-buddy-work/tt-project/harness/bin/beanfield-pick` (read-only). 23:49 PST it
  printed yyz2-c21u08. Box reason line: yyz2-c21u08's broker hold has ended, but the box has 52 G free on /mnt/raid
  (floor 150 GB) and neither the reference device weights, the adapter files nor tree b5fe2096ada7, and a device-weight
  build (503 s) does not fit a 600 s job beside the clips; yyz2-d35u02 takes no FastH3 job while the serving worker
  runs there; yyz2-d30u08 has both arms' device weights -> every job of this task goes to yyz2-d30u08.
- Next: stage `/mnt/raid/smarton/fasth3-d30u08/t1857` (job.env, drive1857.py, box1857.sh, in-A/), ledger entry, then
  `ttp detach a1857 --idle-ok "waits on the yyz2-d30u08 broker" -- tt-project/harness/templates/broker-box/send.sh run
  yyz2-d30u08 1857 afl 570 "t1857 cell A-fl tw + s7" -- bash /mnt/raid/smarton/fasth3-d30u08/t1857/box1857.sh A-fl`;
  probe: `tt-project/harness/templates/broker-box/send.sh probe yyz2-d30u08 1857 afl`.

## State at 00:01 PST 12-14 (6th compaction of run 7250)

- Box folder staged on yyz2-d30u08: /mnt/raid/smarton/fasth3-d30u08/t1857 (job.env, drive1857.py, box1857.sh, in-A = the
  scene and sheet of task 1831 with first + last, sha256 equal to data/ref-cells-base/in-novel). Ledger entry #10265
  (expires 12-20, undo: rm -rf of that folder).
- Cell A-fl is out: broker job 065 on yyz2-d30u08, tag `afl`, sent 23:52 PST with the kit, detached as `a1857`
  (log and rc in tt-project/state/runs/7250/a1857.{log,rc}; probe: tt-project/harness/templates/broker-box/send.sh probe
  yyz2-d30u08 1857 afl). Host load there was about 66 on 64 CPUs: the seconds rows will be 'not clean'.
- Scene B (old-town street of task 1070's fixture: data/t1070/fixture/first.png, last.png): its sheet is built by
  tt-project/t1857/sheet1857.py (sheet1789.py with the postbox + bicycles crop (690, 400, 1120, 700) in the middle row and
  the street strip (0, 250, 1344, 516) in the bottom row); inputs in /home/smarton/fasth3/data/t1857/in-B
  (first.png, last.png, sheet.png, prompt.txt). To stage on the box as t1857/in-B before any B send.
- Console: no Console LightX2V clip exists for scene A or the street. Script: tt-project/t1745/console1745.py through a
  thin wrapper (pattern t1764/console1764.py), mode e = start + last. To write: console1857.py (scene A, seeds 42-44).
- Flicker plan: raw still-area flicker per clip on the box (hm.still_flicker on the raw Y plane) for the ratio against the
  twin; Console comparison on equal encodes (libx264 veryfast crf 23, bframes=0, mbtree=0, as t1762/consoleread1762.sh),
  same code on both sides.
- 2x crop pair in motion, scene A: crop x 864..1344, y 0..384 (price tag and product-box text), twin left, s7 right.
- Next: stage in-B; write post1857.py (box CPU post step: colour mp4, difference mp4, flicker, pairs), read1857.py,
  console1857.py; when job 065 ends read cell A, apply the stop rule, then (picker first) send B-start / B-fl and s6 only
  if s7 passes A-fl 3 of 3.

## State at 00:12 PST 12-14 (7th compaction of run 7250)

- Update 00:01 PST (owner's agent message id 5706): sender proof first. DONE, PASSED, on yyz2-c21u08: broker jobs 034
  (exit 75), 036 (exit 7, by `send.sh run`), 035 (exit 7; I collected by hand before the probe passed, collect booked rc 137
  with the right 1 s; rc file says `7 1`, broker row exit 0). File /home/smarton/fasth3/data/broker-sender-proof.txt, ROWS note
  sent 00:09 PST. Box folder /mnt/raid/smarton/fasth3-c21u08/t1857 (ledger #10268, ends 12-20). Follow-up owed: collect
  should read the rc file again once the broker status says ended.
- Cell A-fl: broker job 065 on yyz2-d30u08 ended rc 0 in 401 s (collected 00:05 PST). Rows copied to
  /home/smarton/fasth3/data/t1857/out/A-fl (setup.jsonl, tw/ s7/ results.jsonl, look-/full- JPEGs; raw frames stay on the box).
  `python_env/bin/python tt-project/t1857/read1857.py /home/smarton/fasth3/data/t1857/out A-fl` prints the numeric table.
  Numeric lines (raw clips): s7 level kept 3 of 3 (M - P -9.6 / -9.8 / -9.0), soft 0 of 3 (sharpness 0.92-1.01 of the twin),
  last level -3.2..-3.5 against L (ok), no flash / jump / fade. Twin: level kept 1 of 3 (M - P -12.7 / -58.9 / -46.8), jump on
  s42 (6.46) and s43 (21.72), fade on s43 (+26.1). Noise hashes equal between arms on all seeds.
  Seconds (host load 63-66, chip clock 1350 MHz on all 32 chips: NOT clean): tw 13.38 / 12.55 / 12.89 s (4 forwards),
  s7 23.89 / 23.18 / 23.06 s (8 forwards). s7 s42: 8 forwards x 2.62 s = 20.98 + set-up 0.25 + before 1.13 + after 1.50.
- Look lines of cell A: read by three subagents (one per seed) from the full-size frames; results in the next section.
- Console LightX2V clips of scene A with first + last, seeds 42-44 (c1857, done 3 of 3):
  /home/smarton/fasth3/data/t1857/console/clips/ttc-lx-nvs-e-s4{2,3,4}/. Prompt has no reference grammar (no sheet).
- yyz2-d30u08's broker answers again (job 066 of task 1856 running at 00:09 PST, Quad's 062 queued).
- Not done yet: B-start, B-fl, the 6-forward try, post step on the box (colour + difference clips, pairs, 2x crop pair, raw
  still flicker), flicker beside Console on equal encodes, sheet page, background-stability, VBench, CELLS-base.md section,
  ROWS note of the cells, a clean time.

## State at 00:17 PST 12-14 (8th compaction of run 7250): cell A read, chain b1857 sent, hand-off `waiting`

luma lines are read on raw clips; the serving host corrects them for users.

### Cell A-fl verdict (broker job 065 on yyz2-d30u08, 12-13 23:52 PST, rc 0, 401 s; tree b5fe2096ada7, build a29b7b89691c)
- Numbers: `python_env/bin/python tt-project/t1857/read1857.py /home/smarton/fasth3/data/t1857/out A-fl` (table.json beside the rows).
- Look (three subagents, one per seed, full-size frames 8 / 24 / 60 / 120 / 180 / 235 and 218 / 226 / 234 / 240 / 242; read by the task, not a person):
  - s42 tw: cat at 24 (partly), 60, 120, 180; clean; no cut; last meets; no fade. s42 s7: cat at 60, 120, 180; clean; at 120 the
    hose reel loses its handle and disc (looks like a plain green tub: an object change, not a fail of the look line); last meets.
    Both arms: the price tag changes from the first picture's text to the last picture's (by f24 in tw, between 60 and 120 in s7).
  - s43 tw: cat at 60, 120; dark 24-218 (M-P -58.9); sign, tag, box drift, a plant shelf of neither picture at right; brightens
    218-226 (fade +26.1, jump 21.7). s43 s7: cat at 60, 120; clean; camera still; last meets; no fade.
  - s44 tw: the cat is on screen twice at f060 and f120 (doubled character: look fails); dark (M-P -46.8); shelves with bottles
    appear at right. s44 s7: cat at 24, 60, 120, 180; one cat; clean; last meets; no fade.
- **s7 passes A-fl 3 of 3** (level kept 3/3: M-P -9.6 / -9.8 / -9.0; held 3/3; look clean 3/3; last frame meets 3/3: -3.2 / -3.2 / -3.5;
  clean last second 3/3; soft 0/3: sharp/tw 1.01 1.01 / 0.97 0.94 / 0.96 0.92). The twin passes 0 of 3 by the same rule
  (s42 jump 6.46 in the last second; s43 level, jump, fade; s44 level, doubled cat). Stop rule does not apply.
- Seconds (same job, not clean: host load 63-66 on 64 CPUs; chip clock 1350 MHz on 32 chips): s7 23.89 / 23.18 / 23.06 s
  (8 forwards x 2.62 s), tw 13.38 / 12.55 / 12.89 s. Reconcile s7 s42: 1.13 before + 0.25 set-up + 20.98 forwards + 1.50 after = 23.87 of 23.89 s.

### Chain b1857 (sent 00:13 PST 12-14), `tt-project/t1857/chain1857.sh`
- Detached: `ttp detach b1857`; log and rc `tt-project/state/runs/7250/b1857.{log,rc}`.
  retry_when: `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7250/b1857.rc`
- Jobs in order, one at a time through `send.sh run` on yyz2-d30u08 (picker read before each; its first box yyz2-c21u08 has no
  reference device weights): tags `bfla` (B-fl, broker job 068, sent 00:13), `bsta` (B-start), `afl6a` (A-fl arm s6: 6 forwards,
  same file, strength 0.7, shifts 12 / 3; s6 is not named in RULE-fl.txt, read by the same rule, say so). A job stopped on time
  (rc 7) is sent once more with suffix b (clips resume). The chain stops on rc 137 / 255 / 75 / 1 (137 = a killed or hung job:
  one urgent note to Quad, nothing more there until Quad's word; no reset by us).
- Log lines to read: `grep CHAIN tt-project/state/runs/7250/b1857.log` (one `CHAIN <tag> cell <cell> rc <n>` line per job).

### Next run, in this order
1. `grep CHAIN` the log; for each ended cell: `ttp copy -- rsync -a --exclude frames.yuv yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1857/out/<cell>/ /home/smarton/fasth3/data/t1857/out/<cell>/`,
   then read1857.py `<cell>` (B cells: default arms; s6: `A-fl tw,s7,s6`), the look per clip (frames above), verdict per cell by RULE-fl.txt.
2. Box CPU post step (not written yet: post1857.py; `$T/venv/bin/python` has PyAV, cv2; nice 19, 4 threads, started by a local
   `ttp detach` + ssh): per clip a colour mp4 and the colour-over-difference sheet clip (|frame - previous| x 8, label band with
   cell / arm / seed / render date / box / tree, one encode for all), the 2x crop pair in motion at real speed (s7 beside twin;
   scene A crop x 864..1344, y 0..384; scene B x 864..1344, y 200..584), raw still-area flicker (`hm.still_flicker` in tmp/h3_clip_measures.py)
   and its ratio against the twin. Copy the mp4s back; sheet under /home/smarton/fasth3/private/fl2v-ref/.
3. Flicker beside Console on equal encodes: the three Console clips of scene A are at
   /home/smarton/fasth3/data/t1857/console/clips/ttc-lx-nvs-e-s4{2,3,4}/ (first + last, seeds 42-44); encode line of
   t1762/consoleread1762.sh line 8 on both sides, `fasth3-cpu`, same still_flicker code; 'at or under Console: yes / no'. No Console
   clip of scene B exists yet (console1857.py makes them: cases1857.json).
4. bgstab.py rows (tw folder as the dense side is wrong: say the twin is sparse; the rule's read is against the picture), VBench of cell A
   through `fasth3-score --list` (may stay owed), dated section at the end of /home/smarton/fasth3/private/fl2v-ref/CELLS-base.md,
   one ROWS note with the per-cell verdict lines, preset proposal in the hand-off if A and B pass.
5. Clean time (msg 5688 (1)): owed; every job so far ran at host load 62-68. Write the load beside the rows and say not clean.
