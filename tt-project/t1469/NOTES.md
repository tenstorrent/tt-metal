# Task 1469: the LightX2V reference once at video shift 12 (held pose beside the shift 6 run of task 1438)

Cells: rule (done), host, render, rows, look, cleanup. No device job, nothing lands (`no_push`).

## State (run 5448, 2026-12-07 21:15 PST)

- **rule: done.** Addendum appended to `/home/smarton/fasth3/private/pulse/held-ref/SETTINGS.txt` at 20:40 PST 12-07,
  before anything of the shift 12 render was staged. Old file 3,704 bytes, sha256 9197de0f...4344; new 7,711 bytes,
  sha256 24a51175...1542; the first 3,704 bytes are unchanged. The line: hold gone at shift 12 = held 2 % or less in W
  and in M, both rows readable (mean step 0.3 grey levels or more), and the fur-window sheets and the difference video
  under the colour video show no held frames either; still there = 5 % or more in W or M; between = not decided
  (reported as less or more than at shift 6, never as gone); numbers and look disagree = first-pass miss, never dropped.
- **host: not started.** The route to the Beanfield boxes (the Mac bridge's forwards on blx04) is down since about
  20:19 PST 12-07: no listener on 127.0.0.1:2251 (yyz2-d30u08) or :2254 (yyz2-d26u02) at each read up to 21:12 PST.
  The coordinator's probe pattern `225[2-4]` does not cover 2251, the first-choice box's port.
  Quad's row for d30u08 read "free" at 20:35 PST but was made with the box not answering ssh; task 1446 found Quad's
  12 h tray soak (unit `tray-reliability.service`, `reliability.sh`) still running there, due to end about 04:00 PST
  12-08, and Quad's next run on the box is its task #15302 at 04:05 PST 12-08. The second choice, yyz2-d26u02, still
  carries task 1437's Mystic render (no `/home/smarton/fasth3/data/t1437/state/FINAL`).
- Nothing was run on blx04's CPUs in the render's place (update of 20:34 PST). `post1469.sh` and `rows1469.py` have
  never run: they first run on the real clip (through the watcher); a failure shows as the post's rc in its note.
- **Open before the chain's launch:** `ttp killscan bean/go1469.sh` flags line 52: the facts read finds weka's busy
  cores with `ps -eo psr,pcpu,comm | awk` on the box (core numbers only, no pid, no kill follows). Replace it by a
  /proc read tried on the box first (read-only, through `ttp lock BOX --`), or launch the chain with
  `ttp killscan --shim DIR` stand-ins on PATH. The other scripts scan clean.

## What is in this folder

- `bean/job1469.sh`: the job on the box. Task 1438's job with `--lx-shift 12`, nice 19 on set-up and render, idle I/O,
  refuses over 28 threads, safetensors-only check after the download. Runner `tt-project/t1438/ref1438.py` unchanged
  (it records `"video_shift"` in record.json and the sigmas in run.log: 0.972973, 0.923077, 0.8 at shift 12).
- `bean/stage1469.sh ALIAS`: stages small files; noise and text conditioning are task 1438's own files
  (`/home/smarton/fasth3/data/t1438/noise-s44`, `ref-s44/text-state.pt`), so the request is the same.
- `bean/busy1469.sh`: read-only look at a box (quad soak, other FastH3 render, tray test sign, process not ours; info
  lines for our scoring and the broker's validator).
- `bean/go1469.sh`: the chain on blx04 (pick a box, note to Quad, change record, stage, start, guard, watch).
- `bean/watch1469.sh`, `post1469.sh`, `rows1469.py`: watcher, the rows on blx04 (through fasth3-cpu), side rows.
  Output folder `/home/smarton/fasth3/private/pulse/held-ref-shift12` (never `held-ref`: that is the shift 6 run's).
- `bean/watchdog1469.sh`: on the box, started by the job: stops the render at once on Quad's soak or on a process
  that is not ours twice 30 s apart, asks it to leave at the next saved forward on a tray test sign (the guard on
  blx04 needs the ssh route; this one does not).
- `post1469.sh` writes into the output folder: `ROWS.txt`, `first-pass.txt`, `BESIDE.txt` (shift 12 table, task 1438's
  shift 6 table, and the shift 6 clip measured again in the same run as a control), sheets with shift 12, shift 6 and
  twin rows, `diff-*.mp4` and `stack-*.mp4` (difference under colour), `pair-shift6.mp4`, `pair-twin.mp4`, one raw
  x264 export per clip (`clip-ref12.mp4`, `clip-ref6.mp4`, `clip-twin.mp4`) and `SIDE.txt` (rows1469.py: detail and
  luma at frames 0, 8, 24, 120, bands, sign-text, leaves and fur flicker).
- `probe-start.sh`: model-free start wait (route up, Quad's row free, made with the box answering and with 2.5 h
  left, lock free, no soak; d26u02 only after task 1437's FINAL; passes anyway at `LATE`, 05:30 PST 12-08, so a model
  run decides; reason of each read in `/home/smarton/fasth3/data/t1469/probe-start.state`).
- `probe1469.sh clip|all [CAP] [RATE_BY]`: the render wait (chain `go1469d`, run folder from `chain.run`, box from
  `go.state`).
- Chain exit codes: 5 change record, staging or start failed; 6 a box Quad's row gives us was refused 5 times (or the
  resume box is not free); 7 no box in 3 h; 1 the render died; 2 left or stopped (then launch again with `RESUME=1`:
  it re-checks the box and starts job `bean1469rN` from the saved forwards).

## Decisions

- A start on a box needs: Quad's row starts with "free" and its column 6 does not say "did not answer ssh"; its
  `until` column open or at least 2.5 h ahead; `ttp occupancy BOX --step test` rc 0; `ttp lock --probe`; the look has
  no blocking line; 220 GB available; the weka cores are not in 4-31.
- Guard while it renders: Quad's row not free or a soak line = stop at once (state is kept per forward); `until` less
  than 90 min ahead = leave at the next saved forward, 10 min = stop at once; tray test sign = leave at the next saved
  forward; a process not ours twice 30 s apart = stop at once. The broker's validator and our own scoring only inform
  (task 1437 yielded to both on d26u02; neither is an ask or a serving worker).
- The render lasts about 4.3 h (78 min a forward; clip after about 5.6 h with set-up, x0 decodes after that).
  Obligation o569 is due 12:00 PST 12-08.

## Exact next step

0. Settle the killscan line of `bean/go1469.sh` (State above).
1. `bash tt-project/t1469/probe-start.sh` passes (or the late epoch): re-read Quad's row
   (`/home/smarton/quad/results/yyz2-803/box-status.tsv`) and tt-buddy's file
   (`/home/smarton/tt-buddy-work/tt-project/state/free-device-boxes.json`), `ttp machines change list BOX`,
   `ttp machines activity BOX`, `ttp occupancy BOX --step test`.
2. Start the chain (it sends the one note to Quad, records the change, stages, starts, watches):
   `tt-project/harness/bin/ttp detach --resumable --step none --idle-ok "waits on a Beanfield box and on its render" go1469d -- bash /home/smarton/fasth3/tt-metal/tt-project/t1469/bean/go1469.sh`
3. Hand off `waiting` on `bash tt-project/t1469/probe1469.sh clip`.
