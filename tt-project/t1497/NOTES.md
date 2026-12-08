# Task 1497: blx04 chips' clock and extra cycles in Flash attention (read-only check)

State 2026-12-08 02:55 PST: steps 1 and 3 read; steps 2, 4, 5, 6 open. No device job, nothing written on the box.

B = tt-project/worktrees/t1442-build (commit 74d30a3909cd, the tree jobs 030 and 032 of task 1491 ran on).

## 1. Is cycles per ns the chip clock? Yes.
- The ops CSV's cycle columns are the chip's own wall-clock counter, which counts AICLK cycles
  (B/tt_metal/impl/streaming_profiler/ops_csv.cpp; B/tt_metal/api/tt-metalium/experimental/streaming_profiler.hpp:124-180,
  `frequency_ghz()`: "The device's average clock frequency over the zone").
- The ns column is host time. One idle eth core per chip samples the counter against the chip's 50 MHz reference clock
  every 80 ns (B/tt_metal/hw/inc/hostdev/streaming_profiler_common.h:274-362; B/tt_metal/tools/profiler/STREAMING_PROFILER_DETAILED.md:455-472);
  job 030's log: link sync scatter 0.84 ns, link pairs rms 1.17 ns.
- Own check on job 030's CSV (clock1497.py, /home/smarton/fasth3/data/t1497/clock-10s.txt): rows before the model's forwards sit on
  1350.00 MHz (2,886 short rows exactly on that PLL step); inside a forward single rows read 1,094-1,354 MHz, median 1,197, and do not
  sit on the 6.25 MHz grid (3.9 % within 0.1 MHz, chance 3.2 %): the clock moves inside a row. Along the forward: 1,237 MHz in the
  first 5 % of its programs, 1,171-1,177 in the middle, 1,193 in the last 5 %.

## 2. Clock each chip reports
- Broker logs (/var/log/tt-device-broker, 2,069 files since 12-02): 207 device-open lines, all "AICLK settled at 1343 MHz, within 5% of
  the requested 1350 MHz" (telemetry, read at open, idle).
- Quad's health-check jobs (e.g. job 089, 2026-12-02_060643_089.log:238-241) print telemetry AICLK per chip under their heavy load:
  every chip "@1350", VCORE mean 768-800 mV, min 667-702 mV.
- No record holds telemetry AICLK or the winning arbiter during a Flash forward (to confirm).

## 3. What sets it (sources under B/tt_metal/third_party/umd/tt-umd/)
- Host asks for the busy state with target 1350 MHz: api/tt-umd/arch/blackhole_implementation.hpp:276-277 (busy 1350, idle 800);
  src/tt_device/firmware/blackhole_device_firmware.cpp:167-187.
- Firmware caps AICLK by the lowest enabled max arbiter: api/tt-umd/types/telemetry.hpp:107-124 (FMAX, TDP, FAST_TDC, TDC, THERMAL,
  BOARD_POWER, VOLTAGE, GDDR_THERMAL, DOPPLER_SLOW, DOPPLER_CRITICAL, HOST_FMAX); read with
  FirmwareInfoProvider::get_aiclk_arbitration() (api/tt-umd/firmware/firmware_info_provider.hpp:461-473; winning arbiter from firmware 19.7).
- Which arbiter wins on blx04 in a Flash forward: not on record. Assumption until read.

## 4. The 8 chips (device ids 3, 7, 11, 15, 16, 20, 24, 28): open (positions to map).
## 5. The read for another box: open.
## 6. Notes to tt-buddy and Quad: open.

## Sizes from task 1491 (ms a forward, mean chip)
10 s: clock under load +183.0, extra cycles on 24 chips +65.1 of the 1,476 ms attention op. 15 s: +404.0, +78.5.

## State at 02:58 PST (after the 3rd compaction)

### 2. Clock each chip reports: done from records
Broker logs `/var/log/tt-device-broker` (since 12-02), read with `ttp lock --shared blx04`:
- 207 device opens, every one "UMD | AICLK settled at 1343 MHz, within 5% of the requested 1350 MHz" (telemetry at open, one 6.25 MHz step under 1350).
- Quad's health check (12 logs, 12-02 06:06 to 12-04 07:26 UTC file names; e.g. `2026-12-02_060643_089.log`) prints per chip "VCORE tray N under load (heavy chunk; mean [min-max] mV @ AICLK MHz)": 384 chip reads, 382 @1350, 2 @800 (job 146, two idle chips). VCORE mean 768-800 mV, min 662-702 mV. Its heavy chunk is 2 s long.
- Sulphur's worker at start: "clock cap: 32/32 chips uncapped (restore accepted, no host cap read back)" (170 lines); at leaving: "clock idle: 32/32 chips at idle ... sysfs clock: 32/32 confirmed" (173 lines).
- Broker health gate after a job: "busy AI clock (max 1350 MHz), idle ceiling 800 MHz".
- No line with "max-arbiter", "failed to settle" or "throttl" in any log. No record holds a telemetry clock or the winning arbiter during a Flash forward.
Profiler rate (clock1497.py on job 030, `/home/smarton/fasth3/data/t1497/clock-10s.txt`): three forwards in a row 1,182.0 / 1,178.6 / 1,177.7 MHz; inside a forward the first 5 % reads 1,237, the next 5 % 1,193, then 1,171-1,177 held (chips 1,104-1,214), last 5 % 1,193. Rows before the forwards: 2,886 rows at exactly 1350.00. Per chip in the forward: min 1,120.8 (chip 15), max 1,209.9 (chip 12). Long rows do not sit on one 6.25 MHz step.
Open tension: health check reads @1350 under its 2 s heavy chunk, the profiler measures 1.12-1.21 GHz in Flash. Question for the owners (note).

### 4. The 8 chips: mapped (job 030's own files under `/home/smarton/fasth3/data/t1491/out/pr2/generated/`)
`inspector/mesh_devices_log.yaml`: mesh shape [4, 8], devices by row:
row 0: 0 1 2 3 27 26 25 24 / row 1: 4 5 6 7 31 30 29 28 / row 2: 12 13 14 15 23 22 21 20 / row 3: 8 9 10 11 19 18 17 16.
The 8 chips are columns 3 and 7 of the 8-long axis (the sequence-parallel, K/V ring axis), in all 4 rows.
`fabric/asic_to_fabric_node_mapping_rank_1_of_1.yaml` (umd id: tray, location on tray): 3: T1 L4; 7: T1 L8; 11: T2 L4; 15: T2 L8; 16: T4 L1; 20: T4 L5; 24: T3 L1; 28: T3 L5.
Each row of the mesh is 4 chips of tray 1 or 2 (columns 0-3), then 4 chips of tray 3 or 4 (columns 4-7). Columns 3 and 7 are the last chip of each tray's 4-chip run: column 3's next ring neighbour (column 4) and column 7's (column 0, the wrap) are on another tray. Two per tray, all four trays.
Still open: why these do the base cycle count (ring attention op source in B).

### Next steps, in order
1. Ring SDPA source in B: why columns 3 and 7 never wait (subagent, conclusion only).
2. Step 5 line (sync check switch name; UMD telemetry read of AICLK and AICLK_ARB_MAX under load).
3. Notes to tt-buddy and Quad (ids into this file).
4. `ttp note` ROWS blx04 chip clock (3 parts max).
5. fasth3-reconcile bucket lines; `ttp obligation progress o569`; tp-commit --check; result.json.

## State at 03:08 PST 12-08 (after the 4th compaction)

### Step 4, result: the 8 chips are the two columns that hold the box's two slowest chips
Scripts `eight1497.py`, `start1497.py`; outputs `/home/smarton/fasth3/data/t1497/eight-10s.txt`, `start-10s.txt`
(job 030, forward [13399, 14524), 47 attention programs on 114 cores).
- The 8 chips do 35.28 M cycles a program, spread over chips 0.031 M; the 24 do 37.46 M, spread 1.80 M.
  In the forward's first attention program all 32 chips do the same count (24 over 8: -0.0 %); the extra
  grows 0.6, 2.0, 2.1, 3.0 % and holds at about 7 % (p50 7.0, max 8.0).
- No launch stagger inside a program (first-to-last start 0), same gap before it on both groups.
- Sums a forward: the 8 take 1,384-1,483 ms in attention in step with their own clock; the 24 take
  1,462-1,517 ms whatever their clock (they busy-wait inside the op: `fused_op_receiver.hpp:57-69`).
- attention + to_out is the same on all 8 (1,570-1,583 ms). to_out is 92 ms on chips 15 and 20 (the least
  of all 32) and 149-196 ms on the other six: those six wait in to_out.
- Chips 15 and 20 are the slowest clocks of the box in that forward: 1,120.8 and 1,124.4 MHz; the third
  slowest is 1,149.4 (chip 22), box mean 1,177.7.
- to_out runs along mesh axis 0 (tensor parallel, `models/tt_dit/layers/linear.py:495-506`): its group of 4
  is a mesh column. Column 3 = chips 3, 7, 15, 11; column 7 = chips 24, 28, 20, 16. So the 8 chips are
  exactly the two columns of chips 15 and 20.
- Time line per chip (starts of the forward's first program taken as one moment): from block 6 on, column 3
  starts attention 9.4 ms and column 7 1.6 ms after the 24's mean; chips 15 and 20 start with their column
  (0.13 ms) and end 1.3-2.0 ms after its other three. Forward ends agree to 0.12 ms over the 32 chips.
- Cycles outside attention + to_out: chip 15 628 ms x 1.1208 = 704 M; a chip of the 24 597 ms x 1.177 =
  703 M. So that part is work with one count on every chip, and chip 15 waits nowhere.
Reading: the forward's time is its fixed cycle count over the slowest chip's clock (2,200 ms x 1,120.8 MHz
= 2,466 M cycles). Chips 15 and 20 fall behind over the first 5 blocks; their column mates wait for them in
to_out and so enter the next attention late with them; the other 24 chips wait in attention for those
columns' shards. The "extra cycles" bucket is that wait, not work: it is the clock spread seen from the
faster chips. Ring source (subagent): same schedule for every ring position; nothing in it singles out
columns 3 and 7.
Sizes (estimates, model: time = cycles / slowest clock; assumes the count does not grow at a higher clock):
attention on chip 15: 1,658.3 M / 1,120.8 = 1,479.6 ms against 1,228.3 at 1,350 MHz: +251 ms a forward
(task 1491's two buckets 183.0 + 65.1 = 248.1). Whole forward: 2,466 M / 1,350 = 1,827 ms: -373 ms a
forward, 2.2 s a 10 s clip of 6 forwards (upper bound). Split: mean clock 1,350 -> 1,178: 266 ms a forward
(1.6 s a clip); slowest chips below the mean: 107 ms a forward (0.64 s a clip). If only chips 15 and 20 ran
at the third slowest's 1,149 MHz: -54 ms a forward, 0.3 s a clip.

### Step 5, the line for task 1486 (not run)
Profiled cell: keep `ops.csv`; `clock1497.py <ops.csv> <first op id of a forward>` gives each chip's clock
under load with no setting changed. Add, on one profiled forward only (not a timed one),
`TT_METAL_STREAMING_PROFILER_SYNC_CHECK=1` (off by default; takes a third idle eth core per chip and fabric
bandwidth; logs "sync check chip N AICLK: mean, sd, range", `sync/check.cpp:389`). A telemetry read while a
forward runs (`get_aiclk()`, `get_aiclk_arbitration()`, tag AICLK_ARB_MAX, firmware 19.7 or later;
`umd/tools/telemetry.cpp:39-57`, Python `py_api_telemetry.cpp:272`) names the winning limit; it is a read,
but through the box's broker only.

### Next steps, in order
1. 15 s check: `clock1497.py /home/smarton/fasth3/data/t1491/out/pr3/ops.032.csv <first id>`: are 15 and 20
   the slowest again.
2. Notes to tt-buddy and Quad (ids here). 3. `ttp note` ROWS blx04 chip clock (3 parts max).
4. fasth3-reconcile bucket lines; `ttp obligation progress o569`, then receipt; tp-commit --check; result.json.

## State at 03:25 PST 12-08: all five cells answered, notes sent

- 15 s check (job 032, forward [13399, 14524); `/home/smarton/fasth3/data/t1497/clock-15s.txt`, `start-15s.txt`):
  chips 15 and 20 are again the two slowest (1,148.2 and 1,149.9 MHz; third 1,159.8, chip 22; mean 1,189.2,
  max 1,226.7); columns 3 and 7 start attention 13.2 and 14.7 ms after the 24's mean from block 6 on;
  forward ends agree to 0.11 ms (4,397.9 ms). Model: 4,397.9 x 1,148.2 = 5,049.7 M cycles; at 1,350 MHz
  3,740 ms, 657 ms a forward less (estimate, upper bound).
- Broker status output (`tt-device-mcp status`, read at 03:20 PST, `/home/smarton/fasth3/data/t1497/broker-status.txt`):
  35 lines, no clock, MHz or telemetry field.
- Earlier records of the clock: tasks 305 and 315 (blx01 and blx03, both retired) met "AICLK failed to
  settle ... observed 900, clamped by max-arbiter index 10" (the host limit); blx04's logs have no such
  line. No A/B of clip time against the clock on blx04 on record.
- `fasth3-reconcile bucket "attention at the slowest chip's clock over 1.35 GHz" 5.35 47 248.1 ...`: exit 0
  (251.5 ms a forward against task 1491's 183.0 + 65.1 = 248.1; a profile, not an A/B).
- Notes to the owners (text: `note-owners.txt`, 2,207 characters, sha256 ef464096b5f9): tt-buddy
  1ee6a7cf9eb562ea, Quad 968a846702f4daaf. Not waited for.
- `ttp note` ROWS blx04 chip clock, 3 parts (`rows-1.txt`, `rows-2.txt`, `rows-3.txt`).
- A check task 1486 gets for free on a Beanfield box: the chips with the fixed attention count should be
  the mesh columns of that box's slowest chips (`clock1497.py`, then `eight1497.py` with its list of 8
  edited). If they are columns 3 and 7 there too with other chips slowest, the slow-chip reading is wrong.
Next step: result.json, `ttp obligation receipt o569`, `tp-commit --check`.

## Hand-off (2026-12-08 03:16 PST)
Done: result.json of run 5555 written (status done, all five cells). Clip split and profiler overhead
(-18.5 ms a forward, profiled minus unprofiled) are task #1491's rows (`tt-project/t1491/NOTES.md` line 177;
`tt-project/t1497/rows-3.txt`). Nothing is left to run. Open: the owners' answers to the two notes.
