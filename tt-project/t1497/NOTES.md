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
