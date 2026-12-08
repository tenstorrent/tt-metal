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
