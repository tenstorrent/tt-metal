# CCE cache and TL1 bugs on Mimir

This note covers four bugs on a Mimir CCE. Three are in how the CCE's caches stay coherent with its TL1 SRAM. The fourth is a store to TL1 that is lost, and its cause is not yet known. For each bug the note explains what fails and why (as far as known), gives a reproduction with existing tests, and lists fixes that address the cause rather than the symptom.

| Bug | Tests that fail | Where the cause is | Reproduction |
|---|---|---|---|
| 1. [Stale L2 lines survive from one device open into the next](#bug-1-stale-l2-lines-survive-from-one-device-open-into-the-next) | `CachedRangeFlush`, `CachedFastFlush`, `NonSnoopingProducer`, `SkipLoadNeverDone` and others, depending on run order | tt-metal runtime | two tests in sequence; 4 of 4 failed |
| 2. [Snooped write lost under `NOC_SNOOP_TL_MASTER_CFG` bit 0](#bug-2-a-snooped-write-is-lost-when-noc_snoop_tl_master_cfg-bit-0-is-set) | `MimirCacheCoherenceRace.DirtyLineRace` `Cfg1`, `Cfg3`, `Cfg5`, `Cfg7` | CCE RTL, snoop master | one test, repeated; fails about half the time |
| 3. [Snooped write past 16 beats loses its cache update (GREN-1691)](#bug-3-a-snooped-write-past-16-beats-in-flight-loses-its-cache-update-gren-1691) | `MimirCacheStress.PreloadChurn`, snoop leg | CCE RTL, snoop master | one test; failed every run |
| 4. [A hart's uncached store to TL1 is occasionally lost](#bug-4-a-harts-uncached-store-to-tl1-is-occasionally-lost) | `MimirPrefetcher.PrefetchOnePagePerSessionLocal0To1` | not known: CCE RTL or the emulator's TL1 memory model | one test, looped; fails about once per 230 prefetcher sessions |

Cache behaviour throughout is as observed on the Mimir emulator (grendelemulation `models/mimir`), which builds the CCE RTL.

Versions:

| Component | Revision | Where it is cited |
|---|---|---|
| tt-metal binary for the 2026-12-07 and 2026-12-09 runs | `build_Debug` built 2026-12-07 from `7a4112f23cb` (`a5864de1032` before the rebases) plus the UMD change later committed as `d334b610c`; HEAD `11ce990ee67` differs only in the UMD pin and documentation | all reproductions |
| tt-metal binary for the 2026-11-19 run, the 2026-11-23 rerun and the 2026-11-24 bug 1 pair | `e033336c941` | bug 1 results, full-run counts |
| 2026-11-24 and 2026-11-25 probe runs (bugs 2, 3 and 4) | temporary modified trees, not in the repository | probe evidence |
| Emulator model | `emu/mimir/26ww36` (`/proj_soc/zebu/released-models/emu/mimir/26ww36`), launched from grendelemulation `5674fe6` | 2026-12-09 runs |
| chippy | `f8f261c85` | 2026-12-09 bring-up |
| soc/cce the emulator builds | `efb9194f`, pinned by mimir_soc `dft_0p4p35` `Bender.lock` | bugs 2 and 3 |
| RTL read for bug 4 | mimir_soc `a27f2e41`, soc/cce `efb9194f`, z_tt_cce_chipyard `be3e2ad7`, pulp axi `95f88d69`, hw-t6-l1 `54cb528b` | bug 4 |
| RTL read for bug 1 | soc/cce `ce574b3`, tensix/soc/chipyard `d82dfe27` | bug 1 |

The bug 1 RTL read used soc/cce `ce574b3`, not the `efb9194f` the emulator builds. Whether the cited lines are the same at `efb9194f` was not checked. Whether the 26ww36 model was built from exactly the pinned revisions was not checked either.

## Background

Terms:
- **Mimir**: the Grendel chiplet that holds GDDR and the CCEs. **`mimir_1x1`** is the tt-metal descriptor for one Mimir; **`mimir_2x_package`** for two.
- **CCE**: a programmable core cluster on Mimir: 8 RISC-V harts, their caches, a local SRAM (TL1) and an iDMA engine. **GDDR** is Mimir's DRAM. A **GDDR view** is tt-metal's name for one DRAM bank window the host and kernels address.
- **NoC**: the on-chip network that carries iDMA traffic between CCEs and GDDR. The harts themselves have no NoC interface. A hart reaches GDDR or another CCE's TL1 with **SPA** loads and stores: plain loads and stores to addresses the CCE maps onto those memories. A **VC** is a NoC virtual channel. The tests use VC 5 for iDMA reads from GDDR (`kBackendFromRemote`) and VC 2 for iDMA copies into a remote CCE's TL1 (`kBackendRemoteSram`).
- **iDMA**: a CCE's DMA engine. A kernel on one CCE programs it to copy data over the NoC.
- **Uncore**: the CCE's shared logic outside the harts, including the L2 and the **DMRISC remap** tables. Those tables map a hart's addresses onto GDDR and other CCEs.
- **Go message**: the mailbox word in TL1 through which tt-metal tells the firmware to run a kernel and the firmware reports `RUN_MSG_DONE`.
- **tt-metal**: the runtime and test framework these tests are written in. **UMD** is its host-to-device transport library.
- **chippy**: the hardware team's bring-up and validation framework; it configures the chip before tt-metal opens it. **SMC firmware** does that on a full Grendel package.
- **grendelemulation**: the ZeBu emulator flow that builds the Mimir RTL. **mimir_soc** is the RTL repository it builds, and it pins **soc/cce**, the CCE RTL.
- **Tickets**: keys such as GREN-1691, GRENSV-2011, AIHWE-7823, CCE-217 and MIM-631 are issue keys as cited in this directory's `README.md`. Saturn, in AIHWE-7823 and AIHWE-7826, is a different chip.
- **Session**: an **emulator session** is one emulator run, from launch and bring-up until it is stopped. A **prefetcher session** (bug 4 only) is one Start, Queue and Stop of the tensor prefetcher inside a test.

Hardware:
- Each Mimir CCE has 8 RISC-V harts (Rocket cores). Each hart has its own L1 I$ and L1 D$. The 8 harts share one L2 of 128 KiB with 64 B lines.
- The CCE's local SRAM is TL1, 4 MiB. Everything in TL1 below 4 MiB is cacheable, including the firmware, the kernel binaries and the kernels' data. A hart can also reach TL1 through an uncached alias, which bypasses both caches.
- The host reads and writes TL1 directly. Host writes are not snooped: they change TL1 and leave any copy of that line in the L2 unchanged.
- The L2 exposes per-line `FLUSH64` (write the line back) and `INVALIDATE64` (drop the line, dirty or not), and a whole-cache `FULLINVALIDATE`. Harts drive them through memory-mapped cache-controller registers (`tt_metal/hw/inc/internal/tt-2xx/quasar/cache.h:28`: `flush_l2_cache_range`; `tt_metal/hw/inc/internal/tt-2xx/risc_common.h`: `invalidate_l2_cache_range`, `invalidate_l2_cache`).
- `mimir_1x1` has two CCEs. Each CCE has an iDMA engine that can copy over the NoC into another CCE's TL1, from that CCE's own TL1 or from GDDR. An iDMA command can carry a snoop tag.
- A NoC write into a CCE's TL1 arrives through that CCE's snoop master (soc/cce `rtl/cce_axi_snoop_master.sv`). The snoop master writes the data to TL1. If the write is tagged snoop, it then tells the L2 so that cached copies of the line stay coherent. How it tells the L2 is set by the per-CCE register `NOC_SNOOP_TL_MASTER_CFG` (`tt_metal/hw/inc/internal/tt-2xx/quasar/tensix_neo_reg.h:8155-8162`):
  - bit 0, `disable_inline_writes`: clear, the snoop master writes the data again through the L2's front port; set, it asks the cache controller to invalidate the line instead.
  - bit 1: with bit 0 set, selects `INVALIDATEFLUSHDIRTY` instead of `INVALIDATE64`.
  - bit 2, `clean_putdata_en`: goes to the Rocket side (`cce_dmrisc_reg_msi_partition.sv`), which was not read. What it does is not established. The README's RTL read says one setting of it sends one L2 request per 128 B beat, which would leave the upper half of each beat stale. But the default `0x6` has bit 2 set, and at the default every beat that gets its L2 update is complete. In bug 3 only whole beats past the table limit are stale, and bug 2's `Cfg6` never fails. So either that reading applies to bit 2 clear, or it is wrong.
  - The register resets to `0x6`. The tt-metal runtime never writes it. Chippy bring-up leaves it at `0x6`.
- Each Mimir test opens the device, loads firmware and kernels, runs, and closes the device. The reproductions below run one test per process, but a runner may put several tests in one process; each test still opens and closes the device itself (for example `ScopedDevice` at `test_mimir_dm_cache.cpp:253`).

## Running tests on the Mimir emulator

All four reproductions run the existing `mimir_tests` binary on the emulator with the `mimir_1x1` descriptor. General emulator setup is in `mimir_setup.md` at the tt-metal root, and the full test environment in this directory's `README.md` (Environment, Run order).

Requirements:
- tt-metal built with the `mimir_tests` target.
- An emulator session, brought up once with chippy's `bringup_mimir_1x1.py`. Bring-up does not release the harts, so the caches start cold.
- Run from the tt-metal root, or from a snapshot of it: kernel sources are compiled when a test runs, and their paths resolve against the working directory. If anyone may edit the kernels while a loop runs, run from a snapshot directory that holds symlinks to the repo and real copies of `tests/tt_metal/tt_metal/test_kernels/{cce,dataflow,misc}`. The 2026-12-09 runs did this.
- One test case per process, each under a timeout so a hang cannot stall a loop.

Starting an emulator session (from a host with `/tools_soc`, e.g. soc-l-12):
```bash
source /tools_soc/tt/bin/bashrc
cd <grendelemulation>/models/mimir && source bin/setup_env.sh
emu run -t 86400 -- -sv tests/test_sival_server.py --disable-dpi > <log> 2>&1 &
grep 'SiVal server bound to' <log>    # gives <host>:<port>
```

Bring-up:
```bash
cd <chippy> && uv run --project validation python validation/metal_bringup/bringup_mimir_1x1.py <host> <port>
```

Environment for every command below:
```bash
REPO=<tt-metal root>
BIN=$REPO/build_Debug/test/tt_metal/mimir_tests          # or build/
RUN="timeout 3600 $BIN"                                  # per-case limit; the 12-09 runs used 900 s
unset TT_METAL_WATCHER TT_METAL_CLEAR_DRAM TT_METAL_CLEAR_L1 TT_METAL_KERNEL_READBACK_ENABLE \
      TT_METAL_SKIP_LOADING_FW TT_METAL_FORCE_REINIT TT_METAL_SIMULATOR
export TT_METAL_HOME=$REPO TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=600 \
       TT_METAL_EMU_SERVER=<host>:<port> \
       TT_METAL_EMU_SOC_DESC=$REPO/tt_metal/third_party/umd/descriptors/soc_descs/mimir_1x1.yaml
cd $REPO
```

The binary used on 2026-12-07 and 2026-12-09 is listed under Versions.

---

## Bug 1: Stale L2 lines survive from one device open into the next

A CCE hart can read, and write back, cache lines that an earlier test left in the CCE's L2. The host writes the new test's data into TL1, but the hart does not see it. The boundary that fails to clean the L2 is a device close and reopen, whether the next test runs in a new process or the same one.

Status on 2026-12-09: reproduced. Not fixed. RTL references in this section are to soc/cce `ce574b3` and tensix/soc/chipyard `d82dfe27` (generated `TTCCEConfigOneClk`).

### What goes wrong

Below, "test A" and "test B" are two tests that each open and close the device.

1. Test A runs a kernel that reads TL1 through the cache. The lines it touched are now in the L2. They may be clean or dirty.
2. Test A closes the device. Test B opens it. Both close and open reset the CCE harts only, not the CCE uncore. A hart reset clears that hart's L1 I$ and L1 D$ and drops its dirty lines (RTL: `ICache.sv:210-218`, `DCache.sv:1330-1332`). The L2 is cleared only by an uncore reset or by `FULLINVALIDATE` (RTL: `Directory.sv:144-154`, `:218-231`). Neither happens, so test A's lines stay in the L2. That the stale copy sits in the L2, not in a hart's L1 D$, follows from this RTL read; it was not measured.
3. Test B's host writes its own data to the same TL1 addresses (RTL for cacheability: `PMAChecker.sv:132`). TL1 now holds B's data, but the L2 still holds A's.
4. A hart in test B touches that line through the cache. It gets A's data from the L2:
   - A cached read returns A's values.
   - A cached store of part of the line merges into A's line. A later flush or eviction writes the whole 64 B line back to TL1, overwriting B's data in the rest of the line with A's.

Within one device open this is the documented behaviour: a hart that wants data the host wrote must invalidate the line first, as `MimirDmCache.Op/L2InvalidateFreshRead` does. The bug is that a new device open starts with whatever the last one left in the L2, and no code in the runtime clears it.

### Why it started

The likely change is commit `75c4735a262` ("Only reset drisc core for Quasar", authored 2026-10-21). It changed the reset that device open asserts on CCE cores from `RiscType::ALL` to `RiscType::ALL_NEO_DMS`, harts only (`dram_core_reset_riscs()` in `tt_metal/impl/device/firmware/risc_firmware_initializer.cpp:54-58`), and removed the uncore release that followed it. `RiscType::ALL` also resets the uncore, which clears the L2. The commit moved uncore and remap ownership to bring-up (chippy on the Mimir-local path, SMC firmware on full Grendel) and does not mention caches.

The affected tests passed on 2026-10-22, 10-23 and 10-26 in the same order, and failed from 2026-11-03 on. The commit existed before the rebase as `3ecb73d1637`, committed 2026-10-23 16:02 UTC, and the 2026-11-03 tree contains it. The 10-26 tree (`3a3d04f9bd2`) no longer exists, so whether it contained the commit cannot be checked. Either the 10-26 pass ran on a tree without it, or that pass counts against this commit as the cause. That makes it the likely change, not a confirmed one.

### The firmware is exposed too

On every launch the firmware invalidates the L2 lines of the kernel binary before it jumps to it (`invalidate_kernel_binary_l2_cache()` in `tt_metal/hw/firmware/src/tt-2xx/drisc.cc:52-59`, called at `:128` and `:165`). Nothing does the same for the firmware itself. After a hart reset, the hart fetches firmware from TL1 through the cache, so it can run the previous process's firmware out of the L2 instead of what the host just loaded. `MimirFwLoadNegative.SkipLoadNeverDone` fits this: with both firmware windows zeroed, the CCEs still report "done" (go signal `RUN_MSG_DONE`, which only firmware writes). This is inferred, not confirmed: the test does not yet read the zeroed window back.

Data the host writes for a kernel, such as runtime arguments, has not been checked for the same exposure.

### Minimal reproduction

Two existing tests, each run as its own process in the same emulator session. (`CachedRangeFlush` also failed in the grouped one-process runs described below the results.)

1. `DmSuitePort/MimirDmCache.Op/L2InvalidateFreshRead` passes. It finishes with a cached read of 64 words, `0xCA0B0000` to `0xCA0B003F`, at TL1 `0x8b4c0` on CCE 0. Those four 64 B lines stay in the L2 as clean lines.
2. `DmSuitePort/MimirDmCachePerf.WritePath/CachedRangeFlush` fails. For each write size it has the host write old data plus a 64 B guard at TL1 `0x8b4c0`. Then a hart stores the new data with 64-bit cached stores and flushes the range with `flush_l2_cache_range`. The host then checks the data and the guard.
   - With an 8 B write, the hart's store merges into the stale line from step 1. The flush writes the whole 64 B line back, so the 14 guard words after the 8 B take `0xCA0B0002` to `0xCA0B000F`.
   - With a 200 B write, the fourth line does the same and the guard takes `0xCA0B0032` to `0xCA0B003F`.
   - The 64 B, 2048 B and 32 KiB writes cover whole lines and pass.

`0xCA0B00xx` is `0xCA000000 | (11 << 16) + i`, the data of cache case 11, `L2InvalidateFreshRead` (`test_mimir_dm_cache.cpp:258`). The failure prints data that only the previous test ever wrote.

Controls in the same session:
- `CachedRangeFlush` alone right after bring-up passes.
- `L2InvalidateFreshRead`, then `DmSuitePort/MimirDmCache.Op/L1InvalidateFull`, then `CachedRangeFlush` passes. Which of `L1InvalidateFull`'s operations drops the stale lines was not checked.

The sequence, in a fresh session after bring-up (about 4 minutes):
```bash
L2F='DmSuitePort/MimirDmCache.Op/L2InvalidateFreshRead'
L1F='DmSuitePort/MimirDmCache.Op/L1InvalidateFull'
CRF='DmSuitePort/MimirDmCachePerf.WritePath/CachedRangeFlush'
$RUN --gtest_filter=$CRF   # control: passes
$RUN --gtest_filter=$L2F   # leaves 0xCA0B00xx in the L2
$RUN --gtest_filter=$CRF   # fails
$RUN --gtest_filter=$L2F
$RUN --gtest_filter=$L1F   # drops the stale lines
$RUN --gtest_filter=$CRF   # passes
```

Expected failure (decimal values from gtest; hex added). The line is `:149` at HEAD and was `:150` in the 11-24 binary:
```
test_mimir_dm_cache.cpp:149: Failure
Expected equality of these values:
  read_cce_tl1(device, kCce, data_offset + num_bytes, kGuardBytes)
    Which is: { 0xCA0B0002, ..., 0xCA0B000F, 0x6A01100E, 0x6A01100F }
  make_guard(tag)
    Which is: { 0x6A011000, ..., 0x6A01100F }
CachedRangeFlush 8 B on CCE0 hart 0, TL1 0x8b4c0: guard overwritten
...
CachedRangeFlush 200 B on CCE0 hart 0, TL1 0x8b4c0: guard overwritten
```

Results:

| Date | Pair, one test per process | `CachedRangeFlush` alone | With `L1InvalidateFull` between |
|---|---|---|---|
| 2026-11-24 | 2 of 2 fail | pass | pass |
| 2026-12-09 | 2 of 2 fail | pass | pass |

Run as above, the pair has failed 4 of 4 times; each control passed both times it ran. The 12-09 failures match the 11-24 ones word for word.

Two earlier runs support this but are not clean repros. In the 2026-11-19 full run and the 2026-11-23 rerun of failures, the cases ran grouped in one process. `L2InvalidateFreshRead` itself failed in both, and other cases (`Uncached1B` and `Uncached8B` on 11-19) ran between it and the failing `CachedRangeFlush`. The 11-19 to 11-24 runs used a binary built from `e033336c941`.

Logs, on the author's machine (copy them out to share): `/localdev/sagarwal/mimir_stale_l2_pair_2026-12-09/` (12-09: `chain.sh`, `chain.log`, `logs/`, `bringup.log`) and `/localdev/sagarwal/mimir_reruns_2026-11-19/cached_range_flush_ab/` (11-24).

### Other failures with the same cause

These cases fail or pass depending on what ran before them. They are grouped here by how firmly each is tied to this cause.

| Test | Evidence |
|---|---|
| `MimirDmCachePerf.WritePath/CachedRangeFlush` | Reproduced, see above. |
| `MimirDmCachePerf.WritePath/CachedFastFlush` | 2026-12-07: guard words `0xCA080002` to `0xCA08000F` at the same address, the data of case 8 (`InvalidateFreshRead`), which ran four cases earlier. Same mechanism. |
| `MimirCacheScopedLock.NonSnoopingProducer` | 2026-11-03: every foreign word in the consumer's warm read traced to data earlier tests left at TL1 `0x8b4c0`. 2026-12-07 (Cce0): the foreign words `0x01D00000 + 16·i` match `kOldValue` pattern words that `test_mimir_dm_cache.cpp` cases write; which earlier case left them was not traced. |
| `MimirFwLoadNegative.SkipLoadNeverDone` | Firmware runs with its TL1 window zeroed; see "The firmware is exposed too". Medium-high confidence, not confirmed. |
| `MimirDmCache.Op/HartToHartCoherent`, `Op/L2InvalidateFreshRead` | The hart's cached reads find fewer of the 64 old words than expected. `HartToHartCoherent` fails on its warm read (`kStatusWarmOld`). `L2InvalidateFreshRead` fails on its cached re-read after the hart's uncached stores (`kStatusStaleBefore`, expected 64 old, got 0 on 2026-11-19). If the warm read pulled in a line an earlier test left in the L2, both reads return that data, which is neither old nor new. Likely this cause; the read values are not logged, so a shared-L2 defect is not ruled out. |
| `MimirCacheScopedLock.MultiConsumer/Cce1`, `MimirDmScopedLockClm.CacheOps/InvalidateOnAcquire`, `MimirDmCache.Op/InvalidateFreshRead` | 2026-12-07: unexpected words in a warm read, as in the cases above. The source case was not traced. |

In the 2026-12-07 run, 7 of the 12 failures are in this table.

### Fixing it

The cause is in the runtime: it treats device open as a clean start, but the CCE L2 keeps the lines of the previous device open, and host writes to cacheable TL1 do not update the L2. A fix has to do one or both of these:
- make every device open start with an L2 that holds nothing from an earlier one
- make the harts see host writes to cacheable TL1

The tests are correct to fail. Test-side workarounds hide the gap: a `FULLINVALIDATE` at the start of each test, or dropping lines before the warm reads. Do not add them.

The Mimir test notes (`README.md`, "Root causes of the 2026-11-03 failures") prefer range invalidates (Option 2), and say neither a full L2 invalidate nor an uncore reset (Option 1) should be adopted without the hardware team.

#### Option 1: clear the L2 at device open, before the harts run firmware

This covers the leak across device opens at its source, including a previous process that crashed or was killed. It also covers the firmware case, provided the clear happens before any hart fetches firmware through the cache. It does not make host writes visible inside one process.

Ways to do it:
- **Reset the uncore on open**, as before `75c4735a262`. Bring-up now owns the uncore and the DMRISC remap, which the uncore reset reprograms, so this needs agreement from the bring-up owners (chippy, SMC firmware) and the hardware team.
- **`FULLINVALIDATE` from the host**, before the harts leave reset. Whether the host can reach the cache controller registers has not been checked.
- **`FULLINVALIDATE` from a hart**, before it runs anything cached. `FULLINVALIDATE` works from a hart on `mimir_1x1` (`MimirCacheOps.FullInvalidate`, `kModeWipeFull` in `cce_cache_ops.cpp`). `invalidate_l2_cache()` in `risc_common.h` expects every hart to take part, or one hart to set the other harts' bits. The firmware would have to issue it before running from cached TL1, for example from a boot stub reached through the uncached alias. Whether a hart can execute from the uncached alias has not been checked.

At open, dropping dirty lines without writing them back is what is wanted: any dirty line belongs to the previous device open. Whether `FULLINVALIDATE` writes dirty lines back or drops them has not been checked.

#### Option 2: invalidate the L2 lines a host write covers

Every host write to cacheable TL1 also invalidates the L2 lines it covers. This also fixes the same problem inside one device open, and it covers firmware loading, which is a host write.

There are two places to do it:
- **Host side**: the host write path issues `INVALIDATE64` for each line it wrote. Whether the host can reach the per-line `INVALIDATE64` register has not been checked. `INVALIDATEFLUSHDIRTY` is a no-op on the emulator.
- **Hart side**: before the harts touch data the host wrote, the firmware or kernel invalidates those lines. The firmware already does this for kernel binaries at each launch (`drisc.cc:52-59`). Extending it would need the firmware to know every range the host wrote. It cannot protect the firmware's own text, which runs before any such code.

Open questions for either:
- `INVALIDATE64` drops a dirty line without writing it back (`risc_common.h:263-264`). If a host write covers only part of a dirty line, the hart's dirty bytes in the rest of that line are lost. Decide whether that is acceptable or whether the line must be written back first.
- Dirty lines a kernel leaves at addresses the host never rewrites are not covered. They reach TL1 whenever they are evicted.
- Cost: one invalidate per 64 B of every host write to TL1.

#### Option 3: clean the L2 at device close

Before close asserts the hart reset, have the harts write back and invalidate the whole L2 (`flush_l2_cache_full()`, then `FULLINVALIDATE`). This alone is not enough: a process that crashes or is killed skips it. Use it with Option 1 if dirty lines should reach TL1 before the next open.

#### Choosing

| | Leak across device opens | Firmware text | Host writes within a device open | Crashed previous process | Open questions |
|---|---|---|---|---|---|
| Option 1 | yes | yes, if done before cached fetch | no | yes | ownership (uncore reset); host reach or uncached execution (`FULLINVALIDATE`) |
| Option 2, host side | yes, for every line the host rewrites | yes | yes | yes | host reach of `INVALIDATE64`; partial dirty lines |
| Option 2, hart side | for ranges the firmware knows | no | for ranges the firmware knows | yes | how the firmware learns the ranges |
| Option 3 | yes | yes | no | no | needs Option 1 for crashes |

Option 2 on the host side covers the most cases, if the host can reach `INVALIDATE64`. Find that out first. Bring the choice to the hardware team in any case.

#### Checking a fix

- The reproduction above: the `CachedRangeFlush` runs after `L2InvalidateFreshRead` must pass, with nothing added between the two tests.
- `MimirFwLoadNegative.SkipLoadNeverDone` after other cases in the same session: it should pass. Run it as `TT_METAL_SKIP_LOADING_FW=1 $RUN --gtest_filter=MimirFwLoadNegative.SkipLoadNeverDone`. Run it last, or restart the emulator after it: it can leave CCE1 failing firmware init. Also add a read-back of the zeroed window and check that `fw_shared_globals_ready` and `subordinate_sync` stay clear.
- A direct test, not yet written: one device open leaves dirty lines at known offsets; the next writes a seed from the host, forces an eviction, and the host checks the seed survived.
- A full shuffled run, one case per process (as on 2026-12-07), with none of the cases in the table above failing.

---

## Bug 2: A snooped write is lost when `NOC_SNOOP_TL_MASTER_CFG` bit 0 is set

A snooped NoC write into a CCE's TL1 lands in TL1, but when the snoop master is set to invalidate (bit 0 set), the invalidate never reaches the L2. A hart that holds the line dirty later writes its stale copy of the whole line back over the new data.

Status on 2026-12-09: root cause found on 2026-11-24 from the RTL and emulator runs. Not fixed in RTL; no Mimir ticket filed. RTL references in this section are to soc/cce `efb9194f`, the revision the emulator builds (pinned by mimir_soc `dft_0p4p35` `Bender.lock`), file `rtl/cce_axi_snoop_master.sv`.

### What the test does

`CceCache/MimirCacheCoherenceRace.DirtyLineRace/Cce<N>_Cfg<C>` (`test_mimir_dm_cache.cpp:1878`; kernel `run_dirty_race()` in `test_kernels/cce/cce_cache_ops.cpp:824`) writes `NOC_SNOOP_TL_MASTER_CFG` of CCE N to C, restores it when the case ends, and runs six legs. Each leg uses one 64 B line at TL1 `0x8bcc0` on CCE N:

1. The host fills the line with old values.
2. Hart 0 of CCE N stores 8 new words into the first half of the line through the cache, so the line is dirty in its cache, and raises a flag.
3. The host then launches an iDMA on the sibling CCE that writes 8 external words, tagged snoop, into the same line of CCE N's TL1. On `Neighbour` legs they go to the other half of the line, words 8-15; on `Same` legs, to the hart's words.
4. Meanwhile hart 0 repeats one action on the line until it sees the external words through the uncached alias: `Evict` (cached reads at a conflicting stride), `Flush64`, or `Invalidate64`. On `Neighbour` legs it stores its 8 words again before each action.
5. Hart 0 flushes the line, and the host reads the line from TL1.

The external words must survive under every configuration. That is what the snoop tag is for.

### What goes wrong

From the RTL:

1. A snooped NoC write is forwarded to TL1 first. The cache is told only when TL1's write response returns.
2. With bit 0 clear, the cache is told by writing the data again through the L2's front port. The cache then holds the external words, and a later write-back by the hart carries them. `Cfg0`, `Cfg2`, `Cfg4` and `Cfg6` have never failed.
3. With bit 0 set, the cache is told only to invalidate: a write of the line address to the cache controller's `INVALIDATE64` register (`0x04010280`, bit 1 clear) or `INVALIDATEFLUSHDIRTY` register (`0x04010340`, bit 1 set).
4. On Mimir that request does not reach the cache controller. The last block of the snoop master keeps only the low 22 address bits (`DMRISC_SPM_ADDR_WIDTH`), so the request becomes an 8-byte write to TL1 offset `0x10280` or `0x10340`. The same line is in soc/cce HEAD as of 2026-11-24.
5. The hart keeps its stale dirty copy of the line. On `Neighbour` legs it re-stores its words every pass, so its next whole-line write-back (a `Flush64`, an eviction, or the final flush) puts the old values back over the external words.

Whether a given run fails depends on where in the hart's loop the external write lands. The two failure signatures:
- "Budget ran out, writer acked, external words not visible in TL1": the write-back came before the hart's next uncached poll, so the hart never saw the words.
- "Kernel done, 0 of 8 external words kept": the poll saw the words, then the final flush overwrote them.

The `Same` legs do not re-store, and `Invalidate64` drops the dirty line without writing it back, so those legs have no stale line to write back. Every recorded failure is on `Neighbour_Evict` or `Neighbour_Flush64`.

There is a second, independent problem in the same block: TL1 is written before the cache is told. Even with a working invalidate, a hart write-back in that window still overwrites the external words. With bit 1 set, the intended flush-dirty operation may itself write the stale line back.

### Evidence

Emulator runs on 2026-11-24, `mimir_1x1`, CCE 0, one session, with a temporary probe that is not in the tree; no saved copy of it was found. The probe read TL1 `0x10280` and `0x10340` from the host around each leg, had the kernel `FLUSH64` those two lines on exit, and could add about 2000 loop iterations of delay before or after the hart's action:

| Run | Result |
|---|---|
| `Cfg6`, unchanged timing | TL1 `0x10280` and `0x10340` stay 0 |
| `Cfg1`, unchanged timing | TL1 `0x10280` becomes `0x8bcc0`, the TL1 address of the test line |
| `Cfg3`, unchanged timing, failed on `Neighbour_Evict` | TL1 `0x10340` becomes `0x8bcc0` during the failing leg; writer acked; 0 of 8 external words kept |
| `Cfg5` and `Cfg7`, unchanged timing | neither word changes |
| `Cfg7`, delay before the action (dirty line held longer), 4 runs | 4 of 4 fail on `Neighbour_Evict` |
| `Cfg7`, same delay after the action instead, 4 runs | 4 of 4 pass |

The `Cfg1` and `Cfg3` rows show the misrouted invalidate directly. The `Cfg3` row also shows the external write reached TL1: the invalidate is issued only after TL1's write response, and its stray copy appeared.

Pass and fail counts of the unchanged test in every recorded run from 2026-11-03 to 2026-12-09: the full runs, the partial `mimir_2x_package` run of 2026-11-13, the 2026-11-23 rerun of failures and the 2026-12-09 reproduction loop below, on `mimir_1x1` and `mimir_2x_package`, all CCEs:

| Config | Bit 0 | Failed |
|---|---|---|
| `Cfg0`, `Cfg2`, `Cfg4`, `Cfg6` | clear | 0 of 54 |
| `Cfg1` | set | 4 of 13 |
| `Cfg3` | set | 10 of 17 |
| `Cfg5` | set | 3 of 11 |
| `Cfg7` | set | 9 of 18 |

Not established:
- `Cfg5` and `Cfg7` showed no stray word, though the RTL cuts the address the same way. Bit 2 goes to the Rocket side (`cce_dmrisc_reg_msi_partition.sv`), which was not read; it may keep the stray write out of TL1. For these two configs the missing invalidate is from the RTL, not observed.
- The delay runs covered `Cce0_Cfg7` on `mimir_1x1` only, and the runs with the longer hold never reached the `Neighbour_Flush64` leg. The explanation of the `Neighbour_Flush64` leg assumes `FLUSH64` removes the line from the cache; that fits the logs but was not read from RTL.
- What varies the timing between runs was not measured.
- That the bit-0-clear configs are safe rests on the snoop-master RTL and the pass counts; the L2 side of that path was not read.

### Minimal reproduction

No test fails on every run, because the outcome depends on timing. The highest-rate cases are `Cfg3` and `Cfg7`, and each bit-0 case has a control that differs only in bit 0: `Cfg3` against `Cfg2`, `Cfg7` against `Cfg6`. Run each five times, one process per run, in a session after bring-up (about 20 minutes):
```bash
T='CceCache/MimirCacheCoherenceRace.DirtyLineRace'
for i in 1 2 3 4 5; do
  for cfg in Cfg3 Cfg2 Cfg7 Cfg6; do
    $RUN --gtest_filter=$T/Cce0_$cfg > dlr_${cfg}_$i.log 2>&1
    echo "$cfg run $i rc=$?"
  done
done
```

Expected: `Cfg2` and `Cfg6` pass every run. `Cfg3` and `Cfg7` each fail in about half of their recorded runs, so if those rates hold, at least one of their ten runs almost certainly fails.

Result on 2026-12-09 (`mimir_1x1`, one session): `Cfg3` failed 3 of 5, `Cfg7` 2 of 5, `Cfg2` and `Cfg6` 0 of 5. The session checks below passed after each of the 5 failures. Logs: `/localdev/sagarwal/mimir_snoop_repros_2026-12-09/` (`chain.sh`, `chain.log`, `logs/`).

The two failure forms, from that run. "Kernel done, 0 of 8 kept" (`Cce0_Cfg3`, run 1):
```
cache DirtyLineRace on CCE0 cfg3_Neighbour_Evict: kernel done after 725 actions; external words kept 0/8;
hart words new 8 old 0; ...
test_mimir_dm_cache.cpp:2013: Failure
Expected equality of these values:
  external_kept
    Which is: 0
  kRaceHartWords
    Which is: 8
DirtyLineRace on CCE0 cfg3_Neighbour_Evict: external write lost; kernel done after 725 actions; external words kept 0/8;
hart words new 8 old 0; with NOC_SNOOP_TL_MASTER_CFG bit 0 set, the snoop master's invalidate is cut to 22 address
bits and lands in TL1, so the hart's stale dirty line is written back over the external words
```
"Budget ran out, acked, not visible" (`Cce0_Cfg7`, run 2):
```
cache DirtyLineRace on CCE0 cfg7_Neighbour_Flush64: kernel race_unresolved after 8456 actions; external words kept 0/8;
hart words new 8 old 0; ...
test_mimir_dm_cache.cpp:2003: Failure
Failed
DirtyLineRace on CCE0 cfg7_Neighbour_Flush64: the hart's budget ran out before it read the external words, so the iDMA
may still be in flight; the writer's command was acked, so its words were accepted but are not visible in TL1
(kernel code acked flags [vc_space true acked true landed false], ...
```
In both, the writer's iDMA was acked, the hart's 8 words survived, and none of the 8 external words did. The "may still be in flight" wording in the second message predates the root cause and is wrong: the write landed and was overwritten.

After a budget failure the test asks for a fresh emulator session. That is probably not needed for this bug, since no iDMA is left in flight. To be safe, after each failure check the session with `CceCache/MimirCacheProbe.SnoopConfig/*`, `DmSuitePort/MimirDmIdma.Copy/OwnTl1` and `DmSuitePort/MimirDmIdma.Copy/SiblingTl1`, and restart if any fails. On 2026-12-09 these passed after all 5 failures.

Under `Cfg1` and `Cfg3` the misrouted invalidate writes the line address into TL1 at `0x10280` or `0x10340`. Nothing resets TL1 between tests, so that word stays for the rest of the emulator session. What those offsets hold for other tests was not checked. Restart the emulator after the loop before running unrelated tests.

A reproduction that fails every run needs a code change. The 11-24 probe that held the dirty line longer before the action failed 4 of 4 on `Neighbour_Evict`; no saved copy of it was found. The same change in the tree would hold the line dirty across the external write, for example a delay in `run_dirty_race()` before `run_race_action()`. Not yet written.

### Fixing it

The fix belongs in the CCE RTL (soc/cce, `cce_axi_snoop_master.sv`). No software layer causes the failure, and none can work around it while bit 0 is set:
- tt-metal runtime: never sets bit 0. Only `DirtyLineRace` writes other values.
- UMD: carries the register write and the TL1 reads; it has no part in the snoop path.
- chippy: bring-up leaves the config at `0x6`. The address is cut after the snoop remap table, so no bring-up setting can steer the invalidate back to the cache controller. Chippy's own snoop test programs `0x2`, bit 0 clear.
- grendelemulation: builds the RTL as pinned. It is the place to try an RTL fix (`models/mimir/mimir_patch/cce/cce.patch` already patches soc/cce), but a patch kept only there would hide the bug on the emulator.

Two problems need a ruling from the CCE designers:
1. **The address cut.** The final block keeps 22 address bits on every request, including the invalidate. It would have to keep the full address for an invalidate so it reaches the cache controller at `0x0401xxxx`. Whether the L2 front port can reach that address was not checked.
2. **The ordering.** TL1 is written before the cache is told, so a hart write-back in that gap still overwrites the external words, even with a working invalidate. Questions for the designers: what ordering of the TL1 write and the cache update is safe against a hart that holds the line dirty? Invalidating first has its own window, in which the hart can refetch the old line before TL1 is written. And does the bit-0-clear path, which writes the data into the L2 itself, close the window? The test's pass counts suggest so, but the L2 side of that path was not read.

The designers may answer that bit 0 set is not meant to be safe against a hart that holds the line dirty. Then the fix is to document bit 0 set as unsupported on Mimir and change what the test expects for `Cfg1`, `Cfg3`, `Cfg5` and `Cfg7`, for example by skipping them with the ticket number.

Steps:
1. File a ticket against soc/cce with the RTL lines and the runs above, and ask whether bit 0 set is a supported mode on Mimir. GRENSV-2011 (snoop scope) is open and is the nearest existing ticket. The same eviction-overwrites-external-write behaviour on Saturn is AIHWE-7823 and AIHWE-7826, status Errata.
2. Add a chippy validation test for bit 0 set against a hart that holds the line dirty. Chippy has none.
3. Make the test deterministic: either hold the dirty line across the write so the bit-0 legs fail every run, or skip them with the ticket number until the RTL changes.
4. Correct the "may still be in flight" and fresh-session wording in the test's failure text.

Checking a fix: with fixed RTL on the emulator, `Cfg3` and `Cfg7` pass the loop above on every run, and so do `Cfg1` and `Cfg5` when added to it (the loop leaves them out because they fail less often). TL1 `0x10280` and `0x10340` stay untouched, and a delay that holds the dirty line longer no longer makes `Neighbour_Evict` fail.

---

## Bug 3: A snooped write past 16 beats in flight loses its cache update (GREN-1691)

A large snooped NoC write into a CCE's TL1 lands in TL1 completely, but part of it never reaches the L2. A hart's cached read of those lines returns the old data.

Status on 2026-12-09: the known RTL bug GREN-1691, matched on 2026-11-25 by the RTL and emulator runs. A fix exists in newer soc/cce behind a define; it is not in the emulator's RTL. RTL references are to soc/cce `efb9194f`, as for bug 2.

### What the test does

`CceCache/MimirCacheStress.PreloadChurn/Cce<N>` (`test_mimir_dm_cache.cpp:2242`; kernel `run_churn_consumer()` in `cce_cache_ops.cpp:926`) runs two legs on CCE N, each with an 8 KiB hot set at TL1 `0x8b4c0`:

1. Hart 0 of CCE N reads the hot set through the cache, so it is cached.
2. For each of 4 rounds, hart 0 raises a flag. The host then runs one iDMA on the sibling CCE that copies 8 KiB from GDDR into CCE N's hot set, as one packet on VC 5.
3. Hart 0 polls the hot set through the uncached alias until all 2048 words hold the round's values.
4. It then reads the hot set through the cache and counts words that are still old (`kStatusStaleBefore`, summed over the 4 rounds).

The `invalidate` leg sends the iDMA without the snoop tag and runs `INVALIDATE64` on every line before the cached read. The `snoop` leg sends it with the snoop tag and does no invalidate: the snoop master must keep the cache coherent. Both must read 0 stale words.

### What goes wrong

From the RTL and GREN-1691:

1. A snooped NoC write arrives as 128 B beats. Each beat is forwarded to TL1 and recorded in a 16-entry table (`pending_wr_ptr_table`) until TL1's write response returns. On the response, the beat's data is written again through the L2's front port as two 64 B requests, and the entry is freed.
2. The table's occupancy counter is 4 bits wide and is compared with `< 16` to hold off new writes. That is always true, so the snoop master never back-pressures the NoC when the table is full.
3. A beat that arrives with all 16 entries in use is still forwarded to TL1, but no entry is recorded for it. When its response returns, nothing matches, so no L2 write is issued.
4. TL1 holds the new data and the L2 keeps the old line. The hart's cached read is stale until the line leaves the cache.

The L2 writes are slower than the TL1 writes, so responses back up and the table fills during a long run of back-to-back beats. An 8 KiB packet is 64 or 65 beats, depending on the destination's alignment.

GREN-1691 describes a full table letting new writes overwrite valid entries; in `efb9194f` the beat is not stored at all. The outcome is the same. Newer soc/cce carries the fix behind a define, commented "GREN-1691 ECO fix". The ticket has a note dated 2026-05-20 that the issue is unlikely to be hit on Mimir and needs no fix there.

### Evidence

Emulator runs on 2026-11-25, `mimir_1x1`, CCE 0, one session, with a temporary probe that recorded a per-line stale map and took the preload size, source and destination offset from the environment. Each run is 4 rounds. The probe patch (`churn_probe.patch`) and logs are in `/localdev/sagarwal/mimir_churn_probe_2026-11-25/` on the author's machine; the patch no longer applies at HEAD.

| Run | Result |
|---|---|
| Unchanged, 8 KiB from local GDDR (VC 5) | fail: 16 of 128 lines stale each round, inside lines 97 to 114 (TL1 `0x8cd00` to `0x8d180`), on both cached reads. TL1 through the uncached alias is complete |
| Same, hot set dropped from L1 D$ before the cached read | same failure: the stale copy is in the L2 |
| Same, about 5000 loop iterations of delay before the cached read | same failure |
| 4096 B from local GDDR | pass |
| 6144 B from local GDDR | pass |
| 8 KiB from the sibling's TL1 (VC 2) | fail: 32 lines stale each round, from line 45 |
| 4096 B from the sibling's TL1 | fail: 16 lines stale each round |
| 2048 B from the sibling's TL1 | pass |
| 8 KiB from local GDDR, destination moved up 64 B | fail: 26 lines stale each round, different lines |

The loss depends on the size of the write and how fast its beats arrive, not on the source or the VC. Whole 128 B beats are lost, which is what an unrecorded beat produces. The loss stayed the same over about 40 rounds in one session, so table entries are not leaking.

The unchanged test has failed in every recorded run since it started asserting the snoop leg (2026-10-30): 13 of 13 across `mimir_1x1` and `mimir_2x_package`, every CCE, most recently the 2026-12-09 reproduction below (`Cce0`). The `invalidate` leg passes at 8 KiB in the same runs.

Not established:
- The emulator image was not checked against the pinned revision.
- The table was not observed; the mechanism rests on the RTL, the ticket and the size and rate results.
- Two rounds lost only the lower 64 B of one beat (240 stale words instead of 256). An unrecorded beat loses both halves, so GREN-1691 does not explain these. They are why the count is sometimes 1008 instead of 1024.
- CCE-217, a per-ID sequence wrap past 32 outstanding writes in the same module, is not ruled out by the RTL. The steady loss count argues against it.
- Only CCE 0 of `mimir_1x1` was probed.

### Minimal reproduction

One existing test, run once in a session after bring-up (about 1.5 minutes):
```bash
$RUN --gtest_filter='CceCache/MimirCacheStress.PreloadChurn/Cce0'
```

It carries its own control: the `invalidate` leg runs first with the same 8 KiB copy, without the snoop tag and with an explicit `INVALIDATE64` per line, and passes. The `snoop` leg then fails (2026-12-07, `Cce1`; `Cce0` is the same with the CCEs swapped):
```
cache PreloadChurn invalidate on CCE1: ... (VC 5, snoop false): ... stale words at the first read 0, ...
cache PreloadChurn snoop on CCE1: ... (VC 5, snoop true): ... stale words at the first read 1024, ...
test_mimir_dm_cache.cpp:2228: Failure
Expected equality of these values:
  status[abi::kStatusStaleBefore]
    Which is: 1024
  0u
    Which is: 0
PreloadChurn snoop on CCE1: hot set TL1 0x8b4c0 8192 B, 4 rounds of CCE0 iDMA from GDDR view 1 (VC 5, snoop true):
stale words consumed; ...: with 16 snooped 128 B beats awaiting TL1 responses, later beats land in TL1 without their
L2 update, so a snooped iDMA write over 2 KiB can leave the cached copy stale; the snoop tag itself is honoured
test_mimir_dm_cache.cpp:2229: Failure
Expected equality of these values:
  status[abi::kStatusMatches]
    Which is: 0
  kChurnRounds
    Which is: 4
```
1024 stale words is 16 lines of 16 words in each of the 4 rounds. The note's "over 2 KiB" predates the 16-beat rule under "Fixing it"; the limit is beats in flight, not bytes. Occasionally the count is 1008 (see "Not established").

Result on 2026-12-09 (`mimir_1x1`, `Cce0`): failed with 1024 stale words, `invalidate` leg passed. Log: `/localdev/sagarwal/mimir_snoop_repros_2026-12-09/logs/01_churn_cce0.log`.

### Fixing it

The fix belongs in the CCE RTL and already exists there:
- soc/cce: the GREN-1691 fix detects a full table directly, so the snoop master holds off the NoC and every snooped beat gets its L2 write. It is behind a define.
- mimir_soc: has to turn that define on, or move its `cce` pin to a revision where the fix is unconditional. Which define it is, and whether the Mimir flow sets it, was not checked.
- grendelemulation: needs only a new `mimir_soc` revision in `Checkout.yml` and a rebuilt emulator. A patch kept only there would hide the bug on the emulator.

No software layer causes it:
- chippy: no bring-up setting avoids it. Bit 0 of `NOC_SNOOP_TL_MASTER_CFG` loses writes (bug 2), and bit 1 acts only with bit 0. What bit 2 does is not established (see Background); clearing it is not a known way out.
- UMD: host transport; it has no part in a write from one CCE to another.
- tt-metal runtime: never sets the snoop tag; a grep of `tt_metal/` finds no snoop tag set true. The CCE tensor prefetcher copies with hart load and store loops, not iDMA (`tt_metal/impl/buffers/kernels/tensor_prefetcher_cce.cpp:160-161`), so it issues no snooped writes.

Until fixed RTL is on the emulator, the rule for software is: a snooped write into a CCE's TL1 is reliable only while at most 16 beats of 128 B are in flight to that CCE. A 2 KiB write is 16 beats only at a 128 B-aligned address; at `0x8b4c0`, 64 B off that alignment, it spans 17. For anything larger, the consumer runs `INVALIDATE64` over the range once the data has landed, as the test's `invalidate` leg does. The 4096 B and 6144 B passes depend on the arrival rate and are not a safe limit. If a snooped preload is ever added to the runtime, put the size limit or the invalidate in that helper.

Steps:
1. Comment on GREN-1691 that one 8 KiB snooped iDMA packet reproduces it on Mimir, with the size sweep above, and ask the CCE designers to revisit the "no fix needed on Mimir" note. If the Mimir RTL cannot change, the 16-beat rule becomes permanent.
2. Keep the 8 KiB snoop leg as a known failure tied to GREN-1691, so it passes once fixed RTL arrives.
3. Add a 2 KiB snoop leg at a 128 B-aligned address that must pass, so the snoop tag stays covered meanwhile.

Checking a fix: with the fixed RTL on the emulator, `PreloadChurn` passes on every CCE, both legs.

---

## Bug 4: A hart's uncached store to TL1 is occasionally lost

About once in 230 prefetcher sessions, one 32-bit store that a CCE hart makes into its own TL1 never takes effect. The word keeps its old value. The store goes through the uncached alias, so the caches are not involved. The failing step is located; the mechanism is not.

Status on 2026-12-09: not root-caused. Located by emulator runs on 2026-11-24 and a read of the firmware and RTL on 2026-11-30. Seen only on the emulator, `mimir_1x1`.

### What the test does

`MimirPrefetcher.PrefetchOnePagePerSessionLocal0To1` (`test_mimir_prefetcher.cpp:1683`, `run_one_page_per_session_route()` at `:1650`) exercises the tensor prefetcher, a runtime feature that streams tensor pages from GDDR into other CCEs' TL1:

1. The host writes two small tensors into GDDR, each one 4 KiB page (1024 words). Every word is a known function of the seed, the tensor, and the word's index.
2. A validator kernel starts on CCE 1. It waits for pages in a FIFO in its TL1 and checks every word.
3. The test runs two prefetcher sessions. In each, the host starts the prefetcher on CCE 0 (the sender), queues one tensor's page, and stops the prefetcher.
4. The sender kernel copies the page in two loops (`deliver_chunk()` in `tt_metal/impl/buffers/kernels/tensor_prefetcher_cce.cpp:137`):
   - GDDR into a stage slot in its own TL1, one 32-bit load and one 32-bit store per word, the stores through the uncached alias (`cce_gddr_read()` in `tt_metal/hw/inc/experimental/cce_gddr.h:30`);
   - the stage slot into the receiver's FIFO on CCE 1.
5. The test checks that the validator saw every word correct.

The host's Stop is 66 single-word writes into the sender's request ring and its `bytes_sent` field, then polls of the sender's go message with no sleep. By the source, it overlaps the sender's copy.

### What goes wrong

In each failing run, one word of stage slot 0 kept the value it held before the session, and the second loop forwarded it. The receiver and the test report that bad word correctly.

What is known about the lost store:
- It is always bytes 0 to 3 of a 16-byte TL1 memory word: the first of the four 32-bit stores the loop makes into that word. The stage slot base `0x190600` is 16-byte aligned, and every lost word index (244, 244, 256, 268, 944, and 256 on 2026-11-19) is a multiple of 4. The other 12 bytes of the word are correct.
- Whether one TL1 bank is involved is not known. Chippy bring-up enables the TL1 group address hash (`cce_program_group_hash()` in chippy `validation/python/tenstorrent/sival_arch/utility/cce.py`): the 2026-12-09 bring-up logs print "TL1 group-hash configured". The 11-19 and 11-24 bring-ups were not checked. With the hash on, address bits [5:4] (1, 0, 3 and 0 for the lost words) do not give the bank.
- With unchanged host traffic, the three failures fell at words 244 to 256 of 1024, across seeds, sessions and emulator hosts. The one run with extra host traffic before Stop (150 host reads with 10 ms pauses) lost word 944, which points to timing rather than an address.
- In the emulator traces of three of the four probed failures, the lost store falls within about 1 µs of emulated time of the end of the host's Stop write burst. The fourth misses it by about 44 words. This was worked out once from the traces and not re-derived.

### Evidence

Emulator runs on 2026-11-24, `mimir_1x1`, sessions soc-zebu-04 and soc-zebu-03, the case alone in its process, with a temporary probe (`temp_probe.diff`, which no longer applies at HEAD). The probe read the tensor's GDDR page, stage slot 0 on CCE 0 (TL1 `0x190600`) and the FIFO on CCE 1 (TL1 `0x8c580`) from the host after each session. It could also poison the stage slot and FIFO before a session, insert host operations between the queue call and Stop, and run 8 sessions per process instead of 2. Four failures in about 916 sessions:

| Log | Host traffic | Session, word | GDDR page | Stage slot word |
|---|---|---|---|---|
| `b_059_m1` | unchanged | 1, 244 | correct | the previous tensor's word 244 |
| `c_001_m2` | unchanged, stage slot and FIFO poisoned first | 1, 244 | correct | poison |
| `h_018_m9` | 30 host reads of CCE 1 TL1 inserted before Stop, all ahead of the request's first write to the sender | 5, 268 | not read | the previous tensor's word 268, decoded from the receiver status |
| `i_003_m10` | 150 host reads of CCE 1 TL1 with 10 ms pauses inserted before Stop, poisoned first | 2, 944 | correct | poison |

Logs, the probe diff and the loop scripts are in `/localdev/sagarwal/mimir_prefetch_flake_2026-11-24/` on the author's machine.

Ruled out by these runs:
- A wrong GDDR load. The two poisoned failures kept the poison in the stage word, which no load can produce.
- The host's tensor write. GDDR read back correct in the three failures where it was read.
- The FIFO store and the credit order. In the same three failures, the FIFO matched the stage slot word for word.

Ruled out by reading the firmware and RTL (2026-11-30), at the commits the emulator model pins (mimir_soc `a27f2e41`, soc/cce `efb9194f`, z_tt_cce_chipyard `be3e2ad7`, pulp axi `95f88d69`, hw-t6-l1 `54cb528b`):
- The store faulting and being skipped: the CCE firmware installs no trap handler, and a denied response on Rocket's uncached store path raises the bus-error unit, not a trap.
- Loop unrolling: the compiled loop is one `lw` and one `sw` per word.
- The L2, the snoop master and GREN-1691: the uncached alias bypasses the L2.
- MIM-631: a 32-bit store cannot reach its trigger, and it drops no write.
- Wrong read data in the memory's read-modify-write: that would corrupt the other 12 bytes.
- The path from the hart to the TL1 wrapper (Rocket DCache, the TileLink width widgets, `TLToAXI4_2`, `axi_to_mem_interleaved`, `mimir_tl1_wrap.sv`): nothing on it treats bytes 0 to 3 differently, and a store is not acknowledged without a write request with a non-zero strobe. The crossbars, buffers and FIFO fixers on the path were taken as pass-throughs by name and not read.

Read, with no loss path found (one read, medium confidence, not cross-checked):
- The L1 memory (`tt_mimir_l1_wrap2.sv`, which instantiates `tt_disp_eng_l1_wrap.sv` with `MIMIR_L1_CFG`). A write of under 16 bytes is a read followed by a write-back about 4 cycles later. A busy bit blocks other grants to that sub-bank for those cycles; there is no address compare and no forwarding. The write is acknowledged before the write-back, so a dropped write-back would return no error, which matches what is seen. Host writes and hart writes use separate ports up to this memory. The only interaction found is that a host write granted in the same lane and cycle can stall the hart's partial write; nothing was found that issues it twice or drops it. This read assumed address hashing was off. Bring-up turns it on (see above); the hash block was not read.

Not read:
- The emulator's TL1 memory macro wrapper (`tt_mem_wrap_2x2048x128_sp_nomask_...` under `/proj_soc/zebu`). The emulator build defines `TT_EMULATION` and `USE_VERILOG_MEM_ARRAY`, and the RTL's one-hot check on the bank port select is compiled out of it.
- The internals of the pass-through blocks named above, and `axi_to_mem_split` on the host write path.

Not established:
- Why the store is lost, and whether the cause is the CCE RTL or the emulator. Not separated: the store dropped in a part that was not read, or the store never issued.
- What sets the timing. An elapsed-time event fits as well as the end of the Stop burst.
- Whether host accesses to the sender's TL1 matter. About 108 sessions with host reads and writes during the copy gave no loss, but at the base rate that predicts only about 0.5 failures, so they show nothing either way.
- Whether the `cce_gddr_read()` loop alone can lose a word, or the prefetcher's host traffic is needed.
- `mimir_2x_package` and the cross-Mimir routes were not run.

This is not the read-after-write race in grendelemulation `docs/dx/cce-readback-of-own-write-races-write-commit.md`: there a re-read returns the right value within microseconds and nothing is lost; here the host reads the stale word seconds later.

### Minimal reproduction

No test fails on every run, and no small sequence makes it more likely. The reproduction is the unchanged test in a loop, one process per run, in one emulator session after bring-up, stopping at the first failure:
```bash
for i in $(seq 1 400); do
  $RUN --gtest_filter='MimirPrefetcher.PrefetchOnePagePerSessionLocal0To1' > prefetch_$i.log 2>&1
  rc=$?
  echo "run $i rc=$rc"
  [ $rc -ne 0 ] && break
done
```

Each run is two sessions and takes about 12 to 20 seconds. At about 1 failure per 230 sessions, expect a failure about once per 115 runs, roughly 30 minutes. 400 runs, about 2 hours, give about a 97% chance of at least one. These rates come from the probe runs above. Outside the probe runs, the test has failed once in 5 recorded runs (2026-11-19).

A failure looks like this (2026-11-19):
```
GcbSmoke receiver CCE 1: magic 0x6cb0d0e5 code 4 requests 2 pages 2 mismatched words 1 first mismatch request 0
page 0 word 256 observed 0x00000000 expected 0x71de8c2c rechecked 0x00000000; ...
test_mimir_prefetcher.cpp:1631: Failure
Expected equality of these values:
  receiver_status[gcb_abi::kStatusCode]
    Which is: 4
  gcb_abi::kCodeOk
    Which is: 1
receiver CCE 1
```
At HEAD the assert is at line 1641 and the namespace is `pipe_abi`. Exactly one word of the 1024 is wrong, at a word index that is a multiple of 4. Here it reads 0. The case ran 18th in a process that ran several cases, so that nothing had written that stage slot word before is an inference, not checked.

### Fixing it

The cause is not known, so no fix can yet be aimed at it. The work is to find it. These steps are proposed in order of cost; none has been done:

1. Have the sender kernel read the stage slot back after the first loop and record the index and cycle count of each stale word. Every loss is then caught and timed in the kernel, not only the ones that reach the receiver.
2. Compare about 1000 sessions each with Stop issued as now and with Stop held until the sender reports the copy done. If holding Stop removes the loss, host traffic to the sender's TL1 is involved.
3. After a failure, read the CCE bus-error unit. If it is empty, a write hidden by a zeroed strobe is ruled out.
4. Move the stage slot base by 4 bytes and see whether the lost store stays on the first store into a 16-byte word. If it does, that points at the partial-write read-modify-write in the L1 memory (a hypothesis, not a finding).
5. Rerun with the emulator's `pc_mon` and `ddr_mon` monitors on, with triggers on a non-one-hot bank port select and on two atomic requests in one lane of the L1 memory.
6. Read the emulator's TL1 memory macro wrapper, or raise the loss with the CCE designers, with the logs.

Where the fix lands depends on what those steps find:
- **Emulator TL1 memory model** (the `TT_EMULATION` / `USE_VERILOG_MEM_ARRAY` macro wrapper): the fix is in the emulator build. The silicon would not be affected, but every emulator result that depends on TL1 writes would be suspect until then.
- **CCE L1 memory RTL** (`tt_disp_eng_l1_wrap.sv` with `MIMIR_L1_CFG`, for example a partial-write write-back lost under contention from the host port): the fix is in the RTL, and it affects silicon.
- **The store never issued**, somewhere on the hart side not read yet: the fix is in that block, and it also affects silicon.

Software workarounds would hide the loss rather than fix it. Examples: re-reading and repairing the stage slot in the sender, or writing whole 16-byte words so no partial write happens. Do not add them before the cause is known. Step 1's read-back is for detection only.

Checking a fix: the loop above runs at least 1000 sessions with no loss, with the step 1 read-back in place so that every loss would be caught.
