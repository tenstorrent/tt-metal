# NOC Deployment Tests
On-chip NOC data integrity tests. They find NOC paths that corrupt data or
hang, even when every Ethernet link is healthy, and report exactly which chip,
source, destination and NOC are affected.

## What it does
For every chip in the mesh, on NOC0 and then NOC1:

1. Each source core writes data patterns (walking 1s, walking 0s,
   checkerboard and its inverse, address-as-data, PRBS) to every destination.
   Writes are split into packets with several in flight before the barrier,
   similar to fabric traffic.
2. It reads the data back into a separate L1 buffer and compares it
   on-device.
3. Steps 1 and 2 run once per transaction type, for every pattern: unicast
   VC 0-3, unlinked and linked (every packet of the slice but the last holds
   the VC), at `NOC_TEST_PACKET_SIZE` and at one 64 B flit. The read-back uses
   the same VC and packet size.
4. It records per destination: mismatch count, first bad offset, expected and
   actual word, pattern, transaction type and iteration, or a barrier timeout,
   plus every transaction type that read back wrong. A failing transaction
   type is attributed as a whole: the line says the write-and-read-back
   failed, not which half.
5. The host reads the results back, prints every failure plus summaries
   grouped by source and by destination, and fails the test if anything
   mismatched or timed out.

Destinations on each chip:
- Every Tensix core (all worker rows by default)
- The unreserved L1 of every other Ethernet core
- The DRAM NOC endpoints in NOC rows 0/1, addressed by coordinate inside an
  allocated DRAM buffer

PCIe, ARC and router-only tiles are never targeted. Each source writes to its
own slice of every destination: a `NOC_TEST_SLICE_SIZE` region at the source's
slot, so concurrent sources never overlap. When the
sources' slices don't all fit in Ethernet L1, sources run in waves.
Destinations run in batches of up to 64 per source.

## Tests
| Test | Sources | Use it to |
|------|---------|-----------|
| `TensixDeploymentNoc00EthSourceIntegrity` | Every Ethernet core, active and idle | Qualify the system; find bad Ethernet-core NOC paths |
| `TensixDeploymentNoc01TensixSourceIntegrity` | Every Tensix core to every Ethernet core; the four corner Tensix cores to every destination | Cover Tensix-to-Ethernet paths; tell a source-side fault from a destination-side one |

## Usage
From the repository root:

```sh
./build_metal.sh --build-metal-tests
tt-smi -glx_reset
TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/unit_tests_deployment --gtest_filter='*DeploymentNoc*'
```

- Slow dispatch is required: kernels on active Ethernet cores need it. Without
  it both tests are skipped.
- Run one test with `--gtest_filter='*DeploymentNoc00*'` or `'*DeploymentNoc01*'`.
- Test only the chips on one tray with `--ubb N` (N = 1-4). All trays are tested by default.
- Add `TT_LOGGER_TYPES=Test` for quieter output.
- The exabox health check's `weekly`, `full` and `install` tiers (`install` is the deployment test suite,
  `tools/scaleout/exabox/health_check_test_suite/run_diag.sh install`) run these as their `noc_integrity` step.

Example, more passes and only worker rows 0/1:
```sh
NOC_TEST_ITERATIONS=10 NOC_TEST_TENSIX_ROWS=2 TT_METAL_SLOW_DISPATCH_MODE=1 \
    ./build/test/tt_metal/unit_tests_deployment --gtest_filter='*DeploymentNoc00*'
```

## Environment variables
| Variable | Default | Meaning |
|----------|---------|---------|
| `NOC_TEST_ITERATIONS` | 1 | Pattern passes per source/destination |
| `NOC_TEST_SLICE_SIZE` | 4096 | Bytes per source in each destination (multiple of 64) |
| `NOC_TEST_PACKET_SIZE` | 2048 | Packet size of the large transaction types; the small ones use one 64 B flit |
| `NOC_TEST_BURST` | 1 | Writes of the slice in flight before each barrier. Above 1 adds stress, but only the last write is read back |
| `NOC_TEST_TENSIX_ROWS` | 0 | Worker rows the tests use, from row 0 (0 = all): destinations in both tests, and sources in `Noc01` |
| `NOC_TEST_TIMEOUT_MS` | 2000 | Barrier timeout in the kernel |
| `NOC_TEST_DRAM_ALL_NIUS` | 0 | Also target non-preferred DRAM NIUs when DRISC firmware is off |
| `NOC_TEST_WATCHDOG_S` | 120 | Fail and exit if one host step (compile, launch, finish, read) makes no progress for this long; reports the chip and UBB (0 = off) |

## Reading the output
Per-batch progress:
```
noc 1 batch 1/3: 384 sources ran, 26 failing source/destination pairs
```

Each failure names the chip (id, PCI BDF, tray/ASIC), source, destination and NOC:
```
NOC mismatch: chip 26 (0000:c3:00.0, ubb: 3, chip: 3) src eth ch 2 [noc0 2-1, logical 0-2, active]
  -> dst tensix [noc0 1-2, logical 0-0] @0x1fdc0 noc 1: 215 words in 6 transfers,
  first at +0x3c, expected 0x00008000, got 0x00008800 (WalkingOnes, vc 2, 2048 B, iteration 0);
  failing transaction types: all 16
```

- `NOC mismatch`: data read back differs from what was written.
- `NOC timeout`: a write or read barrier did not complete. That source stops
  and its remaining destinations in the batch show as `NOC not run`.
- `NOC hang`: a source stopped making progress entirely. The line names the
  destination it was on; its later destinations show as `NOC not run`.

On Blackhole Galaxy, Ethernet channels 10 and 11 are unused by design. Failures
whose source or destination is one of them are logged as warnings and do not
fail the test or appear in the summary.

At the end, a `NOC FAILURE SUMMARY` groups failures per chip and NOC:
- **Recurring sources**: one source failing to several destinations, listed
  with those destinations. Points at the source core's NOC path.
- **Recurring destinations**: one destination failing from several sources,
  listed with those sources. Points at the destination core's NOC path.
- **Isolated pairs**: failures whose source and destination both fail only once.
- **Wedged chips**: chips that hung, with the NOC, batch and reason.

Each section is only printed if it has entries.

```
chip 26 (0000:c3:00.0, ubb: 3, chip: 3) noc 1: 26 failing pair(s), 1 source(s), 26 destination(s)
  Recurring sources (one source -> many destinations: suspect the source's path):
    src eth ch 2 [noc0 2-1, logical 0-2, active] -> 26 destinations
        dst tensix [noc0 1-2, logical 0-0]
        dst tensix [noc0 3-2, logical 1-0]
        ...
        dst tensix [noc0 16-3, logical 12-1]
```

Failures on every chip are reported in one run.

## Wedged chips
A chip is marked wedged when one of its sources stops making progress, or a
host read of the chip fails or does not return. It is also marked wedged when a
source aborted on a NOC timeout and the core's firmware does not finish within
`NOC_TEST_TIMEOUT_MS`: with transactions still outstanding, the firmware's
NOC-idle checks can trap the core, and waiting on it would block every other
chip. Each chip is polled
separately, so a wedged chip does not block the others:
```
chip 31 (0000:c8:00.0, ubb: 3, chip: 8) wedged in noc 0 batch 1/3: 1 source(s) stopped making progress; skipping it for the rest of the test
```
- The wedged chip is skipped for the remaining batches and NOC phases; every
  other chip keeps running, so the final report covers the whole system.
- If the chip can still be read, its results up to the hang are reported,
  including the `NOC hang` line for the stuck source.
- Wedged chips can't be closed cleanly, so after the report the test exits
  with code 2 without the usual teardown (the watchdog uses the same code).
  The health check runs the NOC tests once a run, and its
  `noc_integrity` check asks for a reset if this happens. Later tests in the same run (for
  example `Noc01` after `Noc00`) don't run. Reset the boards before the next
  run.
