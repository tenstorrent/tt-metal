# Power Virus

A C++ gtest (`unit_tests_didt_power_virus`, Blackhole only) that holds constant load in four domains, each turned on and throttled on its own, until a duration elapses or Ctrl-C.
It needs slow dispatch.

| Domain | Generator | Knob |
|---|---|---|
| TRISC (FPU) | MVMUL loop from pre-filled L1 on every worker | `PV_TRISC` |
| DRAM | BRISC on every worker reads round-robin across all DRAM banks | `PV_DRAM` |
| NOC | NCRISC posted L1-to-L1 writes along long row/column ring routes | `PV_NOC` |
| Ethernet | Bidirectional traffic on every link between chips in the same run | `PV_ETH` |

```bash
# Everything at 100% on every chip for 60 s
TT_METAL_SLOW_DISPATCH_MODE=1 PV_TRISC=100 PV_DRAM=100 PV_NOC=100 PV_ETH=100 PV_SUPER_SYNC=1 PV_DURATION_S=60 \
  ./build/test/didt/unit_tests_didt_power_virus --gtest_filter=MeshDispatchFixture.PowerVirus_AllDevices

# One chip, FPU at 50% until Ctrl-C
TT_METAL_SLOW_DISPATCH_MODE=1 PV_TRISC=50 PV_DURATION_S=0 \
  ./build/test/didt/unit_tests_didt_power_virus --gtest_filter=MeshDispatchFixture.PowerVirus_SingleDevice
```

Tests (suite `MeshDispatchFixture`):
- `PowerVirus_Smoke`: device 0 with TRISC, DRAM and NOC at 100% and super-sync, for 2 s.
- `PowerVirus_SingleDevice`: device 0.
- `PowerVirus_AllDevices`: every chip. Ethernet only runs here, because both ends of a link must run together. Links that leave the cluster are skipped.

Run knobs:

| Knob | Meaning | Default |
|---|---|---|
| `PV_DURATION_S` | Run time in seconds; 0 runs until Ctrl-C | 10 (Smoke: 2) |
| `PV_SUPER_SYNC` | 1 runs a one-time start barrier so every Tensix generator on a chip starts in the same window (for periodic load steps, use `PV_DUTY_CYCLE_PCT` / `PV_DUTY_QUIET_512`) | 0 (Smoke: 1) |
| `PV_DETERMINISM` | 1 enables continuous in-kernel + end-of-run bit-exact checking on all enabled domains; 0 disables it | 1 |
| `PV_DUTY_CYCLE_PCT` | Chip-wide hot/quiet duty cycle (1–100) over every generator, synced on each chip's wall clock | 100 (off) |
| `PV_DUTY_PERIOD_512` | Duty-cycle period in units of 512 AICLK ticks, a power of two | 4096 (~1.6 ms at 1.35 GHz) |
| `PV_DUTY_QUIET_512` | Explicit quiet window per duty period in units of 512 ticks (overrides `PV_DUTY_CYCLE_PCT`; e.g., `PV_DUTY_PERIOD_512=32768 PV_DUTY_QUIET_512=256` gives ~12 ms period with ~97 µs quiet for MaxUtil-style periodic synchronized load steps) | unset |
| `PV_ETH_LINK_GBPS` | Override the nominal per-direction full-rate Ethernet link bandwidth in GB/s | auto (24.1 on BH Galaxy 200G, 48.0 on p150/p300 400G) |
| `PV_VERBOSE` | 1 prints every individual ETH link even on >8-device clusters (failed links always print) | 0 |

Per-domain knobs, where `<X>` is `PV_TRISC`, `PV_DRAM`, `PV_NOC` or `PV_ETH`:

| Knob | Meaning | Default |
|---|---|---|
| `<X>` | Utilization as a percentage of the domain's own maximum; 0 turns it off | TRISC 100, the others 0 |
| `<X>_MODE` | Below 100: `smooth` spreads the load evenly; `phase` runs at full rate for that share of every period, with every core on the chip switching together | `smooth` |
| `<X>_PERIOD_512` | Period of `phase` mode in units of 512 ticks, a power of two | 256 (~97 µs) |
| `<X>_BURST`, `<X>_IDLE_512` | Burst mode: units of work, then idle (units of 512 ticks). Overrides `<X>` and `<X>_MODE` | unset |
| `<X>_XFER_BYTES` | Transfer size, a power of two (not TRISC). DRAM 64–16384, NOC 64–65536, ETH 64–8192 | DRAM 8192, NOC 65536, ETH 8192 |

How the smooth mode throttles each domain:
- TRISC: MATH pads every tile with a fixed number of NOPs, interpolated from the FPU calibration (as a percentage of the ~92% unthrottled loop maximum; e.g., `PV_TRISC=54` matches old MaxUtil's `MAX_UTIL_FPU_UTILIZATION_PCT=50`). Below about 11% it falls back to `phase`.
- NOC: each route times every transfer and then idles for `transfer time × (100 − pct) / pct`.
- DRAM and Ethernet: each core or link issues one transfer at a fixed interval. The interval is set from the full rate (64 GB/s per DRAM bank shared across all Tensix cores; 24.1 GB/s per link on BH Galaxy 200G or 48.0 GB/s on p150/p300 400G, or `PV_ETH_LINK_GBPS`) at the nominal 1.35 GHz AICLK. When the chip throttles, these rates scale down with AICLK.

Note on comparing with old MaxUtil (`tests/didt/max_util_workload`):
- `PV_TRISC` is scaled to 0–100% of the ~92% FPU max (`PV_TRISC=50` ≈ 46% absolute FPU util vs MaxUtil's 50%; use `PV_TRISC=54` for parity).
- `PV_DRAM` drives all Tensix cores with 8 KB reads across all banks (512 GB/s full scale), whereas old MaxUtil used up to 8 ETH cores with 1 KB reads (roughly comparable to `PV_DRAM=30`).
- `PV_SUPER_SYNC=1` fires once at startup because this test launches once and runs continuously; old MaxUtil re-launched every ~10 ms. Use `PV_DUTY_CYCLE_PCT` or `PV_DUTY_PERIOD_512` + `PV_DUTY_QUIET_512` for periodic chip-wide load steps.

The test fails if:
- any enabled generator does no work on some core;
- the FPU output on a core is missing, non-finite or all zero;
- an Ethernet link does not shut down cleanly;
- determinism checking (`PV_DETERMINISM=1`, on by default) finds any bit mismatch:
  - TRISC: UNPACK alternates two A-input buffers (`in0_a`/`in0_b`) so every loop produces new output; PACK verifies a rolling 64-word slice against captured golden buffers on every loop, and at end-of-run the host verifies `out` against golden and checks cross-core/cross-device consensus across all chips.
  - DRAM: BRISC verifies a rolling 64-word slice of L1 staging after read barriers (poisoning a sentinel before the next batch) and the host checks every core's final staging buffer and the source DRAM buffer.
  - NOC: NCRISC writes to a separate sentinel-initialized destination buffer; destination cores continuously verify rolling slices in-kernel and the host checks every destination buffer at end-of-run.
  - Ethernet: ERISC periodically checks rolling slices of incoming RX slots (with sentinel poisoning) and verifies all RX and TX slots in full before exit.

When a Tensix generator runs without the other Tensix generators (at its default transfer size), the test also checks it against what its knobs should give:
- FPU utilization within ±4 points of the expected value;
- DRAM and NOC bandwidth above 60% of the expected rate.

At the default 8192 B transfer size, Ethernet bandwidth is checked against 60% of the link's expected rate; in smooth (rate-paced) mode that floor scales down with each link's measured AICLK when the chip throttles. A cluster-wide summary (AICLK, per-domain throughput/utilization, and determinism pass/fail) is printed at the end of every run.
