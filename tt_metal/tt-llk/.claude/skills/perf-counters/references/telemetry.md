# Telemetry: fabric routers, ARC and board, dispatch, JIT build

Sources on main: `tt_metal/fabric/fabric_telemetry.hpp`,
`tt_metal/fabric/fabric_telemetry_reader.hpp`, `tt_metal/llrt/rtoptions.cpp`,
`tt_metal/llrt/rtoptions.hpp`, `tt_metal/llrt/tt_cluster.cpp`,
`tools/triage/` (`device_telemetry.py`, `check_arc.py`, `check_dram_health.py`,
`check_eth_status.py`), `tt_metal/api/tt-metalium/experimental/dispatch_telemetry.hpp`,
`tt_metal/api/tt-metalium/experimental/jit_telemetry.hpp`.

These are not hardware counter banks like the Tensix or NoC counters. They are
values that firmware or the host runtime keeps, and they answer system-level
questions around a measurement.

## What it is

- **Fabric router telemetry.** The fabric routers (firmware on the Ethernet
  RISC-V cores) keep a telemetry buffer in Ethernet L1
  (`AERISC_FABRIC_TELEMETRY_ADDR` in the Wormhole and Blackhole
  `eth_l1_address_map.h`). A snapshot holds static information (version, mesh
  id, neighbour, direction, supported stats, fabric config, channels in use)
  and optional dynamic information: TX / RX bandwidth counters
  (`elapsed_active_cycles`, `elapsed_cycles`, `words_sent`, `packets_sent`),
  the router state per Ethernet RISC-V (Standby, Active, Paused, Draining), and
  TX / RX heartbeats (`fabric_telemetry.hpp`).
- **ARC and board telemetry.** Values the ARC firmware publishes and the host
  reads through the device driver: AI clock (AICLK), ASIC and board
  temperature, DDR status and speed, a timer heartbeat, per-GDDR error counts
  (`tools/triage/device_telemetry.py`, `check_dram_health.py`).
- **Dispatch telemetry.** Per command queue utilisation and blocked counts and
  device core efficiency (`dispatch_telemetry.hpp`).
- **JIT build telemetry.** Host build metrics such as
  `program_config_size.total.TENSIX` with count, total, min and max
  (`jit_telemetry.hpp`). Not a hardware counter.

## What it is for

- Fabric: is a router active or paused, how long it had packets in flight
  (the bandwidth stat is a coarse time with unsent and in-flight packets,
  `rtoptions.hpp`), are the routers alive (heartbeats).
- ARC: is the chip clock what you assumed, is ARC alive, is DRAM healthy
  (Blackhole only: corrected vs uncorrected errors, training, BIST), Ethernet
  retrain, CRC and FEC state.
- Dispatch: is the host feeding the device fast enough.
- JIT: how large the built program configuration is.

## Capture (metal)

Fabric router telemetry (`rtoptions.cpp`):

```bash
export TT_METAL_FABRIC_TELEMETRY=1        # all stats, all chips, Ethernet channels and RISC-V cores
export TT_METAL_FABRIC_TELEMETRY="chips=all;eth=0,2,7;erisc=all;stats=ROUTER_STATE|BANDWIDTH"
export TT_METAL_FABRIC_BW_TELEMETRY=1     # coarse software bandwidth telemetry
```

- Spec keys: `chips`, `eth`, `erisc` (comma lists or `all`) and `stats`
  (`ROUTER_STATE`, `BANDWIDTH`, `HEARTBEAT_TX`, `HEARTBEAT_RX`, or an integer
  mask; `|` or `,` between names). An unknown key throws.
- `TT_METAL_FABRIC_BW_TELEMETRY` costs 0-2 % of fabric traffic performance
  (`rtoptions.hpp`).
- Read a snapshot from the host:
  `tt::tt_fabric::read_fabric_telemetry(mesh_device, fabric_node_id)` returns
  one sample per active Ethernet channel; an overload reads one channel
  (`fabric_telemetry_reader.hpp`).
- `TT_FABRIC_PROFILE_RX_CH_FWD=1` turns on fabric RX channel forwarding
  profiling (`rtoptions.cpp`); its output is not described on main.

ARC and board:

- tt-triage scripts in `tools/triage/` (run through tt-triage,
  `python tools/tt-triage.py`; see `docs/source/tt-metalium/tools/triage.rst`):
  - `device_telemetry.py`: AICLK, ASIC and board temperature, DDR status and
    speed, ARC uptime from the heartbeat.
  - `check_arc.py`: the heartbeat must advance at 9 to 11 per second over a sample of at least 2 s.
  - `check_dram_health.py` (Blackhole only): per-GDDR corrected and uncorrected error counts,
    training, BIST, from ARC telemetry only.
  - `check_eth_status.py`: port and link state, retrains, CRC, FEC, firmware
    heartbeat compared after a 100 ms wait.
- C++: `Cluster::get_device_aiclk(chip)`, `get_arc_timer_heartbeat(chip)`,
  `is_arc_telemetry_available(chip)` (`tt_metal/llrt/tt_cluster.cpp`).

Dispatch telemetry is on by default; `TT_METAL_DISPATCH_TELEMETRY_DISABLE=1`
turns it off (`rtoptions.cpp`). Read it with
`tt::tt_metal::DispatchTelemetry(tt::umd::TTDevice&)` and its `read_info`,
which returns a `DispatchTelemetryDeviceInfo`. Utilisation needs worker
dispatch (`dispatch_telemetry.hpp`).

JIT build telemetry: `experimental::jit_telemetry::begin_capture()` and
`end_capture(id)` return per-token statistics; captures may nest
(`jit_telemetry.hpp`).

## Capture (LLK)

None. The LLK harness runs one tile with no fabric, no dispatch and no
tt-metal build. The fabric router firmware has its own telemetry code under
`tt_metal/fabric/hw/inc/edm_fabric/telemetry/` and
`tt_metal/fabric/hw/inc/edm_fabric/router/`.

## Outputs

- Fabric: snapshot structs from the read API (`fabric_telemetry.hpp`). A
  default output file is not described on main.
- tt-triage: tables per device on the console. An uncorrected DRAM error fails
  `check_dram_health`; corrected counts are reported only.
- Dispatch and JIT: C++ structs from the APIs above.

## How to read it

- Fabric router duty cycle: `elapsed_active_cycles / elapsed_cycles` of the
  bandwidth counters. `words_sent` and `packets_sent` give the volume.
- Heartbeats that move between two snapshots: the router is alive. A router
  stuck in Draining or Paused while traffic is expected points at the fabric.
- AICLK: the clock that turns cycle counts into time. Compare it between runs.
- Dispatch: low core efficiency with high blocked counts in the prefetch or
  dispatch queues suggests a host or dispatch bound op rather than a device
  bound one (inference from the fields in `dispatch_telemetry.hpp`).

## What you can do with it

- Check AICLK before comparing two runs in nanoseconds; a clock change moves
  every cycles-to-time conversion.
- Rule out the system before tuning a kernel: ARC alive, DRAM without
  uncorrected errors, Ethernet links up without retrains.
- Find an idle or stuck fabric router in a multi-chip hang, together with
  `check_eth_status.py` and the Ethernet counters ([ethernet.md](ethernet.md)).
- If dispatch is the bound, kernel work will not help; look at the host side
  first.

## Pitfalls

- `TT_METAL_FABRIC_BW_TELEMETRY` slows fabric traffic by up to 2 %.
- ARC telemetry depends on the ARC firmware; check
  `is_arc_telemetry_available` first.
- tt-triage needs Python 3.10 or newer and Inspector enabled (`triage.rst`).
- The bandwidth stat is coarse software time, not a hardware link counter.
  For link bytes use the Ethernet queue counters.

## Arch support

| Source | Wormhole | Blackhole | Quasar |
|---|---|---|---|
| Fabric router telemetry | telemetry address defined | telemetry address defined | telemetry address defined; firmware use not stated on main |
| ARC telemetry, tt-triage | not stated on main; `check_dram_health.py` is Blackhole only | yes | not stated on main; `check_dram_health.py` is Blackhole only |
| Dispatch telemetry | not stated on main | not stated on main | not stated on main |
| JIT build telemetry | host side | host side | host side |
