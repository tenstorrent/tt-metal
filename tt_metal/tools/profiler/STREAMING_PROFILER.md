# Streaming profiler

The streaming profiler sends the zones, events and timestamped data that device kernels record to the host while the
workload runs. All processors of all devices share one timeline. Kernels record them with the macros in
`api/debug/kernel_profiler.hpp` (`DeviceZoneScopedN`, `DeviceRecordEvent`, `DeviceTimestampedData`). The host receives
the records in callbacks, in Tracy or in CSV files. The profiler uses
[tt-insight](https://github.com/tenstorrent/tt-insight) to transport the records. tt-insight is a submodule at
`tt_metal/third_party/tt-insight`.

## Usage

```cpp
#include <tt-metalium/experimental/streaming_profiler.hpp>
using namespace tt::tt_metal::experimental::streaming_profiler;

Callback zones = RegisterCallback([](const Batch<Zone>& batch) {
    for (const Zone& zone : batch.records<Zone>()) {
        use(zone.descriptor().name, zone.core().logical, zone.duration());
    }
}, "my-tool");
```

Each callback runs on its own thread and receives one batch at a time until its `Callback` object is destroyed or
reset. A record is valid until the callback returns. Copy a record if you need to keep it.

The profiler captures records from the time Metal opens devices until it closes them. A callback that is registered
before the devices are opened and keeps up with them receives every record. Some records can arrive after the devices
are closed. To read complete results, close the devices, reset the callback (`zones.reset()`) and then read what the
callback collected.

The profiler is configured with the following environment variables.

| Variable | Description |
|---|---|
| `TT_METAL_STREAMING_PROFILER=1` | Enables the streaming profiler. It cannot be used together with `TT_METAL_DEVICE_PROFILER`, device prints or the tensor prefetcher. |
| `TT_METAL_STREAMING_PROFILER_TRACY=1` | Sends every record to a connected Tracy capture. |
| `TT_METAL_STREAMING_PROFILER_ZONE_CSV=<path>` | Writes the zones to a CSV file when the last capture stops. |
| `TT_METAL_STREAMING_PROFILER_OPS_CSV=<path>` | Writes the ops to a CSV file when the last capture stops. |
| `TT_METAL_STREAMING_PROFILER_FIFO_MB=<n>` | Sets the maximum host memory in MiB that buffers each device's records. The default is 1024. A callback that falls further behind than this loses records. |
| `TT_METAL_STREAMING_PROFILER_DRAM_MB=<n>` | Gives each drainer on a DRAM core a device DRAM buffer of this size in MiB. The default is 0, which disables the buffer. With a buffer, the drainers can absorb a burst that is faster than the link to the host. While the buffer is in use, the workload's own DRAM traffic can slow down by up to a quarter. |
| `TT_METAL_STREAMING_PROFILER_INLINE_ENABLED=0` | Compiles every marker as a function call instead of inline code. Kernels are smaller, and each marker costs one more call. |
| `TT_METAL_STREAMING_PROFILER_SYNC_EVENTS=1` | Records the sync event markers (`SYNC_WAIT`, `SYNC_SIGNAL`). |
| `TT_METAL_STREAMING_PROFILER_SYNC_CHECK=1` | Runs tt-insight's clock sync self-test, which measures the clock sync error between devices. Use it to check a setup. Do not enable it for runs whose performance you measure. |

## Requirements

- The devices must be Blackhole, and the host's IOMMU must translate the cards' DMA.
- On each device, the profiler uses every idle Ethernet core and the DRAM cores that Metal does not use to reach DRAM.
  The profiler's drainers run on these cores. One idle Ethernet core keeps the device's time, and a second one serves
  the sync check when it is enabled.
- The profiler uses the profiler area of every Tensix and active Ethernet mailbox, and up to
  `TT_METAL_STREAMING_PROFILER_FIFO_MB` of pinned host memory per device.

## Output

```
[streaming profiler] active on 1 device(s)
tt-insight: capture of 1 device ran 5.9 s: 418 KB received, none lost
```

Metal logs the first line when a capture starts. The capture covers every device that Metal detects, even if the
workload opens only some of them.

tt-insight prints the lines that start with `tt-insight:` to standard error. It prints one line when a capture stops,
with the amount of data that was received and lost. When the sync check is enabled, it also prints the result
(`tt-insight: clock sync self-test: ...`). It prints one line for each loss or fault when it first detects it.
`tt_metal/third_party/tt-insight/.claude/skills/troubleshooting-tt-insight/` explains each message. Set
`TT_INSIGHT_VERBOSE=1` for more detail.

## Limitations

- When a processor's ring is full, the processor blocks until the ring has room. The wait is reported as a zone named
  `PROFILER-STALL`.
- A callback that falls behind loses records. tt-insight reports the loss, and `Batch::dropped_bytes` returns the
  number of bytes that the callback missed.
- Metal does not run kernels on DRAM cores or idle Ethernet cores while the profiler is enabled. Dispatch kernels do
  not emit records.
- Close all devices before the process exits.
- On a machine with several cards, a capture prints one warning for each Ethernet link that does not connect to
  another device of the capture.
