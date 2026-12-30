# Device events on Blackhole

A core on a Blackhole chip can tell the host about an error within milliseconds, without the host polling the core.
The core hands a record to ARC, ARC publishes it as a device event, and a tt-metal listener thread passes the event to
the handler for its type. The first user is the L1 ECC halt: a Tensix BRISC that halts on an L1 double-bit error.

The device side needs ARC firmware 19.18 or later and KMD 2.14.0 or later. Without them nothing reaches the host, and
each event type's fallback applies.

## Scope

"Device event" is the feature's name; each event comes from one chip.

| Level | What it has |
|---|---|
| Chip (one Blackhole ASIC) | One ARC event ring (64 events), one KMD queue (256 events) and one PMM mailbox with a word per tile. An event's `source` names the tile; the listener passes the chip's ID to the handler. |
| `MeshDevice` | Nothing of its own: its chips' events go to the context's listener. |
| `MetalContext` | One listener thread for all its chips and meshes, one handler per event type, and one device error that every wait in every mesh throws. |

## How an event travels

1. **The core writes a record** into its own L1, then sends ARC's PMM (power management messaging) block one 4-byte
   message with its NOC0 x, y, flag0 and the record's address.
2. **The PMM** stores the message in the mailbox word of that x, y. Setting flag0 in that word raises the PMM's flag0
   count to 1, which interrupts ARC.
3. **ARC** reads the record over the NoC, appends an event (type, source, cause, 3 data words) to a ring in its own
   memory (CSM), and sends the host an MSI. It then clears the mailbox word and the record's magic.
4. **KMD** copies the ring into a per-chip queue of 256 events; each open file reads it through its own cursor.
5. **tt-metal's listener thread**, blocked in UMD's read, wakes up and calls the handler registered for the event's
   type.
6. **The handler** acts on the event. For an error the device cannot recover from, it calls
   `MetalContext::report_device_error()`, and every host wait throws that error at its next poll.

## Contracts: `tt_metal/hw/inc/hostdev/device_events.h`

These values are shared with ARC firmware and change only together with it.

| Item | Layout |
|---|---|
| Event type | 16 bits. `0x0000`–`0x0FFF` ARC, `0x1000`–`0x1FFF` tt-metal, `0x2000`–`0x7FFF` spare, `0x8000`–`0xFFFF` KMD (`0x8000` = ARC lost events). ARC forwards a tile record's type unchanged. |
| Event source | 16 bits. Kind of sender in bits 15:12, the sender within that kind in 11:0 (see below). For a tile, the tile's **translated** y in 11:6 and x in 5:0. ARC converts the message's NOC0 x, y to translated coordinates; KMD and UMD pass the source on unchanged. |
| Tile record | The first 24 bytes, which ARC reads: magic `0x54455654` ("TEVT"), type in the low half of word 1, cause, 3 data words. A record can be longer; the host reads the rest from L1. 512-byte aligned and below 128 KB. |
| PMM message | **NOC0 (physical)** x in 31:26 and y in 25:20, flag0 at bit 12, record address >> 9 in bits 7:0. The core reads its NOC0 x, y from `NOC_NODE_ID` on NOC0. Its translated coordinates would name another tile's word (Tensix past a harvested column) or fall outside the 17 x 12 grid and be dropped (Ethernet, DRAM). Build it with `arc_pmm_record_message()`, which sets nothing else. |

A tile has one PMM mailbox word, shared by all its RISCs, so it can have one record in flight: a second message from
the same tile replaces the first until ARC takes it. Each tile has its own word, so different tiles can have records in
flight at the same time, and ARC takes every flagged word. If ARC's ring fills, though, it drops events (see below).

Source kinds, as ARC firmware defines them:

| Kind | Sender | Bits 11:0 | Raised by |
|---|---|---|---|
| 0 | None | 0 | KMD's own events |
| 1 | Tile: Tensix, ERISC, DRISC | translated `x \| y << 6` | ARC, for each tile record |
| 2 | ARC, about ARC or the whole chip | 0 | nothing yet |
| 3 | GDDR controller | instance, 0-7 | nothing yet |
| 4-15 | Reserved | | |

ARC's test command copies the source from the host's request, so a test event can carry any value. tt-metal defines only
the tile kind; the halt listener decodes x, y only for a tile source.

## Host side

- **`DeviceEventListener`**: one per `MetalContext`, covering every chip the context opens, across all its
  `MeshDevice`s. It starts before any firmware launches, since a reader sees only events that arrive after it opens.
  One thread reads up to 16 events per chip per pass.
- **Handlers**: a `DeviceEventHandler{type, name, on_event}` per event type, listed in `device_event_handlers()` in
  `risc_firmware_initializer.cpp`. Two handlers for one type fail the device open. `on_event` runs on the listener
  thread, so it must be quick and thread-safe; the listener logs any exception it throws and goes on.
- **Device errors**: `report_device_error()` logs each message and keeps the first. Until the next init, every wait in
  every `MeshDevice` of the context (through `DeviceErrorWatch`) throws it, whichever chip the error came from. Device
  close skips dispatch teardown, and the next init tears the context down first.

## Adding an event type

1. **Type**: add it to `DeviceEventType` in `device_events.h`, in `0x1000`–`0x1FFF`, with a range `static_assert`.
2. **Device**: write the record with its magic last, then call `arc_pmm_prepare_message<record_addr>()` (`arc_pmm.h`).
   It checks the record address at compile time, returns false when the NoC has coordinate translation off, builds the
   message from the core's NOC0 coordinates and fences, so the record and the message are visible to the NoC. If it
   returns true, write the 4-byte message to `arc_pmm_message_addr` on ARC (`arc_noc_x`, `arc_noc_y`) on the same NoC.
   Send through a command buffer no other RISC is using, and not between a `set_state` and the `with_state` writes that
   rely on it: when both data movement kernels share one NoC (`SHARED_DISJOINT_TRAFFIC`), BRISC and NCRISC write
   through the same one. For examples, see `send_pmm_message()` and the NCRISC stop before it in `brisc.cc`, and the
   test kernel `arc_pmm_record_send.cpp`.
3. **Host**: add the handler to `device_event_handlers()`. Events can be lost, so whatever the event reports must also
   be findable without it, the way waits find a halted core's record. For an example, see
   `l1_ecc_halt_event_handler()` in `l1_ecc_halt.cpp`.
4. **Test**: check the record, the mailbox word and the event end to end, as `ArcPmmCoreTypeTest` does for Tensix,
   Ethernet and DRAM cores, and for a kernel sending through `arc_pmm_prepare_message()`. What to expect depends on two
   things, which `device_event_test_utils.hpp` checks separately:
   - **ARC takes the record**: ARC firmware with device events enabled (UMD's `FirmwareCapability::DEVICE_EVENTS`),
     and coordinate translation on.
   - **The host reads the event**: KMD 2.14.0 or later, delivering this chip's firmware events.

   With both, the test checks the record, the mailbox word and the event. With ARC only, it checks the record and the
   mailbox word.

## When an event does not arrive

| Case | What happens |
|---|---|
| ARC's ring (64 events) fills before KMD drains it | ARC drops the newest; KMD adds a `0x8000` event with the count. The listener logs it. |
| The listener falls 256 events behind on a chip | KMD drops the oldest and reports the count. The listener logs it. |
| A chip without its own PCIe link | It gets no events. Every Blackhole chip tt-metal opens has one. |
| Coordinate translation off on the core's NoC | ARC reads tile records at translated coordinates, so without translation it does not take them, and the core skips its message (on NOC1 it would not reach ARC). |
| KMD older than 2.14.0 | No listener starts. ARC still takes tile records (it clears the mailbox word and the magic), and drops them once its ring fills. |
| KMD 2.14.0 or later that has not attached to ARC's ring | Only KMD's own events arrive. UMD logs a warning when the firmware has events enabled. |
| ARC firmware without device events, or with them off in its firmware table | The listener runs but receives nothing. |

For the L1 ECC halt, the host then falls back to polling: each host wait reads the halt records once it has been stalled
for 10 s.

## Example: the L1 ECC halt, the first user

On an L1 double-bit error (or an unexpected IRQ 3), the BRISC handler writes `l1_ecc_halt_msg_t` at
`MEM_L1_ECC_HALT_BASE`: the tile record header, then `ECC_CTRL`, the L1 error counts, both last-error words and the
program ID. It stops NCRISC, which may be writing through the command buffer the message uses, then sends the PMM
message `arc_pmm_prepare_message()` prepares and spins. The host handler checks that the event came from a Tensix core,
reads the whole record from it and reports the error with its location and program. The next device open releases the
BRISC and restarts NCRISC.
