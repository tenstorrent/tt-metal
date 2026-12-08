# Task 1500: blx04 clock limit under a dense Flash forward

Run 5563 started 03:22 PST 12-08.

## Step 1: owners' answers (03:30 PST)
- tt-buddy (note 1ee6a7cf9eb562ea): delivered, no reply yet.
- Quad (note 968a846702f4daaf): replied with note bcc23fb59cf9e77e. Reading only, no telemetry
  read under load: hwmon power1_max is 160 W on all 32 chips; firmware 19.x takes the lowest
  of its max arbiters; the drop fits the tdp or tdc/fast_tdc arbiter at 160 W ("our reading,
  not a firmware owner's statement"). Tags that tell: AICLK_ARB_MAX (66: [15:0] lowest clock,
  [31:16] which arbiter), AICLK_PPM_INFO (69). tray-test reads tags 63/66/69 about every 5 s.
- So no answer names the winning limit from a read under load: step 3 (one job) is needed.

## Next
- CPU proof: telemetry calls in the built tree; job command starts with the test's mesh parameters.

## 03:35 PST coordinator update (wins over the spec)
Quad's answer (note bcc23fb59cf9e77e) is its own reading (hwmon power1_max 160 W on all 32 chips; fits tdp or
tdc/fast_tdc arbiter), not a telemetry read under load: step 3 stands. Read per chip AICLK (14), AICLK_ARB_MAX (66),
AICLK_PPM_INFO (69), power and current beside the 160 W limit. Reads written by me against the built tree's UMD API;
no other repository's code. Who set 160 W: only if a record shows it, else "not known".
Quad thanked: reply note 1ac3b70d0c00d2ff. tt-buddy (1ee6a7cf9eb562ea) had not replied.

## CPU proof, part 1 (read-only study of the built tree; B = tt-project/worktrees/t1442-build, never edited)
Route: ctypes in the job's own process, on libraries already loaded, calling only
FirmwareTelemetryReader::read_entry / is_entry_available on the reader objects the process already holds.
No new device handle, no second process, no ARC message, no write.
- U = B/tt_metal/third_party/umd/tt-umd. Tags: U/api/tt-umd/types/telemetry.hpp enum (14 AICLK, 66 AICLK_ARB_MAX,
  69 AICLK_PPM_INFO, 65 ARB_MIN, 7 TDP, 8 TDC, 6 VCORE, 11 ASIC_TEMP, 54 INPUT_POWER, 39 INPUT_CURRENT, 63
  AICLK_LIMIT_MAX, 64 TDP_LIMIT_MAX, 55 TDC_LIMIT_MAX, 53 BOARD_POWER_LIMIT, 56 THM_LIMIT_THROTTLE, 68 ENABLED_MAX_ARB,
  70 HOST_AICLK_LIMIT, 75-77 kernel throttler/NOP). AiclkMaxArbiter (same file ~106-124, "lowest ceiling wins"):
  FMAX 0, TDP 1, FAST_TDC 2, TDC 3, THERMAL 4, BOARD_POWER 5, VOLTAGE 6, GDDR_THERMAL 7, DOPPLER_SLOW 8,
  DOPPLER_CRITICAL 9, HOST_FMAX 10. AiclkArbitration struct ~144-163: "Published from firmware 19.7".
- Decode: U/src/firmware/firmware_info_provider_implementation.cpp: temps x 1/65536 (149-154); AICLK, TDP, TDC, VCORE,
  INPUT_POWER raw (155-162, 189); ARB_MAX freq [15:0] (301), arbiter [31:16] (311); PPM_INFO arbiter [15:0] (313),
  reason [31:16] (314); ARB_MIN 300/310.
- Chain and exported symbols (nm -D): libtt_metal.so MetalContext::instance_exists(ContextId)
  _ZN2tt8tt_metal12MetalContext15instance_existsEN4ttsl10StrongTypeIiNS0_12ContextIdTagEEE, ::instance (same suffix,
  ...8instanceE...), _ZN2tt8tt_metal12MetalContext11get_clusterEv, _ZNK2tt7Cluster10get_driverEv (const unique_ptr&:
  deref 8 bytes), _ZNK2tt7Cluster16get_device_aiclkERKi (cross-check); libtt-umd.so _ZNK2tt3umd7Cluster13get_tt_deviceEi,
  _ZNK2tt3umd8TTDevice29get_firmware_telemetry_readerEv, _ZN2tt3umd18ArcTelemetryReader10read_entryEhNS0_5NocIdE,
  _ZN2tt3umd18ArcTelemetryReader18is_entry_availableEhNS0_5NocIdE.
- ABI: ContextId = StrongType<int> with defaulted copies (tt_stl strong_type.hpp:71-79,102) -> plain int; NocId enum
  uint8, DEFAULT 0 (api/tt-umd/types/noc_id.hpp:13). Vtable (firmware_telemetry_reader.hpp:15-32): slot 2 read_entry,
  slot 3 is_entry_available; guard = slots equal the exported ArcTelemetryReader symbols, else sampler off.
- No throw through ctypes: is_entry_available before each read_entry; chip ids only from the open mesh.
- Thread safety: PcieProtocol::read_data holds io_lock_ (U/src/tt_device/protocol/pcie_protocol.cpp:117-120);
  ArcTelemetryReader::read_entry (U/src/firmware_telemetry/arc_telemetry_reader.cpp ~121-146) = one read_data of 4
  bytes + store into an existing std::map key.
- Sampler: PyDLL (GIL held, RTLD_NOLOAD on paths from /proc/self/maps); static tags before and after, dynamic tags
  about once a second during renders; each sweep's ms recorded; jsonl under /home/smarton/fasth3/data/t1500.

## State at 03:38 PST
Copied, NOT yet edited: drive_flash1500.py (from t1491), run1500.sh, chain1500.sh, blx04-submit.sh (harness template).
Next: (1) chip-id source for the Python mesh device; (2) write telem1500.py; (3) hook into drive_flash1500.py
(env T1500_TELEM, profiler off); (4) names in run1500.sh / chain1500.sh / blx04-submit.sh, outputs under data/t1500;
(5) CPU check: symbols resolve, instance_exists(0) False without a device; collect-only start shows the mesh
parameters; (6) owners' answers once more, box-health, occupancy, device-lint, ONE 600 s job through the chain.

## State at 03:44 PST (after compaction 4)
Done since 03:38:
- Chip ids of the open mesh: `mesh_device.get_device_ids()` (B/ttnn/core/distributed/distributed_nanobind.cpp:311).
- A Python host thread does run during the forwards: execute_trace (B/ttnn/cpp/ttnn-nanobind/operations/trace.cpp:187,
  guard :198), synchronize_device (device.cpp:761, guard :781), every op call (bind_function.hpp:83) and tensor moves
  run under nb::gil_scoped_release. So the sampler uses CDLL (GIL released during each read), not PyDLL.
- Bodies read: MetalContext::get_cluster B/tt_metal/impl/context/metal_context.cpp:557-560; instance_exists :390-393;
  check_context_id :73-79 (TT_FATAL on an id out of range: only 0 is ever passed); Cluster::get_device_aiclk
  B/tt_metal/llrt/tt_cluster.cpp:850-858 (get_chip(id)->get_clock(), a read, used once per chip at attach as a
  cross-check of tag 14); TTDevice::get_firmware_telemetry_reader U/src/tt_device/tt_device.cpp:293-299;
  ArcTelemetryReader::is_entry_available U/src/firmware_telemetry/arc_telemetry_reader.cpp:148-150 (map lookup).
- telem1500.py written (py_compile ok): bind(), Sampler thread (attach with vtable guard, sweeps of dynamic tags about
  1 /s during a render, 5 s idle, static tags before and after, json lines), __main__ = CPU proof.
- drive_flash1500.py hooked: T1500_TELEM names telem1500.py; render_start / render_end marks; start in test_t1205 from
  mesh_device.get_device_ids(); finally: TELEM.stop() before the fixture closes the device. Profiler stays off.
- data/t1491: tree copy 254 M, jit 18 G (too big to copy under my 5 G cap).
Next: (4) run1500.sh names + outputs under data/t1500, tree copy of my own (254 M) so the driver copy is not written
into task 1491's folder; decide jit (read task 1491's warm cache in place); chain1500.sh, blx04-submit.sh names;
(5) the two CPU checks; (6) answers once more, box-health, occupancy, device-lint, ONE 600 s job.
