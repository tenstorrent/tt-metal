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

## State at 03:49 PST (after compaction 5): cpu-proof done, scripts ready

Cell cpu-proof: done. Results (logs in run dir 5563: collect.log, cpuproof.log, jitcopy.log):
- `bash tt-project/t1500/run1500.sh check dn1=<plan>` -> `T1500 check ok: dn1 on a918af9bf47e..., build 74d30a3909cd..., flash leaf 914cbb9c38f9,
  load switches H3_SOL_ATTN=0 LTX_TRACED=1 MINIMAX_H3_AGMM_TABLE_FLOOR=1 MINIMAX_H3_DYNAMIC_LENGTH=0 MINIMAX_H3_LOWRES_STEPS=0 T1474_LADDER=fit512
  TT_METAL_CACHE=/home/smarton/fasth3/data/t1500/jit`.
- Collect-only (`T1205_COLLECT=1 bash run1500.sh 570 <plan>`, CPU, driver loaded with T1500_TELEM set): rc 0, `collected 1 item`,
  `<Function test_t1205[NOTSET-4x8]>`: the test's own mesh parameters (GALAXY_MESHES[:1], 4x8), as in task 1491's driver.
- Sampler proof (`telem1500.py` main under the job's environment, devices masked): rc 0; LIBS = t1442-build libtt_metal.so and libtt-umd.so.0.9.17;
  `SYMBOLS 9`; `CONTEXT0_EXISTS False`; `ATTACH_WITHOUT_DEVICE False RuntimeError('no MetalContext 0 in this process')`; an `off` row written.
- device-lint.sh g15blx04 --workdir t1500 --env t636/env636.yaml --timeout 600 t1500 bash run1500.sh 570 <plan>: rc 0.

Scripts (all `bash -n` ok, `ttp killscan` clean):
- run1500.sh: run1491.sh with names changed to 1500, own data folder /home/smarton/fasth3/data/t1500, profiler arm removed (pr labels refused),
  exports T1500_TELEM and T1500_TELEM_OUT=$O/telem.<job>.jsonl in device mode. Writes uptime at start and end to out/<label>/load.txt.
- chain1500.sh: chain1491.sh with names changed, CAP=1 (one job only). Spec: TIMEOUT=600, ENV=t636/env636.yaml, CMD=bash run1500.sh 570 <blocks>.
- blx04-submit.sh: the harness template, lines 2 and 12 (names) changed only.

Data folder /home/smarton/fasth3/data/t1500 (btrfs): `jit` and `tree-a918af9bf47e` are reflink copies (cp -a --reflink=always) of task 1491's
(18 G and 254 M apparent, shared extents, almost no new disk use). Remove both and tmp/ at hand-off, after copying the job's
telem.<job>.jsonl, results.jsonl and load.txt into tt-project/t1500/.

Plan for the one job: `dn1=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,ex4s-n243-f6-e-s42,ex4s-n243-f6-e-s43` (task 1491's dn1: 1 warm + 3 measured
dense 10 s first + last clips; its run took about 149 s), budget 570, timeout 600.

Next step, exactly:
1. Read the owners' answers once more (ackwait.replies for tt-buddy 1ee6a7cf9eb562ea, Quad 968a846702f4daaf).
2. `tt-project/harness/bin/fasth3-box-health blx04`; `ttp occupancy blx04 --step test`.
3. `ttp detach t1500-chain --idle-ok "waits on the blx04 broker" -- bash tt-project/t1500/chain1500.sh c1 <plan>` (one job, no second).
4. Wait on `test -e tt-project/t1500/c1.done`; then read out/dn1/telem.<job>.jsonl, results.jsonl, load.txt; write the proposal.

## State at 03:58 PST 12-08 (after compaction 6): the one job is in blx04's line

- Job: blx04 broker job 075, submitted 03:49 PST by chain `c1` (detached as `t1500-chain`, run 5563; rc file
  `tt-project/state/runs/5563/t1500-chain.rc`). Queued 4th at submit (ahead: 071, 072, 074). Broker log:
  `/var/log/tt-device-broker/2026-12-08_114931_075.log` (older `*_075.log` files there are other days' jobs).
- Checks before the submit, all passed: owners' answers re-read 03:50 PST (Quad unchanged, tt-buddy none),
  fasth3-box-health blx04 rc 0, ttp occupancy rc 0, device-lint rc 0.
- Box ledger entry #8158 (data folder /home/smarton/fasth3/data/t1500, reflink copies). Still open: the job needs
  the folder. Close it (`ttp machines change close 8158`) after `rm -rf` of the folder at the final hand-off.
- Wait probe: `tt-project/t1500/probe1500.sh` (exit 0 once job 075 ended or c1.done exists).
- After the job: `tt-project/t1500/after1500.sh` copies telem.*.jsonl, results.jsonl, load.txt and the broker
  log's last 20 lines + first error line into `tt-project/t1500/job/`, runs post1500.py into
  `job/clock-limit.txt` (last line `post rc=N`), and tp-commits them with the chain files.
- This is the only job. No second job and no other clock read without the coordinator's word.

### Exact next step (standard tier, once the job ended)
1. `head -c 3000 tt-project/t1500/job/clock-limit.txt`, then the per-chip table (`sed -n` ranges). If the job
   failed: quote `job/broker-075.last20.txt` and `job/broker-075.first-error.txt`; no retry of ours.
2. Check: `get_device_aiclk == tag 14`; sweeps inside forwards (want >= 20); forward s beside 2.225 (task 1491);
   per-chip clock beside task 1497's (gap over 25 % named); load.txt start/end.
3. Write the proposal (result.json `message`, PST, links) and the `ROWS blx04 clock limit` note (<= 3 parts,
   each < 1,100 chars, finding first). Send Quad the per-chip table (promised in reply 1ac3b70d0c00d2ff).
4. `ttp obligation receipt o569 "<evidence>"`; remove the data folder; close ledger #8158; `tp-commit --check`.

### Proposal skeleton (fill from job/clock-limit.txt)
- Finding: per chip the clock (tag 14), the lowest max arbiter and its clock (tag 66), the deciding arbiter and
  reason (tag 69), power (7, 54) and current (8, 39) beside limits (64, 55, 53; hwmon power1_max 160 W from Quad's
  note bcc23fb59cf9e77e), voltage (6, 9), temperature (11, 12, 13, 51) beside throttle (56).
- Firmware statements cite: telemetry.hpp ~106-163 (arbiters, "lowest ceiling wins", struct published from
  firmware 19.7), firmware_info_provider_implementation.cpp 149-189, 300-314 (decode); else "assumption".
  VREG_TEMPERATURE (12) and INPUT_CURRENT (39) have no decode line there: raw, units an assumption.
- Who set the 160 W limit: only if a record shows it; otherwise "not known".
- Options, seconds per 10 s clip, estimates from task 1497 (upper bounds): all chips at 1,350 MHz 2.2 s (gap left
  4.9 s); mean clock part 1.6 s; chips 15 and 20 up to the mean 0.64 s; up to the third slowest 0.3 s; nothing 0 s.
- gap: 15.10 s now against 8.0 s, gap 7.1 s. reconcile: 6 forwards 13.46 + decode 1.29 + picture encode 0.16 +
  rest 0.19 = 15.10 s (task 1497); give this job's forward s x 6 beside it.
- Not known: list what the tags do not show (e.g. per-arbiter targets other than the lowest, who set limits).

## 03:57 PST 12-08: the wait has no on_pass_cmd
The daemon refused `after1500.sh` as on_pass_cmd (such a command must itself record a done hand-off; this task
needs a model run to judge the table and write the proposal). So the wake runs `tt-project/t1500/after1500.sh`
by hand as its first step (seconds, CPU only, safe to run twice), then follows 'Exact next step' above.
Job 075 was still queued at 03:56 PST.

## 04:25 PST 12-08: job 075 read, finding (run 5580)
`after1500.sh` ran (commit a0b996acdf21: job/ folder and chain records). Job 075: completed, exit 0, 151.6 s,
post-job health gate healthy. 101 sweeps, 39 inside the 18 measured forwards (1,248 chip-samples).
- **The limit: the firmware's TDP (power) arbiter at TDP_LIMIT_MAX = 160 W per chip, on all 32 chips.** Tag 66 names
  arbiter TDP in 1,247 of 1,248 chip-samples inside forwards; tag 69 reads (TDP, MAX_ARBITER) in the same 1,247. The one
  other sample (chip 25) is the idle state at a forward's edge (clock 1350).
- Chip power in forwards: box mean 156.8 W (per chip 139.3-166.5, peaks to 251) beside 160 W. Not binding: current
  220.7 A mean (max 318) beside 500 A; temperature 66.7-71.4 C (max 73.3) beside 90 C; host limit 0; thermal trips 0;
  board power limit 0 (off).
- Clock in forwards: box mean 1,167.5 MHz; slowest chips 15 (1,106.4), 20 (1,110.4), 22 (1,137.5); fastest 25 (1,206.9).
  Within 1.6 % of task 1497's profiler read on every chip. Idle before and after: 1350 on all.
- Chips 15 and 20 are held by the same limit; they draw the most watts per MHz (0.150, 0.143; box mean 0.134).
- Forward 2.225 s (2.211-2.237) = task 1491's 2.225 s. Calls 15.33, 15.11, 15.03 s.
- Per-chip table: job/per-chip.txt; full table job/clock-limit.txt.
- Supported route to the limit in the tree's UMD (never called by us): `set_tdp_limit` / `restore_default_tdp_limit`
  (firmware_utils.hpp:38-50, firmware_utils.cpp:88-141, blackhole_arc.hpp:31 SET_TDP_LIMIT 0x22): per ASIC, lost on
  chip reset, firmware 19.11+, refused above the board's max_tdp_limit (SPI firmware table).
- Sizes (estimates; forward = cycles / slowest chip's clock; power taken as linear in clock, with and without a fixed
  45 W idle part): uniform limit 170 W 0.8-1.1 s a clip; 180 W 1.5-2.0 s; 190-195 W 2.1-2.4 s (all chips at 1,350:
  2.2 s by task 1497's size, 2.4 s with this job's chip-15 clock); only chips 15 and 20 raised about 3 % (level with
  chip 22) 0.3-0.4 s; every chip below the mean (18 chips) raised to the mean 0.64-0.70 s; nothing 0 s.
- Not known: who chose 160 W (no record; the header says the default is in the board's SPI firmware table); blx04's
  max_tdp_limit; power-supply and cooling headroom; what the voltage arbiter would do at more power (VCORE in
  forwards 690-745 mV per chip mean, VDD lower limit tag reads 700); ceilings of the arbiters that did not win.
- tt-buddy: note 1ee6a7cf9eb562ea delivered, no reply by 04:20 PST. Quad: replied (bcc23fb59cf9e77e), thanked.

### Exact next step (if this run dies here)
ROWS note, reply to Quad with the finding, `ttp obligation receipt o569`, `rm -rf /home/smarton/fasth3/data/t1500`,
`ttp machines change close 8158`, `tp-commit --check`, result.json (message = the proposal). No second job.

## 04:40 PST 12-08: hand-off state (run 5580)
- tt-buddy answered (note 525789114f194de7): no reading of the limit under load, sets no limit, a change is the user's
  decision. Neither owner names the limit; job 075 does (TDP arbiter, 160 W).
- Sent: ROWS blx04 clock limit (3 parts); per-chip result to tt-buddy (8d1a61048c9d72f3) and Quad (ba1ff68843fd583a).
- Receipt on o569 filed. Data folder /home/smarton/fasth3/data/t1500 removed; ledger #8158 closed.
- This job's clip split (seed 42): picture encode 0.19 + denoise 13.49 (6 x 2.225 = 13.35 + 0.14 set-up before the
  first forward) + audio 0.06 + decode 1.28 + text encode and gaps 0.09 = 15.11 s.
- Left: nothing for this task. A second job or clock read needs the coordinator's word; a change to the box is the
  owners' and the user's.
