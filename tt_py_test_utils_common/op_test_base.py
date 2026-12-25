# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import hashlib
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from loguru import logger
import torch

from tt_py_test_utils_common.utility_functions import comp_pcc
import ttnn

from tt_py_test_utils_common import nd_core_map
from tt_py_test_utils_common.chip_identity import chip_identities

MAX_ND_TILE_LINES = 20  # hash mismatches logged per device; the end-of-run summary counts them all


class OpParameter:
    def __init__(self, shape, dtype, layout, mem_config):
        self.shape = shape
        self.mem_config = mem_config
        self.dtype = dtype
        self.layout = layout


class OpTestBase:
    # VF sweep settings for tests that do not pass them to the constructor. tests/didt/conftest.py fills these from
    # --didt-vf-sweep / --sweep-iterations for each test, so every didt test gets the sweep without signature changes.
    vf_sweep_defaults = {"freqs": None, "sweep_iterations": None, "vdd_offsets": None, "devices": None}
    # On replicated inputs every device computes the same thing, so healthy devices produce bit-identical outputs and
    # each reference comes from the cross-device majority (_majority_reference). None derives it: True only
    # while the inputs go through this class's own ReplicateTensorToMesh path (see _outputs_identical). A subclass
    # that feeds its devices another way sets True (still replicated) or False (devices get different data).
    outputs_identical_across_devices = None
    # reference_from_loop: take each activation's reference output from the first loop run that uses it, after the
    # current VF point is applied (again at every sweep step; once at loop start without a sweep), instead of a separate
    # reference phase before the loop. For self-checking tests (output_failures): their first run at a point is judged
    # at that point, and a hang in it is a hang at that point.
    reference_from_loop = False
    # Activation tensors cycled through determinism checks; a test whose activation is unused sets 1
    determinism_activations = 10
    # holds_results: the test keeps what every run left until the next determinism check reads it (read_outputs), as
    # the NOC integrity test keeps its result records. The loop then also checks after the last run at each VF sweep
    # point and after its own last run, so every run is judged, and judged at the point it ran at.
    holds_results = False
    # Class-level defaults, so a subclass that does not call __init__ (the didt runner's test fakes) still runs
    vf_sweep_freqs = None
    sweep_iterations = None
    vdd_offsets = [0]

    def __init__(
        self,
        mesh_device,
        activation: OpParameter,
        arguments: [OpParameter],
        out_mem_config,
        out_dtype,
        program_config,
        compute_config,
        loop_count=1000,
        determinism_check_enabled=False,
        determinism_check_interval=False,
        vf_sweep_freqs=None,
        sweep_iterations=None,
        vdd_offsets=None,
        vf_sweep_devices=None,
    ):
        self.mesh_device = mesh_device
        # This will be removed once we rebase onto new main with the new open_mesh_device API
        # that will allow opening mesh_device with any specific device from the available ones
        if isinstance(mesh_device, ttnn.MeshDevice):
            self.from_torch_mesh_mapper = ttnn.ReplicateTensorToMesh(self.mesh_device)
            self._replicate_mapper = self.from_torch_mesh_mapper  # _outputs_identical: still this mapper?
            self.device_ids = self.mesh_device.get_device_ids()
        else:
            # ttnn.Device
            self.from_torch_mesh_mapper = None
            self.device_ids = [self.mesh_device.id()]

        self.activation = activation
        self.arguments = arguments
        self.out_dtype = out_dtype
        self.out_mem_config = out_mem_config
        self.program_config = program_config
        self.compute_config = compute_config
        self.loop_count = loop_count
        self.determinism_check_enabled = determinism_check_enabled
        self.determinism_check_interval = determinism_check_interval

        # Weights and activations tensors are needed for subclasses to run the operation
        self.activations = None
        self.inputs = []

        # VF sweep: for each forced AICLK in vf_sweep_freqs (in that order), run sweep_iterations iterations at each
        # VDD offset in vdd_offsets (mV over the VCORE the firmware picks for that clock; 0 = firmware voltage).
        if vf_sweep_freqs is None:
            vf_sweep_freqs = OpTestBase.vf_sweep_defaults["freqs"]
        if sweep_iterations is None:
            sweep_iterations = OpTestBase.vf_sweep_defaults["sweep_iterations"]
        if vdd_offsets is None:
            vdd_offsets = OpTestBase.vf_sweep_defaults["vdd_offsets"]
        if vf_sweep_devices is None:
            vf_sweep_devices = OpTestBase.vf_sweep_defaults.get("devices")
        self.vf_sweep_freqs = list(vf_sweep_freqs) if vf_sweep_freqs else None
        self.sweep_iterations = sweep_iterations
        self.vdd_offsets = list(vdd_offsets) if vdd_offsets else [0]
        # Devices whose AICLK and VDD the sweep forces (default every device). The workload still runs on every
        # device; the others stay at the firmware's clock and voltage, so a failing chip is swept under the load it
        # failed under.
        self.vf_devices = list(vf_sweep_devices) if vf_sweep_devices else list(self.device_ids)
        if self.vf_sweep_freqs:
            unknown = sorted(set(self.vf_devices) - set(self.device_ids))
            if unknown:
                raise ValueError(f"VF sweep devices {unknown} are not in this mesh ({sorted(self.device_ids)})")
            if not self.sweep_iterations or self.sweep_iterations <= 0:
                raise ValueError("VF sweep needs a positive sweep_iterations (--sweep-iterations)")
            interval = self.determinism_check_interval
            if not self.determinism_check_enabled or not interval or interval <= 0:
                # Every point would report NO CHECKS and the sweep could not fail
                raise ValueError("VF sweep needs determinism checks (--determinism-check-interval > 0)")
            if any(o < 0 or o > 100 for o in self.vdd_offsets):
                raise ValueError(f"VDD offsets must be 0-100 mV, got {self.vdd_offsets}")
            if self.sweep_iterations % interval:
                # Checks run at i % interval == 0, so otherwise some steps get no check at all (and would look clean)
                raise ValueError(
                    f"--sweep-iterations {self.sweep_iterations} must be a multiple of --determinism-check-interval "
                    f"{interval}, so every VF sweep step is checked the same number of times"
                )
            # One step per (clock, offset), offsets in the order given within each clock.
            self.vf_steps = [(mhz, off) for mhz in self.vf_sweep_freqs for off in self.vdd_offsets]
            self.loop_count = len(self.vf_steps) * self.sweep_iterations

        self._init_nd_state()

    def _init_nd_state(self):
        """Attribution and sweep state, created only where missing: run_op_test calls this too, so a subclass that
        skips __init__ (the didt runner's test fakes) gets it as well. All core coordinates are device logical."""
        state = vars(self)
        state.setdefault("nd_core_hits", {})  # device_idx -> {(x, y): failing checks}
        state.setdefault("nd_core_structures", {})  # device_idx -> {(x, y): [block_structure() per failing check]}
        state.setdefault("nd_core_translated", {})  # (device_idx, x, y) -> translated coordinates
        state.setdefault("_chip_locations", None)
        state.setdefault("nd_core_layouts", {})  # device_idx -> layout of its last attributed check
        state.setdefault("nd_core_layout_sigs", {})  # device_idx -> signatures of every layout it was attributed under
        # Layout (output -> core map) of each check iteration, cached per signature, and every change of it:
        # [(iteration, signature)], so each attribution can cite the layout that check actually ran with
        state.setdefault("_nd_layout_cache", {})
        state.setdefault("nd_layout_changes", [])
        state.setdefault("nd_reference_layouts", {})  # activation index -> layout of the run that made that reference
        state.setdefault("_sweep_steps", [])  # the VF sweep steps run so far, so a failed run can still report them
        state.setdefault("_sweep_summary_logged", False)
        state.setdefault("_vf_clock", None)  # the VF sweep's AiclkController until stop_vf_sweep releases it

    def get_device(self, device_idx):
        return self.mesh_device

    # --- Which core wrote which part of the output -------------------------------------------------------------
    #
    # A test opts in to ND core attribution by declaring how its output is laid out over cores, in one of these ways
    # (first match wins):
    #   nd_core_block = (rows, cols) [+ nd_core_linear_x, nd_core_transpose, nd_core_origin]: one rectangular block
    #       per core, the layout the program config fixes (matmul 2D / 1D)
    #   nd_core_config = the matmul program config the test passes (2D or 1D multicast): the same blocks, read from
    #       the config, including the window origin of a config restricted to a window (matmul_window.py)
    #   nd_core_capture = "conv2d" (+ nd_conv_out_hw = (output height, output width), set from conv2d's own
    #       return_output_dim on each call): conv2d picks its shard layout
    #       and DRAM slices at run time. The reference run is observed with graph capture (it does not change
    #       execution) and its slices give the map; check iterations reuse it, uncaptured, so the measured load is
    #       the plain op's. That assumes the op picks the same layout every call (same shapes, program cache).
    #   nd_core_owner = callable(output_shape) -> (owner tile table, cores): a fixed per-tile table (nd_core_map.py
    #       owner_* builders) from the op's own work split
    #   nd_core_from_shard_spec = True, and a sharded output: the output's shard spec read from that check's output
    #       tensor (each shard is written by the core holding it)
    # Otherwise the mismatch is reported without a core, with the reason. A test that declares none of these runs
    # exactly as before: no attribution, no extra logging.

    def nd_attribution_enabled(self):
        return bool(
            getattr(self, "nd_core_block", None) is not None
            or getattr(self, "nd_core_config", None) is not None
            or getattr(self, "nd_core_owner", None)
            or getattr(self, "nd_core_capture", None)
            or getattr(self, "nd_core_from_shard_spec", False)
        )

    def _run_reference(self, observe):
        """(output, graph): the op run plainly, or under graph capture when observe and the test asks for it."""
        mode = getattr(self, "nd_core_capture", None)
        if not observe or not mode:
            return self.run_device_operation(), None
        if mode != "conv2d":
            raise ValueError(f"unknown nd_core_capture {mode!r}")
        try:
            ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
        except Exception as e:  # attribution is diagnostics: never fail the workload over it
            logger.warning(f"ND attribution: graph capture unavailable, layout unknown: {e!r}")
            return self.run_device_operation(), None
        try:
            out = self.run_device_operation()
        finally:
            try:
                graph = ttnn.graph.end_graph_capture()
            except Exception as e:
                logger.warning(f"ND attribution: ending graph capture failed, layout unknown: {e!r}")
                graph = None
        return out, graph

    def _cached_layout(self, key, build):
        if key not in self._nd_layout_cache:
            try:
                self._nd_layout_cache[key] = build()
            except Exception as e:  # an unmappable layout is reported, never guessed
                self._nd_layout_cache[key] = {"kind": "none", "signature": str(key), "reason": f"{e}"}
        return self._nd_layout_cache[key]

    def _layout_for(self, out, graph=None):
        """The output -> core map of one op call: {"kind": "block" | "owner" | "none", "signature": ..., ...}.
        graph: that call's graph capture, for nd_core_capture tests."""
        block = getattr(self, "nd_core_block", None)
        if block is not None:  # a declared block needs nothing from the output itself
            origin = tuple(getattr(self, "nd_core_origin", (0, 0)))
            linear_x = getattr(self, "nd_core_linear_x", None)
            transpose = getattr(self, "nd_core_transpose", False)
            fold_batch = bool(getattr(self, "nd_core_fold_batch", False))
            sig = (
                f"declared blocks {tuple(block)} linear_x={linear_x} transpose={transpose} origin={origin}"
                f"{' fold_batch' if fold_batch else ''}"
            )
            return {
                "kind": "block",
                "block": tuple(block),
                "linear_x": linear_x,
                "transpose": transpose,
                "origin": origin,
                "fold_batch": fold_batch,
                "grid": getattr(self, "nd_core_grid_size", None),
                "signature": sig,
            }
        shape = tuple(out.shape)
        if graph is not None:
            slices, whole = nd_core_map.conv_slices_from_graph(graph)
            if slices or whole:
                key = ("conv2d", shape, repr(slices), repr(whole))
                return self._cached_layout(key, lambda: self._conv_layout(shape, slices, whole))
            # neither sliced nor moved to DRAM: the output stayed sharded, and its own shard spec is the map
            mc = out.memory_config()
            if mc.is_sharded():
                return self._cached_layout(("shard", shape, str(mc)), lambda: self._shard_layout(shape, mc))
            raise ValueError("graph capture shows no conv output slice and the output is not sharded")
        config = getattr(self, "nd_core_config", None)
        if config is not None:
            return self._cached_layout(("matmul", repr(config)), lambda: self._matmul_layout(config))
        owner_fn = getattr(self, "nd_core_owner", None)
        if owner_fn is not None:

            def build():
                owner, cores = owner_fn(shape)
                return {"kind": "owner", "owner": owner, "cores": cores, "signature": f"declared owner table {shape}"}

            return self._cached_layout(("owner", shape), build)
        mc = out.memory_config()
        if getattr(self, "nd_core_from_shard_spec", False) and mc.is_sharded():
            return self._cached_layout(("shard", shape, str(mc)), lambda: self._shard_layout(shape, mc))
        return {
            "kind": "none",
            "signature": f"none {mc.memory_layout}",
            "reason": f"{mc.memory_layout} {mc.buffer_type} output and the test declares no core map for it",
        }

    def _check_layout(self, out, act):
        """The layout a check iteration attributes with: a captured test reuses its reference run's (check iterations
        run uncaptured), every other test reads it from this call's output."""
        if not getattr(self, "nd_core_capture", None):
            return self._layout_for(out)
        return self.nd_reference_layouts.get(act) or {
            "kind": "none",
            "signature": "unknown",
            "reason": "the reference run's captured layout is unknown",
        }

    def _conv_layout(self, shape, slices, whole):
        def spec(layout, shard, grid, row_major):
            return f"{layout} {tuple(shard)} on {grid} {'ROW' if row_major else 'COL'}_MAJOR"

        if whole is not None:  # one piece, moved to DRAM interleaved from the cores that computed it
            owner, cores = nd_core_map.owner_sharded(shape, *whole)
            return {"kind": "owner", "owner": owner, "cores": cores, "signature": f"conv2d whole {spec(*whole)}"}
        out_h, out_w = self.nd_conv_out_hw
        owner, cores = nd_core_map.owner_conv_slices(shape, out_h, out_w, slices)
        sig = "conv2d " + "; ".join(f"n{s[0]}-{s[1]} h{s[2]}-{s[3]} w{s[4]}-{s[5]} {spec(*s[6:])}" for s in slices)
        return {"kind": "owner", "owner": owner, "cores": cores, "signature": sig}

    @staticmethod
    def _shard_layout(shape, mc):
        spec = mc.shard_spec
        layout = {
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED: "HEIGHT",
            ttnn.TensorMemoryLayout.WIDTH_SHARDED: "WIDTH",
            ttnn.TensorMemoryLayout.BLOCK_SHARDED: "BLOCK",
        }[mc.memory_layout]
        grid = [((r.start.x, r.start.y), (r.end.x, r.end.y)) for r in spec.grid.ranges()]
        row_major = spec.orientation == ttnn.ShardOrientation.ROW_MAJOR
        owner, cores = nd_core_map.owner_sharded(shape, layout, tuple(spec.shape), grid, row_major)
        sig = f"{layout} sharded {tuple(spec.shape)} on {grid} {'ROW' if row_major else 'COL'}_MAJOR"
        return {"kind": "owner", "owner": owner, "cores": cores, "signature": sig}

    @staticmethod
    def _matmul_layout(config):
        from tt_py_test_utils_common.matmul_window import config_grid

        name = type(config).__name__
        block = (32 * config.per_core_M, 32 * config.per_core_N)
        # Both factories place and size the grid from the bounding box of allowed_worker_cores
        # (matmul_multicore_reuse_mcast_2d_program_factory.cpp: sub_device_start_core)
        origin, (gx, gy) = config_grid(config)
        # fuse_batch folds the batch into M (Mt = B * M), so the block rows run across batches: map the output with
        # its leading dims flattened into rows, not summed
        fold_batch = bool(getattr(config, "fuse_batch", False))
        if name == "MatmulMultiCoreReuseMultiCastProgramConfig":  # 2D: core (x, y) = block (by = y, bx = x)
            return {
                "kind": "block",
                "block": block,
                "linear_x": None,
                "transpose": bool(config.transpose_mcast),
                "origin": origin,
                "fold_batch": fold_batch,
                "grid": (gx, gy),
                "signature": f"{name} {config}",
            }
        if name == "MatmulMultiCoreReuseMultiCast1DProgramConfig":  # 1D: core i = block i, row-major over the grid
            # gather_in0 / hop cores place blocks in ring or shard order, not row-major: refuse rather than guess
            hop = getattr(config, "hop_cores", None)
            if (
                getattr(config, "gather_in0", False)
                or (hop is not None and hop.ranges())
                or getattr(config, "num_global_cb_receivers", 0) > 1
            ):
                raise ValueError(f"{name} with gather_in0, hop cores or global CB receivers has no core map")
            return {
                "kind": "block",
                "block": block,
                "linear_x": gx,
                "transpose": False,
                "origin": origin,
                "fold_batch": fold_batch,
                "grid": (gx, gy),
                "signature": f"{name} {config}",
            }
        raise ValueError(f"matmul program config {name} has no core map")

    def _note_layout(self, iteration, layout):
        if not self.nd_layout_changes or self.nd_layout_changes[-1][1] != layout["signature"]:
            self.nd_layout_changes.append((iteration, layout["signature"]))
            logger.info(f"ND layout from iteration {iteration}: {layout['signature']}")

    def _map_cores(self, ref, out, layout):
        """({(x, y): mismatching elements}, {(x, y): (by, bx) block} or {}, elements no core owns)."""
        if layout["kind"] == "block":
            ox, oy = layout["origin"]
            if layout.get("fold_batch"):
                ref, out = ref.reshape(-1, ref.shape[-1]), out.reshape(-1, out.shape[-1])
            mapped = nd_core_map.core_map(
                ref, out, layout["block"], linear_x=layout["linear_x"], transpose=layout["transpose"]
            )
            cores = {(x + ox, y + oy): n for (x, y), (n, _) in mapped.items()}
            blocks = {(x + ox, y + oy): b for (x, y), (_, b) in mapped.items()}
            return cores, blocks, 0
        if layout["kind"] == "owner":
            cores, unowned = nd_core_map.owner_core_mismatches(ref, out, layout["owner"], layout["cores"])
            return cores, {}, unowned
        return {}, {}, None

    @staticmethod
    def _core_elements(layout, core):
        """Output elements the core writes under a layout: its block, or its owned tiles (padding included)."""
        if layout["kind"] == "block":
            return layout["block"][0] * layout["block"][1]
        if "owned" not in layout:
            counts = torch.bincount(layout["owner"][layout["owner"] >= 0].flatten(), minlength=len(layout["cores"]))
            layout["owned"] = {c: int(n) * nd_core_map.TILE * nd_core_map.TILE for c, n in zip(layout["cores"], counts)}
        return layout["owned"].get(core, 0)

    def log_nd_cores(self, device_idx, ref, out, layout=None, reference_layout=None):
        """Log which cores produced the mismatching output elements of one failed check; returns {(x, y): elements}.

        layout is the check run's output -> core map, reference_layout the map of the run that produced the
        reference output. When they differ, a mismatch may come from either run, so both attributions are logged.
        """
        layout = layout or {"kind": "none", "signature": "none", "reason": "no layout"}
        if layout["kind"] == "none":
            logger.info(f"ND device {device_idx}: no core mapping ({layout.get('reason', '')})")
            return {}
        cores, blocks, unowned = self._map_cores(ref, out, layout)
        # Where the errors sit inside each failing core's block (row/column strips, whole tiles, a face lane,
        # scattered; bits), to tell which stage of the core corrupted them. Rectangular 2D blocks only; capped
        # at 8 cores per check; aggregated into the end-of-run report.
        structures = {}
        if layout["kind"] == "block" and not layout["linear_x"]:
            # With fold_batch the block indices are in the folded (rows, cols) frame: analyse that same view
            sref, sout = ref, out
            if layout.get("fold_batch"):
                sref, sout = ref.reshape(-1, ref.shape[-1]), out.reshape(-1, out.shape[-1])
            for core, _ in sorted(cores.items(), key=lambda c: -c[1])[:8]:
                by, bx = blocks[core]
                structures[core] = nd_core_map.block_structure(sref, sout, by, bx, layout["block"])
        hits = self.nd_core_hits.setdefault(device_idx, {})
        self.nd_core_layouts[device_idx] = layout
        self.nd_core_layout_sigs.setdefault(device_idx, set()).add(layout["signature"])
        for (x, y), count in sorted(cores.items(), key=lambda c: (c[0][1], c[0][0])):
            hits[(x, y)] = hits.get((x, y), 0) + 1
            if (x, y) in structures:
                self.nd_core_structures.setdefault(device_idx, {}).setdefault((x, y), []).append(structures[(x, y)])
            translated = self.nd_translated(device_idx, x, y)
            logger.info(
                f"ND device {device_idx} logical core ({x},{y})"
                f"{f' translated=({translated[0]},{translated[1]})' if translated else ''}: "
                f"{count}/{self._core_elements(layout, (x, y))} elements differ"
            )
        if unowned:
            logger.info(f"ND device {device_idx}: {unowned} differing elements lie in tiles no core writes")
        # Structure detail per check goes into the end-of-run report (aggregated), not here, to keep logs short
        logger.info(
            f"ND device {device_idx} [{self.chip_locations().get(device_idx, 'unknown')}] pattern: "
            f"{self.nd_pattern(cores, layout)} | layout: {layout['signature']}"
        )
        if reference_layout is not None and reference_layout["signature"] != layout["signature"]:
            ref_cores, _, _ = self._map_cores(ref, out, reference_layout)
            logger.info(
                f"ND device {device_idx}: the reference output was made with a different layout "
                f"({reference_layout['signature']}); under it the same mismatches map to "
                + (" ".join(f"({x},{y})x{n}" for (x, y), n in sorted(ref_cores.items())) or "no core")
            )
        return cores

    def nd_pattern(self, cores, layout=None):
        """classify() of device-logical cores. For a block layout the edges are those of the op's grid, so the cores
        are shifted to grid-relative coordinates first, and the pattern says so when the grid is not at (0, 0)."""
        layout = layout or {}
        ox, oy = layout.get("origin", (0, 0))
        pattern = nd_core_map.classify({(x - ox, y - oy) for x, y in cores}, layout.get("grid"))
        return pattern if (ox, oy) == (0, 0) else f"{pattern} [grid-relative, grid origin ({ox},{oy})]"

    def nd_translated(self, device_idx, x, y):
        key = (device_idx, x, y)
        if key not in self.nd_core_translated:
            try:
                core = self.get_device(device_idx).worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self.nd_core_translated[key] = (core.x, core.y)
            except Exception:
                self.nd_core_translated[key] = None
        return self.nd_core_translated[key]

    # Physical location of each device id, e.g. "UBB3 ASIC2 /dev/tenstorrent/17 0000:c2:00.0 board=0x47331831011
    # tray_serial=T38S7TBA0080614002K asic_id=0x4caffe663b97a01c", read from the cluster descriptor metal is already
    # using (same source as tt-triage's T<tray>:N<asic> labels); the tray serial from the BMC FRU (bmc_fru.read_fru).
    # Never a "]": the ND summary line brackets it and the didt runner parses up to the first "]".
    def chip_locations(self):
        if self._chip_locations is None:
            self._chip_locations = {}
            try:
                import tt_umd

                with open(ttnn.cluster.serialize_cluster_descriptor()) as f:
                    cluster_yaml = f.read()
                cd = tt_umd.ClusterDescriptor.create_from_yaml_content(cluster_yaml)
                pci, bdfs = cd.get_chips_with_mmio(), cd.get_chip_pci_bdfs()
                for chip in cd.get_all_chips():
                    tray = cd.get_tray_id(chip)
                    where = f"UBB{tray} ASIC{cd.get_asic_location(chip)}" if tray is not None else "non-UBB"
                    if chip in pci:
                        where += f" /dev/tenstorrent/{pci[chip]}"
                    if chip in bdfs:
                        where += f" {bdfs[chip]}"
                    self._chip_locations[chip] = f"{where} board=0x{cd.get_board_id_for_chip(chip):x}"
            except Exception as e:
                logger.warning(f"Chip location lookup failed, ND logs will show device ids only: {e}")
                return self._chip_locations
            ids, host_line = chip_identities(list(self._chip_locations), cluster_yaml)
            logger.info(f"asic map: host {host_line}")
            for chip, ident in ids.items():
                extra = [f"tray_serial={ident['tray_serial']}" if ident.get("tray_serial") else None]
                extra += [f"asic_id={ident['asic_id']}" if ident.get("asic_id") else None]
                self._chip_locations[chip] = " ".join([self._chip_locations[chip]] + [e for e in extra if e])
        return self._chip_locations

    # End of run: location of every device in the test, then a short report per device with ND: where it is,
    # which cores failed in how many checks, the overall pattern, and each core's error signature across checks.
    def log_nd_core_summary(self, num_checks, nd_checks_per_device):
        locations = self.chip_locations()
        for device_idx in sorted(self.device_ids):
            logger.info(f"Chip map device {device_idx}: {locations.get(device_idx, 'unknown')}")
        failing = {d: n for d, n in nd_checks_per_device.items() if n}
        logger.info(
            f"ND report: {len(failing)} of {len(self.device_ids)} devices non-deterministic ({num_checks} checks)"
        )
        for it, sig in self.nd_layout_changes:
            logger.info(f"ND report: layout from iteration {it}: {sig}")
        for device_idx in sorted(failing):
            hits = self.nd_core_hits.get(device_idx, {})
            # Same frame as the per-check lines: grid-relative, with the op's grid edges, under the last layout used
            layout = self.nd_core_layouts.get(device_idx) or {"grid": getattr(self, "nd_core_grid_size", None)}
            if not hits:
                pattern = "no core mapping for this test"
            elif len(self.nd_core_layout_sigs.get(device_idx, ())) > 1:
                # Hits from different grids or origins: one frame would misplace some, so report device-logical cores
                pattern = f"{nd_core_map.classify(hits)} (device-logical, the core layout changed during the run)"
            else:
                pattern = self.nd_pattern(hits, layout)
            per_core = " ".join(
                f"({x},{y})x{n}" for (x, y), n in sorted(hits.items(), key=lambda c: (-c[1], c[0][1], c[0][0]))
            )
            where = locations.get(device_idx, "unknown")
            logger.info(
                f"ND summary device {device_idx} [{where}]: {failing[device_idx]}/{num_checks} checks; "
                f"pattern {pattern}; failing checks per core: {per_core}"
            )
            for (x, y), n in sorted(hits.items(), key=lambda c: (-c[1], c[0][1], c[0][0]))[:8]:
                summary = nd_core_map.summarize_structures(self.nd_core_structures.get(device_idx, {}).get((x, y), []))
                translated = self.nd_translated(device_idx, x, y)
                logger.info(
                    f"ND summary device {device_idx} core ({x},{y})"
                    f"{f' translated=({translated[0]},{translated[1]})' if translated else ''}: "
                    f"failed {n}/{num_checks} checks; {nd_core_map.describe_summary(summary)}"
                )

    # Override if needed
    def set_seed(self):
        torch.manual_seed(1234)

    # Override if needed
    def generate_torch_activations(self, shape):
        return torch.randn(shape)

    # Override if needed
    def generate_torch_input(self, shape):
        return torch.randn(shape)

    def generate_tt_activations_from_torch(self, torch_tensor):
        return ttnn.from_torch(
            torch_tensor,
            dtype=self.activation.dtype,
            layout=self.activation.layout,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            device=self.mesh_device,
            mesh_mapper=self.from_torch_mesh_mapper,
        )

    def generate_tt_input_from_torch(self, torch_tensor, dtype, layout, mem_config, ind):
        return ttnn.from_torch(
            torch_tensor,
            dtype=dtype,
            layout=layout,
            memory_config=mem_config,
            device=self.mesh_device,
            mesh_mapper=self.from_torch_mesh_mapper,
        )

    def convert_activations_to_memory_config(self, activations):
        return ttnn.to_memory_config(activations, self.activation.mem_config)

    def run_device_operation(self):
        # Default Op is matmul. Override in derived class if needed.
        return ttnn.matmul(
            self.activations,
            self.inputs[0],
            program_config=self.program_config,
            memory_config=self.out_mem_config,
            dtype=self.out_dtype,
            compute_kernel_config=self.compute_config,
        )

    # Override if run_device_operation does not return a device tensor: per-device torch tensors to compare.
    def read_outputs(self, out, pool):
        return list(pool.map(ttnn.to_torch, ttnn.get_device_tensors(out.cpu())))

    # Override together with read_outputs.
    def release_output(self, out):
        out.deallocate(True)

    # Override to also judge each output on its own: a list with one bool per device (True = this device's output is
    # bad), counted like a non-deterministic output. Called on the reference outputs and at every determinism check.
    def output_failures(self, outputs):
        return None

    def deallocate_activations(self):
        self.activations.deallocate(True)

    def run_op_test(self):
        self._init_nd_state()
        clock = None
        if self.vf_sweep_freqs:
            from tt_py_test_utils_common.aiclk_control import AiclkController

            clock = self._vf_clock = AiclkController(self.vf_devices)
            forced = (
                "every device" if set(self.vf_devices) == set(self.device_ids) else f"devices {sorted(self.vf_devices)}"
            )
            logger.info(
                f"VF sweep on {forced}: AICLK {self.vf_sweep_freqs} MHz x VDD offsets {self.vdd_offsets} mV, "
                f"{self.sweep_iterations} iterations each ({self.loop_count} in total), "
                f"determinism check every {self.determinism_check_interval}"
            )
        try:
            if clock is not None:
                clock.check_clocks(self.vf_sweep_freqs)  # before anything is forced
            self._run_op_test(clock)
        finally:
            self.stop_vf_sweep()

    def stop_vf_sweep(self):
        """Release the VF sweep's forced AICLK and VDD, once, after logging the summary of the points that ran if the
        loop did not log it. run_op_test calls this when the test ends. A test that ends its own process (os._exit,
        when closing the mesh would wait on a wedged chip forever) calls it first: os._exit skips run_op_test's
        cleanup, which would leave the chips forced until their next reset."""
        clock, self._vf_clock = self._vf_clock, None
        if clock is None:
            return
        if self._sweep_steps and not self._sweep_summary_logged:
            # A step raised (a VDD target outside VDD_LIMITS, a clock that did not settle, a hang): still report the
            # points that ran, so a long sweep's results are not lost
            try:
                tel = clock.stop_step_sampling()
                if tel is not None:
                    self._sweep_steps[-1]["tel"] = tel
                logger.error(f"VF sweep stopped early, after {len(self._sweep_steps)} step(s)")
                self._log_sweep_summary(self._sweep_steps, clock.therm_trips())
            except Exception as e:
                logger.error(f"VF sweep summary failed: {e!r}")
        clock.release()
        logger.info(f"VF sweep: released the forced AICLK and VDD on devices {list(self.vf_devices)}")

    def _outputs_identical(self):
        """Whether every device gets the same inputs, so healthy devices' outputs are bit-identical (see
        outputs_identical_across_devices). Derived as True only when the mapper is still the ReplicateTensorToMesh
        __init__ made and neither input method is overridden: a subclass may feed devices different data either way."""
        if self.outputs_identical_across_devices is not None:
            return self.outputs_identical_across_devices
        mapper = getattr(self, "from_torch_mesh_mapper", None)
        if mapper is None or mapper is not getattr(self, "_replicate_mapper", None):
            return False
        cls = type(self)
        return all(
            getattr(cls, m) is getattr(OpTestBase, m)
            for m in ("generate_tt_activations_from_torch", "generate_tt_input_from_torch")
        )

    @staticmethod
    def _bytes(t):
        """The tensor's raw bytes as a uint8 tensor: the one notion of "same output" for the majority vote and the
        determinism check. Bitwise, so a deterministic NaN equals itself (torch.equal would call it a mismatch)."""
        return t.contiguous().reshape(-1).view(torch.uint8)  # reshape: a 0-dim tensor has no last dim to view

    def _nd_queue(self):
        """DIDT_ND_QUEUE=N: ops queued between device syncs, their outputs checked by tile hash. 0 = the synced loop."""
        queue = int(os.environ.get("DIDT_ND_QUEUE") or 0)
        if queue < 0:
            raise ValueError(f"DIDT_ND_QUEUE={queue}: must be 0 or more")
        if not queue or not self.determinism_check_enabled:
            return 0
        judges = any(getattr(type(self), f) is not getattr(OpTestBase, f) for f in ("read_outputs", "output_failures"))
        if judges or self.reference_from_loop or self.holds_results:
            raise ValueError(f"DIDT_ND_QUEUE: {type(self).__name__} judges its outputs on the host, a hash cannot")
        return queue

    def _tile_hashes(self, out):
        """One uint32 per 32x32 tile of out, hashed on the device over the raw tile bytes; a torch tensor per device."""
        hashes = ttnn.experimental.tile_hash(out)
        host = [self._as_int32(t) for t in ttnn.get_device_tensors(hashes.cpu())]
        hashes.deallocate(True)
        return host

    @staticmethod
    def _as_int32(hashes):
        return ttnn.to_torch(hashes).contiguous().view(torch.int32)  # torch supports few operations on uint32

    def _run_queued(self, queue, a_t, reference_hash, num_nd_outputs, min_loop_seconds, clock):
        """The iteration loop with the devices kept busy: queue `queue` ops, hash the output of every
        determinism_check_interval-th one, then sync once and compare all the hashes. The outputs are gone by then, so
        a mismatch names tiles and cores, not a PCC. Returns the number of outputs checked."""
        start = time.monotonic()
        i = batch = checks = checked_batches = 0
        step, base_vcore, at_clock = None, None, ""
        while i < self.loop_count or time.monotonic() - start < min_loop_seconds:
            if clock is not None and i % self.sweep_iterations == 0:
                step, base_vcore = self._start_sweep_step(clock, i, self._sweep_steps, base_vcore, len(num_nd_outputs))
                at_clock = f" (VF sweep AICLK {step['mhz']} MHz, VDD +{step['offset']} mV)"
            act = checked_batches % len(a_t)  # as in the synced loop: only a check moves to the next activation
            if batch:
                if self.activation.mem_config.buffer_type == ttnn.BufferType.L1:
                    self.deallocate_activations()
                self.activations = self.convert_activations_to_memory_config(a_t[act])
            n = min(queue, self.loop_count - i) if i < self.loop_count else queue
            if step is not None:
                n = min(n, self.sweep_iterations - i % self.sweep_iterations)  # a batch runs at one clock and VDD
            hashes, hashed = [], []
            for iteration in range(i, i + n):
                out = self.run_device_operation()
                if iteration % self.determinism_check_interval == 0:
                    hashes.append(ttnn.experimental.tile_hash(out))
                    hashed.append(iteration)
                self.release_output(out)
            joined = ttnn.concat(hashes, dim=-2) if len(hashes) > 1 else None
            ttnn.synchronize_device(self.mesh_device)
            if hashes:
                host = ttnn.get_device_tensors((hashes[0] if joined is None else joined).cpu())
                for output_id, got in enumerate(host):
                    ref = reference_hash[act][output_id]
                    got = self._as_int32(got).reshape(len(hashed), *ref.shape[-2:])
                    differs = (got != ref.reshape(1, *ref.shape[-2:])).flatten(1).any(1)
                    for k in differs.nonzero().flatten().tolist():
                        num_nd_outputs[output_id] += 1
                        cores = self._log_nd_tiles(
                            output_id, f"iteration {hashed[k]}", num_nd_outputs[output_id], ref, got[k], act, at_clock
                        )
                        if step is not None:
                            step["nd"][output_id] += 1
                            for core in cores:
                                step["cores"][output_id][core] = step["cores"][output_id].get(core, 0) + 1
            for t in hashes if joined is None else [*hashes, joined]:
                t.deallocate(True)
            checks += len(hashed)
            if step is not None:
                step["checks"] += len(hashed)
            i += n
            batch += 1
            checked_batches += bool(hashed)
            logger.debug(f"Iteration = {i - 1}, done!")
        return checks

    def _log_nd_tiles(self, output_id, run, failures, ref, got, act, at_clock=""):
        """Count one hash mismatch against the cores that own its tiles, for the end-of-run ND summary. Returns those
        cores."""
        device_idx = self.device_ids[output_id]
        ref = ref.reshape(-1, ref.shape[-1])
        cores = {}
        layout = self.nd_reference_layouts.get(act) or {"kind": "none"}
        if layout["kind"] == "block":
            tiles = {**layout, "block": tuple(b // ttnn.TILE_SIZE for b in layout["block"])}
            cores = self._map_cores(ref, got, tiles)[0]
            hits = self.nd_core_hits.setdefault(device_idx, {})
            for core in cores:
                hits[core] = hits.get(core, 0) + 1
            self.nd_core_layouts[device_idx] = layout
            self.nd_core_layout_sigs.setdefault(device_idx, set()).add(layout["signature"])
        if failures <= MAX_ND_TILE_LINES:
            where = " ".join(f"({x},{y})x{n}" for (x, y), n in sorted(cores.items())) or "no core mapping"
            logger.warning(
                f"Device {device_idx} tile hashes differ at {run}: {int((ref != got).sum())} tiles; "
                f"tiles per core: {where}{at_clock}"
            )
        return cores

    def _log_nd_reference(self, output_id, act, ref, got, queue, attribute):
        """Name the cores that made an outvoted reference output wrong, as for a failed check in the loop."""
        device_idx = self.device_ids[output_id]
        try:  # diagnostics only: the ND verdict must still be reached
            if queue:
                self._log_nd_tiles(output_id, f"reference run {act}", 1, ref, got, act)
                return
            _, pcc = comp_pcc(ref, got)
            logger.warning(f"Device {device_idx} PCC: {pcc} (reference run {act})")
            if attribute:
                self.log_nd_cores(device_idx, ref, got, self.nd_reference_layouts.get(act))
        except Exception as e:
            logger.warning(f"ND core attribution failed on device {device_idx}: {e!r}")

    @staticmethod
    def _bitwise_equal(a, b):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        return torch.equal(OpTestBase._bytes(a), OpTestBase._bytes(b))

    @staticmethod
    def _majority_reference(outputs, act):
        """Replace the outputs that differ from the strict cross-device majority in place; return their indices.

        A non-deterministic device can corrupt its own reference output, after which every later check against it
        fails, its good outputs too. With identical outputs expected on every device, the majority is the right
        reference. Without a strict majority nothing is replaced and the result is None."""
        try:
            keys = [
                (
                    tuple(o.shape),
                    str(o.dtype),
                    hashlib.sha1(OpTestBase._bytes(o).numpy().tobytes()).digest(),
                )
                for o in outputs
            ]
        except Exception as e:  # outputs that are not plain tensors
            logger.debug(f"No cross-device reference for output {act}: {e!r}")
            return None
        key, count = Counter(keys).most_common(1)[0]
        if count * 2 <= len(outputs):
            logger.warning(
                f"Reference output {act}: no majority across {len(outputs)} devices (largest group "
                f"{count}), each device keeps its own reference"
            )
            return None
        majority = outputs[keys.index(key)]
        replaced = [i for i, k in enumerate(keys) if k != key]
        for i in replaced:
            outputs[i] = majority.clone()
        return replaced

    def _set_sweep_clock(self, clock, mhz, label):
        """Drain the devices, hand VDD back to the firmware, force AICLK, wait until every device reports it and
        return {device_id: VCORE mV} (the firmware's voltage for that clock).

        The caller drains the devices first. VCORE is read idle; the step sampler records telemetry during the
        iterations.
        """
        if clock.vdd_forced:
            clock.release_vdd()  # lower or raise the clock on the firmware's own V/F curve
        readings = clock.set_clock(mhz)
        aiclk = sorted({r[0] for r in readings.values()})
        vcore = {device_idx: r[1] for device_idx, r in readings.items()}
        logger.info(
            f"VF sweep: {label}: AICLK forced to {mhz} MHz, telemetry AICLK {aiclk} MHz on all "
            f"{len(readings)} devices, VCORE {min(vcore.values())}-{max(vcore.values())} mV"
        )
        return vcore

    def _set_sweep_vdd(self, clock, base_vcore, offset_mv, label):
        """Force each device's VDD to its firmware VCORE + offset_mv (devices drained by the caller); return the
        readback."""
        targets = {d: v + offset_mv for d, v in base_vcore.items()}
        readback = clock.set_vdd(targets)
        logger.info(
            f"VF sweep: {label}: VDD forced to firmware VCORE +{offset_mv} mV "
            f"(targets {min(targets.values())}-{max(targets.values())} mV), "
            f"VCORE readback {min(readback.values())}-{max(readback.values())} mV"
        )
        return readback

    def _start_sweep_step(self, clock, i, sweep_steps, base_vcore, num_devices):
        """At the first iteration of a sweep step: end the previous step, set this step's clock and VDD and start its
        telemetry. Returns (this step's record, the firmware VCORE per device at its clock)."""
        # Drain once, then close the previous step's telemetry before any force changes
        for device_idx in self.device_ids:
            ttnn.device.synchronize_device(self.get_device(device_idx))
        if sweep_steps:
            self._end_sweep_step(clock, sweep_steps[-1])
        step_idx = i // self.sweep_iterations
        mhz, offset = self.vf_steps[step_idx]
        label = f"step {step_idx + 1}/{len(self.vf_steps)} (iterations {i}-{i + self.sweep_iterations - 1})"
        if step_idx == 0 or self.vf_steps[step_idx - 1][0] != mhz:
            base_vcore = self._set_sweep_clock(clock, mhz, label)
        if offset:
            vcore = self._set_sweep_vdd(clock, base_vcore, offset, label)
        else:
            if clock.vdd_forced:
                clock.release_vdd()
            vcore = base_vcore
        if self.reference_from_loop:
            # The next launch is the first run at this point (its reference): say what is applied before it starts
            logger.info(
                f"VF sweep: {label}: AICLK {mhz} MHz, VDD +{offset} mV applied on devices {sorted(self.vf_devices)}; "
                f"first run (reference) next"
            )
        step = {
            "mhz": mhz,
            "offset": offset,
            "checks": 0,
            "nd": [0] * num_devices,
            "vcore": [vcore.get(device_idx) for device_idx in self.device_ids],  # None: not forced
            "cores": [{} for _ in range(num_devices)],  # failing checks per core, per device
        }
        sweep_steps.append(step)
        clock.start_step_sampling()
        return step, base_vcore

    def _end_sweep_step(self, clock, step):
        """Close a finished step's telemetry and log its result lines. The summary repeats them, but a hang at a later
        point kills the process before it logs one."""
        step["tel"] = clock.stop_step_sampling()
        try:
            logger.info("\n".join(["VF sweep step result:", *self._sweep_step_lines([step])]))
        except Exception as e:  # diagnostics only: the sweep goes on
            logger.error(f"VF sweep step result failed: {e!r}")

    def _run_op_test(self, clock):
        attribute = self.determinism_check_enabled and self.nd_attribution_enabled()
        num_devices = len(self.device_ids)
        with ThreadPoolExecutor(num_devices) as pool:
            self.set_seed()

            logger.debug(f"Running on {num_devices} devices")

            a_shape = self.activation.shape

            num_activation_tensors = 1
            if self.determinism_check_enabled:
                # If we are running determinism checks, we want to switch activation tensors
                # every time we complete an iteration of a determinism check, to confirm that
                # device is producing new results, and not just reusing an already existing buffer
                num_activation_tensors = self.determinism_activations

            A = []
            for act in range(num_activation_tensors):
                A.append(self.generate_torch_activations(a_shape))
            B = [self.generate_torch_input(a.shape) for a in self.arguments]

            logger.debug("Pushing activations to devices...")
            a_t = []
            for act in range(num_activation_tensors):
                a_t.append(self.generate_tt_activations_from_torch(A[act]))

            logger.debug("Pushing inputs to devices...")
            self.inputs = [
                self.generate_tt_input_from_torch(b, a.dtype, a.layout, a.mem_config, i)
                for i, (b, a) in enumerate(zip(B, self.arguments))
            ]

            logger.debug("Activations and inputs pushed to devices!")

            reference_out = None
            queue = self._nd_queue()
            reference_hash = [None] * num_activation_tensors
            voted_references = 0
            if self.determinism_check_enabled:
                num_nd_outputs = [0] * num_devices
                reference_out = [None for _ in range(num_activation_tensors)]
                # reference_from_loop: act -> output ids whose recorded reference failed its own check; each takes
                # its reference from its next run that passes, so a bad first run is not counted again later
                pending_refs = {}
            if self.determinism_check_enabled and not self.reference_from_loop:
                if clock is not None:
                    # A chip that is non-deterministic at its default clock can also corrupt the reference, which
                    # would then fail every sweep step. Take the reference at the lowest sweep clock instead.
                    for device_idx in self.device_ids:  # the input pushes above may still be in flight
                        ttnn.device.synchronize_device(self.get_device(device_idx))
                    self._set_sweep_clock(clock, min(self.vf_sweep_freqs), "reference outputs")
                # One reference run per activation; we then cycle through them and compare output to
                # reference_out[act]. Deallocate only for L1 due to memory constraints.
                # For DRAM we keep all a_t[act] live; we still switch self.activations each time, so
                # determinism checking is unchanged (different inputs, match reference per activation).
                identical = self._outputs_identical()
                derived = self.outputs_identical_across_devices is None  # not a subclass's deliberate setting
                if derived and not identical and num_devices > 2:
                    logger.info(
                        "Inputs not known to be replicated across devices, so each device keeps its own "
                        "reference outputs (set outputs_identical_across_devices to opt in)"
                    )
                references = reference_hash if queue else reference_out
                wrong_references = []  # logged after the loop: a captured layout is known only then
                for act in range(num_activation_tensors):
                    self.activations = self.convert_activations_to_memory_config(a_t[act])
                    # A captured layout is observed once, on the last reference run: the first conv2d call also
                    # prepares weights on device, so the last one is the call the check iterations repeat.
                    captured = getattr(self, "nd_core_capture", None)
                    output, graph = self._run_reference(attribute and act == num_activation_tensors - 1)
                    if attribute and (not captured or act == num_activation_tensors - 1):
                        try:
                            layout = self._layout_for(output, graph) if graph is not None or not captured else None
                            for a in range(num_activation_tensors) if captured else [act]:
                                self.nd_reference_layouts[a] = layout
                        except Exception as e:
                            logger.warning(f"ND layout of reference run {act} unknown: {e!r}")
                    for device_idx in self.device_ids:
                        ttnn.device.synchronize_device(self.get_device(device_idx))
                    if queue:
                        reference_hash[act] = self._tile_hashes(output)
                    else:
                        reference_out[act] = self.read_outputs(output, pool)
                    self.release_output(output)
                    if identical and num_devices > 2:
                        own = list(references[act])
                        outvoted = self._majority_reference(references[act], act)
                        # A sweep reports failures per clock and voltage point, and a reference belongs to none
                        count = clock is None and outvoted is not None
                        voted_references += count
                        for output_id in outvoted or []:
                            logger.warning(
                                f"Device {self.device_ids[output_id]} reference output {act} differs from "
                                f"the cross-device majority; checking it against the majority's"
                            )
                            if count:
                                num_nd_outputs[output_id] += 1
                                wrong_references.append((output_id, act, references[act][output_id], own[output_id]))
                    for output_id, failed in enumerate(self.output_failures(reference_out[act]) or []):
                        if failed:
                            logger.warning(f"Device {self.device_ids[output_id]} reference output {act} failed")
                            num_nd_outputs[output_id] += 1
                    if self.activation.mem_config.buffer_type == ttnn.BufferType.L1:
                        self.deallocate_activations()
                for output_id, act, ref, got in wrong_references:
                    self._log_nd_reference(output_id, act, ref, got, queue, attribute)

            current_act_tensor = 0
            out = [None] * num_devices
            self.activations = self.convert_activations_to_memory_config(a_t[0])

            # DIDT_MIN_LOOP_SECONDS keeps iterating past loop_count until the loop has run that long: a rerun on one
            # chip iterates faster than the full mesh, so a fixed count would load the chip for a shorter time.
            min_loop_seconds = float(os.environ.get("DIDT_MIN_LOOP_SECONDS") or 0)
            if clock is not None and min_loop_seconds:
                # Extra iterations would all run at the sweep's last forced point. A sweep runs the full mesh, so its
                # steps already load each chip as the screen did; scale --sweep-iterations instead.
                logger.info(f"VF sweep: DIDT_MIN_LOOP_SECONDS={min_loop_seconds:g} ignored, the sweep has fixed steps")
                min_loop_seconds = 0
            sweep_steps = self._sweep_steps = []  # one record per VF sweep step (clock, VDD offset)
            step, base_vcore = None, None  # the current step, and the firmware VCORE per device at its clock
            logger.debug("Starting iterations")
            loop_start = time.monotonic()
            i, checks = 0, 0
            more = not queue and (self.loop_count > 0 or min_loop_seconds > 0)
            if queue:
                checks = self._run_queued(queue, a_t, reference_hash, num_nd_outputs, min_loop_seconds, clock)
            while more:
                if clock is not None and i % self.sweep_iterations == 0:
                    step, base_vcore = self._start_sweep_step(clock, i, sweep_steps, base_vcore, num_devices)
                    if self.reference_from_loop and reference_out is not None:
                        # Every point takes its own references, at that point's clock and VDD
                        reference_out = [None] * num_activation_tensors
                        pending_refs = {}

                check_iteration = self.determinism_check_enabled and i % self.determinism_check_interval == 0
                out = self.run_device_operation()

                # Synchronize devices in mesh in order (this ensures we sync with closer devices first -
                # - eg. if the chip is remote, we first sync its local pair);
                # The device ids don't necessarily start from 0, as it is possible to target a specific chip in the mesh
                for device_idx in self.device_ids:
                    logger.debug(f"Start sync device id: {device_idx}")
                    ttnn.device.synchronize_device(self.get_device(device_idx))
                    logger.debug(f"End sync device id: {device_idx}")

                # Decided here, after the run, so the loop ends exactly after the run that was last judged
                more = i + 1 < self.loop_count or time.monotonic() - loop_start < min_loop_seconds
                if self.holds_results and self.determinism_check_enabled:
                    # Otherwise this run's results would wait for the next point's first check, or for no check at all
                    point_ends = clock is not None and (i + 1) % self.sweep_iterations == 0
                    check_iteration = check_iteration or point_ends or not more

                # Check if the output matches the first run output
                if check_iteration:
                    checks += 1
                    check_layout = None
                    if attribute:
                        try:  # this check's output -> core map, from this op call (captured layouts: the reference's)
                            check_layout = self._check_layout(out, current_act_tensor)
                            self._note_layout(i, check_layout)
                        except Exception as e:
                            logger.warning(f"ND layout lookup failed at iteration {i}: {e!r}")
                            check_layout = {
                                "kind": "none",
                                "signature": "unknown",
                                "reason": f"layout lookup failed: {e!r}",
                            }
                    outputs = self.read_outputs(out, pool)
                    at_clock = (
                        f" (VF sweep AICLK {step['mhz']} MHz, VDD +{step['offset']} mV)" if clock is not None else ""
                    )
                    recording = self.reference_from_loop and reference_out[current_act_tensor] is None
                    judged = self.output_failures(outputs)
                    bad = judged or [False] * num_devices
                    if recording:
                        # This run is the reference: nothing to compare it with, only its own check (output_failures)
                        reference_out[current_act_tensor] = outputs
                        if attribute:
                            self.nd_reference_layouts[current_act_tensor] = check_layout
                        if clock is not None and self._outputs_identical() and num_devices > 2:
                            for output_id in self._majority_reference(outputs, current_act_tensor) or []:
                                logger.warning(
                                    f"VF sweep: device {self.device_ids[output_id]} reference output "
                                    f"{current_act_tensor} differs from the cross-device majority; checking it "
                                    f"against the majority's"
                                )
                        logger.info(f"Reference output {current_act_tensor} taken from iteration {i}{at_clock}")
                        matches = [True] * num_devices
                        pending_refs[current_act_tensor] = {o for o in range(num_devices) if bad[o]}
                    else:
                        matches = list(pool.map(self._bitwise_equal, reference_out[current_act_tensor], outputs))
                        for output_id in sorted(pending_refs.get(current_act_tensor, ())):
                            matches[output_id] = True  # judged by its own check only, until it has a reference
                            if not bad[output_id]:
                                reference_out[current_act_tensor][output_id] = outputs[output_id]
                                pending_refs[current_act_tensor].discard(output_id)
                                logger.info(
                                    f"Device {self.device_ids[output_id]} reference output {current_act_tensor} "
                                    f"retaken from iteration {i}{at_clock}: its first one failed its own check"
                                )
                    # A reference run counts as a check only where the test judges each output on its own
                    if clock is not None and not (recording and judged is None):
                        step["checks"] += 1

                    for output_id in range(num_devices):
                        device_idx = self.device_ids[output_id]
                        if matches[output_id] and not bad[output_id]:
                            logger.debug(f"Device {device_idx} PCC: 1.0")
                        elif matches[output_id]:
                            # Same as the reference, but the output's own check (output_failures) failed
                            logger.warning(f"Device {device_idx} output failed its own check{at_clock}")
                            num_nd_outputs[output_id] += 1
                            if clock is not None:
                                step["nd"][output_id] += 1
                        else:
                            # For determinism check, we avoid calling comp_pcc func as it is heavy and with too many operations,
                            # part of the code that replaces nans/infs with zeros starts leaking memory, even if deallocation is forced,
                            # so we call it only in case we see tensors are not equal
                            _, pcc = comp_pcc(
                                reference_out[current_act_tensor][output_id].float(), outputs[output_id].float()
                            )
                            logger.warning(f"Device {device_idx} PCC: {pcc}{at_clock}")
                            if attribute:
                                # Diagnostics only: a failure here must not replace the ND verdict below
                                try:
                                    cores = self.log_nd_cores(
                                        device_idx,
                                        reference_out[current_act_tensor][output_id],
                                        outputs[output_id],
                                        check_layout,
                                        self.nd_reference_layouts.get(current_act_tensor),
                                    )
                                    if clock is not None:
                                        for core in cores:
                                            step["cores"][output_id][core] = step["cores"][output_id].get(core, 0) + 1
                                except Exception as e:
                                    logger.warning(f"ND core attribution failed on device {device_idx}: {e!r}")
                            num_nd_outputs[output_id] += 1
                            if clock is not None:
                                step["nd"][output_id] += 1

                    current_act_tensor = (current_act_tensor + 1) % num_activation_tensors
                    logger.debug("Switching activation tensor for new determinism iterations...")
                    if self.activation.mem_config.buffer_type == ttnn.BufferType.L1:
                        self.deallocate_activations()
                    self.activations = self.convert_activations_to_memory_config(a_t[current_act_tensor])

                self.release_output(out)

                logger.debug(f"Iteration = {i}, done!")
                i += 1
            if min_loop_seconds:
                logger.debug(
                    f"Iterations: {i} in {time.monotonic() - loop_start:.1f} s (DIDT_MIN_LOOP_SECONDS={min_loop_seconds:g})"
                )

        if clock is not None:
            try:
                if sweep_steps:
                    self._end_sweep_step(clock, sweep_steps[-1])  # the last iteration synced the devices
                self._sweep_summary_logged = True
                self._log_sweep_summary(sweep_steps, clock.therm_trips())
            except Exception as e:  # diagnostics only: the ND verdict below must still be reached
                logger.error(f"VF sweep summary failed: {e!r}")

        catch_nd_on_fail = True
        if self.determinism_check_enabled:
            self.log_nd_core_summary(
                checks + voted_references,
                {self.device_ids[i]: n for i, n in enumerate(num_nd_outputs)},
            )
            for nd_output_id in range(num_devices):
                device_idx = self.device_ids[nd_output_id]
                if num_nd_outputs[nd_output_id] > 0:
                    logger.warning(
                        f"Number of non-deterministic outputs on device {device_idx} is {num_nd_outputs[nd_output_id]}"
                    )
                    catch_nd_on_fail = False
                else:
                    logger.debug(
                        f"Number of non-deterministic outputs on device {device_idx} is {num_nd_outputs[nd_output_id]}"
                    )
        assert catch_nd_on_fail

    def _log_sweep_summary(self, sweep_steps, therm_trips):
        """One line per (clock, VDD offset) and device: checks, failures with a 95 % interval, the idle VCORE readback,
        and the telemetry during the step's iterations; then the result grids and THERM_TRIP_COUNT."""
        lines = [
            "VF sweep summary. VCORE set = idle readback after the clock / VDD was set (+0 = firmware voltage); "
            "during step = min/median/max over every telemetry update of the step, workload and host-side checks "
            "alike (the minimum VCORE and maximum TDC / temperature are the loaded values):"
        ]
        lines += self._sweep_step_lines(sweep_steps)
        if self.determinism_check_enabled:
            lines += self._sweep_result_lines(sweep_steps)
        trips = ", ".join(f"dev {d}: {a} -> {b}" for d, (a, b) in sorted(therm_trips.items()))
        rose = any(a is not None and b is not None and b > a for a, b in therm_trips.values())
        lines.append(
            f"THERM_TRIP_COUNT start -> end: {trips}{' (ROSE: a step ended in a thermal reset)' if rose else ''}"
        )
        logger.info("\n".join(lines))

    def _sweep_step_lines(self, sweep_steps):
        """The result lines of these steps, in the format the didt runner reads (runner/checks.py sweep_points)."""
        lines = []
        forced = set(self.vf_devices)
        # Every forced device gets a line at every point when they are few or a subset (the didt runner reads a swept
        # chip's points from its lines); a device that is not forced gets one only when it failed.
        per_device = len(self.device_ids) <= 4 or len(forced) < len(self.device_ids)
        for step in sweep_steps:
            if not per_device:
                tels = [(step.get("tel") or {}).get(d) or {} for d in self.device_ids]
                worst = lambda key, i: [t[key][i] for t in tels if key in t]
                vmin, tmax, imax = worst("vcore_mv", 0), worst("temp_c", 2), worst("tdc_a", 2)
                failed = sum(1 for k in step["nd"] if k)
                vset = [v for v in step["vcore"] if v is not None]
                lines.append(
                    f"  AICLK {step['mhz']:>5} MHz VDD +{step['offset']:>3} mV all {len(self.device_ids)} devices | "
                    f"{failed} failing of {step['checks']} checks | VCORE set {min(vset)}-{max(vset)} mV | during step: "
                    f"min VCORE {min(vmin) if vmin else '-'} mV, max temp {max(tmax) if tmax else '-'} C, "
                    f"max TDC {max(imax) if imax else '-'} A"
                )
            for o, device_idx in enumerate(self.device_ids):
                if not (per_device and device_idx in forced) and not step["nd"][o]:
                    continue
                k, n = step["nd"][o], step["checks"]
                fail = f"ND {k}/{n} {self._ci_text(k, n)} | " if self.determinism_check_enabled else ""
                if device_idx not in forced:
                    # not forced: at the firmware's clock and voltage, no telemetry sampled
                    lines.append(
                        f"  AICLK {step['mhz']:>5} MHz VDD +{step['offset']:>3} mV dev {device_idx} | {fail}"
                        f"not forced (firmware clock and voltage)"
                    )
                    continue
                tel = (step.get("tel") or {}).get(device_idx) or {}
                lines.append(
                    f"  AICLK {step['mhz']:>5} MHz VDD +{step['offset']:>3} mV dev {device_idx} | {fail}"
                    f"VCORE set {step['vcore'][o]} mV | {self._step_telemetry_text(tel)}"
                )
        return lines

    @staticmethod
    def _wilson(k, n, z=1.96):
        """95 % Wilson score interval for k failures in n checks."""
        if n == 0:
            return 0.0, 1.0
        p = k / n
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
        return max(0.0, c - h), min(1.0, c + h)

    def _ci_text(self, k, n):
        lo, hi = self._wilson(k, n)
        return f"[{lo:.0%}-{hi:.0%}]"

    @staticmethod
    def _step_telemetry_text(tel):
        """Telemetry of one step on one device: VCORE, temperature, TDC, TDP over the step, how many updates held the
        forced clock, and whether the firmware would have throttled (forced clock above what its arbiters allow)."""
        if not tel.get("samples"):
            return "no telemetry samples"
        fmt = lambda t, unit, p=0: f"{t[0]:.{p}f}/{t[1]:.{p}f}/{t[2]:.{p}f}{unit}"
        parts = [
            f"{name} {fmt(tel[key], unit, p)}"
            for key, name, unit, p in (
                ("vcore_mv", "VCORE", " mV", 0),
                ("temp_c", "temp", " C", 1),
                ("tdc_a", "TDC", " A", 0),
                ("tdp_w", "TDP", " W", 0),
            )
            if key in tel
        ]
        text = f"during step {', '.join(parts)} | {tel['samples']} updates"
        if "clock_held" in tel:
            text += f", clock held in {tel['clock_held']}"
        if tel.get("fw_would_cap"):
            text += " | FW would throttle (" + ", ".join(f"{a} x{c}" for a, c in tel["fw_would_cap"].items()) + ")"
        return text

    def _sweep_result_lines(self, sweep_steps):
        """Result grid (clock x VDD offset) over all devices, then per failing device with its failing cores.

        A cell is k/n failed checks with the 95 % Wilson interval of the fail rate. A point PASSES when every check at
        it was bit-exact; with n checks that bounds the fail rate only to the interval's upper edge, so two points
        differ only when their intervals do not overlap.
        """
        clocks = list(dict.fromkeys(step["mhz"] for step in sweep_steps))
        offsets = list(dict.fromkeys(step["offset"] for step in sweep_steps))
        at = {(step["mhz"], step["offset"]): step for step in sweep_steps}

        def cell(step, o=None):
            n = step["checks"]
            if o is None:
                k = max(step["nd"], default=0)  # worst device
                failed = [f"d{self.device_ids[i]}" for i, c in enumerate(step["nd"]) if c]
                if n == 0:
                    return "NO CHECKS"
                text = f"{'FAIL' if k else 'PASS'} {k}/{n} {self._ci_text(k, n)}"
                return text + (f" {','.join(failed)}" if failed else "")
            k = step["nd"][o]
            at_v = "not forced" if step["vcore"][o] is None else f"@{step['vcore'][o]}mV"
            if n == 0:
                return f"NO CHECKS {at_v}"
            return f"{'FAIL' if k else 'PASS'} {k}/{n} {self._ci_text(k, n)} {at_v}"

        def grid(title, o=None):
            rows = [
                [f"{mhz} MHz"] + [cell(at[(mhz, off)], o) if (mhz, off) in at else "-" for off in offsets]
                for mhz in clocks
            ]
            header = ["AICLK \\ VDD"] + [f"+{off} mV" for off in offsets]
            widths = [max(len(r[c]) for r in rows + [header]) for c in range(len(header))]
            fmt = lambda r: "    " + " | ".join(v.ljust(w) for v, w in zip(r, widths))
            return [title, fmt(header)] + [fmt(r) for r in rows]

        failing = [o for o in range(len(self.device_ids)) if any(step["nd"][o] for step in sweep_steps)]
        lines = ["", *grid("VF sweep result, worst device per point (k/n failed checks [95 % interval]):")]
        if not failing:
            lines.append(f"  every clock and VDD combination PASSED on all {len(self.device_ids)} devices")
        for o in failing:
            lines += ["", *grid(f"Device {self.device_ids[o]} (failed checks/checks [95 %] @ VCORE set):", o)]
            for mhz in clocks:
                ran = [off for off in offsets if (mhz, off) in at]
                # a step without a check proves nothing: it never counts as passing
                ok = [at[(mhz, off)]["nd"][o] == 0 and at[(mhz, off)]["checks"] > 0 for off in ran]
                # lowest offset from which every higher offset also passed
                k = next((k for k in range(len(ok)) if all(ok[k:])), None)
                if k is None:
                    verdict = f"fails at +{ran[-1]} mV" + (
                        " (passed at " + ", ".join(f"+{off}" for off, good in zip(ran, ok) if good) + " mV)"
                        if any(ok)
                        else ", every VDD offset failed"
                    )
                elif k == 0 and ran[0] == 0:
                    verdict = "passes at the firmware voltage"
                else:
                    verdict = f"passes from +{ran[k]} mV"
                cores = {}
                for off in ran:
                    for core, c in at[(mhz, off)]["cores"][o].items():
                        cores[core] = cores.get(core, 0) + c
                where = (
                    "; failing cores "
                    + " ".join(f"({x},{y})x{c}" for (x, y), c in sorted(cores.items(), key=lambda t: -t[1]))
                    if cores
                    else ""
                )
                lines.append(f"    {mhz} MHz: {verdict}{where}")
        return lines


def get_mesh_grid_size(mesh_device):
    return mesh_device.compute_with_storage_grid_size()
