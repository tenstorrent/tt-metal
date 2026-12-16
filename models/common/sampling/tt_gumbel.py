# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Exact full-vocabulary sampling on device (Gumbel-max), the full-vocab path of TTSampling.

For every row r of the [1, 1, 32, local vocab] logits on each device (rows = users, vocabulary sharded over the
sampling all-gather axis), GumbelSampler returns ``argmax_i(logits[r, i] - M[r] + w[r] * G[r, i])`` over the
whole vocabulary, with ``M[r]`` the row's maximum logit (0 for a greedy row), ``G`` i.i.d. standard Gumbel noise in
FP32 and ``w[r]`` the row's temperature (0 for a greedy row). That is a draw from ``softmax(logits[r] / T)`` up to the
small errors in the precision note (``argmax`` with the lowest id on ties when ``w = 0``). Steps per call, all
trace-safe:

1. Maximum pass, ``kernels/gumbel_{reader,max,writer}.cpp`` on the noise cores of every device: each core takes a
   contiguous range of the device's real vocabulary tiles (padded ids are never read) and keeps the maximum of
   every row -> 32 (order key, id) pairs in its page of ``ref_cand``.
2. All-gather of ``ref_cand`` over the vocab shards (skipped with one shard), then ``kernels/gumbel_pick.cpp`` on
   one core per device: per row, the maximum over all cores and shards -> ``M`` in the FP32 tile ``ref_tile``.
3. Noise pass, ``kernels/gumbel_{reader,compute,writer}.cpp`` on the same cores and tiles: subtracts ``M``, adds
   FP32 noise (``-log(-log1p(-V))``) and keeps, per row, the maximum and its global id (ties to the lowest id) ->
   ``cand``.
4. All-gather of ``cand``, then ``kernels/gumbel_pick.cpp``: per row, the maximum over all cores and shards -> the
   token.

Randomness: each noise core re-seeds its PRNG at every launch from a per-core state page in device memory (core
seed, launch counter) and the writer advances the counter. A captured trace therefore draws fresh noise on every
replay without host writes, and the noise does not depend on other users of the PRNG. Core seeds are derived from
(base seed, vocab shard, user group): replicas of a shard serving the same users draw the same noise and agree on
the token. The noise cores are disjoint from the cores ttnn.sampling uses, whose PRNG state the top-k path relies
on being identical across devices.

Precision: the draw follows softmax(logits / T) up to two small errors, whatever constant the logits carry.
1. Rounding. Scores (logit - M + w * G) are rounded to FP32 and compared. Rounding never reorders two scores, it can
   only make them equal (ties go to the lowest id), so a draw changes only when the top two scores lie within one
   FP32 step u of each other, which has probability at most u / T. Subtracting M rounds only at the scale of
   logit - M (exactly for logits within a factor 2 of M), so the winning score stays between about -2.8 T and
   22.2 T, u < 2^-18 T and this moves less than 2^-18 (4e-6) of probability (total variation). Without M, logits
   near 2^30 (FP32 spacing 128) would round the noise away and a flat row would always draw its lowest id.
2. Noise resolution. Each token gets 31 random bits: V lies on a 2^-31 grid in [2^-32, 1 - 2^-23], so G lies in
   [-2.77, 22.18] and its upper tail is coarse. A token more than about 25 T below the row maximum is never drawn,
   and one 21 to 25 T below is drawn too rarely (by 2 % at 21 T, by half at 23 T). A host model of the noise (the exact
   V grid, logs in float64; the device log and log1p are FP32 polynomials) puts this at most at about 5.5e-11 of
   probability per token: 1.1e-5 for a 201,088-token vocabulary in the worst case (every other token 23 T below
   one leading token).
Greedy rows (w = 0) use M = 0, so they compare their raw logits exactly; so does a row whose maximum is not finite.
T is limited to [2^-64, 2^64] (full_vocab.MIN_TEMPERATURE / MAX_TEMPERATURE): there w * G stays finite, and a
logit - M that overflows to -inf belongs to a token softmax also gives probability 0.

Every device buffer is allocated at construction; a call allocates only the gathered candidates (like the top-k
path's gathers) and, when the caller passes none, the token tensor.
"""

from __future__ import annotations

import os

import torch
from loguru import logger

import ttnn
from models.common.sampling.full_vocab import TILE, core_base_seeds, core_work, mesh_coords, vocab_shard_and_group

KERNEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
CAND_WORDS = 64  # 32 rows x (key, id)
STATE_WORDS = 16  # core seed, launch counter, padding: 64-byte pages stay aligned on every DRAM
PICK_CHUNK = 8  # candidate rows the pick core holds in L1 at a time
DEFAULT_NUM_CORES = 32
_TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}
_NUM_CB_MODES = 64  # unpack_to_dest_mode entries; at least NUM_CIRCULAR_BUFFERS on every architecture

CB_IN, CB_W, CB_SEED, CB_OUT, CB_RES, CB_STATE, CB_REF = 0, 1, 2, 3, 4, 5, 6


class GumbelSampler:
    def __init__(
        self,
        mesh_device,
        *,
        vocab_size: int,
        padded_vocab_size: int,
        cluster_shape,
        sampling_all_gather_axis: int = 0,
        sampling_dp: int = 1,
        param_dims=(None, None),
        core_pool: ttnn.CoreRangeSet | None = None,
        exclude_cores: ttnn.CoreRangeSet | None = None,
        num_cores: int = DEFAULT_NUM_CORES,
        all_gather=None,
        seed: int | None = None,
    ):
        """mesh_device: the sampling mesh; vocab_size: real ids (ids >= vocab_size are padding and never drawn);
        padded_vocab_size: global logits width (shard stride = padded_vocab_size / vocab shards); param_dims: mesh
        dims of the per-row noise weights (TTSampling._greedy_col_dims()); core_pool: cores the program may use
        (default: the compute grid); exclude_cores: cores to leave alone (ttnn.sampling's lane cores);
        all_gather(tensor) -> tensor gathered over the vocab shards along dim 3 (unused with one shard); seed: base
        seed of the noise (default: fresh entropy)."""
        self.mesh_device = mesh_device
        self.vocab_size = int(vocab_size)
        self.padded_vocab_size = int(padded_vocab_size)
        self.cluster_shape = tuple(int(x) for x in cluster_shape)
        self.sampling_all_gather_axis = sampling_all_gather_axis
        self.sampling_dp = int(sampling_dp)
        self.param_dims = tuple(param_dims)
        self.all_gather = all_gather

        self.coords = mesh_coords(self.cluster_shape)
        layout = [
            vocab_shard_and_group(c, self.cluster_shape, sampling_all_gather_axis, sampling_dp) for c in self.coords
        ]
        self.num_shards = max(s for s, _ in layout) + 1
        self.shard_of = dict(zip(self.coords, (s for s, _ in layout)))
        self.group_of = dict(zip(self.coords, (g for _, g in layout)))
        if self.padded_vocab_size % self.num_shards != 0:
            raise ValueError(f"padded_vocab_size {self.padded_vocab_size} does not split over {self.num_shards} shards")
        self.shard_width = self.padded_vocab_size // self.num_shards
        if self.shard_width % TILE != 0:
            raise ValueError(f"vocab shard width {self.shard_width} is not a multiple of {TILE}")

        if core_pool is None:
            grid = mesh_device.compute_with_storage_grid_size()
            core_pool = ttnn.CoreRangeSet(
                [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))]
            )
        excluded = set()
        if exclude_cores is not None:
            excluded = {(c.x, c.y) for c in ttnn.corerange_to_cores(exclude_cores, row_wise=True)}
        free = [c for c in ttnn.corerange_to_cores(core_pool, row_wise=True) if (c.x, c.y) not in excluded]
        max_tiles = -(-min(self.vocab_size, self.shard_width) // TILE)
        self.cores = free[: min(int(num_cores), max_tiles)]
        if not self.cores:
            raise ValueError("no free cores for the full-vocab sampler")
        self.core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])
        self.n_slots = len(self.cores)
        self.pick_chunk = next(c for c in range(min(PICK_CHUNK, self.n_slots), 0, -1) if self.n_slots % c == 0)
        self.pick_core = self.cores[0]

        num_devices = len(self.coords)
        self.base_seed = int.from_bytes(os.urandom(4), "little") if seed is None else int(seed) & 0xFFFFFFFF
        state = torch.zeros(num_devices * self.n_slots, STATE_WORDS, dtype=torch.int64)
        for d, coord in enumerate(self.coords):
            seeds = core_base_seeds(self.base_seed, self.shard_of[coord], self.group_of[coord], self.n_slots)
            state[d * self.n_slots : (d + 1) * self.n_slots, 0] = torch.tensor(seeds, dtype=torch.int64)
        self.state = ttnn.from_torch(
            state.reshape(*self.cluster_shape, self.n_slots, STATE_WORDS).to(torch.uint32),
            device=mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=(0, 1), mesh_shape=self.cluster_shape),
        )
        self.cand, self.ref_cand = (
            ttnn.from_torch(
                torch.zeros(1, 1, self.n_slots, CAND_WORDS, dtype=torch.int32),
                device=mesh_device,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )
            for _ in range(2)
        )
        self.ref_tile = ttnn.from_torch(
            torch.zeros(1, 1, TILE, TILE),
            device=mesh_device,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        self.weights = ttnn.from_torch(
            self._weights_host_tensor([0.0] * (TILE * self.sampling_dp)),
            device=mesh_device,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=self._weights_mapper(),
        )
        self._logits_spec = None
        self._max_program = None
        self._noise_program = None
        self.binds = 0
        logger.info(
            f"Full-vocab sampler: {self.n_slots} noise cores per device, {self.num_shards} vocab shard(s) of "
            f"{self.shard_width}, vocab {self.vocab_size}"
        )

    # --- per-row noise weights ---

    def _weights_mapper(self):
        if self.sampling_dp > 1:
            return ttnn.ShardTensor2dMesh(self.mesh_device, dims=self.param_dims, mesh_shape=self.cluster_shape)
        return ttnn.ReplicateTensorToMesh(self.mesh_device)

    def _weights_host_tensor(self, weights):
        w = torch.tensor([float(x) for x in weights], dtype=torch.float32)
        if w.numel() != TILE * self.sampling_dp:
            raise ValueError(f"expected {TILE * self.sampling_dp} noise weights, got {w.numel()}")
        return w.reshape(1, 1, -1, 1).expand(1, 1, w.numel(), TILE).contiguous()

    def set_weights(self, weights):
        """Per-row noise weights (temperature, 0 for greedy rows), one per row of every user group. Host write;
        call outside trace capture (TTSampling.reset_params)."""
        host = ttnn.from_torch(
            self._weights_host_tensor(weights),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=(
                ttnn.ShardTensor2dMesh(self.mesh_device, dims=self.param_dims, mesh_shape=self.cluster_shape)
                if self.sampling_dp > 1
                else None
            ),
        )
        ttnn.copy_host_to_device_tensor(host, self.weights)

    # --- programs ---

    def _check_logits(self, logits):
        shape = list(logits.shape)  # per device
        if len(shape) != 4 or shape[:2] != [1, 1] or shape[2] != TILE or logits.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"full-vocab sampling needs [1, 1, 32, local vocab] tile logits, got {shape}")
        if shape[-1] != self.shard_width:
            raise ValueError(f"logits width {shape[-1]} per device, expected the vocab shard width {self.shard_width}")
        if logits.dtype not in _TILE_BYTES:
            raise ValueError(f"full-vocab sampling: unsupported logits dtype {logits.dtype}")
        # The kernels read whole 32 x 32 tiles of four 16 x 16 faces (reader page size, writer face indexing)
        tile = logits.get_tile()
        if tuple(tile.tile_shape) != (TILE, TILE) or tile.transpose_within_face or tile.transpose_of_faces:
            raise ValueError(f"full-vocab sampling needs standard 32 x 32 logits tiles, got {tile}")

    @staticmethod
    def _check_tokens(tt_out_tok):
        # gumbel_pick.cpp writes the 32 tokens with one 128-byte write to page 0: the row must be a single page
        shape = list(tt_out_tok.shape)
        if (
            shape[-1] != TILE
            or tt_out_tok.layout != ttnn.ROW_MAJOR_LAYOUT
            or any(d != 1 for d in shape[:-1])
            or tt_out_tok.dtype not in (ttnn.uint32, ttnn.int32)
            or tt_out_tok.is_sharded()
        ):
            raise ValueError(
                "full-vocab sampling writes 32 row-major uint32 / int32 tokens ([1, 1, 1, 32], interleaved), "
                f"got {shape} {tt_out_tok.dtype} {tt_out_tok.memory_config().memory_layout}"
            )

    def bind(self, logits):
        """Build the maximum and noise programs for this logits tensor (host only). A no-op when the tensor's shape,
        dtype, tile, memory config and address match the current programs."""
        self._check_logits(logits)
        tile = logits.get_tile()
        spec = (
            tuple(logits.shape),
            logits.dtype,
            logits.layout,
            tuple(tile.tile_shape),
            tile.transpose_within_face,
            tile.transpose_of_faces,
            str(logits.memory_config()),
            logits.buffer_address(),
        )
        if spec == self._logits_spec:
            return
        self._max_program = self._mesh_program(logits, noise=False)
        self._noise_program = self._mesh_program(logits, noise=True)
        self._logits_spec = spec
        self.binds += 1
        logger.debug(
            f"Full-vocab sampler bound to logits at {logits.buffer_address():#x} ({logits.dtype}), bind #{self.binds}"
        )

    def _mesh_program(self, logits, *, noise: bool):
        """Maximum pass (noise=False: per-row maxima -> ref_cand, the PRNG state untouched) or noise pass (noise=True:
        subtracts ref_tile, adds the noise -> cand, advances the PRNG counters), same cores and tiles."""
        tile_bytes = _TILE_BYTES[logits.dtype]
        cbs = [
            self._cb(CB_IN, 2, tile_bytes, logits.dtype),
            self._cb(CB_OUT, 2, 4096, ttnn.float32),
            self._cb(CB_RES, 1, CAND_WORDS * 4, ttnn.uint32),
            self._cb(CB_STATE, 1, STATE_WORDS * 4, ttnn.uint32),
        ]
        if noise:
            cbs += [
                self._cb(CB_W, 1, 4096, ttnn.float32),
                self._cb(CB_SEED, 1, STATE_WORDS * 4, ttnn.uint32),
                self._cb(CB_REF, 1, 4096, ttnn.float32),
            ]
        state_page = STATE_WORDS * 4
        cand = self.cand if noise else self.ref_cand
        reader_ct = [CB_IN, CB_W, CB_SEED, CB_REF, tile_bytes, 4096, state_page, int(noise)]
        reader_ct += ttnn.TensorAccessorArgs(logits).get_compile_time_args()
        reader_ct += ttnn.TensorAccessorArgs(self.weights).get_compile_time_args()
        reader_ct += ttnn.TensorAccessorArgs(self.state).get_compile_time_args()
        reader_ct += ttnn.TensorAccessorArgs(self.ref_tile).get_compile_time_args()
        writer_ct = [CB_OUT, CB_RES, CB_STATE, state_page, int(noise)]
        writer_ct += ttnn.TensorAccessorArgs(cand).get_compile_time_args()
        writer_ct += ttnn.TensorAccessorArgs(self.state).get_compile_time_args()
        compute_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
        )
        modes = [ttnn.UnpackToDestMode.Default] * _NUM_CB_MODES
        modes[CB_W] = ttnn.UnpackToDestMode.UnpackToDestFp32
        modes[CB_REF] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if logits.dtype == ttnn.float32:
            modes[CB_IN] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute_cfg.unpack_to_dest_mode = modes
        compute = (
            ("gumbel_compute.cpp", [CB_IN, CB_W, CB_SEED, CB_OUT, CB_REF])
            if noise
            else ("gumbel_max.cpp", [CB_IN, CB_OUT])
        )

        mesh_program = ttnn.MeshProgramDescriptor()
        for coord in self.coords:
            work = core_work(self.vocab_size, self.shard_width, self.shard_of[coord], self.n_slots)
            rrt, wrt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for slot, (core, (t0, n, id_base, cols)) in enumerate(zip(self.cores, work)):
                rrt[core.x][core.y] = [
                    logits.buffer_address(),
                    self.weights.buffer_address(),
                    self.state.buffer_address(),
                    self.ref_tile.buffer_address(),
                    slot,
                    t0,
                    n,
                ]
                wrt[core.x][core.y] = [
                    cand.buffer_address(),
                    self.state.buffer_address(),
                    slot,
                    n if noise else min(n, 2),  # gumbel_max.cpp packs at most two tiles, the real last one last
                    id_base,
                    cols,
                ]
                crt[core.x][core.y] = [n]
            kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(KERNEL_DIR, "gumbel_reader.cpp"),
                    core_ranges=self.core_set,
                    compile_time_args=reader_ct,
                    runtime_args=rrt,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0
                    ),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(KERNEL_DIR, "gumbel_writer.cpp"),
                    core_ranges=self.core_set,
                    compile_time_args=writer_ct,
                    runtime_args=wrt,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
                    ),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(KERNEL_DIR, compute[0]),
                    core_ranges=self.core_set,
                    compile_time_args=compute[1],
                    runtime_args=crt,
                    config=compute_cfg,
                ),
            ]
            mesh_program[
                ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))
            ] = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        return mesh_program

    def _cb(self, index, pages, page_size, dtype, core_ranges=None):
        return ttnn.CBDescriptor(
            total_size=pages * page_size,
            core_ranges=core_ranges or self.core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)],
        )

    def _pick(self, cand, shards, out, *, out_tile: bool):
        """gumbel_pick.cpp: per row, the maximum over all candidates -> tokens (out_tile=False) or the FP32
        reference tile (out_tile=True)."""
        row_bytes = CAND_WORDS * shards * 4
        scratch = self.pick_chunk * row_bytes + (4096 if out_tile else 128)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(self.pick_core, self.pick_core)])
        ct = [0, self.n_slots, shards, self.pick_chunk, int(out_tile)]
        ct += ttnn.TensorAccessorArgs(cand).get_compile_time_args()
        ct += ttnn.TensorAccessorArgs(out).get_compile_time_args()
        args = ttnn.RuntimeArgs()
        args[self.pick_core.x][self.pick_core.y] = [cand.buffer_address(), out.buffer_address()]
        kernel = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KERNEL_DIR, "gumbel_pick.cpp"),
            core_ranges=cores,
            compile_time_args=ct,
            runtime_args=args,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        program = ttnn.ProgramDescriptor(
            kernels=[kernel], semaphores=[], cbs=[self._cb(0, 1, scratch, ttnn.uint32, core_ranges=cores)]
        )
        return ttnn.generic_op([cand, out], program)

    def _gather_and_pick(self, cand, out, *, out_tile: bool):
        if self.num_shards == 1:
            return self._pick(cand, 1, out, out_tile=out_tile)
        gathered = self.all_gather(cand)
        result = self._pick(gathered, self.num_shards, out, out_tile=out_tile)
        ttnn.deallocate(gathered)
        return result

    def allocate_tokens(self):
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, TILE]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh_device, ttnn.DRAM_MEMORY_CONFIG
        )

    def __call__(self, logits, tt_out_tok=None):
        """logits: [1, 1, 32, vocab shard] per device (tile layout, bf16 / bfp8 / bfp4 / fp32); tt_out_tok: optional
        UINT32 / INT32 [1, 1, 1, 32] row-major interleaved token tensor -> tokens, row r = the token sampled for row r.
        """
        self.bind(logits)
        if tt_out_tok is None:
            tt_out_tok = self.allocate_tokens()
        else:
            self._check_tokens(tt_out_tok)
        ttnn.generic_op([logits, self.ref_cand], self._max_program)
        self._gather_and_pick(self.ref_cand, self.ref_tile, out_tile=True)
        ttnn.generic_op([logits, self.weights, self.state, self.ref_tile, self.cand], self._noise_program)
        return self._gather_and_pick(self.cand, tt_out_tok, out_tile=False)
