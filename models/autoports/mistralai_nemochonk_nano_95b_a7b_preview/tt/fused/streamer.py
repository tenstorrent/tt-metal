"""STREAMER role, host side: core placement next to the DRAM banks, per-core weight layout, job tables.

Weight layout (one DRAM HEIGHT_SHARDED tensor per program, one shard per DRAM bank): the bank's shard is the
concatenation of the streams of the cores reading from that bank; a core's stream is, job after job, its N slice in
consumption order: for each output group g (ct tiles), for each K block (kb tiles), the kb x ct tiles in [k][c] order.
Every tile is converted to bfp8_b (or kept bf16) on its own. With `transposed` (the default for checkpoint weights)
a tile holds W[n-block, k-block] of the nn.Linear weight [N, K] (custom_mm transposes it on unpack), so the bfp8
shared exponent runs along K, like the MX block scales.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import ttnn

from .kernels_layout import DEST_WORDS, JOB_WORDS, SEG_WORDS
from .program import NO_SEM, Role, Variant, KERNEL_DIR, tile_bytes

EPI_NONE, EPI_CLAMPED_SQ_RELU, EPI_ROUND = 0, 1, 2  # bits; EPI_ROUND for every output that feeds a matvec
EPI_RNE16 = 4  # round to nearest bf16 before a bf16 pack (outputs that feed no matvec)

GAIN_TOL = 1e-3  # least-squares output scale vs the fp64 golden must be within this of 1 (no bias into the residual)


def round_srcb(t):
    """Host model of kernels/sfpu_round.h: fp32 -> nearest value with 6 explicit mantissa bits (what LoFi multiplies
    exactly; ties away from zero)."""
    import torch

    u = t.float().contiguous().view(torch.int32)
    u = (u + 0x10000) & -0x20000
    return u.view(torch.float32)


def gain(dev, ref):
    """Least-squares scale of dev against ref, in fp64."""
    dev, ref = dev.double().flatten(), ref.double().flatten()
    return float((dev * ref).sum() / (ref * ref).sum())
FLAG_POP_ACT = 1
FLAG_HIFI2 = 2  # kernels/streamer.hpp: two fidelity phases (weights with more than 1+4 mantissa bits)
FLAG_HIFI2_PAIR = 4  # experiment: phase-pair variant
FLAG_KMAJOR = 8  # kernels/streamer.hpp: K-block-major over chunks of output groups held in DEST (Job.kmajor)


@dataclass
class Dest:
    """Destination of a producer's output tiles (kernels/fused_common.hpp ncf::Dest)."""

    kind: int  # 0 unicast, 1 multicast
    x0: int
    y0: int
    x1: int
    y1: int
    addr: int
    sem: int  # program semaphore id (< 1024) or L1 address
    ndest: int = 1
    loopback: int = 0
    first: int = 0
    count: int = 0
    row_stride: int = 0
    rt_mask: int = 0  # bit rt: this entry takes row tile rt (0 = all)

    def words(self):
        w = [self.kind, self.x0, self.y0, self.x1, self.y1, self.addr, self.sem,
             self.ndest | (self.loopback << 16), self.first, self.count, self.row_stride, self.rt_mask]
        assert len(w) == DEST_WORDS
        return w


KIND_DRAM_TILES = 2
MAX_DESTS = 16  # kernels/streamer.hpp


def dram_tiles_dest(tensor, first_global_tile, first, count, mesh):
    """Dest writing output tiles [first, first+count) of a producer to a DRAM-interleaved TILE tensor (32x32 tiles,
    the out CB's dtype): output tile t goes to tile column first_global_tile + (t - first), batch row b to tile row b
    (B <= 16). For the LM head logits [32, V/4] per chip."""
    page = 4096 if tensor.dtype == ttnn.float32 else 2048
    return Dest(KIND_DRAM_TILES, first_global_tile, mesh.dram_grid_size().x, page, 0, tensor.buffer_address(),
                0xFFFFFFFF, 1, 0, first, count, 0)


@dataclass
class Job:
    """One matvec job of the table: out[B, N] = act[B, K] @ W^T, W the nn.Linear weight [N, K] (this chip's slice)."""

    name: str
    weight: torch.Tensor  # [N, K] (per chip: list of tensors, see Streamers.add_job)
    act_cb: int
    act_sem: int  # NO_SEM: same activation as the previous job
    act_count: int
    out_cb: int
    epi: int = EPI_NONE
    pop_act: bool = True
    ct: int = 1
    # dests(chip, core_index, core) -> list[Dest] (first/count relative to this core's nt tiles)
    dests: object = None
    # routed experts: `experts` weights stored back to back per core; at run time the reader takes the expert
    # number from the L1 word `index_addr` once semaphore `index_sem` (id or address) is >= 1.
    # expert_weight(chip, e) -> [N, K]; `weight` is then only the shape reference.
    experts: int = 0
    expert_weight: object = None
    # output tiles per streamer core (default: equal split); lets N tile counts that do not divide evenly stream
    split: object = None
    index_sem: int = NO_SEM
    index_addr: int = 0
    # HiFi2 (two fidelity phases, kernels/custom_mm_hifi2.h): exact products for 1+6-rounded activations and any
    # bf16/bfp8 weight. LoFi truncates the weight to 1+4 bits (BF16-checkpoint weights: gain 0.978-0.987) and still
    # biases fp8 weights (dense FFN chain 0.997); HiFi2 measured gain 1.00001 at the same time (DRAM-bound), so it is
    # the default
    hifi: bool = True
    # K-block-major: the core's output groups in chunks of 4 // (rt * ct) groups (fp32 DEST), each chunk
    # accumulating every K block over all its groups (weights streamed in that order); with `stage` the K blocks
    # below k1 run before the activation is complete
    kmajor: bool = False
    # (k1, count1): the K tiles [0, k1) of every row tile are valid once act_sem >= count1 (< act_count); the writer
    # hands the activation to compute in two steps. Needs kmajor (the early blocks of every group of a chunk)
    stage: object = None
    # (k_off, act_kt): the weight is the K slice [k_off, k_off + K/32) tiles of an activation of act_kt tiles per row
    # tile (a K split over cores: two jobs on disjoint cores, partial outputs summed by the consumer)
    k_range: object = None


def noc_xy(mesh, core):
    v = mesh.worker_core_from_logical_core(core)
    return v.x, v.y


def dram_bank_cores(mesh, per_bank: int, noc=ttnn.NOC.NOC_0, skip: int = 0):
    """`per_bank` worker cores per DRAM bank, starting from the optimal core of each bank and growing to the right
    along its row, then left of it when the row ends (QB2 Blackhole, 11x10 grid: optimal cores at logical x 0 and 7;
    the right group has 4 cores to the edge, a 5th at x 6). `skip`: leave the first `skip` cores of each bank to another
    role (the MoE expert workers take 2). Returns [(bank, core)], banks interleaved."""
    if skip:
        return [(b, c) for i, (b, c) in enumerate(dram_bank_cores(mesh, per_bank + skip, noc))
                if i >= skip * len(mesh.get_optimal_dram_bank_to_logical_worker_assignment(noc))]
    grid = mesh.compute_with_storage_grid_size()
    opt = mesh.get_optimal_dram_bank_to_logical_worker_assignment(noc)
    taken = set()
    per = []
    for b, c in enumerate(opt):
        cores = [c]
        taken.add((c.x, c.y))
        step = 1
        x = c.x
        while len(cores) < per_bank:
            x += step
            if not (0 <= x < grid.x):
                if step == 1:  # the row ends: continue left of the bank's optimal core
                    step, x = -1, c.x
                    continue
                raise RuntimeError(f"cannot place {per_bank} cores for bank {b} on row {c.y}")
            if (x, c.y) in taken:
                continue
            cores.append(ttnn.CoreCoord(x, c.y))
            taken.add((x, c.y))
        per.append(cores)
    out = []
    for i in range(per_bank):
        for b in range(len(opt)):
            out.append((b, per[b][i]))
    return out


_SHARED_WEIGHTS = {}  # (mesh id, cache name, layout key) -> DRAM weight tensor (Streamers.build_weights)


class Streamers:
    """A STREAMER role: cores, ring, job table; builds the weight tensor and runtime args."""

    def __init__(self, prog, name, placement, *, rows, row_tiles=1, block_tiles=8, ring_blocks=6, max_inflight=2,
                 wdtype=ttnn.bfloat8_b, transposed=True, noc1_cores=None, vc=0, ring_tensor=None):
        """ring_tensor: a resident L1 tensor on these cores holding the weight ring (cross-program prefetch: the
        previous program fills its first blocks, see prefetch_into)."""
        self.prog = prog
        self.mesh = prog.mesh
        self.name = name
        self.placement = placement  # [(bank, core)]
        self.cores = [c for _, c in placement]
        self.rows = rows  # R: rows per activation tile (1, 2, 4, 8)
        self.rt = row_tiles
        self.block_tiles = block_tiles
        self.ring_blocks = ring_blocks
        self.max_inflight = max_inflight
        self.wdtype = wdtype
        self.transposed = transposed
        self.noc1 = set() if noc1_cores is None else {(c.x, c.y) for c in noc1_cores}
        self.vc = vc
        self.jobs: list[Job] = []
        self.ring_tensor = ring_tensor
        self.w_cb = prog.cb(f"{name}.ring", self.cores, wdtype, block_tiles * ring_blocks, tensor=ring_tensor)
        self.pre = 0  # blocks of this ring filled by the previous program (prefetch_into, prefetch_role)
        self.pre_cores = None  # cores whose ring the previous program filled (None: all; prefetch_role: a subset)
        self.pf = None  # (next Streamers, blocks): this program's reader fills the next ring's first blocks
        self.weight_tensor = None
        self.core_offset = None

    # ------------------------------------------------------------------ jobs
    def add_job(self, job: Job):
        self.jobs.append(job)
        return job

    def nts(self, job):
        """Output tiles of each streamer core."""
        n = self._chip_weight(job, 0).shape[0] // 32
        if job.split is not None:
            if len(job.split) != len(self.cores) or sum(job.split) != n:
                raise ValueError(f"{job.name}: split {job.split} does not cover {n} tiles on {len(self.cores)} cores")
            return list(job.split)
        if n % len(self.cores):
            raise ValueError(f"{job.name}: {n} N tiles do not split over {len(self.cores)} streamer cores")
        return [n // len(self.cores)] * len(self.cores)

    def n0(self, job, ci):
        return sum(self.nts(job)[:ci])

    @staticmethod
    def _chip_weight(job, chip):
        return job.weight[chip] if isinstance(job.weight, (list, tuple)) else job.weight

    def _job_shape(self, job, ci=0):
        w = self._chip_weight(job, 0)
        N, K = w.shape
        kt, nt = K // 32, self.nts(job)[ci]
        if job.stage is not None:
            if not job.kmajor or job.act_sem == NO_SEM or not 0 < job.stage[1] < job.act_count:
                raise ValueError(f"{job.name}: stage needs kmajor, an act semaphore and count1 < act_count")
        if any(n % job.ct for n in self.nts(job)):
            raise ValueError(f"{job.name}: ct {job.ct} does not divide every core's tiles {self.nts(job)}")
        if self.block_tiles % job.ct:
            raise ValueError(f"{job.name}: ct {job.ct} does not divide block {self.block_tiles}")
        kb = self.block_tiles // job.ct
        if kt % kb:
            raise ValueError(f"{job.name}: kb {kb} does not divide kt {kt}")
        if self.rt * job.ct > 4:
            raise ValueError("fp32 DEST holds 4 custom_mm tiles: rt * ct <= 4")
        if job.kmajor and self._hifi(job) == FLAG_HIFI2_PAIR:
            raise ValueError(f"{job.name}: kmajor runs the phase-major HiFi2 (pm_block) only")
        if job.k_range is not None and job.k_range[0] + kt > job.k_range[1]:
            raise ValueError(f"{job.name}: K slice {job.k_range} past the activation")
        if job.stage is not None and job.stage[0] % kb:
            raise ValueError(f"{job.name}: stage k1 {job.stage[0]} not a multiple of kb {kb}")
        return kt, nt, job.ct, kb

    def chunk_groups(self, job):
        """Output groups per DEST chunk of a kmajor job (kernels/streamer.hpp, the same formula)."""
        return max(1, 4 // (self.rt * job.ct))

    def _order(self, job, ci):
        """[(g, kblk)] in stream order: group-major, or K-block-major per chunk of groups (kmajor)."""
        kt, nt, ct, kb = self._job_shape(job, ci)
        G, KB = nt // ct, kt // kb
        if not job.kmajor:
            return [(g, k) for g in range(G) for k in range(KB)]
        cg = self.chunk_groups(job)
        return [(g, k) for c0 in range(0, G, cg) for k in range(KB) for g in range(c0, min(G, c0 + cg))]

    # ------------------------------------------------------------------ weights
    def _job_tiles(self, job, ci=0):
        kt, nt, _, _ = self._job_shape(job, ci)
        return kt * nt * max(1, job.experts)

    def _core_stream(self, job, chip, ci):
        """This core's stream of the job as a [tiles * 32, 32] tensor (tile order of the reader)."""
        if job.experts:
            return torch.cat([self._core_stream_w(job, job.expert_weight(chip, e), ci) for e in range(job.experts)])
        return self._core_stream_w(job, self._chip_weight(job, chip), ci)

    def _core_stream_w(self, job, w, ci):
        kt, nt, ct, kb = self._job_shape(job, ci)
        n0 = self.n0(job, ci)
        wc = w[n0 * 32:(n0 + nt) * 32].float()
        # [G, ct, 32 rows, KB, kb, 32 cols] -> [G, KB, kb, ct, 32, 32]: for group g, for K block, kb x ct tiles [k][c]
        t = wc.reshape(nt // ct, ct, 32, kt // kb, kb, 32).permute(0, 3, 4, 1, 2, 5)
        if not self.transposed:
            t = t.transpose(-1, -2)
        if job.kmajor:  # blocks (g, kblk) in _order
            t = torch.stack([t[g, k] for g, k in self._order(job, ci)])
        return t.reshape(-1, 32)

    def build_weights(self, cache_name=None):
        """One DRAM HEIGHT_SHARDED tensor holding every job's weights for every streamer core (per chip).
        cache_name: on-disk cache (tt/common.py cached) under a key of the name and the stream layout."""
        nbanks = self.mesh.dram_grid_size().x
        chips = len(self.prog.chips)
        self.core_offset = {}  # core index -> tile offset in its bank
        bank_tiles = [0] * nbanks
        for ci, (b, c) in enumerate(self.placement):
            self.core_offset[ci] = bank_tiles[b]
            bank_tiles[b] += sum(self._job_tiles(j, ci) for j in self.jobs)
        T = max(bank_tiles)
        self.bank_tiles = T
        dram = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nbanks - 1, 0))])
        mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.DRAM,
            ttnn.ShardSpec(dram, [T * 32, 32], ttnn.ShardOrientation.ROW_MAJOR),
        )
        if cache_name is not None:
            import hashlib

            from ..common import cached

            sig = repr((chips, nbanks, T, self.block_tiles, self.transposed, str(self.wdtype),
                        [(b, c.x, c.y) for b, c in self.placement],
                        [(j.name, self._chip_weight(j, 0).shape, j.ct, self.nts(j), j.experts)
                         + ((self.rt, "kmajor") if j.kmajor else ()) for j in self.jobs]))
            key = hashlib.sha1(sig.encode()).hexdigest()[:12]
            # one device copy per stream layout in the process (decode buckets: programs of the same layout share it;
            # weights are read-only)
            mk = (id(self.mesh), cache_name, key)
            if mk not in _SHARED_WEIGHTS:
                _SHARED_WEIGHTS[mk] = cached(self.mesh, f"fused/{cache_name}_{key}",
                                             lambda: self._full(chips, nbanks, T),
                                             ttnn.ShardTensorToMesh(self.mesh, dim=0), self.wdtype, mem=mc)
            self.weight_tensor = _SHARED_WEIGHTS[mk]
            self.prog.io_tensors.append(self.weight_tensor)
            return self.weight_tensor
        full = self._full(chips, nbanks, T)
        host = ttnn.from_torch(
            full, dtype=self.wdtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0)
        )
        self.weight_tensor = ttnn.to_device(host, self.mesh, memory_config=mc)
        self.prog.io_tensors.append(self.weight_tensor)
        return self.weight_tensor

    def _full(self, chips, nbanks, T):
        full = torch.zeros(chips, nbanks, T * 32, 32, dtype=torch.float32)
        for chip in range(chips):
            for ci, (b, c) in enumerate(self.placement):
                off = self.core_offset[ci]
                for j in self.jobs:
                    st = self._core_stream(j, chip, ci)
                    full[chip, b, off * 32:off * 32 + st.shape[0]] = st
                    off += st.shape[0] // 32
        return full.reshape(-1, 32)  # [chips * nbanks * T * 32, 32]

    def tile_map(self, job_name):
        """Where each weight tile of a static job lives, for readers outside the streamers (prefill re-layout):
        int64 [N/32, K/32, 2] = (DRAM bank, tile index in the bank's shard); byte address in the bank =
        weight_tensor.buffer_address() + tile index * tile_bytes(wdtype) (the same on every chip). Tile (n, k) holds
        W[n*32:(n+1)*32, k*32:(k+1)*32] (transposed in the stream iff not self.transposed: see _core_stream_w)."""
        import torch

        if self.core_offset is None:
            raise RuntimeError("build_weights first")
        job = next(j for j in self.jobs if j.name == job_name)
        if job.experts:
            raise ValueError("expert jobs are addressed by expert index")
        out = torch.zeros(sum(self.nts(job)), self._job_shape(job)[0], 2, dtype=torch.int64)
        for ci, (b, c) in enumerate(self.placement):
            kt, nt, ct, kb = self._job_shape(job, ci)
            n0 = self.n0(job, ci)
            base = self.core_offset[ci]
            for j in self.jobs:
                if j is job:
                    break
                base += self._job_tiles(j, ci)
            i = base
            for g, kblk in self._order(job, ci):
                for kk in range(kb):
                    for cc in range(ct):
                        out[n0 + g * ct + cc, kblk * kb + kk] = torch.tensor([b, i])
                        i += 1
        return out

    def weight_bytes_per_chip(self):
        """Bytes each chip streams per program (one expert per expert job)."""
        return sum(self._job_shape(j, ci)[0] * self._job_shape(j, ci)[1]
                   for j in self.jobs for ci in range(len(self.cores))) * tile_bytes(self.wdtype)

    # ------------------------------------------------------------------ runtime args
    def _job_table(self, ci):
        words = [len(self.jobs)]
        for j in self.jobs:
            kt, nt, ct, kb = self._job_shape(j, ci)
            words += [kt, nt, ct, kb, j.act_cb, j.act_sem, j.act_count, j.out_cb, j.epi,
                      (FLAG_POP_ACT if j.pop_act else 0) | self._hifi(j) | (FLAG_KMAJOR if j.kmajor else 0),
                      (j.stage[0] | j.stage[1] << 16) if j.stage is not None else 0,
                      (j.k_range[0] | j.k_range[1] << 16) if j.k_range is not None else 0]
        assert len(words) == 1 + JOB_WORDS * len(self.jobs)
        return words

    def prefetch_into(self, nxt: "Streamers", blocks: int):
        """After its own blocks, this program's reader loads the first `blocks` blocks of `nxt`'s stream (per core;
        static segments only) into nxt's ring, and nxt starts with them pushed. Both rings must be resident tensors
        (different ones: they alternate), nxt's cores among this program's cores."""
        assert nxt.ring_tensor is not None and self.ring_tensor is not None
        assert nxt.ring_tensor is not self.ring_tensor, "alternate two ring tensors"
        mine = {(c.x, c.y) for c in self.cores}
        assert all((c.x, c.y) in mine for c in nxt.cores), "next program's streamer cores must be among these"
        blocks = min(blocks, nxt.ring_blocks)
        self.pf = (nxt, blocks)
        nxt.pre = blocks

    def _pf_words(self, chip, core):
        if self.pf is None:
            return [0]
        nxt, blocks = self.pf
        return _pf_section(nxt, blocks, chip, core)

    def _pre(self, core):
        return self.pre if self.pre_cores is None or (core.x, core.y) in self.pre_cores else 0

    def _segments(self, chip, core):
        """Reader args: the segments (after the `pre` blocks the previous program loaded), then the prefetch
        section (kernels/streamer.hpp)."""
        segs = self._raw_segments(chip, core)
        pre = self._pre(core)
        left = pre
        bb = self.block_tiles * tile_bytes(self.wdtype)
        while left:
            sg = segs[0]
            assert sg[3] == NO_SEM, "prefetched blocks must be static"
            k = min(sg[2], left)
            sg[0] += k * bb
            sg[2] -= k
            left -= k
            if sg[2] == 0:
                segs.pop(0)
        words = [len(segs)]
        for sg in segs:
            words += sg
        return words + [pre] + self._pf_words(chip, core)

    def _raw_segments(self, chip, core):
        """Reader segments: consecutive static jobs merge into one; each expert job is its own indexed segment."""
        if not hasattr(self, "_cidx"):
            self._cidx = {(c.x, c.y): i for i, c in enumerate(self.cores)}
        ci = self._cidx[(core.x, core.y)]
        b = self.placement[ci][0]
        tb = tile_bytes(self.wdtype)
        segs = []
        off = self.core_offset.get(ci, 0)
        for j in self.jobs:
            kt, nt, _, _ = self._job_shape(j, ci)
            blocks = kt * nt // self.block_tiles
            addr = self.weight_tensor.buffer_address() + off * tb
            if j.experts:
                segs.append([addr, b, blocks, j.index_sem, j.index_addr, kt * nt * tb])
            elif segs and segs[-1][3] == NO_SEM:
                segs[-1][2] += blocks
            else:
                segs.append([addr, b, blocks, NO_SEM, 0, 0])
            off += self._job_tiles(j, ci)
        return segs

    def _dests(self, chip, core):
        ci = self._cidx[(core.x, core.y)]
        words = []
        for j in self.jobs:
            ds = j.dests(chip, ci, core) if j.dests is not None else []
            if len(ds) > MAX_DESTS:
                raise ValueError(f"at most {MAX_DESTS} destinations per job and core")
            words.append(len(ds))
            for d in ds:
                words += d.words()
        return words

    @staticmethod
    def _hifi(j):
        import os

        v = os.environ.get("NCF_HIFI")  # experiment override: 0 = all LoFi, 1 = all HiFi2, 2 = all HiFi2 (pair variant)
        if v is not None:
            return {0: 0, 1: FLAG_HIFI2, 2: FLAG_HIFI2_PAIR}[int(v)]
        return FLAG_HIFI2 if j.hifi else 0

    def role(self) -> Role:
        if self.weight_tensor is None:
            self.build_weights()
        self._cidx = {(c.x, c.y): i for i, c in enumerate(self.cores)}
        named = dict(w_cb=self.w_cb, block_tiles=self.block_tiles, rt=self.rt, max_inflight=self.max_inflight,
                     vc=self.vc, transpose_w=1 if self.transposed else 0)
        v0 = [c for c in self.cores if (c.x, c.y) not in self.noc1]
        v1 = [c for c in self.cores if (c.x, c.y) in self.noc1]
        variants = []
        if v0:
            variants.append(Variant(cores=v0, ncrisc_noc=ttnn.NOC.NOC_0))
        if v1:
            variants.append(Variant(cores=v1, ncrisc_noc=ttnn.NOC.NOC_1))
        def table(chip, core):
            return self._job_table(self._cidx[(core.x, core.y)])

        def brisc(chip, core):
            return table(chip, core) + self._dests(chip, core)

        role = Role(
            name=self.name,
            source=f"{KERNEL_DIR}/streamer_role.cpp",
            named=named,
            variants=variants,
            fidelity=ttnn.MathFidelity.LoFi,
            fp32_dest=True,
            per_core={"ncrisc": self._segments, "brisc": brisc, "trisc": table},
        )
        return self.prog.add_role(role)


def _pf_section(nxt: Streamers, blocks, chip, core):
    """Prefetch section of a reader's args on `core`: `[n] + n x (addr, bank, blocks, block_bytes, dst)` loading the
    first `blocks` static blocks of nxt's stream on that core into nxt's resident ring ([0]: core not in nxt)."""
    if not hasattr(nxt, "_cidx"):
        nxt._cidx = {(c.x, c.y): i for i, c in enumerate(nxt.cores)}
    if (core.x, core.y) not in nxt._cidx:
        return [0]
    bb = nxt.block_tiles * tile_bytes(nxt.wdtype)
    out, left, dst = [], blocks, nxt.ring_tensor.buffer_address()
    for addr, bank, n, sem, _, _ in nxt._raw_segments(chip, core):
        if left == 0 or sem != NO_SEM:
            break
        k = min(n, left)
        out.append([addr, bank, k, bb, dst])
        dst += k * bb
        left -= k
    assert left == 0, f"{nxt.name}: fewer than {blocks} static blocks on core {core}"
    words = [len(out)]
    for o in out:
        words += o
    return words


def prefetch_role(prog, nxt: Streamers, blocks: int, *, delay=0, gate_sem=NO_SEM, gate_count=0):
    """Cross-program prefetch from a program whose roles do not use nxt's streamer cores (e.g. the MoE FFN before a
    GDP mixer: the GDP / dense streamer cores idle during it): a PREFETCH role (kernels/prefetch_role.cpp, reader
    only) on those of nxt's cores that `prog` leaves free loads the first `blocks` blocks of nxt's stream into nxt's
    resident ring; nxt starts with them pushed on those cores (pre_cores). delay: wall-clock cycles before the
    reads; gate_sem / gate_count: a semaphore of `prog` to wait for first (NO_SEM: none). Returns the Role (None:
    no free core)."""
    assert nxt.ring_tensor is not None, "the next program's ring must be a resident tensor"
    used = {(c.x, c.y) for r in prog.roles for c in r.cores}
    cores = [c for c in nxt.cores if (c.x, c.y) not in used]
    if not cores or blocks <= 0:
        return None
    blocks = min(blocks, nxt.ring_blocks)
    nxt.pre, nxt.pre_cores = blocks, {(c.x, c.y) for c in cores}
    role = Role(
        name=f"pf_{nxt.name}",
        source=f"{KERNEL_DIR}/prefetch_role.cpp",
        named={},
        variants=[Variant(cores=cores, ncrisc_noc=ttnn.NOC.NOC_0)],
        per_core={"ncrisc": lambda chip, core: [delay, gate_sem, gate_count] + _pf_section(nxt, blocks, chip, core)},
    )
    prog.io_tensors += [nxt.ring_tensor, nxt.weight_tensor]
    return prog.add_role(role)


def prime_program(nxt: Streamers, other_ring, blocks: int):
    """A program that only fills `nxt`'s first `blocks` ring blocks (what its predecessor would have prefetched):
    run once before the first run of a prefetch chain. other_ring: a resident ring tensor other than nxt's."""
    from .program import FusedProgram

    prog = FusedProgram(nxt.mesh, f"{nxt.name}.prime")
    st = Streamers(prog, f"{nxt.name}_prime", nxt.placement, rows=nxt.rows, row_tiles=nxt.rt,
                   block_tiles=nxt.block_tiles, ring_blocks=1, wdtype=nxt.wdtype, ring_tensor=other_ring)
    st.weight_tensor, st.core_offset = nxt.weight_tensor, {}
    pre = nxt.pre
    st.prefetch_into(nxt, blocks)
    nxt.pre = pre if pre else blocks
    st.role()
    prog.io_tensors += [nxt.ring_tensor, nxt.weight_tensor]
    return prog
