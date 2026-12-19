"""Decode embedding and LM head programs.

Embedding (one program): each of the 24 workers gathers 5 hidden column tiles of rows ids[b] from the pre-scaled bf16
table and writes layer 0's input (bf16 copy and fp32 residual, [TH, 3840] in [TH, 32] tiles).

LM head (one program): F multicasts the final hidden rows (bf16, [TH, 3840]) to the 24 DRAM workers; each computes
the final-norm 1/rms itself (sum of squares by a ones matmul), streams its vocab column slice of W' (final-norm
gamma folded in, bfp8, bank-stacked) and writes softcapped fp32 logits (30 * tanh(z / 30)) to [32, V/2] per chip.
"""
import os

import torch

import ttnn

from .. import weights as W
from ..model_config import Gemma4Config
from .post_attn import F_CORE, RECT, bank_stack, f32_bits, workers
from .smm import KDIR, TILE_BYTES, crs

KTX = 120
CACHE_ROOT = "/home/ttuser/bringup-gemma4-12b-p300/ttcache/decode"


def _cbd(cb_id, dtype, page, ntiles, cores, tile=None):
    fd = ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=dtype, page_size=page)
    if tile is not None:
        fd = ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=dtype, page_size=page, tile=tile)
    return ttnn.CBDescriptor(total_size=page * ntiles, core_ranges=cores, format_descriptors=[fd])


def _ta(t):
    return ttnn.TensorAccessorArgs(t).get_compile_time_args()


# ---------------------------------------------------------------------------------------------- embedding
EMBED_CORES = [(x, y) for y in range(6) for x in range(10)]


def build_embed_program(mesh, table, ids, xf, xb, B, th, cfg: Gemma4Config = None, extra=None):
    """table: raw bf16 embedding [V, H] row-major (load_embedding); scale sqrt(H) applied exactly in fp32.
    extra: (kernels, cbs) on other cores to run in the same program (the step's rope prep)."""
    import math

    cfg = cfg or Gemma4Config()
    ws = EMBED_CORES
    nc = KTX // len(ws)
    assert nc * len(ws) == KTX
    CB_SCR = 0
    scr = 64 + 64 + B * nc * 64 + nc * th * 64 + nc * th * 128
    cbs = [_cbd(CB_SCR, ttnn.bfloat16, scr, 1, crs(ws))]
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(ws):
        rt[c[0]][c[1]] = [
            i * nc,
            ids.buffer_address(),
            table.buffer_address(),
            xf.buffer_address(),
            xb.buffer_address(),
        ]
    k = ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/embed.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs(ws),
        compile_time_args=[CB_SCR, th, B, nc, f32_bits(math.sqrt(cfg.hidden))]
        + _ta(ids)
        + _ta(table)
        + _ta(xf)
        + _ta(xb),
        runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default
        ),
    )
    ek, ecb = extra or ([], [])
    return ttnn.ProgramDescriptor(kernels=[k, *ek], cbs=cbs + list(ecb), semaphores=[])


def load_embedding(mesh, cache_root=CACHE_ROOT):
    """Raw bf16 embedding table [V, H] row-major, replicated (the scale is applied in the embedding kernel)."""
    os.makedirs(cache_root, exist_ok=True)
    base = os.path.join(cache_root, "embed_raw")
    path = f"{base}_dtype_BFLOAT16_layout_ROW_MAJOR.tensorbin"
    t = ttnn.as_tensor(
        None if os.path.isfile(path) else W._file().get_tensor(W.P + "embed_tokens.weight"),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=None,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        cache_file_name=base,
    )
    return ttnn.to_device(t, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


# ---------------------------------------------------------------------------------------------- LM head
class LMHeadWeights:
    def __init__(self, mesh, cfg: Gemma4Config = None, wdtype=ttnn.bfloat8_b, cache_root=CACHE_ROOT):
        cfg = cfg or Gemma4Config()
        ws, banks = workers(3)
        self.nt = cfg.vocab // cfg.tp // 32  # column tiles per chip
        # per bank 512 columns, split 171/171/170 over its 3 workers
        self.ncols, self.col0 = [], []
        per_bank = self.nt // 8
        seen = {}
        for b in banks:
            r = seen.get(b, 0)
            seen[b] = r + 1
            base, rem = divmod(per_bank, 3)
            n = base + (1 if r < rem else 0)
            self.ncols.append(n)
            self.col0.append(b * per_bank + sum(base + (1 if q < rem else 0) for q in range(r)))
        offs, tpb = [], 0
        per = [0] * 8
        for n, b in zip(self.ncols, banks):
            offs.append(per[b])
            per[b] += n * KTX
        tpb = max(per)
        self.offs, self.tpb, self.wdtype = offs, tpb, wdtype
        os.makedirs(cache_root, exist_ok=True)
        dn = {ttnn.bfloat8_b: "BFLOAT8_B", ttnn.bfloat4_b: "BFLOAT4_B", ttnn.bfloat16: "BFLOAT16"}[wdtype]
        base = os.path.join(cache_root, f"lm_head_bankstack_{dn}")
        path = f"{base}_dtype_{dn}_layout_TILE.tensorbin"

        def make():
            per_chip = []
            for chip in range(cfg.tp):
                w = W.lm_head(cfg, chip)  # [3840, V/2] fp32
                seqs = [
                    torch.cat([w[:, n * 32 : (n + 1) * 32] for n in range(c0, c0 + nc)])
                    for c0, nc in zip(self.col0, self.ncols)
                ]
                st, o, t = bank_stack(seqs, banks)
                assert o == offs and t == tpb
                per_chip.append(st)
                del w, seqs
            return torch.stack(per_chip)

        dram_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
        mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.DRAM,
            ttnn.ShardSpec(dram_grid, [tpb * 32, 32], ttnn.ShardOrientation.ROW_MAJOR),
        )
        t = ttnn.as_tensor(
            None if os.path.isfile(path) else make(),
            dtype=wdtype,
            layout=ttnn.TILE_LAYOUT,
            device=None,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
            cache_file_name=base,
        )
        self.w = ttnn.to_device(t, mesh, memory_config=mem)


def logits_tensor(mesh, cfg: Gemma4Config = None):
    """[1, 1, 32, V/2] fp32 per chip (chip c holds vocab [c*V/2, (c+1)*V/2)); rows >= TH stay zero."""
    cfg = cfg or Gemma4Config()
    return ttnn.from_torch(
        torch.zeros(1, 1, 32, cfg.vocab),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=3),
    )


# exact ties at the row max go to the lowest vocab id (vLLM's host greedy, torch.argmax, picks the first max): the
# others of the tie are pushed 2^-20 below the max before ttnn.sampling, whose own order among equal values differs.
# Without it a greedy request's tokens at an exact fp32 tie (~1 in 4500 tokens, logits from HiFi2 products) depend
# on whether a logprobs or penalty request moved its batch to the host sampler.
TIE_LOW = os.environ.get("GEMMA4_SAMPLER_TIE_LOW", "1") == "1"
LM_SPLIT = os.environ.get("GEMMA4_LM_SPLIT", "1") == "1"  # top-64 scan split writer / compute pack thread


def build_lm_program(
    mesh, LW: LMHeadWeights, x, logits, cand, th, cfg: Gemma4Config = None, block_tiles=20, num_bufs=6
):
    """cand: (values, labels, B) candidate tensors from candidate_tensors()."""
    cfg = cfg or Gemma4Config()
    ws, banks = workers(3)
    tb = TILE_BYTES[LW.wdtype]
    block_bytes = block_tiles * tb
    pages = 1
    while block_bytes // pages > 16384 or block_bytes % pages:
        pages += 1
    (rx0, ry0), (rx1, ry1) = RECT
    rect = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(rx0, ry0), ttnn.CoreCoord(rx1, ry1))})
    n_rect = (rx1 - rx0 + 1) * (ry1 - ry0 + 1)
    rect_f = rect.merge(crs([F_CORE]))
    wk = crs(ws)
    v = lambda c: mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))
    m0, m1 = v((rx0, ry0)), v((rx1, ry1))
    T16, T32 = th * 64, th * 128
    tt = ttnn.TileDescriptor(th, 32, False)
    CB_X, CB_W, CB_SQ, CB_ONES, CB_RINV, CB_LG, CB_PART, CB_HEAP, CB_LGI, CB_MX = range(10)
    B = cand[2]
    bw = (B + 1) // 2 if LM_SPLIT else B  # users scanned by the writer; the rest on the compute's pack thread
    CH = 8
    cbs = [
        _cbd(CB_X, ttnn.bfloat16, T16, KTX, rect_f, tt),
        _cbd(CB_W, LW.wdtype, tb, block_tiles * num_bufs, wk),
        _cbd(CB_SQ, ttnn.float32, T32, CH, wk, tt),
        _cbd(CB_ONES, ttnn.bfloat16, 2048, 1, wk),
        _cbd(CB_RINV, ttnn.float32, T32, 1, wk, tt),
        _cbd(CB_LG, ttnn.float32, T32, 8, wk, tt),
        _cbd(CB_HEAP, ttnn.float32, B * 64 * 8 + 2 * 4096 + 64, 1, wk),  # + done flag
        _cbd(CB_PART, ttnn.float32, T32, KTX // CH, wk, tt),
        _cbd(CB_LGI, ttnn.float32, T32, 1, wk, tt),
        _cbd(CB_MX, ttnn.float32, T32, 8, wk, tt),
    ]
    SEM_IN = 0
    sems = [ttnn.SemaphoreDescriptor(id=SEM_IN, core_ranges=rect_f, initial_value=0)]
    rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    w_addr, lg_addr = LW.w.buffer_address(), logits.buffer_address()
    for i, c in enumerate(ws):
        nblocks = LW.ncols[i] * KTX // block_tiles
        rd_rt[c[0]][c[1]] = [banks[i], w_addr + LW.offs[i] * tb, nblocks, (banks[i] + i) & 3, block_bytes]
        wr_rt[c[0]][c[1]] = [LW.ncols[i], LW.col0[i], lg_addr, cand[0].buffer_address(), cand[1].buffer_address(), i]
        cp_rt[c[0]][c[1]] = [LW.ncols[i], LW.col0[i]]
    hub_rt = ttnn.RuntimeArgs()
    hub_rt[F_CORE[0]][F_CORE[1]] = [x.buffer_address(), m0.x, m0.y, m1.x, m1.y, n_rect]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/smm_reader.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=wk,
            compile_time_args=[CB_W, block_tiles, tb, block_bytes // pages, pages, num_bufs],
            runtime_args=rd_rt,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.RISCV_0_default
            ),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/lm_writer.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=wk,
            compile_time_args=[CB_X, CB_ONES, CB_LG, th, KTX, SEM_IN, B, CB_HEAP, CB_MX, bw]
            + _ta(logits)
            + _ta(cand[0])
            + _ta(cand[1]),
            runtime_args=wr_rt,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_1_default
            ),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/lm_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=wk,
            compile_time_args=[
                CB_X,
                CB_W,
                CB_SQ,
                CB_ONES,
                CB_RINV,
                CB_LG,
                block_tiles,
                KTX,
                f32_bits(1.0 / cfg.hidden),
                f32_bits(cfg.eps),
                f32_bits(1.0 / cfg.final_softcap),
                f32_bits(cfg.final_softcap),
                CB_PART,
                CB_LGI,
                CB_MX,
                CB_HEAP,
                th,
                B,
                bw,
            ],
            runtime_args=cp_rt,
            config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/p1_hub.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs([F_CORE]),
            compile_time_args=[CB_X, KTX, SEM_IN, th] + _ta(x),
            runtime_args=hub_rt,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_1_default
            ),
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)


def candidate_tensors(mesh, B):
    """Per chip [1, 1, 32, 2048] fp32 values (-inf where unused) and uint32 chip-local labels; worker w owns columns
    [64w, 64w + 64)."""
    v = ttnn.from_torch(
        torch.full((1, 1, 32, 2048), float("-inf")),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    i = ttnn.from_torch(
        torch.zeros(1, 1, 32, 2048, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    return v, i, B


# ---------------------------------------------------------------------------------------------- sampler
class Sampler:
    """Device sampler over the two chips' LM-head candidates: per chip the exact top-64 of its 131072 columns (fused
    in the LM head as 24 per-worker top-64 lists, merged here by ttnn.topk over 2048), gathered to [32, 128] on both
    chips; the row max is subtracted (so the bf16 values ttnn.sampling takes are exact near the top), then
    ttnn.sampling (per-user top-k <= 64, top-p, temperature) with per-slot seeds that advance once per sample.
    Stock ops after the fused LM head: a merge across both chips' vocab that cannot overlap the LM head stream.
    Parameter tensors are persistent (updated in place), so a captured trace keeps reading the current values."""

    K = 64

    def __init__(self, mesh, cfg: Gemma4Config = None):
        self.mesh = mesh
        cfg = cfg or Gemma4Config()
        self.vc = cfg.vocab // cfg.tp
        off = torch.stack([torch.full((1, 32, self.K), c * self.vc, dtype=torch.int32) for c in range(cfg.tp)])
        self.off = ttnn.from_torch(
            off, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)
        )
        rep = ttnn.ReplicateTensorToMesh(mesh)
        mk = lambda t, dt: ttnn.from_torch(
            t,
            dtype=dt,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=rep,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.k = mk(torch.ones(32, dtype=torch.int32), ttnn.uint32)
        self.p = mk(torch.zeros(32), ttnn.bfloat16)
        self.t = mk(torch.ones(32), ttnn.bfloat16)
        self.seeds = mk(torch.arange(32, dtype=torch.int32), ttnn.uint32)
        self.uids = mk(torch.arange(32, dtype=torch.int32), ttnn.uint32)

    @staticmethod
    def host_params(k, p, temp):
        """vLLM-style per-row (k, p, temperature) -> the op's (k, p, 1/T) with greedy = (k=1, 1/T=1)."""
        n = 32
        k = torch.as_tensor(k).to(torch.int64).reshape(-1)
        p = torch.as_tensor(p, dtype=torch.float32).reshape(-1)
        temp = torch.as_tensor(temp, dtype=torch.float32).reshape(-1)
        kk, pp, tt = torch.ones(n, dtype=torch.int64), torch.zeros(n), torch.zeros(n)
        kk[: len(k)], pp[: len(p)], tt[: len(temp)] = k, p, temp
        kk = torch.where((kk < 1) | (kk > Sampler.K), torch.full_like(kk, Sampler.K), kk)
        greedy = tt <= 0
        kk = torch.where(greedy, torch.ones_like(kk), kk)
        pp = torch.where(greedy | (pp <= 0) | (pp > 1), torch.ones_like(pp), pp)
        inv = torch.where(greedy, torch.ones_like(tt), 1.0 / tt.clamp(min=1e-4))
        return kk.to(torch.int32), pp, inv

    def set_params(self, k, p, temp, seeds=None):
        """Per row k (<1 or >64 -> 64), top-p, temperature (0 = greedy); seeds: per-row uint31 stream starts."""
        kk, pp, inv = self.host_params(k, p, temp)
        rep = ttnn.ReplicateTensorToMesh(self.mesh)
        cp = lambda t, dt, dst: ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(t, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), dst
        )
        cp(kk, ttnn.uint32, self.k)
        cp(pp, ttnn.bfloat16, self.p)
        cp(inv, ttnn.bfloat16, self.t)
        if seeds is not None:
            sd = torch.zeros(32, dtype=torch.int64)
            s = torch.as_tensor(seeds).to(torch.int64).reshape(-1)
            sd[: len(s)] = s
            cp((sd & 0x7FFFFFFF).to(torch.int32), ttnn.uint32, self.seeds)

    def candidates(self, cand):
        """cand: (values, labels, B) written by the LM head -> (values fp32 [1,1,32,128], global ids int32), gathered
        on both chips."""
        vals, idx = ttnn.topk(cand[0], k=self.K, dim=-1, largest=True, sorted=True, indices_tensor=cand[1])
        idx = ttnn.typecast(idx, ttnn.int32) if idx.dtype != ttnn.int32 else idx
        idx2 = ttnn.add(idx, self.off)
        ttnn.deallocate(idx)
        gv = ttnn.all_gather(vals, dim=3, cluster_axis=1, topology=ttnn.Topology.Linear)
        gi = ttnn.all_gather(idx2, dim=3, cluster_axis=1, topology=ttnn.Topology.Linear)
        ttnn.deallocate(vals)
        ttnn.deallocate(idx2)
        return gv, gi

    def __call__(self, cand, out=None):
        gv, gi = self.candidates(cand)
        mx = ttnn.max(gv, dim=-1, keepdim=True)
        rel = ttnn.subtract(gv, mx)
        tmp = []
        if TIE_LOW:
            gif = ttnn.typecast(gi, ttnn.float32)  # ids < 2^24: exact
            ids = ttnn.where(ttnn.eqz(rel), gif, 1.0e9)  # ids of the row max's ties, 1e9 elsewhere
            low = ttnn.min(ids, dim=-1, keepdim=True)
            nl = ttnn.ne(ids, low)  # 1 everywhere except at the lowest tied id
            rel2 = ttnn.subtract(rel, ttnn.multiply(nl, 2.0**-20))
            tmp = [gif, ids, low, nl, rel]
            rel = rel2
        relb = ttnn.typecast(rel, ttnn.bfloat16)
        gi_rm = ttnn.to_layout(gi, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.manual_seed(seeds=self.seeds, user_ids=self.uids)
        tok = ttnn.sampling(relb, gi_rm, k=self.k, p=self.p, temp=self.t, output_tensor=out)
        ttnn.plus_one(self.seeds)
        for t in [gv, gi, mx, rel, relb, gi_rm] + tmp:
            ttnn.deallocate(t)
        return tok
