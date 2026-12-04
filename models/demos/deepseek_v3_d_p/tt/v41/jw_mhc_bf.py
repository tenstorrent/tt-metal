# jw: fused mHC weighted sums, bf16 streams read directly (V41_MHC_FUSED_MIX=1 -> mix, V41_MHC_FUSED_COLLAPSE=1 -> collapse).
#   mix:      out_k = sum_{j<4} comb[j,k] * X_j + post[k] * y     (k = 0..3)
#   collapse: out   = sum_{j<4} pre[j] * X_j
# fp32 SFPU math in DEST, bf16 out. One tiny matmul expands the per-row weights into column-broadcast fp32 tiles,
# then ONE generic_op program (reader / SFPU compute / writer) does the whole site.
import torch
import ttnn
from models.demos.deepseek_v3_d_p.tt.v4 import mhc_math as M

KDIR = "ttnn/cpp/ttnn/operations/experimental/jw_mhc/kernels/"
HC = M.HC
TILE_FP32 = 4096
TILE_BF16 = 2048


def mix_expand() -> torch.Tensor:
    """[1,1,64,20*32]: rows = concat(comb_row, post_row); tile t = k*5+j is the column broadcast of its weight."""
    E = torch.zeros(1, 1, 2 * M.ROW, HC * (HC + 1) * 32)
    for k in range(HC):
        for j in range(HC + 1):
            src = M.comb_index(j, k) if j < HC else M.ROW + M.POST0 + k
            t = k * (HC + 1) + j
            E[0, 0, src, t * 32 : (t + 1) * 32] = 1.0
    return E


def collapse_expand() -> torch.Tensor:
    """[1,1,32,4*32]: rows = pre_row; tile j is the column broadcast of pre[j]."""
    E = torch.zeros(1, 1, M.ROW, HC * 32)
    for j in range(HC):
        E[0, 0, M.PRE0 + j, j * 32 : (j + 1) * 32] = 1.0
    return E


_CORES = {}
_PROGS = {}


def _cores(device):
    key = id(device)
    if key not in _CORES:
        g = device.compute_with_storage_grid_size()
        _CORES[key] = [(x, y) for y in range(g.y) for x in range(g.x)]
    return _CORES[key]


def bf_program(device, xs, Wexp, outs):
    """xs: 4 (collapse) or 5 (mix: streams + y) bf16 [1,1,S,D] tensors; Wexp [1,1,S,NW*32] fp32; outs: 4 or 1."""
    nout, nj = len(outs), len(xs)
    key = (id(device), str(Wexp.dtype), nout, nj, tuple(int(v) for v in xs[0].shape), tuple(x.buffer_address() for x in xs),
           Wexp.buffer_address(), tuple(o.buffer_address() for o in outs))
    if key in _PROGS:
        return _PROGS[key]
    if len(_PROGS) >= 256:
        _PROGS.clear()
    nw = nout * nj
    S, D = int(xs[0].shape[2]), int(xs[0].shape[3])
    Ht, Wt = S // 32, D // 32
    units = Ht * Wt
    cores = _cores(device)
    ncore = min(len(cores), units)
    base, extra = divmod(units, ncore)
    used = cores[:ncore]
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, yy), ttnn.CoreCoord(x, yy)) for x, yy in used])

    def cb(idx, fmt, page, n):
        return ttnn.CBDescriptor(
            total_size=n * page,
            core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
        )

    cbs = [cb(0, ttnn.bfloat16, TILE_BF16, 2 * nj), cb(2, Wexp.dtype, TILE_FP32 if Wexp.dtype == ttnn.float32 else TILE_BF16, nw), cb(16, outs[0].dtype, TILE_BF16, 2 * nout)]
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    xa = [x.buffer_address() for x in xs] + [xs[0].buffer_address()] * (5 - nj)
    oa = [o.buffer_address() for o in outs]
    oa = oa + [oa[0]] * (4 - nout)
    u = 0
    for i, (x, yy) in enumerate(used):
        n = base + (1 if i < extra else 0)
        rd[x][yy] = xa + [Wexp.buffer_address(), u, n, Wt, nj, nw]
        wr[x][yy] = [nout] + oa + [u, n]
        cp[x][yy] = [u, n, Wt]
        u += n
    xs5 = list(xs) + [xs[0]] * (5 - nj)
    rd_cta = []
    for t in xs5 + [Wexp]:
        rd_cta += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    wr_cta = ttnn.TensorAccessorArgs(outs[0]).get_compile_time_args()
    ccfg = ttnn.ComputeConfigDescriptor()
    ccfg.fp32_dest_acc_en = True
    ccfg.dst_full_sync_en = True  # 8 fp32 dst slots: all 5 products live at once
    ccfg.math_fidelity = ttnn.MathFidelity.HiFi4
    kernels = [
        ttnn.KernelDescriptor(kernel_source=KDIR + "reader_jw_mhc_bf.cpp", core_ranges=crs, compile_time_args=rd_cta,
                              runtime_args=rd, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=KDIR + "writer_jw_mhc_wsum.cpp", core_ranges=crs, compile_time_args=wr_cta,
                              runtime_args=wr, config=ttnn.WriterConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=KDIR + "compute_jw_mhc_bf.cpp", core_ranges=crs,
                              compile_time_args=[nout, nj], runtime_args=cp, config=ccfg),
    ]
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    _PROGS[key] = prog
    return prog


def fused_wsum_bf(device, xs, rows, E, nout, out_dtype, out_mem, mm_cfg, w_mem=None, w_dtype=None):
    """xs: [streams..., (y)] bf16; rows [1,1,S,*] fp32 weight row(s); E its expand const."""
    Wexp = ttnn.matmul(
        rows, E, dtype=ttnn.float32, memory_config=w_mem or ttnn.L1_MEMORY_CONFIG, compute_kernel_config=mm_cfg
    )
    if w_dtype is not None and w_dtype != ttnn.float32:
        Wexp = ttnn.typecast(Wexp, w_dtype)
    S, D = int(xs[0].shape[2]), int(xs[0].shape[3])
    outs = [
        ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, S, D]), out_dtype, ttnn.TILE_LAYOUT, device, out_mem)
        for _ in range(nout)
    ]
    ttnn.generic_op(list(xs) + [Wexp] + outs, bf_program(device, xs, Wexp, outs))
    ttnn.deallocate(Wexp)
    return outs
