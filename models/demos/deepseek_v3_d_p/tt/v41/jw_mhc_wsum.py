# jw: fused mHC weighted sums (V41_MHC_FUSED_MIX=1 -> mix, V41_MHC_FUSED_COLLAPSE=1 -> collapse).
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


def _cores(device):
    key = id(device)
    if key not in _CORES:
        g = device.compute_with_storage_grid_size()
        _CORES[key] = [(x, y) for y in range(g.y) for x in range(g.x)]
    return _CORES[key]


def wsum_program(device, Xf, y, Wexp, outs):
    nout, has_y = len(outs), int(y is not None)
    nw = nout * (HC + has_y)
    S, D = int(Xf.shape[2]), int(Xf.shape[3])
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

    cbs = [cb(0, ttnn.float32, TILE_FP32, 2 * HC), cb(2, ttnn.float32, TILE_FP32, nw), cb(16, outs[0].dtype, TILE_BF16, 2 * nout)]
    if has_y:
        cbs.append(cb(1, ttnn.bfloat16, TILE_BF16, 2))
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    oaddr = [o.buffer_address() for o in outs]
    oaddr = oaddr + [oaddr[0]] * (4 - nout)
    y_addr = y.buffer_address() if has_y else 0
    u = 0
    for i, (x, yy) in enumerate(used):
        n = base + (1 if i < extra else 0)
        rd[x][yy] = [Xf.buffer_address(), y_addr, Wexp.buffer_address(), u, n, Wt, Ht * Wt, nw, has_y]
        wr[x][yy] = [nout] + oaddr + [u, n]
        cp[x][yy] = [u, n, Wt]
        u += n
    rd_cta = (
        ttnn.TensorAccessorArgs(Xf).get_compile_time_args()
        + ttnn.TensorAccessorArgs(y if has_y else Xf).get_compile_time_args()
        + ttnn.TensorAccessorArgs(Wexp).get_compile_time_args()
    )
    wr_cta = ttnn.TensorAccessorArgs(outs[0]).get_compile_time_args()
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
    modes[2] = ttnn.UnpackToDestMode.UnpackToDestFp32
    ccfg = ttnn.ComputeConfigDescriptor()
    ccfg.fp32_dest_acc_en = True
    ccfg.math_fidelity = ttnn.MathFidelity.HiFi4
    ccfg.unpack_to_dest_mode = modes
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=KDIR + "reader_jw_mhc_wsum.cpp",
            core_ranges=crs,
            compile_time_args=rd_cta,
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=KDIR + "writer_jw_mhc_wsum.cpp",
            core_ranges=crs,
            compile_time_args=wr_cta,
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=KDIR + "compute_jw_mhc_wsum.cpp",
            core_ranges=crs,
            compile_time_args=[nout, has_y],
            runtime_args=cp,
            config=ccfg,
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def fused_wsum(device, Xf, y, rows, E, nout, out_dtype, out_mem, mm_cfg, w_mem=None):
    """Xf [1,4,S,D] fp32 (bf16-valued), y [1,1,S,D] bf16 or None, rows [1,1,S,*] fp32 weight row(s), E its expand const."""
    Wexp = ttnn.matmul(
        rows, E, dtype=ttnn.float32, memory_config=w_mem or ttnn.L1_MEMORY_CONFIG, compute_kernel_config=mm_cfg
    )
    S, D = int(Xf.shape[2]), int(Xf.shape[3])
    outs = [
        ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, S, D]), out_dtype, ttnn.TILE_LAYOUT, device, out_mem)
        for _ in range(nout)
    ]
    ttnn.generic_op([Xf] + ([y] if y is not None else []) + [Wexp] + outs, wsum_program(device, Xf, y, Wexp, outs))
    ttnn.deallocate(Wexp)
    return outs
