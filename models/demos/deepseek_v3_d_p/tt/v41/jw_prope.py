# jw: in-place partial RoPE on the last rope_dim columns of a [B, H, S, D] bf16 TILE tensor (V41_PARTIAL_ROPE=1):
# replaces slice(nope) + slice(rope) + rotary_embedding_llama (+ neg(sin)) + concat; only the R rope tiles are touched.
import ttnn

KDIR = "ttnn/cpp/ttnn/operations/experimental/jw_mhc/kernels/"
_CORES, _PROGS = {}, {}


def _cores(device):
    k = id(device)
    if k not in _CORES:
        g = device.compute_with_storage_grid_size()
        _CORES[k] = [(x, y) for y in range(g.y) for x in range(g.x)]
    return _CORES[k]


def _program(device, t, cos, sin, tm, neg):
    B, H, S, D = (int(v) for v in t.shape)
    R = int(cos.shape[-1]) // 32
    key = (id(device), B, H, S, D, R, bool(neg), t.buffer_address(), cos.buffer_address(), sin.buffer_address(), tm.buffer_address())
    if key in _PROGS:
        return _PROGS[key]
    if len(_PROGS) > 512:
        _PROGS.clear()
    St, Dt = S // 32, D // 32
    units = B * H * St
    cores = _cores(device)
    nc = min(len(cores), units)
    base, extra = divmod(units, nc)
    used = cores[:nc]
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in used])
    page = 2048

    def cb(idx, n):
        return ttnn.CBDescriptor(total_size=n * page, core_ranges=crs,
                                 format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=page)])

    cbs = [cb(0, 2 * R), cb(1, 2 * R), cb(2, 2 * R), cb(3, 1), cb(24, R), cb(25, R), cb(26, R), cb(16, 2 * R)]
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    u = 0
    for i, (x, y) in enumerate(used):
        n = base + (1 if i < extra else 0)
        rd[x][y] = [t.buffer_address(), cos.buffer_address(), sin.buffer_address(), tm.buffer_address(), u, n, St, Dt, R]
        wr[x][y] = [t.buffer_address(), u, n, Dt, R]
        cp[x][y] = [n]
        u += n
    rd_cta = []
    for z in (t, cos, sin, tm):
        rd_cta += list(ttnn.TensorAccessorArgs(z).get_compile_time_args())
    ccfg = ttnn.ComputeConfigDescriptor()
    ccfg.math_fidelity = ttnn.MathFidelity.HiFi4
    ccfg.math_approx_mode = True
    ccfg.fp32_dest_acc_en = False
    kernels = [
        ttnn.KernelDescriptor(kernel_source=KDIR + "reader_jw_prope.cpp", core_ranges=crs, compile_time_args=rd_cta,
                              runtime_args=rd, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=KDIR + "writer_jw_prope.cpp", core_ranges=crs,
                              compile_time_args=list(ttnn.TensorAccessorArgs(t).get_compile_time_args()), runtime_args=wr,
                              config=ttnn.WriterConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=KDIR + "compute_jw_prope.cpp", core_ranges=crs,
                              compile_time_args=[R, 1 if neg else 0], runtime_args=cp, config=ccfg),
    ]
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    _PROGS[key] = prog
    return prog


def partial_rope_(t, cos, sin, trans_mat, neg=False):
    """In place on t [B, H, S, D] (bf16 TILE, interleaved): the last cos.shape[-1] columns get x*cos +/- (x@T)*sin."""
    ttnn.generic_op([t, cos, sin, trans_mat], _program(t.device(), t, cos, sin, trans_mat, neg))
    return t
