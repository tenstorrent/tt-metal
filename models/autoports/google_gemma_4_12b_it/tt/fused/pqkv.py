"""Prefill q/k/v head post-processing (PQ): one generic_op program that replaces nlp_create_qkv_heads + q/k/v
rms_norm + rotary_embedding_hf on q and k. Reads the fused qkv matmul output [1, 1, S, (NQ + 2 NKV) hd] and writes
q [1, NQ, S, hd], k and v [1, NKV, S, hd] (bf16, the layouts the stock heads op produced):

  q = rope(rms(q_h) * q_norm), k = rope(rms(k_h) * k_norm), v = rms(v_h)

Items (row tile, head slot) are split in consecutive ranges over the grid; a head's rms is local to its core. Norm and
rope stay fp32 in between (the stock chain rounded to bf16 after the norm); the products that involve fp32 values
run on the SFPU (the FPU's source registers keep 19 bits).
"""
import struct

import ttnn

KDIR = "models/autoports/google_gemma_4_12b_it/tt/kernels"
TB = {ttnn.bfloat16: 2048, ttnn.float32: 4096}


def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def weight_tiles(w):
    """[hd] norm weight -> [1, 1, 32, hd] (rows replicated)."""
    return w.reshape(1, 1, 1, -1).expand(1, 1, 32, -1).contiguous()


class PQkv:
    def __init__(self, mesh, eps):
        self.mesh = mesh
        self.eps = eps
        g = mesh.compute_with_storage_grid_size()
        self.cores = [(x, y) for y in range(g.y) for x in range(g.x)]
        self.full = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})

    def __call__(self, qkv, nq, nkv, hd, wq, wk, cos, sin, q, k, v):
        S = qkv.shape[-2]
        RT, DHt = S // 32, hd // 32
        NCT = qkv.shape[-1] // 32
        assert NCT == (nq + 2 * nkv) * DHt and DHt % 4 == 0
        for t in (qkv, wq, wk, cos, sin, q, k, v):
            assert t.dtype == ttnn.bfloat16
        n_items = RT * (nq + 2 * nkv)
        nc = len(self.cores)
        per = -(-n_items // nc)
        bf, f32 = ttnn.bfloat16, ttnn.float32
        ids, cbs = {}, []

        def cb(name, ntiles, df):
            i = len(ids)
            ids[name] = i
            fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=df, page_size=TB[df])
            cbs.append(ttnn.CBDescriptor(total_size=TB[df] * ntiles, core_ranges=self.full, format_descriptors=[fmt]))

        cb("x", 2 * DHt, bf)
        cb("ones", 1, bf)
        cb("sq", DHt, f32)
        cb("rinv", 1, f32)
        cb("xn", DHt, f32)
        cb("wq", DHt, bf)
        cb("wk", DHt, bf)
        cb("cos", DHt, bf)
        cb("sin", DHt, bf)
        cb("out", 2 * DHt, bf)

        ta = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()
        rd_ct = [ids[n] for n in ("x", "ones", "wq", "wk", "cos", "sin")] + [DHt, nq, nkv, NCT]
        rd_ct += ta(qkv) + ta(wq) + ta(wk) + ta(cos) + ta(sin)
        wr_ct = [ids["out"], DHt, nq, nkv, RT] + ta(q) + ta(k) + ta(v)
        cp_ct = [ids[n] for n in ("x", "ones", "sq", "rinv", "xn", "wq", "wk", "cos", "sin", "out")]
        cp_ct += [DHt, nq, nkv, f32_bits(1.0 / hd), f32_bits(self.eps)]

        rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        addrs_rd = [qkv.buffer_address(), wq.buffer_address(), wk.buffer_address()]
        addrs_rd += [cos.buffer_address(), sin.buffer_address()]
        addrs_wr = [q.buffer_address(), k.buffer_address(), v.buffer_address()]
        for c, (xx, yy) in enumerate(self.cores):
            i0 = min(c * per, n_items)
            n = min(per, n_items - i0)
            rd_rt[xx][yy] = [i0, n] + addrs_rd
            wr_rt[xx][yy] = [i0, n] + addrs_wr
            cp_rt[xx][yy] = [i0, n]
        dm = lambda p, n: ttnn.DataMovementConfigDescriptor(processor=p, noc=n)
        cp_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64  # one per circular buffer id of the runtime
        for n in ("rinv", "xn"):
            modes[ids[n]] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cp_cfg.unpack_to_dest_mode = modes
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/pq_reader.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.full,
                compile_time_args=rd_ct,
                runtime_args=rd_rt,
                config=dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/pq_writer.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.full,
                compile_time_args=wr_ct,
                runtime_args=wr_rt,
                config=dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/pq_compute.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.full,
                compile_time_args=cp_ct,
                runtime_args=cp_rt,
                config=cp_cfg,
            ),
        ]
        ttnn.generic_op([qkv, wq, wk, cos, sin, q, k, v], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs))
        return q, k, v
