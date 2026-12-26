"""NoC writes that add into the receiver's L1 (NOC_CMD_L1_ACC_AT_EN): right sums with many senders on one address? Rate?

  tools/djob.sh -t 120 -w 60 -n p_acc -- python models/autoports/tencent_hy4_1_flash/tools/probes/p_acc.py
Every one of 110 cores sends K packets; packet k goes to core (me + 1 + 7 k) % 110, buffer k % 4, on chip 0-3 alike."""
import numpy as np
import torch

import ttnn
from models.autoports.tencent_hy4_1_flash.tools.probes.common import crs, kernel, mesh, noc, read

SRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0), K = get_compile_time_arg_val(1), FMT = get_compile_time_arg_val(2);
    constexpr uint32_t BYTES = get_compile_time_arg_val(3), ACC = get_compile_time_arg_val(4);
    const uint32_t base = get_common_arg_val<uint32_t>(0), me = get_arg_val<uint32_t>(0), at = get_arg_val<uint32_t>(1);
    volatile tt_l1_ptr uint32_t* res = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + 5 * 6144);
    while ((int32_t)(get_timestamp_32b() - at) < 0 && false);
    const uint32_t t0 = get_timestamp_32b();
    while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
    if (ACC) NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_L1_ACC_AT_INSTRN, NOC_AT_INS(NOC_AT_INS_ACC) | NOC_AT_ACC_FORMAT(FMT));
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t d = (me + 1 + 7 * k) % N;
        const uint64_t to = get_noc_addr(get_common_arg_val<uint32_t>(1 + 2 * d), get_common_arg_val<uint32_t>(2 + 2 * d), base + 6144 * (1 + k % 4));
        while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_CTRL, NOC_CMD_CPY | NOC_CMD_WR | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(NOC_UNICAST_WRITE_VC) | NOC_CMD_RESP_MARKED | (ACC ? NOC_CMD_L1_ACC_AT_EN : 0));
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_TARG_ADDR_LO, base);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_LO, (uint32_t)to);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_COORDINATE, (uint32_t)(to >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_AT_LEN_BE, BYTES);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
        noc_nonposted_writes_num_issued[noc_index] += 1;
        noc_nonposted_writes_acked[noc_index] += 1;
    }
    noc_async_write_barrier();
    while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
    NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_L1_ACC_AT_INSTRN, 0);
    res[0] = get_timestamp_32b() - t0;
    res[1] = 0x600d;
}
"""
N, W = 110, 6 * 1536
cores = [(x, y) for y in range(10) for x in range(11)]


def case(m, name, fmt, bytes_, K, acc, x):
    """x [110, values]"""
    raw = np.zeros((N, W), np.uint32)
    if fmt == 0:
        raw[:, : x.shape[1]] = x.astype(np.float32).view(np.uint32)
    else:
        raw[:, : x.shape[1] // 2] = np.ascontiguousarray((x.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)).view(np.uint32)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs(cores), [1, W], ttnn.ShardOrientation.ROW_MAJOR))
    t = ttnn.from_torch(torch.from_numpy(raw.view(np.int32).copy()), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=mc, mesh_mapper=ttnn.ReplicateTensorToMesh(m))
    k = kernel(SRC, cores, rt={c: [i, 0] for i, c in enumerate(cores)}, ct=[N, K, fmt, bytes_, acc], risc=0)
    k.common_runtime_args = [t.buffer_address()] + [v for c in cores for v in noc(m, c)]
    ttnn.generic_op([t, t], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[]))
    ttnn.synchronize_device(m)
    out = [r.numpy().astype(np.uint32).reshape(N, W) for r in read(t)]
    ttnn.deallocate(t)
    want = np.zeros((N, 4, x.shape[1]))
    for s in range(N):
        for q in range(K):
            want[(s + 1 + 7 * q) % N, q % 4] += x[s]
    for c, r in enumerate(out):
        b = np.ascontiguousarray(r[:, 1536 : 5 * 1536]).reshape(N, 4, 1536)
        got = b.view(np.float32) if fmt == 0 else (np.ascontiguousarray(b[:, :, : x.shape[1] // 2]).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        got = got[..., : x.shape[1]].astype(np.float64)
        cyc = r[:, 5 * 1536]
        ok = (r[:, 5 * 1536 + 1] == 0x600D).all()
        rel = np.linalg.norm(got - want) / np.linalg.norm(want)
        if c == 0 or not ok:
            print(f"RES {name} chip {c}: finished {ok}, relative error {rel:.2e}, exact {np.array_equal(got, want)}, additions per address {K // 4 * 1},"
                  f" {K * bytes_ / cyc.max() * 1.35:.1f} GB/s per core out and in ({cyc.max() / K:.0f} cycles per packet)", flush=True)  # fmt: skip


with mesh() as m:
    rng = np.random.default_rng(0)
    ints = rng.integers(-1000, 1000, (N, 1536)).astype(np.float64)
    small = rng.integers(-2, 3, (N, 1536)).astype(np.float64)
    real = rng.standard_normal((N, 1536))
    case(m, "plain write bf16", 2, 3072, 64, 0, small)
    case(m, "add fp32 integers", 0, 6144, 16, 1, ints)
    case(m, "add fp32 reals", 0, 6144, 256, 1, real)
    case(m, "add bf16 small integers", 2, 3072, 16, 1, small)
    case(m, "add bf16 reals", 2, 3072, 64, 1, real)
    case(m, "add bf16 rate", 2, 3072, 1024, 1, small)
