# Micro-bench of the bfp8 conditioning loop on one core (cycles via the RISC wall clock).
#   scripts/run_safe_pytest.sh ttnn/ttnn/operations/g6_to_layout/perf_experiments/bfp8_condition_dm_fast/micro/test_micro.py -s
import random
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import ttnn

HERE = Path(__file__).resolve().parent
WORDS = 512
SOLO = [
    "base_rows",
    "base_flat",
    "or16",
    "or32",
    "loads16",
    "base_rows_cache",
    "or16_cache",
    "loads16_cache",
    "or32_cache",
    "or8",
    "or8_cache",
    "asm8",
    "asm16",
    "pipe8",
    "loads_asm8",
    "asm8_cache",
    "asm16_cache",
    "pipe8_cache",
    "loads_asm8_cache",
    "asm4",
    "orb8",
    "orb16",
    "orb8_cache",
    "orb16_cache",
    "base_flat_cache",
    "s8d1",
    "s8d2",
    "s16d1",
    "s16d2",
    "s8d1_cache",
    "s16d1_cache",
    "s16d2_cache",
    "b4_cache",
    "b12_cache",
    "b16_cache",
    "b16",
]
CONC = ["base_flat_cache", "b16_cache", "base_flat"]
NROWS = len(SOLO) + len(CONC) + 1


def condition_ref(words):
    w = words.to(torch.int64) & 0xFFFFFFFF
    s = ((w & 0x007F007F) + 0x00010001) & 0x00800080
    return (w ^ (s >> 7)) & 0xFFFFFFFF


def make_data(kind):
    g = torch.Generator().manual_seed(460)
    if kind == "group_scales":
        base = torch.randn(32, 32, generator=g)
        k = torch.randint(-8, 9, (32, 2), generator=torch.Generator().manual_seed(461))
        bf = (base * torch.pow(2.0, k).repeat_interleave(16, dim=-1)).to(torch.bfloat16)
    else:  # dense all-ones mantissas: every 4th datum
        bf = torch.randn(32, 32, generator=g).to(torch.bfloat16)
        v = bf.view(torch.int16)
        v[:, ::4] = v[:, ::4] | 0x007F
    halves = bf.reshape(-1).view(torch.int16).to(torch.int64) & 0xFFFF
    return (halves[0::2] | (halves[1::2] << 16)).to(torch.int64)


@pytest.mark.parametrize("kind", ["group_scales", "dense"])
def test_micro(device, kind):
    words = make_data(kind)
    as_i32 = ((words + 2**31) % 2**32 - 2**31).to(torch.int32)
    inp = ttnn.from_torch(
        as_i32.view(1, 1, 1, WORDS),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out = ttnn.from_torch(
        torch.zeros(1, 1, NROWS, WORDS, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])

    def cb(i, size):
        return ttnn.CBDescriptor(
            total_size=size,
            core_ranges=core,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=size)],
        )

    ct = ttnn.TensorAccessorArgs(inp).get_compile_time_args() + ttnn.TensorAccessorArgs(out).get_compile_time_args()
    rt = ttnn.RuntimeArgs()
    nonce = random.randrange(1, 1 << 20) << 8
    rt[0][0] = [inp.buffer_address(), out.buffer_address(), nonce]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(HERE / "micro_nc.cpp"),
            core_ranges=core,
            compile_time_args=ct,
            runtime_args=rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(HERE / "micro_br.cpp"),
            core_ranges=core,
            compile_time_args=ct,
            runtime_args=rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb(0, 2048), cb(1, 2048), cb(2, 64)])
    ttnn.generic_op([inp, out], desc)
    res = ttnn.to_torch(out).to(torch.int64) & 0xFFFFFFFF
    ref = condition_ref(words)
    t = res[0, 0, NROWS - 1]
    print(f"\nMICRO kind={kind} changed_words={(ref != words).sum().item()}")
    for i, name in enumerate(SOLO):
        row = res[0, 0, i]
        ok = "-" if "loads" in name else ("OK" if torch.equal(row, ref) else "MISMATCH")
        print(
            f"MICRO solo {name:16s} cyc={t[i].item():6d} pass2={t[48 + i].item():6d} "
            f"cyc/word={t[i].item() / WORDS:5.2f} {ok}"
        )
    for j, name in enumerate(CONC):
        row = res[0, 0, len(SOLO) + j]
        ok = "OK" if torch.equal(row, ref) else "MISMATCH"
        print(
            f"MICRO conc {name:16s} NC={t[96 + j].item():6d} BR={t[128 + j].item():6d} "
            f"solo_half={t[112 + j].item():6d} {ok}"
        )
    for i, name in enumerate(SOLO):
        if "loads" not in name:
            assert torch.equal(res[0, 0, i], ref), name
    for j, name in enumerate(CONC):
        assert torch.equal(res[0, 0, len(SOLO) + j], ref), name
