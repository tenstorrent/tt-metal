"""SEL32 in the served DRAM state (lead, after rc_final's OOM in sel32.select at 02:53Z): the adapter built as the
server builds it, without vLLM: NemoGenerator (B 16, 1M), NemoChonkForCausalLM, the KV pool from the adapter's own
budget (kv_budget: clamped to its floor as served), prefix snapshot pool, warmup_model_prefill, warmup_model_decode
(decode traces), the served mesh (trace region 256 MB, L1_SMALL 24576, worker L1 -64 KB). Then whole prompts of
32768 and 131072 random tokens through gen.model.prefill_row in 8192-token chunks (slot 0, fresh blocks past the
warm-up's), per mode:
  sel32    NEMOCHONK_MQA_SEL32=1, NEMOCHONK_SEL32_FAST=1, row pieces (NEMOCHONK_SEL32_PIECE default)
  bf16     NEMOCHONK_MQA_SEL32=0 (the release default)
  old      SEL32=1, FAST=0, PIECE=0 (rc_final's code: expected to reproduce the OOM at 32K; runs last)
Per chunk: seconds; per prompt the DRAM peak of its last chunk (memwatch.Peak) and the free DRAM before; an
exception is printed and ends that mode. FAIL if sel32 raises, or its peak over the start exceeds 0.8 GiB per chip or
its min largest free block reaches 0.
Run (snapjob, lane all): python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.sel32_served
"""
import os
import sys
import time
import traceback

import torch

os.environ.setdefault("NEMOCHONK_MQA_SEL32", "1")  # the SEL32 weights (i_ww_raw) load at build only when on
# the served warm-up's MQA p0 shapes (warm_p0_shapes to 64K) take ~28 min cold (rc_final: 1712 s) and leave no DRAM
# allocated (scratch cache, freed): skipped here (device jobs <= 15 min); the prompts below compile theirs lazily
os.environ.setdefault("NEMOCHONK_WARM_P0_MAX", "0")

import ttnn

from ..tt import memwatch
from ..tt.common import close_mesh, dram_free_bytes, heartbeat, open_mesh
from ..tt.generator import NemoGenerator
from ..tt.generator_vllm import NemoChonkForCausalLM

MODES = {"sel32": {"NEMOCHONK_MQA_SEL32": "1", "NEMOCHONK_SEL32_FAST": "1"},
         "bf16": {"NEMOCHONK_MQA_SEL32": "0"},
         "old": {"NEMOCHONK_MQA_SEL32": "1", "NEMOCHONK_SEL32_FAST": "0", "NEMOCHONK_SEL32_PIECE": "0"}}
LENS = [int(x) for x in os.environ.get("SEL32S_LENS", "32768,131072").split(",")]
ORDER = os.environ.get("SEL32S_MODES", "sel32,bf16,old").split(",")


def view(mesh):
    v = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    return v.total_bytes_free_per_bank, v.largest_contiguous_bytes_free_per_bank


def main():
    mesh = open_mesh(trace_region_size=268435456)
    fails = []
    try:
        with heartbeat("sel32_served"):
            gen = NemoGenerator(mesh, max_batch=16, max_seq_len=1 << 20, block_size=128)
            ad = NemoChonkForCausalLM(gen)
            n, line = NemoChonkForCausalLM._budget_line(1 << 20, 16)
            print(f"RES {line}", flush=True)
            ad.allocate_kv_cache((n, 1, 128, 256), None, 8)
            ad.warmup_model_prefill()
            ad.warmup_model_decode()
            fr, lg = view(mesh)
            print(f"RES served state: DRAM free {dram_free_bytes(mesh) / 2**30:.3f} GiB per chip (min(free, largest) x "
                  f"banks); per bank free {fr / 2**20:.1f} MB, largest {lg / 2**20:.1f} MB", flush=True)
            base = 66  # the warm-up's blocks are 0 .. 65
            g = torch.Generator().manual_seed(0)
            base_env = {k: os.environ.get(k) for m in MODES.values() for k in m}
            for mode in ORDER:
                for k, v in base_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
                os.environ.update(MODES[mode])
                for L in LENS:
                    ids = torch.randint(1000, 200000, (L,), generator=g)
                    nbk = (L + 127) // 128
                    assert base + nbk <= n, (base, nbk, n)
                    pt = torch.arange(base, base + nbk, dtype=torch.int32)
                    ts = []
                    fr0, lg0 = view(mesh)
                    try:
                        for s in range(0, L, 8192):
                            e = min(L, s + 8192)
                            last = e == L
                            t = time.perf_counter()
                            if last:
                                pk = memwatch.Peak(mesh, f"{mode} L={L} chunk {s}")
                                with pk:  # prints its line at exit
                                    gen.model.prefill_row(ids[:e], s, 0, pt, want_hidden=True)
                                    ttnn.synchronize_device(mesh)
                            else:
                                gen.model.prefill_row(ids[:e], s, 0, pt, want_hidden=False)
                                ttnn.synchronize_device(mesh)
                            ts.append(time.perf_counter() - t)
                        gib = max(0, pk.max_al - pk.start_al) * mesh.dram_grid_size().x / 2**30
                        print(f"RES {mode} L={L}: OK; {sum(ts):.2f} s, chunks {[round(x, 2) for x in ts]}; last chunk peak "
                              f"+{gib:.3f} GiB per chip over its start, min largest free {(pk.min_lg or 0) / 2**20:.1f} MB "
                              f"per bank; before the prompt free {fr0 / 2**20:.1f} MB, largest {lg0 / 2**20:.1f} MB per bank",
                              flush=True)
                        if mode == "sel32" and (gib > 0.8 or not pk.min_lg):
                            fails.append(f"sel32 L={L} peak {gib:.3f} GiB, min largest {pk.min_lg}")
                    except Exception as ex:  # noqa: BLE001 (report, end this mode)
                        print(f"RES {mode} L={L}: RAISED after {len(ts)} chunks: {str(ex).splitlines()[0][:300]}",
                              flush=True)
                        traceback.print_exc(limit=4)
                        if mode == "sel32":
                            fails.append(f"sel32 L={L} raised")
                        break
                    ttnn.synchronize_device(mesh)
    finally:
        close_mesh(mesh)
    print("FAILS", fails, flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
