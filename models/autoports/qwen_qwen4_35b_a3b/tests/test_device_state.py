# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""DeviceState allocation + load_prefilled (tt/device_state.py), read back and compared with the goldens' cache_after_prefill.
  tools/devjob.sh dstate 1200 python models/autoports/qwen_qwen4_35b_a3b/tests/test_device_state.py [--full]
Small case: B = 4, max_ctx 512, layers 0..7, P200 golden in slots 0 and 2 (slots 1, 3 stay zero / inactive).
--full: B = 32, max_ctx 4096, all 40 layers, P3000 golden in all 32 slots (allocation + load time, spot checks)."""

import argparse
import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import DeviceState, chip_channels
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.head_stage import S_CTX0, S_CTX1, S_POS, S_TOK
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

G200 = "/home/ubuntu/bringup/ref/goldens/decode_P200_T8"
G3000 = "/home/ubuntu/bringup/ref/goldens/decode_P3000_T8"


def check(st, gold, slots, layers, nchips=4, loaded=None):
    bad = 0
    loaded = slots if loaded is None else loaded
    P = int(__import__("json").load(open(f"{gold}/index.json"))["P"])
    ids = __import__("json").load(open(f"{gold}/index.json"))["token_ids"]
    for L in layers:
        cache = torch.load(f"{gold}/cache_after_prefill/layer_{L:02d}.pt")
        for c in range(nchips):
            if L in st.gdn:
                conv, S = st.read_gdn(L, c)
                gc = cache["gdn.conv_state"][chip_channels(c), 1:4]
                gs = cache["gdn.rec_state"][8 * c : 8 * c + 8]
                for u in range(st.B):
                    ex_c, ex_s = (gc, gs) if u in loaded else (torch.zeros_like(gc), torch.zeros_like(gs))
                    if not (torch.equal(conv[u], ex_c) and torch.equal(S[u], ex_s)):
                        print(f"  GDN L{L} chip {c} slot {u}: MISMATCH")
                        bad += 1
            else:
                kv = st.read_qsa(L, "kv")[c].float().reshape(-1, 4, 512)
                kc = st.read_qsa(L, "kc")[c].float()
                tail = st.read_qsa(L, "tail")[c].float().reshape(32, 4, 128)
                kvh = c // 2
                for u in slots:
                    t = torch.arange(P)
                    page = st.bt[u, t // 128].long() * 32 + (t % 128) // 4
                    exp = torch.cat([cache["qsa.k"][kvh], cache["qsa.v"][kvh]], -1).bfloat16().float()
                    if not torch.equal(kv[page, t % 4], exp):
                        print(
                            f"  QSA L{L} chip {c} slot {u}: kv MISMATCH max {float((kv[page, t % 4] - exp).abs().max())}"
                        )
                        bad += 1
                    g = torch.arange(P // 4)
                    ek = cache["qsa.idx_ckeys"].bfloat16().float()
                    if not torch.equal(kc[st.bt[u, g // 32].long() * 32 + g % 32], ek):
                        print(f"  QSA L{L} chip {c} slot {u}: kc MISMATCH")
                        bad += 1
                    r = cache["qsa.idx_tail_raw"].shape[0]
                    if r and not torch.equal(tail[u, :r], cache["qsa.idx_tail_raw"]):
                        print(f"  QSA L{L} chip {c} slot {u}: tail MISMATCH")
                        bad += 1
    pos = ttnn.to_torch(ttnn.get_device_tensors(st.shared_pos)[0]).reshape(-1)
    exp = [P if u in loaded else -1 for u in range(32)]
    if pos.tolist() != exp:
        print("  pos MISMATCH", pos.tolist()[:8])
        bad += 1
    rows = st.decode.get(0)
    for u in slots:
        if (int(rows[u, S_TOK]), int(rows[u, S_POS]), int(rows[u, S_CTX0]), int(rows[u, S_CTX1])) != (
                ids[P], P, ids[P - 2], ids[P - 1]):  # fmt: skip
            print(f"  decode row slot {u} MISMATCH {rows[u].tolist()}")
            bad += 1
    return bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true")
    a = p.parse_args()
    mesh = open_mesh()
    bad = 0
    try:
        t = time.time()
        st = DeviceState(mesh, B=4, max_ctx=512, layers=range(8))
        print(f"small alloc {time.time() - t:.2f}s, per chip bytes {st.device_bytes_per_chip()}", flush=True)
        t = time.time()
        st.load_prefilled(G200, [0, 2])
        print(f"small load_prefilled {time.time() - t:.2f}s", flush=True)
        bad += check(st, G200, [0, 2], [0, 1, 2, 3, 4, 7])
        print("small:", "PASS" if bad == 0 else f"FAIL {bad}", flush=True)
        # a second load replaces the first (slots 1, 3 now)
        st.load_prefilled(G200, [1, 3])
        bad += check(st, G200, [1, 3], [0, 3])
        del st
        if a.full:
            t = time.time()
            st = DeviceState(mesh, B=32, max_ctx=4096)
            print(f"full alloc {time.time() - t:.2f}s (alloc_s {st.alloc_s:.2f}) per chip bytes "
                  f"{ {k: round(v / 1e6) for k, v in st.device_bytes_per_chip().items()} } MB, blocks {st.num_blocks}",
                  flush=True)  # fmt: skip
            t = time.time()
            st.load_prefilled(G3000, list(range(32)))
            print(f"full load_prefilled P3000 x 32 slots: {time.time() - t:.1f}s", flush=True)
            bad += check(st, G3000, list(range(0, 32, 9)), [0, 1, 3, 39], nchips=4, loaded=list(range(32)))
    finally:
        close_mesh(mesh)
    print("RESULT", "PASS" if bad == 0 else f"FAIL ({bad})")


if __name__ == "__main__":
    main()
