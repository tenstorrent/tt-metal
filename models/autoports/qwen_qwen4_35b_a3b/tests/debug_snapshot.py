#!/usr/bin/env python3
"""Debug: snapshot slot 9 after 256 tokens, restore into slot 7, compare every slot-indexed state tensor."""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tt"))
os.environ.setdefault("QWEN4_WARMUP_LENS", "100")
import generator_vllm as G  # noqa: E402

import ttnn  # noqa: E402


class Cfg:
    vocab_size = G.VOCAB
    num_hidden_layers = G.N_LAYERS


def h(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()


def main():
    base = torch.load("/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/long2304.pt")["tokens"].tolist()
    from tt.fused.common import open_q4_mesh

    mesh = open_q4_mesh(50000000)  # same device params as the served launch
    try:
        ad = G.Qwen4ForCausalLM.initialize_vllm_model(Cfg(), mesh, 32, max_seq_len=8192)
        ad.allocate_kv_cache((1000, 1, 64, 256), None, 40)
        S = ad.state
        A = base[:256]
        pt = torch.arange(1, 129, dtype=torch.int32).reshape(1, 128)
        ad.prefill_forward(torch.tensor([A]), np.array([0]), np.array([256]), pt, None, empty_slots=[9])
        print("store", G._STORE.stats, G._STORE.lengths())
        snap = next(e[2] for e in G._STORE.entries.values() if e[1] == G.prefix_key(A, 256))
        ad.slots.restore(7, snap)
        for li in list(S.gdn_rec)[:3]:
            r = h(S.gdn_rec[li])
            print(
                f"rec L{li}: |s9| {r[9].abs().max():.4f} |s7-s9| {(r[7]-r[9]).abs().max():.3e} "
                f"|snap-s9| {(h(snap['rec'][li])[0]-r[9]).abs().max():.3e}"
            )
        for li in list(S.gdn_conv)[:3]:
            c = h(S.gdn_conv[li])
            print(
                f"conv L{li}: shape {tuple(c.shape)} |s9| {c[:, :, 9].abs().max():.4f} "
                f"|s7-s9| {(c[:, :, 7]-c[:, :, 9]).abs().max():.3e} snap {tuple(snap['conv'][li].shape)} "
                f"|snap-s9| {(h(snap['conv'][li]).reshape(c.shape[0], -1)-c[:, 0, 9]).abs().max():.3e}"
            )
        for li in S.ple_conv:
            c = h(S.ple_conv[li])
            print(f"ple L{li}: |s9| {c[:, :, 9].abs().max():.4f} |s7-s9| {(c[:, :, 7]-c[:, :, 9]).abs().max():.3e}")
        print("ple_ctx", S.ple_ctx.get(9), S.ple_ctx.get(7))
        # caches: A in slot 3 as chunks 0..200 | 200..300 (blocks 260..), A[:256] one-shot in slot 15 (blocks 1700..)
        W = 128

        def ptr(f):
            return torch.arange(f, f + W, dtype=torch.int32).reshape(1, W)

        A3 = base[:300]
        ad.prefill_forward(torch.tensor([A3]), np.array([0]), np.array([200]), ptr(260), None, empty_slots=[3])
        ad.prefill_forward(torch.tensor([A3]), np.array([200]), np.array([300]), ptr(260), None, empty_slots=[3])
        ad.prefill_forward(torch.tensor([A3[:256]]), np.array([0]), np.array([256]), ptr(400), None, empty_slots=[15])
        ad.prefill_forward(torch.tensor([A3[:200]]), np.array([0]), np.array([200]), ptr(140), None, empty_slots=[16])

        for li in S.k:
            line = []
            for name, cache in (("k", S.k[li]), ("v", S.v[li]), ("raw", S.idx_raw[li]), ("comp", S.idx_comp[li])):
                c = h(cache)
                x, y = c[140:144], c[400:404]  # one-shot 200 (slot 16) vs one-shot 256 (slot 15)
                rel = [(x[b] - y[b]).abs().max().item() / (y[b].abs().max().item() + 1e-6) for b in range(4)]
                line.append(name + " " + " ".join(f"{r:.3f}" for r in rel))
            print(f"CACHE200 L{li}: " + " | ".join(line))

        def kl(a, b):
            pa, pb = torch.log_softmax(a.double(), -1), torch.log_softmax(b.double(), -1)
            return float((pa.exp() * (pa - pb)).sum())

        A2 = A3[:256] + base[1000:1050]
        T2 = torch.tensor([A2])
        ref = ad.prefill_forward(T2, np.array([0]), np.array([306]), ptr(450), None, empty_slots=[11])[0, 0]
        res = {}
        for name, first4, slot in (
            ("snap+chunkedKV", 260, 7),
            ("snap+oneshotKV", 400, 8),
            ("slot15+oneshotKV", 400, 15),
        ):
            pt = ptr(first4)
            pt[0, 4:] = torch.arange(520 + 10 * slot, 520 + 10 * slot + W - 4)
            if slot != 15:
                ad.hist[slot] = None
            o = ad.prefill_forward(T2, np.array([256]), np.array([306]), pt, None, empty_slots=[slot])[0, 0]
            print(
                f"CONT {name}: top1 {int(o.argmax())} vs ref {int(ref.argmax())} KL {kl(o, ref):.4f} stats {ad.stats}"
            )
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
