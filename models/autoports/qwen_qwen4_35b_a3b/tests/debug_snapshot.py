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
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2))
    try:
        ad = G.Qwen4ForCausalLM.initialize_vllm_model(Cfg(), mesh, 32, max_seq_len=8192)
        ad.allocate_kv_cache((600, 1, 64, 256), None, 40)
        S = ad.state
        A = base[:256]
        pt = torch.arange(1, 129, dtype=torch.int32).reshape(1, 128)
        ad.prefill_forward(torch.tensor([A]), np.array([0]), np.array([256]), pt, None, empty_slots=[9])
        print("store", G._STORE.stats, G._STORE.lengths())
        snap = G._STORE.get(G.prefix_key(A, 256))[1]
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
        for li in list(S.k)[:2]:
            for name, cache in (
                ("k", S.k[li]),
                ("v", S.v[li]),
                ("idx_raw", S.idx_raw[li]),
                ("idx_comp", S.idx_comp[li]),
            ):
                c = h(cache)
                for b in range(4):
                    x, y, z = c[260 + b], c[400 + b], c[140 + b]
                    rows = (x - y).abs().amax(-1).reshape(-1)
                    bad = torch.nonzero(rows > 0.05 * (y.abs().max() + 1e-6)).reshape(-1).tolist()
                    print(
                        f"L{li} {name} block {b}: |chunked-oneshot256| {(x-y).abs().max():.3e} "
                        f"|oneshot200-oneshot256| {(z-y).abs().max():.3e} scale {y.abs().max():.3f} bad rows {bad[:12]}"
                    )
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
