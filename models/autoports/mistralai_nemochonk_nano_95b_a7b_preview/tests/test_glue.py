"""Device test of the prefill glue: dense-FFN sublayer of block 0 (read+norm, FFN, all-reduce, write) and the
embedding + LM head, against torch fp32 with the checkpoint's weights (ARCH.md §1, §4).

  python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.test_glue
"""
import time

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.common import (
    all_reduce,
    close_mesh,
    open_mesh,
    replicate,
    to_torch_chip,
    to_torch_concat,
)
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.glue import (
    DenseFFN,
    Embedding,
    LMHead,
    Streams,
    norm_weight,
    read_factors,
    write_factors,
)


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + ckpt.EPS) * w


def main():
    torch.manual_seed(0)
    T = 64
    blk = ckpt.blocks()[0]
    p = f"layers.{blk.ffn_sub}."
    f = read_factors(p + "ffn_connection.reader.read_logit")
    wfac = write_factors(p + "ffn_connection.")
    nw = ckpt.vec(p + "ffn_norm.weight")
    w1, w2 = ckpt.linear(p + "ffn.ffn.w1"), ckpt.linear(p + "ffn.ffn.w2")
    X = [torch.randn(T, ckpt.D) * 0.5 for _ in range(3)]
    # torch fp32
    a = sum(fs * x for fs, x in zip(f, X))
    g = rms(a, nw)
    hh = g @ w1.t()
    act = torch.relu(16 * torch.tanh(hh / 16)) ** 2
    z = act @ w2.t()
    Xr = [x * wfac.ret[s] + z * wfac.wr[s] for s, x in enumerate(X)]

    mesh = open_mesh()
    try:
        ffn = DenseFFN(mesh, blk)
        nwt = norm_weight(mesh, p + "ffn_norm.weight")
        st = Streams([replicate(mesh, x.reshape(1, 1, T, -1), dtype=ttnn.float32) for x in X])
        gt = st.read(f, nwt)
        print("g pcc", pcc(to_torch_chip(gt).reshape(T, -1), g))
        zt = all_reduce(ffn(gt))
        zz = to_torch_chip(zt).reshape(T, -1)
        print("z pcc", pcc(zz, z), "max err", (zz - z).abs().max().item(), "ref max", z.abs().max().item())
        st.write(wfac, zt)
        for s in range(3):
            xs = to_torch_chip(st.xs[s]).reshape(T, -1)
            print(f"X{s} pcc", pcc(xs, Xr[s]), "max err", (xs - Xr[s]).abs().max().item())
        # embedding + LM head on the embedded streams
        ids = torch.randint(0, ckpt.VOCAB, (1, T))
        emb = Embedding(mesh)
        idt = ttnn.from_torch(ids.int(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                              mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        e = emb(idt)
        ref_e = ckpt.raw("tok_embeddings.weight")[ids[0]].float()
        print("emb exact", torch.equal(to_torch_chip(e).reshape(T, -1), ref_e))
        head = LMHead(mesh)
        st2 = Streams.from_embedding(e)
        t0 = time.time()
        lg = head(st2)
        lg_t = to_torch_concat(lg, dim=-1).reshape(T, -1)
        rf = read_factors("wide_residual_readout.read_logit")
        o = rms(sum(rf) * ref_e, ckpt.vec("norm.weight"))
        ref_lg = o @ ckpt.raw("output.weight").float().t()
        print("logits pcc", pcc(lg_t, ref_lg), "top1 agree", (lg_t.argmax(-1) == ref_lg.argmax(-1)).float().mean().item(),
              f"{time.time()-t0:.2f}s")
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
