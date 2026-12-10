# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill runtime (the common-runner plug-in), single rank, layers 0..N-1, from token ids.

TtM4PrefillRuntime.compile() then T/C chunks of user 1 (with junk user 0 chunks interleaved) through
make_chunk_input / prefill_chunk. The runtime's taps give every layer's pre-FFN and output for every chunk of user 1;
the caches are read back per layer.

Gate (PCC >= 0.99), teacher-forced per layer: layer l's reference is m4ref's layer l run on the DEVICE's own input to
that layer (the embedding for L0, the device's L(l-1) output otherwise, and the device's pre-FFN of the lookahead
source). That isolates each layer's own error from the drift it inherits. Synthetic random stacks amplify small
differences, so the end-to-end comparison against the pure reference stack (embed + forward_layers) is reported, not
gated. Each layer also reports its attention-branch PCC (pre-FFN minus the layer input). The embeddings are small
(row norm ~1), so the residual doesn't hide that branch the way it does in the layer tests. Routed experts are
bf4-quantized in the reference (the M4 gate decision). The layer-completion sink is checked for global layer ids and
order.

`split` = s runs the layers as two pipeline ranks in one process: [0, s) (first rank, not last) and [s, N) (not first,
last), the first's D2D payload ([1, planes, cl, H], hidden + lookahead pre-FFN planes) fed straight into the second.
s=1 exercises a 2-plane boundary, s=3 a 3-plane one.
"""

import functools

import os

import pytest
import torch
from loguru import logger

import ttnn
from m4ref import M4Config, M4Reference
from models.common.utility_functions import comp_pcc, is_blackhole
from models.demos.deepseek_v3_d_p.reference.deepseek_v3_config import DeepSeekV3Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import moe_fabric_payload, torus_y_device_params
from models.demos.minimax_m4.tt.expert_bank import BankedSyntheticM4Weights
from models.demos.minimax_m4.tt.runtime import (M4RuntimeConfig, TtM4PrefillRuntime, activation_planes,
                                                allocate_runtime_caches)
from models.demos.minimax_m4.tt.weights import index_perm, latent_perm

SEED, USERS = 51, 2


def _pcc(name, ref, got, bar=0.99):
    ref, got = ref.float(), got.float()
    ok, pcc = comp_pcc(ref, got, bar)
    rel = ((got - ref).norm() / ref.norm().clamp_min(1e-30)).item()
    logger.info(f"{name}: PCC {pcc:.6f} rel_L2 {rel:.5f} (bar PCC {bar})")
    return ok, pcc


class _Sink:
    def __init__(self):
        self.calls = []

    def layers_completed(self, lo, hi, slot, start, end):
        self.calls.append((lo, hi, slot, start, end))


@functools.lru_cache(maxsize=2)
def _reference(num_layers: int, total: int, quant: str):
    cfg = M4Config.load()
    layers = range(num_layers)
    wq = BankedSyntheticM4Weights(cfg, seed=SEED, layers=list(layers), quant=None if quant == "none" else quant)
    tokens = torch.randint(0, cfg.vocab, (total,), generator=torch.Generator().manual_seed(87))
    m = M4Reference(cfg, wq)
    return tokens, m.forward_layers(m.embed(tokens), layers)[1]


@pytest.mark.parametrize("split", [None, 1, 3], ids=["1rank", "split1", "split3"])
@pytest.mark.parametrize("num_layers", [int(os.getenv("M4_RT_LAYERS", "6"))], ids=lambda n: f"L0-{n - 1}")
@pytest.mark.parametrize("total, chunk", [(4096, 2048)], ids=["T4096-C2048"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 1),
            torus_y_device_params(fabric_payload_size=moe_fabric_payload(DeepSeekV3Config)),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 1), topology="ring"),
            id="torus-y-8x1",
        )
    ],
    indirect=True,
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(7200)
def test_m4_runtime(mesh_device, device_params, num_layers, total, chunk, split):
    cfg = M4Config.load()
    layers = range(num_layers)
    logger.info(f"layers {list(layers)}: moe {[l for l in layers if cfg.is_moe(l)]}")
    w = BankedSyntheticM4Weights(cfg, seed=SEED, layers=list(layers))
    quant = os.getenv("M4_REF_EXPERT_QUANT", "bf4")
    tokens, ref = _reference(num_layers, total, quant)
    junk = torch.randint(0, cfg.vocab, (total,), generator=torch.Generator().manual_seed(3))
    logger.info(f"reference L0-{num_layers - 1} T={total} ready (routed experts: {quant})")

    sp = mesh_device.shape[0]
    # Bank-aligned slots: pooled-key rows per chip (max_seq / 32) must be a multiple of 32 tokens x 8 DRAM banks.
    max_seq = -(-total // 8192) * 8192
    links = int(os.getenv("M4_NUM_LINKS", "1"))
    bounds = [0, num_layers] if split is None else [0, split, num_layers]
    rts, cache_of = [], []
    for r, (a, b) in enumerate(zip(bounds, bounds[1:])):
        rc = M4RuntimeConfig(num_layers=b - a, first_layer_idx=a, is_first_rank=r == 0, is_last_rank=b == num_layers,
                             chunk_size=chunk, max_seq_len=max_seq, num_users=USERS,
                             mesh_shape=tuple(mesh_device.shape), num_links=links)
        rt = TtM4PrefillRuntime(mesh_device, cfg, w, rc, weight_cache_path=os.getenv("M4_WEIGHT_CACHE"))
        rts.append(rt)
        cache_of.append(allocate_runtime_caches(mesh_device, cfg, rc))
    for prev, nxt in zip(rts, rts[1:]):
        assert prev.out_planes == nxt.in_planes == activation_planes(nxt.config.first_layer_idx, cfg.lookahead)
        logger.info(f"boundary before L{nxt.config.first_layer_idx}: {nxt.in_planes} planes")

    def run(user, data, s, e):
        x = rts[0].make_chunk_input(data[s:e].tolist(), s)
        for rt, kv in zip(rts, cache_of):
            x = rt.prefill_chunk(x, kv, slot_id=user, actual_start=s, actual_end=e)
            if not rt.config.is_last_rank:
                assert x.shape[1] == rt.out_planes, f"payload planes {x.shape[1]} != {rt.out_planes}"

    if split is None:
        rts[0].compile(cache_of[0])
    else:  # a later rank's compile() would warm on zero planes; warm the pipeline as it runs (slot 0, rewritten below)
        for s0 in [0, chunk]:
            run(0, junk, s0, s0 + chunk)
    sink = _Sink()
    for rt in rts:
        rt.set_layer_completion_sink(sink)
        rt.taps = {}
    rows = lambda t: ttnn.to_torch(t, mesh_composer=ttnn.ConcatMesh2dToTensor(  # noqa: E731
        mesh_device, mesh_device.shape, dims=(0, 1))).reshape(-1, t.shape[-1])
    dev_pre = {l: [] for l in layers}
    dev_out = {l: [] for l in layers}
    for k in range(total // chunk):
        s, e = k * chunk, (k + 1) * chunk
        for user, data in ((0, junk), (1, tokens)):
            run(user, data, s, e)
            if user == 1:  # chip c holds rows c*cl .. c*cl+cl-1 of a chunk-aligned chunk: the concat is natural order
                for rt in rts:
                    for l, (p, o) in rt.taps.items():
                        dev_pre[l].append(rows(p).bfloat16())
                        dev_out[l].append(rows(o).bfloat16())
        logger.info(f"chunk {k} [{s}, {e}) done")
    ttnn.synchronize_device(mesh_device)
    dev_pre = {l: torch.cat(v) for l, v in dev_pre.items()}
    dev_out = {l: torch.cat(v) for l, v in dev_out.items()}

    want = [(l, l + 1, u, k * chunk, (k + 1) * chunk) for k in range(total // chunk) for u in (0, 1) for l in layers]
    assert sink.calls == want, f"sink calls {sink.calls[:8]}... != {want[:8]}..."

    inv = torch.argsort(latent_perm(cfg.head_dim, cfg.rotary_dim))
    ip = index_perm(cfg.idx_dim, cfg.idx_rotary_dim)
    tf_model = M4Reference(cfg, BankedSyntheticM4Weights(cfg, seed=SEED, layers=list(layers),
                                                        quant=None if quant == "none" else quant))
    emb = tf_model.embed(tokens).bfloat16()
    bad = {}
    for l in layers:
        r = max(j for j in range(len(rts)) if bounds[j] <= l)
        lat, keys = rts[r].read_layer_cache(cache_of[r], 1, l - bounds[r], total)
        x_in = emb if l == 0 else dev_out[l - 1]
        q_src = cfg.query_source(l)
        tf = tf_model.layer(l, x_in, None if q_src == l else dev_pre[q_src])  # teacher-forced on the device's input
        logger.info(f"--- L{l} ({'moe' if cfg.is_moe(l) else 'dense'}): teacher-forced (gated)")
        checks = {
            "latent": _pcc(f"L{l} latent cache", tf.kv_rows, lat[:, inv]),
            "keys": _pcc(f"L{l} key cache", tf.index_keys[:, ip], keys),
            "pre_ffn": _pcc(f"L{l} pre-FFN", tf.pre_ffn, dev_pre[l]),
            "out": _pcc(f"L{l} output", tf.out, dev_out[l]),
        }
        _pcc(f"L{l} attention branch (pre-FFN - input; reported)", tf.pre_ffn.float() - x_in.float(),
             dev_pre[l].float() - x_in.float())
        agree = sum(set(a.tolist()) - {-1} == set(b.tolist()) - {-1} for a, b in zip(tf.block_ids, ref[l].block_ids))
        logger.info(f"L{l} drift vs pure reference (reported): selection same-set tokens tf-vs-pure {agree / total:.3f}")
        _pcc(f"L{l} output vs pure reference stack (reported)", ref[l].out, dev_out[l])
        bad.update({f"L{l}.{k}": v[1] for k, v in checks.items() if not v[0]})
        if l == 0:  # attribution: how much of the attention-branch error is E4M3 rounding (device RNE, m4ref truncates)?
            import m4ref.model as mm

            trunc = mm.e4m3_truncate
            mm.e4m3_truncate = lambda t: t.to(torch.float8_e4m3fn).float()  # noqa: E731  round-to-nearest
            try:
                rne = tf_model.layer(0, x_in, None)
            finally:
                mm.e4m3_truncate = trunc
            _pcc("L0 attention branch vs an RNE-latent reference (diagnostic)", rne.pre_ffn.float() - x_in.float(),
                 dev_pre[0].float() - x_in.float())
            _pcc("L0 latent cache vs RNE latent (diagnostic)", rne.kv_rows, lat[:, inv])
    assert not bad, f"runtime L0-{num_layers - 1} split={split} failed: {bad}"
