# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill runtime (the common-runner plug-in), single rank, layers 0..N-1, from token ids.

TtM4PrefillRuntime.compile() then T/C chunks of user 1 (with junk user 0 chunks interleaved) through
make_chunk_input / prefill_chunk, vs the whole-sequence m4ref stack (embed + forward_layers). Per layer: latent and
pooled-key caches read back from the runtime's own caches, pre-FFN and layer output of the last chunk via the
runtime's taps. Every check gates PCC >= 0.99. The reference uses bf4-quantized routed experts (the M4 gate
decision); the device errors compound through the stack, so per-layer numbers are reported for every layer.
The layer-completion sink is checked for global layer ids and order.
"""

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
from models.demos.minimax_m4.tt.runtime import M4RuntimeConfig, TtM4PrefillRuntime, allocate_runtime_caches
from models.demos.minimax_m4.tt.weights import latent_perm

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
def test_m4_runtime(mesh_device, device_params, num_layers, total, chunk):
    cfg = M4Config.load()
    layers = range(num_layers)
    logger.info(f"layers {list(layers)}: moe {[l for l in layers if cfg.is_moe(l)]}")
    w = BankedSyntheticM4Weights(cfg, seed=SEED, layers=list(layers))
    quant = os.getenv("M4_REF_EXPERT_QUANT", "bf4")
    wq = BankedSyntheticM4Weights(cfg, seed=SEED, layers=list(layers), quant=None if quant == "none" else quant)
    g = torch.Generator().manual_seed(87)
    tokens = torch.randint(0, cfg.vocab, (total,), generator=g)
    junk = torch.randint(0, cfg.vocab, (total,), generator=torch.Generator().manual_seed(3))

    ref_model = M4Reference(cfg, wq)
    _, ref = ref_model.forward_layers(ref_model.embed(tokens), layers)
    logger.info(f"reference L0-{num_layers - 1} T={total} done (routed experts: {quant})")

    sp = mesh_device.shape[0]
    # Bank-aligned slots: pooled-key rows per chip (max_seq / 32) must be a multiple of 32 tokens x 8 DRAM banks.
    max_seq = -(-total // 8192) * 8192
    rc = M4RuntimeConfig(num_layers=num_layers, first_layer_idx=0, is_first_rank=True, is_last_rank=True,
                         chunk_size=chunk, max_seq_len=max_seq, num_users=USERS, mesh_shape=tuple(mesh_device.shape),
                         num_links=int(os.getenv("M4_NUM_LINKS", "1")))
    rt = TtM4PrefillRuntime(mesh_device, cfg, w, rc, weight_cache_path=os.getenv("M4_WEIGHT_CACHE"))
    caches = allocate_runtime_caches(mesh_device, cfg, rc)
    rt.compile(caches)
    sink = _Sink()
    rt.set_layer_completion_sink(sink)
    rt.taps = {}
    rows = lambda t: ttnn.to_torch(t, mesh_composer=ttnn.ConcatMesh2dToTensor(  # noqa: E731
        mesh_device, mesh_device.shape, dims=(0, 1))).reshape(-1, t.shape[-1])
    for k in range(total // chunk):
        s, e = k * chunk, (k + 1) * chunk
        for user, data in ((0, junk), (1, tokens)):
            rt.prefill_chunk(rt.make_chunk_input(data[s:e].tolist(), s), caches, slot_id=user, actual_start=s,
                             actual_end=e)
        logger.info(f"chunk {k} [{s}, {e}) done")
    ttnn.synchronize_device(mesh_device)

    want = [(l, l + 1, u, k * chunk, (k + 1) * chunk) for k in range(total // chunk) for u in (0, 1) for l in layers]
    assert sink.calls == want, f"sink calls {sink.calls[:8]}... != {want[:8]}..."

    # The block-cyclic rows of one chunk, chip-major -> natural.
    cl = chunk // sp
    last = slice(total - chunk, total)
    nat = lambda t: t.reshape(sp, cl, -1).reshape(chunk, -1)  # noqa: E731  (chip c holds rows c*cl..c*cl+cl-1)
    inv = torch.argsort(latent_perm(cfg.head_dim, cfg.rotary_dim))
    bad = {}
    for i, l in enumerate(layers):
        lat, keys = rt.read_layer_cache(caches, 1, i, total)
        checks = {
            "latent": _pcc(f"L{l} latent cache", ref[l].kv_rows, lat[:, inv]),
            "keys": _pcc(f"L{l} key cache", ref[l].index_keys, keys),
            "pre_ffn": _pcc(f"L{l} pre-FFN (last chunk)", ref[l].pre_ffn[last], nat(rows(rt.taps[l][0]))),
            "out": _pcc(f"L{l} output (last chunk)", ref[l].out[last], nat(rows(rt.taps[l][1]))),
        }
        bad.update({f"L{l}.{k}": v[1] for k, v in checks.items() if not v[0]})
    assert not bad, f"runtime L0-{num_layers - 1} failed: {bad}"
