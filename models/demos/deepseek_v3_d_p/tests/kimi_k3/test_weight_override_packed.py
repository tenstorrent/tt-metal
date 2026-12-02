# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The prefill weight override reads a packed GPTQ checkpoint (format "k31-gptq-packed/1") and the bytes prefill packs
for the device are the checkpoint's bytes. Host only, no device (ttnn's host packer; set TT_METAL_MOCK_CLUSTER_DESC_PATH
on a box without one).

    K3_PACKED_CKPT_DIR     a packed checkpoint root (tt-blaze tools/k31_gptq/ckpt.py pack); skipped when unset
    K3_PACKED_SOURCE_DIRS  optional "L=<GPTQ layer dir>,...": GPTQ's own carriers, to cross-check the rebuilt tensors
    $KimiK31Adapter.env_var  the dequantized K3.1 checkpoint (the non-GPTQ KDA tensors: A_log, conv1d, norms)

0. default grids ("prefill"): a dense tensor is served only where its packed grid is prefill's own format (KDA q/k/v,
   layer-0 down, MLA kv_b / o_proj / indexer wq_b / wk and the MLA-layer MoE dense tensors), equal to the
   checkpoint-mode value; every other record is coarser than prefill's format and left stock; experts always served.
   Tests 1-4 run with K3_WEIGHT_OVERRIDE_GRIDS=checkpoint (every packed tensor):
1. every dense tensor the override rebuilds equals GPTQ's carrier value for value (bf8 kv_b / o_proj, joint b_proj);
2. KDA: the real host prep at TP=4 (fused [Q|K|V|f_a|beta|g] input projection, o_proj, f_b_proj) hands ttnn's bf8
   packer tensors it packs to themselves (no re-rounding), and o_proj's tiles are the checkpoint's bytes;
3. MLA: o_proj (HF transposed), q_a / kv_a / g_proj / q_b (bf8 in prefill: bf4-grid values, exact) and per-head kv_b1
   (the HF nope rows, blocks along kv_lora) tile to the checkpoint's bytes or pack to themselves;
4. routed experts: the override's [in, out] values tile to the shard's bf4 bytes.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = os.environ.get("K3_PACKED_CKPT_DIR", "")
SOURCES = dict(s.split("=", 1) for s in os.environ.get("K3_PACKED_SOURCE_DIRS", "").split(",") if "=" in s)
pytestmark = pytest.mark.skipif(not ROOT, reason="set K3_PACKED_CKPT_DIR to a packed GPTQ checkpoint")


def _layers(kind):
    man = json.loads((Path(ROOT) / "manifest.json").read_text())
    out = []
    for L in man["layers"]:
        lm = json.loads((Path(ROOT) / f"layer_{L:02d}" / "manifest.json").read_text())
        if (kind == "mla") == lm["mla"]:
            out.append(L)
    return out


def _active(monkeypatch, grids):
    from models.demos.deepseek_v3_d_p.tt.kimi_k3 import weight_override as wo

    monkeypatch.setenv("K3_WEIGHT_OVERRIDE_DIR", ROOT)
    monkeypatch.delenv("K3_WEIGHT_OVERRIDE_LAYERS", raising=False)
    if grids is None:
        monkeypatch.delenv("K3_WEIGHT_OVERRIDE_GRIDS", raising=False)
    else:
        monkeypatch.setenv("K3_WEIGHT_OVERRIDE_GRIDS", grids)
    monkeypatch.setattr(wo, "_INIT", False)
    monkeypatch.setattr(wo, "OVERRIDE", None)
    ov = wo.active()
    assert ov is not None and ov.packed
    return ov


@pytest.fixture()
def override(monkeypatch):
    return _active(monkeypatch, "checkpoint")


KDA_PREFILL_GRID = {"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"}
MLA_PREFILL_GRID = {
    "self_attn.kv_b_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.indexer.wq_b.weight",
    "self_attn.indexer.wk.weight",
    "block_sparse_moe.routed_expert_down_proj.weight",
    "block_sparse_moe.routed_expert_up_proj.weight",
    "block_sparse_moe.shared_experts.gate_proj.weight",
    "block_sparse_moe.shared_experts.up_proj.weight",
    "block_sparse_moe.shared_experts.down_proj.weight",
}


def test_default_grids_serve_only_prefill_formats(monkeypatch):
    from models.demos.deepseek_v3_d_p.tt.kimi_k3 import weight_override as wo

    full = _active(monkeypatch, "checkpoint")
    layers = json.loads((Path(ROOT) / "manifest.json").read_text())["layers"]
    want_all = {L: dict(full.dense(L)) for L in layers}
    ov = _active(monkeypatch, None)
    assert ov.grids == "prefill"
    for L in layers:
        lm = json.loads((Path(ROOT) / f"layer_{L:02d}" / "manifest.json").read_text())
        want = MLA_PREFILL_GRID if lm["mla"] else KDA_PREFILL_GRID | ({"mlp.down_proj.weight"} if L == 0 else set())
        got = ov.dense(L)
        assert set(got) == want, (L, sorted(set(got) ^ want))
        for rel, v in got.items():
            assert torch.equal(v.float(), want_all[L][rel].float()), (L, rel)
        for r in lm["dense"]["tensors"]:  # (every record left out is coarser than prefill's format, or MLA's bf4 copy)
            rel = r["hf"].split(f"layers.{L}.", 1)[1]
            if rel not in got:
                assert wo.coarser_than_prefill(r) or r["fmt"] != ov.mla_fmt, (L, r["key"])
        if L >= 1:
            assert ov.expert_index(L) and len(ov.expert_index(L)) == len(full.expert_index(L)), L


def _tile_bytes(exp: np.ndarray, codes: np.ndarray, fmt: str) -> bytes:
    """ttnn TILE-layout bytes of a packed [K, N] matrix (32x32 tiles row-major; per tile the 64 exponents of faces
    0..3, then the codes in the same order): the layout ttnn's host packer writes."""
    K, nb = exp.shape
    N = nb * 16
    c = np.asarray(codes, dtype=np.uint8)
    if fmt == "bf4":
        c = np.stack([c & 0xF, c >> 4], -1).reshape(K, N)
    out = bytearray()
    for ti in range(K // 32):
        for tj in range(N // 32):
            e_t = exp[ti * 32 : ti * 32 + 32, tj * 2 : tj * 2 + 2]
            c_t = c[ti * 32 : ti * 32 + 32, tj * 32 : tj * 32 + 32]
            out += np.concatenate([e_t[r : r + 16, b] for r in (0, 16) for b in (0, 1)]).astype(np.uint8).tobytes()
            body = np.concatenate([c_t[r : r + 16, b * 16 : b * 16 + 16].reshape(-1) for r in (0, 16) for b in (0, 1)])
            if fmt == "bf4":
                body = (body[0::2] | (body[1::2] << 4)).astype(np.uint8)
            out += body.tobytes()
    return bytes(out)


def _ttnn_bytes(x: torch.Tensor, fmt: str) -> bytes:
    import ttnn

    dt = ttnn.bfloat8_b if fmt == "bf8" else ttnn.bfloat4_b
    t = ttnn.from_torch(x.float().contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT)
    n = (x.shape[0] // 32) * (x.shape[1] // 32) * (64 + (1024 if fmt == "bf8" else 512))
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "t.tensorbin"
        ttnn.dump_tensor(str(f), t)
        return f.read_bytes()[-n:]


def _packs_to_itself(x: torch.Tensor, fmt: str) -> int:
    """Elements ttnn's bf8/bf4 packer changes (0: it is the identity on x)."""
    import ttnn

    dt = ttnn.bfloat8_b if fmt == "bf8" else ttnn.bfloat4_b
    src = x.float().contiguous().reshape(-1, x.shape[-1])
    back = ttnn.to_torch(ttnn.from_torch(src, dtype=dt, layout=ttnn.TILE_LAYOUT)).float().reshape(src.shape)
    return int((back != src).sum())


def _packed(L: int, key: str):
    from safetensors import safe_open

    with safe_open(str(Path(ROOT) / f"layer_{L:02d}" / "dense.safetensors"), framework="np") as h:
        return h.get_tensor(key + ":exp"), h.get_tensor(key + ":codes")


def _records(L: int) -> list[dict]:
    return json.loads((Path(ROOT) / f"layer_{L:02d}" / "manifest.json").read_text())["dense"]["tensors"]


def test_rebuilt_tensors_equal_gptq_carriers(override):
    from safetensors import safe_open

    if not SOURCES:
        pytest.skip("set K3_PACKED_SOURCE_DIRS for the carrier cross-check")
    n = 0
    for L, d in SOURCES.items():
        L = int(L)
        got = override.dense(L)
        for fname, want_suffix in (("carriers", ""), ("carriers_alt", ":joint")):
            with safe_open(str(Path(d) / f"{fname}.safetensors"), framework="pt") as h:
                for k in h.keys():
                    if fname == "carriers_alt" and not k.endswith(":joint"):
                        continue  # (bf4 copies of MLA o_proj / kv_b: the override loads bf8)
                    if fname == "carriers" and k.endswith("self_attn.b_proj.weight"):
                        continue  # (decode's per-element b_proj: not shipped; the joint copy is, from carriers_alt)
                    rel = k.split(f"layers.{L}.", 1)[1][: -len(want_suffix) or None]
                    assert torch.equal(got[rel].float(), h.get_tensor(k).float()), (L, rel)
                    n += 1
    assert n > 0


def test_kda_host_prep_packs_exactly(override):
    from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import kimi_k3_kda_config
    from models.demos.deepseek_v3_d_p.tests.kda.checkpoint_utils import load_kda_layer_state_dict
    from models.demos.deepseek_v3_d_p.tt.kda import weights as kw
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.kimi_k3_1 import KimiK31Adapter

    ckpt = Path(os.getenv(KimiK31Adapter.env_var) or KimiK31Adapter.hf_model_default)
    if not (ckpt / "model.safetensors.index.json").is_file():
        pytest.skip(f"dequantized K3.1 checkpoint not here ({ckpt})")
    layers = _layers("kda")
    assert layers
    cfg = kimi_k3_kda_config()
    for L in layers:
        kda = load_kda_layer_state_dict(ckpt, L, cfg)  # (the override's tensors for this layer's GPTQ'd keys)
        assert torch.equal(kda["o_proj.weight"].float(), override.dense(L)["self_attn.o_proj.weight"].float())
        host = kw._prepare_kda_host_weights(kda, cfg, tensor_parallel_size=4)
        for what in ("input_projection", "output_projection", "decay_output_projection"):
            assert _packs_to_itself(getattr(host, what), "bf8") == 0, (L, what)
        e, c = _packed(L, f"language_model.model.layers.{L}.self_attn.o_proj.weight:bf8")
        assert _ttnn_bytes(host.output_projection, "bf8") == _tile_bytes(e, c, "bf8"), L


def test_mla_tensors_tile_to_checkpoint_bytes(override):
    layers = _layers("mla")
    assert layers
    for L in layers:
        dense = override.dense(L)
        for r in _records(L):
            if r["fmt"] == "bf4" and r["layout"] in ("kv_b1", "kv_b2") or r["variant"] == "bf4" and "o_proj" in r["hf"]:
                continue  # (the bf4 copies: not what prefill loads by default)
            rel = r["hf"].split(f"layers.{L}.", 1)[1]
            e, c = _packed(L, r["key"])
            if r["layout"] == "T":
                host = dense[rel].float().T.contiguous()  # (prefill: every [out, in] matrix transposed)
                if r["fmt"] == "bf8":
                    assert _ttnn_bytes(host, "bf8") == _tile_bytes(e, c, "bf8"), r["key"]
                else:  # bf4-grid tensors load into prefill's bf8 exactly (bf4 values are bf8 values)
                    assert _packs_to_itself(host, "bf8") == 0, r["key"]
            elif r["layout"] == "kv_b1":  # per head the HF nope rows [128, kv_lora], not transposed
                heads = dense[rel].float().reshape(96, 256, -1)[:, :128, :]
                for h in (0, 47, 95):
                    assert _ttnn_bytes(heads[h], "bf8") == _tile_bytes(e[h], c[h], "bf8"), (r["key"], h)
            elif r["layout"] == "kv_b2":  # per head the HF v rows transposed [kv_lora, v]
                heads = dense[rel].float().reshape(96, 256, -1)[:, 128:, :]
                for h in (0, 47, 95):
                    assert _ttnn_bytes(heads[h].T.contiguous(), "bf8") == _tile_bytes(e[h], c[h], "bf8"), (r["key"], h)


def test_routed_experts_tile_to_shard_bytes(override):
    from safetensors import safe_open

    for L in [L for L in json.loads((Path(ROOT) / "manifest.json").read_text())["layers"] if L >= 1]:
        shard = Path(ROOT) / f"layer_{L:02d}" / "experts" / "shard_000.safetensors"
        with safe_open(str(shard), framework="np") as h:
            for e_idx, w in ((0, "w1"), (3, "w2"), (7, "w3")):
                key = f"model.layers.{L}.block_sparse_moe.experts.{e_idx}.{w}.weight"
                x = override.tensor(L, f"block_sparse_moe.experts.{e_idx}.{w}.weight")  # HF [out, in]
                assert x is not None
                host = x.float().T.contiguous()  # (prefill: [in, out] before stacking per chip)
                want = _tile_bytes(h.get_tensor(key + ":exp"), h.get_tensor(key + ":bf4"), "bf4")
                assert _ttnn_bytes(host, "bf4") == want, key
