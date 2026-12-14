# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host checks of the drafter's weight converter (fused/dfly2/weights.py) and its host control (fused/dfly2/
control.py): the WP2 row of hy4_specs/dfly2_device_spec.md.

* The source: the 80 tensors at the config's shapes, from a dict or a safetensors file; another name or shape is
  refused. The parts (hidden halves, token tables) equal reference/dfly2.py's ``Folded`` (WP0's device form); the
  mask row of T' is the plain E[mask]. Draft layer i's projections equal the reference's weights in the backbone's
  LayerWeights form.
* Stamps (spec 4.5, revision 3): the files' stamp round-trips; the drafter and the backbone are named apart, with the
  configuration "hy4" or "mechanical" (the preview's backbone: only when asked for, refused by anything that serves);
  a conversion that did not finish, a part that was not written, and a stamp with another configuration, shard,
  RoPE pairing, eps, format or layout are refused; tables of another embedding are refused for the tables part; so
  is a table file whose own stamp differs. A second conversion under the same stamp merges its parts; the full
  hashes are verified.
* Stored formats: the pure-torch BFP8 / BFP4 values equal ttnn's host packing bit for bit; every stream read back
  from its file equals the stored value of its weight exactly and the fp32 weight within the format's bound (BFP8:
  |w - q| <= 2^-7 max|run|; two BFP4 terms: 2^-6 max|run|); the control rounds the attention in the orientation of
  the chips' operands.
* The host control (device formats, the row's own scalar) against the fp32 reference on random blocks (spec
  revision 3, ruling (c)): a TENSOR bound (z PCC, c PCC with prev forced to the reference's ids, no differing id
  the logit margin does not explain) on shard 245's weights ($HY4_DFLY_SHARD; with $HY4_DFLY2_BACKBONE the
  backbone's own embedding and head, else random ones); the free-running fraction of equal ids and the
  constant-scalar control's figures are printed and gate nothing. At small dims the same machinery as a smoke test.
* Sizes against the estimates of spec 3.3 (printed).

The stream checks pack BFP tensors with ttnn on the host: they run only with TT_METAL_MOCK_CLUSTER_DESC_PATH set (the
host conversion creates the device context, which opens the board otherwise) and are skipped without it.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
import torch

from models.experimental.hy4_preview.fused.dfly2 import control as C
from models.experimental.hy4_preview.fused.dfly2 import weights as WT
from models.experimental.hy4_preview.reference import dfly2 as D
from models.experimental.hy4_preview.reference.attention import AttentionConfig, Hy4Attention

HIDDEN, VOCAB, MASK, TOPK = 64, 101, 100, 6
MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
needs_mock = pytest.mark.skipif(
    not MOCK, reason="packs BFP tensors with ttnn: set TT_METAL_MOCK_CLUSTER_DESC_PATH (never the board)"
)
SHARD = os.environ.get(WT.SHARD_ENV)
HY4_CONFIG = {  # tencent/Hy4 config.json: the fields model_name and Dfly2Config.from_hf read (copied from the file)
    "architectures": ["HYV4VLForConditionalGeneration"],
    "num_nextn_predict_layers": 0,
    "hidden_size": 6144,
    "vocab_size": 120832,
    "intermediate_size": 18432,
    "num_attention_heads": 64,
    "q_lora_rank": 2048,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "v_head_dim": 256,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [12, 10, 10], "rope_theta": 10000000},
    "dfly_enable_ihc": False,
    "dfly_mtp_fusion": "slot0",
    "dfly_target_index_topk": 2048,
    "dfly_context_local_window": None,
    "dfly_enable_hidden_correction": True,
    "dfly_num_hidden_layers": 5,
    "dfly_mlp_type": "dense",
    "dfly_mask_token_id": 120009,
    "dfly_target_index_layer": [61, 65, 69, 73, 77],
    "dfly_target_kv_layers": [61, 65, 69, 73, 77],
    "dfly_attn_causal": True,
    "dfly_block_size": 7,
}
PREVIEW_CONFIG = {"architectures": ["HYV4ForCausalLM"], "num_nextn_predict_layers": 1, "hidden_size": 6144}


def small_cfg():
    """Small dims whose every output width is a multiple of 16 (the BFP runs) and of 32 (the tiles)."""
    return D.Dfly2Config(
        hidden_size=HIDDEN,
        vocab_size=VOCAB,
        intermediate_size=96,
        attention=AttentionConfig(
            hidden_size=HIDDEN,
            num_heads=4,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=16,
            norm_eps=1e-5,
            rope_theta=1e7,
        ),
        target_index_topk=TOPK,
        mask_token_id=MASK,
    )


def small_model(seed=7):
    """A small random drafter whose every part matters (WP0's test model, these dims), its values BF16 as the
    checkpoint's."""
    torch.manual_seed(seed)
    model = D.Hy4Dfly2(small_cfg()).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 2:
                p.mul_(20)
            elif name.endswith("learnable_sink_param"):
                p.add_(torch.randn_like(p))
            elif name == "mtp_fusion.gate":
                p.copy_(0.5 * torch.randn_like(p))
            else:
                p.add_(0.1 * torch.randn_like(p))
            p.copy_(p.to(torch.bfloat16).float())
    return model


def tables(seed=3):
    g = torch.Generator().manual_seed(seed)
    bf = lambda t: t.to(torch.bfloat16).float()
    return bf(torch.randn(VOCAB, HIDDEN, generator=g)), bf(torch.randn(VOCAB, HIDDEN, generator=g))


def run_max(t: torch.Tensor) -> torch.Tensor:
    """max |t| of each element's BFP run (16 along the last dim), broadcast to t's shape."""
    runs = t.abs().reshape(*t.shape[:-1], -1, 16)
    return runs.amax(-1, keepdim=True).expand_as(runs).reshape(t.shape)


# ---------------------------------------------------------------------------------------------------------------
# the source and the parts
# ---------------------------------------------------------------------------------------------------------------
def test_source_names_and_shapes(tmp_path):
    model = small_model()
    src = WT.Source.from_model(model)
    assert set(src.tensors) == set(D.DFLY2_PARAMETERS)
    bad = dict(src.tensors)
    bad["0.mlp.gate_proj.weight"] = torch.zeros(5, 5)
    with pytest.raises(  # allow-pytest.raises: a host assertion, no device
        AssertionError, match="not the ones of this config"
    ):
        WT.Source(model.cfg, tensors=bad)
    extra = dict(src.tensors, **{"5.mlp.gate_proj.weight": torch.zeros(1)})
    with pytest.raises(  # allow-pytest.raises: a host assertion, no device
        AssertionError, match="not the ones of this config"
    ):
        WT.Source(model.cfg, tensors=extra)
    # from a safetensors file holding the prefix, the ignored confidence head and a backbone tensor beside them
    from safetensors.torch import save_file

    on_disk = {WT.PREFIX + k: v.to(torch.bfloat16).contiguous() for k, v in src.tensors.items()}
    on_disk[WT.PREFIX + "confidence_head.proj.weight"] = torch.zeros(1, HIDDEN, dtype=torch.bfloat16)
    on_disk[WT.PREFIX + "confidence_head.proj.bias"] = torch.zeros(1, dtype=torch.bfloat16)
    on_disk["model.norm.weight"] = torch.ones(HIDDEN, dtype=torch.bfloat16)
    path = tmp_path / WT.SHARD_FILE
    save_file(on_disk, str(path))
    shard = WT.Source.from_shard(path, model.cfg)
    for name, t in src.tensors.items():
        assert shard.get(name).dtype == torch.bfloat16 and torch.equal(shard.fp32(name), t), name


def test_parts_equal_the_reference_folded_form():
    model = small_model()
    embedding, _ = tables()
    parts = WT.Parts(WT.Source.from_model(model))
    folded = D.Folded(model, embedding)
    halves = parts.halves()
    assert list(halves) == list(WT.HALVES)
    for name, want in zip(WT.HALVES, (folded.H2, folded.Gh, folded.Uh, folded.D)):
        assert torch.equal(halves[name], want), name
    ids = torch.arange(VOCAB)
    assert torch.allclose(parts.table_rows("fusion", ids, embedding), folded.fusion_rows(ids), rtol=0, atol=1e-6)
    tg, tu = folded.correction_rows(ids)
    assert torch.allclose(parts.table_rows("gate", ids, embedding), tg, rtol=0, atol=1e-6)
    assert torch.allclose(parts.table_rows("up", ids, embedding), tu, rtol=0, atol=1e-6)
    # the mask row of T' is the plain embedding row (spec 3.3); the tables are BF16 of the fp32 rows
    fusion = parts.table("fusion", embedding, chunk=17)
    assert fusion.dtype == torch.bfloat16 and tuple(fusion.shape) == (VOCAB, HIDDEN)
    assert torch.equal(fusion[MASK].float(), embedding[MASK])
    assert torch.equal(fusion, parts.table_rows("fusion", ids, embedding).to(torch.bfloat16))
    # the device form with these parts gives the reference's block input and correction (no scalar folded in)
    h = 3.0 * torch.randn(HIDDEN)
    x = folded.block_input(5, h, 7)
    r = D.row_scale(h[None])[0]
    assert torch.allclose(
        x[0], parts.table_rows("fusion", [5], embedding[[5]])[0] + r * (halves["fusion_hidden"] @ h), atol=1e-5
    )


def test_layer_weights_are_the_reference_layers(monkeypatch):
    model = small_model()
    src = WT.Source.from_model(model)
    c = model.cfg.attention
    for i in (0, 4):
        a = model.layers[i].self_attn
        lw = WT.layer_weights(src, i)
        assert torch.equal(lw.q_a, a.q_a_proj.t()) and torch.equal(lw.kv_a, a.kv_a_proj_with_mqa.t())
        assert torch.equal(lw.gate, a.linear_gate.t()) and torch.equal(lw.o, a.o_proj.t())
        assert torch.equal(lw.q_b, (a.q_b_proj * a.q_a_layernorm[None, :]).t())
        w_k, w_v = model.absorb_weights(i)
        assert torch.equal(lw.w_k, w_k) and torch.equal(lw.w_v, w_v.transpose(1, 2))
        assert torch.equal(lw.kv_norm, a.kv_a_layernorm) and not lw.full
        _, sink = WT.attention_weights(src, i)
        assert torch.equal(sink, a.learnable_sink_param.flatten())
        n = WT.norms(src, i)
        assert torch.equal(n["input_layernorm"], model.layers[i].input_layernorm)
    assert torch.equal(WT.final_norm(src), model.final_norm)
    try:  # (the MTP layer's module, while it exists: the same constants)
        from models.experimental.hy4_preview.fused.mtp import weights as MW
    except ImportError:
        MW = None
    if MW is not None:
        for a, b in ((WT.residual_site(), MW.residual_site()), (WT.head_site(), MW.head_site())):
            assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert c.norm_eps == 1e-5
    monkeypatch.setenv("HY4_ROPE_PAIRING", "half_split")
    with pytest.raises(AssertionError, match="interleaved"):  # allow-pytest.raises: a host assertion, no device
        WT.layer_weights(src, 0)


# ---------------------------------------------------------------------------------------------------------------
# stamps
# ---------------------------------------------------------------------------------------------------------------
def test_model_name():
    assert WT.model_name(HY4_CONFIG) == WT.MODEL
    assert WT.model_name({"text_config": dict(HY4_CONFIG), "architectures": HY4_CONFIG["architectures"]}) == WT.MODEL
    assert WT.model_name(PREVIEW_CONFIG) == "tencent/Hy4-preview"
    preview = Path(os.environ.get("HY4_PREVIEW_MODEL") or "generated/hy4_preview/models/Hy4-preview") / "config.json"
    if preview.is_file():  # (the preview checkpoint's own config, where it is on the host)
        assert WT.model_name(json.loads(preview.read_text())) == "tencent/Hy4-preview"
    with pytest.raises(ValueError):  # allow-pytest.raises: a host assertion, no device
        WT.model_name({"architectures": ["LlamaForCausalLM"]})
    cfg = D.Dfly2Config.from_hf(HY4_CONFIG)
    assert cfg.attention.norm_eps == 1e-5 and cfg.target_layers == (61, 65, 69, 73, 77) and cfg.block_size == 7


def test_hub_revision(tmp_path, monkeypatch):
    monkeypatch.delenv("HY4_HF_REVISION", raising=False)
    snap = tmp_path / "models--tencent--Hy4" / "snapshots" / ("a" * 40)
    snap.mkdir(parents=True)
    assert WT.hub_revision(snap) == "a" * 40
    local = tmp_path / "Hy4"
    meta = local / ".cache" / "huggingface" / "download"
    meta.mkdir(parents=True)
    (meta / "config.json.metadata").write_text("b" * 40 + "\netag\n1.0\n")
    assert WT.hub_revision(local) == "b" * 40
    assert WT.hub_revision(tmp_path) is None
    monkeypatch.setenv("HY4_HF_REVISION", "c" * 40)
    assert WT.hub_revision(local) == "c" * 40


def fake_shard(path: Path, nbytes=3 << 20, seed=0):
    """A safetensors file of ``nbytes`` of BF16 data."""
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(seed)
    save_file({"x": torch.randn(nbytes // 2, generator=g).to(torch.bfloat16)}, str(path))
    return path


def test_shard_stamp(tmp_path):
    path = fake_shard(tmp_path / WT.SHARD_FILE)
    kw = dict(samples=8, chunk=4096)
    stamp = WT.shard_stamp(path, **kw)
    assert stamp == WT.shard_stamp(path, **kw) and stamp["bytes"] == path.stat().st_size
    assert stamp["file"] == WT.SHARD_FILE
    # a changed byte in a sampled chunk (the last one ends at the file's end) changes the hash, not the header's
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0xFF
    path.write_bytes(bytes(raw))
    other = WT.shard_stamp(path, **kw)
    assert other["sample_sha256"] != stamp["sample_sha256"] and other["header_sha256"] == stamp["header_sha256"]
    # another file of the same tensor names and size: another hash
    assert (
        WT.shard_stamp(fake_shard(tmp_path / "b.safetensors", seed=1), **kw)["sample_sha256"] != other["sample_sha256"]
    )


def small_want(cfg, shard, **over):
    want = WT.drafter_stamp(HY4_CONFIG, shard, drafter_revision="r" * 40, backbone_revision="r" * 40, cfg=cfg)
    want.update(over)
    return want


def test_stamp_round_trip_and_refusals(tmp_path, monkeypatch):
    model = small_model()
    embedding, _ = tables()
    emb = WT.embedding_stamp(embedding)
    cfg = model.cfg
    shard = WT.shard_stamp(fake_shard(tmp_path / WT.SHARD_FILE), samples=4, chunk=1024)
    want = small_want(cfg, shard)
    out = tmp_path / "out"
    rec = WT.convert(out, WT.Source.from_model(model), want, embedding, parts=("tables",))
    assert rec["complete"] and rec["parts"] == ["tables"]
    assert WT.check(out, want, "tables", embedding=emb)["stamp"] == want
    # the stamp names everything spec 4.5 asks for, the two checkpoints apart
    for field in ("format", "configuration", "drafter", "drafter_config", "backbone", "rope_pairing", "layout"):
        assert field in want, field
    assert want["configuration"] == "hy4" and want["drafter"]["name"] == want["backbone"]["name"] == "tencent/Hy4"
    assert want["rope_pairing"] == "interleaved" and want["drafter_config"]["latent_norm_eps"] == 1e-5
    assert want["backbone"]["latent_eps"] == 1e-5 and want["drafter"]["shard"] == shard
    assert want["drafter_config"]["mask_token_id"] == MASK and want["drafter_config"]["block_size"] == 7
    assert "embedding" not in want and rec["embedding"]["vocab"] == VOCAB and rec["embedding"]["sha256"]
    WT.refuse_mechanical(want)
    with pytest.raises(AssertionError, match="no dense"):  # allow-pytest.raises: a host assertion, no device
        WT.check(out, want, "dense")
    # every other stamp is refused
    for wrong in (
        dict(want, configuration="mechanical"),
        dict(want, drafter=dict(want["drafter"], revision="s" * 40)),
        dict(want, backbone=dict(want["backbone"], name="tencent/Hy4-preview")),
        dict(want, backbone=dict(want["backbone"], latent_eps=1e-6)),
        dict(want, rope_pairing="half_split"),
        dict(want, format=WT.FORMAT + 1),
        dict(want, drafter=dict(want["drafter"], shard=dict(shard, sample_sha256="0" * 32))),
        dict(want, drafter_config=dict(want["drafter_config"], target_layers=[60, 64, 68, 72, 76])),
        dict(want, drafter_config=dict(want["drafter_config"], mask_token_id=MASK - 1)),
        dict(want, drafter_config=dict(want["drafter_config"], latent_norm_eps=1e-6)),
        dict(want, layout=dict(want["layout"], halves=dict(want["layout"]["halves"], fmt="bfp4"))),
    ):
        with pytest.raises(AssertionError, match="another drafter"):  # allow-pytest.raises: a host assertion, no device
            WT.check(out, wrong, "tables", embedding=emb)
        with pytest.raises(AssertionError, match="another drafter"):  # allow-pytest.raises: a host assertion, no device
            WT.load_tables(out, wrong, embedding=emb)
    # the tables of another embedding are refused for the tables part only
    other_embedding = embedding.clone()
    other_embedding[0, 0] += 1.0
    with pytest.raises(AssertionError, match="another embedding"):  # allow-pytest.raises: a host assertion, no device
        WT.load_tables(out, want, embedding=WT.embedding_stamp(other_embedding))
    # a config that is not tencent/Hy4 as the drafter's is refused where the stamp is made
    with pytest.raises(AssertionError, match="drafter"):  # allow-pytest.raises: a host assertion, no device
        WT.drafter_stamp(PREVIEW_CONFIG, shard, cfg=cfg, drafter_revision="r" * 40)
    # the Hy4 configuration names its revisions
    with pytest.raises(AssertionError, match="revisions"):  # allow-pytest.raises: a host assertion, no device
        WT.drafter_stamp(HY4_CONFIG, shard, cfg=cfg)
    # a conversion that did not finish
    record = json.loads((out / WT.STAMP_FILE).read_text())
    (out / WT.STAMP_FILE).write_text(json.dumps(dict(record, complete=False)))
    with pytest.raises(AssertionError, match="did not finish"):  # allow-pytest.raises: a host assertion, no device
        WT.check(out, want)
    (out / WT.STAMP_FILE).unlink()
    with pytest.raises(  # allow-pytest.raises: a host assertion, no device
        AssertionError, match="no complete drafter conversion"
    ):
        WT.check(out, want)


def test_mechanical_stamp(tmp_path):
    """The preview's backbone with Hy4's drafter (spec 4.5): refused unless asked for; then its own configuration,
    the backbone named apart with the preview's latent eps 1e-6, a null revision allowed; a loader of the Hy4
    configuration refuses its files and anything that serves refuses it."""
    model = small_model()
    cfg = model.cfg
    shard = WT.shard_stamp(fake_shard(tmp_path / WT.SHARD_FILE), samples=4, chunk=1024)
    with pytest.raises(AssertionError, match="mechanical"):  # allow-pytest.raises: a host assertion, no device
        WT.drafter_stamp(HY4_CONFIG, shard, PREVIEW_CONFIG, drafter_revision="r" * 40, cfg=cfg)
    mech = WT.drafter_stamp(HY4_CONFIG, shard, PREVIEW_CONFIG, cfg=cfg, mechanical=True)
    assert mech["configuration"] == "mechanical" and mech["backbone"]["name"] == "tencent/Hy4-preview"
    assert mech["backbone"]["latent_eps"] == 1e-6 and mech["backbone"]["revision"] is None
    assert mech["drafter"]["name"] == "tencent/Hy4" and mech["drafter_config"]["latent_norm_eps"] == 1e-5
    with pytest.raises(AssertionError, match="serving run"):  # allow-pytest.raises: a host assertion, no device
        WT.refuse_mechanical(mech)
    out = tmp_path / "out"
    WT.convert(out, WT.Source.from_model(model), mech, parts=())
    WT.check(out, mech)
    with pytest.raises(AssertionError, match="another drafter"):  # allow-pytest.raises: a host assertion, no device
        WT.check(out, small_want(cfg, shard))


def test_convert_merges_parts(tmp_path, monkeypatch):
    """spec 4.5 / F2.3: a second conversion under the same stamp keeps the first one's parts (the record is the
    union; a part written again replaces its own entry); under another stamp the record starts over."""
    model = small_model()
    embedding, _ = tables()
    emb = WT.embedding_stamp(embedding)
    shard = WT.shard_stamp(fake_shard(tmp_path / WT.SHARD_FILE), samples=4, chunk=1024)
    want = small_want(model.cfg, shard)
    out = tmp_path / "out"
    source = WT.Source.from_model(model)

    rec = WT.convert(out, source, want, parts=())
    assert rec["parts"] == []
    rec = WT.convert(out, source, want, embedding, parts=("tables",))
    assert rec["parts"] == ["tables"] and rec["embedding"]["sha"] == emb["sha"]
    # a second call with another part (its writer stubbed: the streams are full-dims): both are in the record, and
    # both checks pass
    monkeypatch.setattr(WT, "prepare_halves", lambda out_, parts_, chips=None: 123)
    rec = WT.convert(out, source, want, parts=("halves",))
    assert rec["parts"] == ["halves", "tables"] and rec["bytes_written"]["halves"] == 123, rec
    assert rec["embedding"]["sha"] == emb["sha"] and "tables" in rec["bytes_written"]
    WT.check(out, want, "halves")
    assert set(WT.load_tables(out, want, embedding=emb)) == set(WT.TABLES)
    # another stamp: the record starts over
    other = small_want(model.cfg, shard, drafter=dict(want["drafter"], revision="s" * 40))
    rec = WT.convert(out, source, other, parts=())
    assert rec["parts"] == [] and rec["embedding"] is None
    with pytest.raises(AssertionError, match="has no tables"):  # allow-pytest.raises: a host assertion, no device
        WT.check(out, other, "tables", embedding=emb)


def small_checkpoint(root: Path, model, embedding, config=None) -> Path:
    """A directory shaped like a tencent/Hy4 checkpoint: config.json, the index, the embedding in one shard and the
    drafter in shard 245 (small dims)."""
    from safetensors.torch import save_file

    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(config or HY4_CONFIG))
    save_file({WT.EMBEDDING: embedding.to(torch.bfloat16).contiguous()}, str(root / "model-00053-of-00245.safetensors"))
    tensors = {
        WT.PREFIX + k: model.get_parameter(p).detach().to(torch.bfloat16).contiguous()
        for k, p in model.parameter_map.items()
    }
    save_file(tensors, str(root / WT.SHARD_FILE))
    weight_map = {WT.EMBEDDING: "model-00053-of-00245.safetensors"} | {k: WT.SHARD_FILE for k in tensors}
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return root


def test_run_stamp_from_a_checkpoint(tmp_path, monkeypatch):
    """The stamp of a run is made from the checkpoint directory: its config (tencent/Hy4), its index (shard 245 found
    through it); the embedding is read by slice for the tables part only; a directory with another embedding is
    refused by the tables' check. With the preview's directory as the backbone: the mechanical configuration, only
    when asked for. The full hashes are verified (spec 4.5)."""
    model = small_model()
    embedding, _ = tables()
    root = small_checkpoint(tmp_path / "a", model, embedding)
    monkeypatch.setenv("HY4_HF_MODEL", str(root))
    monkeypatch.delenv(WT.SHARD_ENV, raising=False)
    monkeypatch.delenv("HY4_DFLY_REVISION", raising=False)
    monkeypatch.setenv("HY4_HF_REVISION", "d" * 40)
    assert WT.find_shard() == root / WT.SHARD_FILE
    source = WT.Source.from_shard(cfg=model.cfg)
    want = WT.run_stamp(source)
    assert want["configuration"] == "hy4" and want["drafter"]["revision"] == want["backbone"]["revision"] == "d" * 40
    assert want["drafter"]["shard"] == WT.shard_stamp(root / WT.SHARD_FILE)
    out = tmp_path / "out"
    WT.convert(out, source, want, WT.read_embedding(), parts=("tables",))
    assert set(WT.load_tables(out, WT.run_stamp(source))) == set(WT.TABLES)
    got = WT.verify(out, root / WT.SHARD_FILE, WT.read_embedding())
    assert set(got) == {"shard_sha256", "embedding_sha256"} and all(a == b for a, b in got.values()), got
    # a changed byte of the shard: refused by the full hash (the sampled one may not see it)
    other = embedding.clone()
    other[VOCAB // 2, 3] += 1.0  # (a row inside the hashed sample)
    b = small_checkpoint(tmp_path / "b", model, other)
    with pytest.raises(AssertionError, match="full hashes"):  # allow-pytest.raises: a host assertion, no device
        WT.verify(out, root / WT.SHARD_FILE, WT.read_embedding(b))
    monkeypatch.setenv("HY4_HF_MODEL", str(b))
    with pytest.raises(AssertionError, match="another embedding"):  # allow-pytest.raises: a host assertion, no device
        WT.load_tables(out, WT.run_stamp(WT.Source.from_shard(cfg=model.cfg)))
    # the preview's directory as the backbone, the drafter's shard named by HY4_DFLY_SHARD
    preview = small_checkpoint(tmp_path / "p", model, other, config=PREVIEW_CONFIG)
    monkeypatch.setenv("HY4_HF_MODEL", str(preview))
    monkeypatch.setenv(WT.SHARD_ENV, str(root / WT.SHARD_FILE))
    with pytest.raises(AssertionError, match="mechanical"):  # allow-pytest.raises: a host assertion, no device
        WT.run_stamp(WT.Source.from_shard(cfg=model.cfg))
    mech = WT.run_stamp(WT.Source.from_shard(cfg=model.cfg), mechanical=True)
    assert mech["configuration"] == "mechanical" and mech["backbone"]["name"] == "tencent/Hy4-preview"
    assert (
        mech["drafter"]["revision"] is None
    )  # (the drafter's directory records none; HY4_HF_REVISION is the backbone's)


def test_tables_files(tmp_path):
    model = small_model()
    embedding, _ = tables()
    emb = WT.embedding_stamp(embedding)
    shard = WT.shard_stamp(fake_shard(tmp_path / WT.SHARD_FILE), samples=4, chunk=1024)
    want = small_want(model.cfg, shard)
    out = tmp_path / "out"
    with pytest.raises(AssertionError):  # allow-pytest.raises: a host assertion, no device
        WT.convert(out, WT.Source.from_model(model), want, embedding[:-1], parts=("tables",))
    WT.convert(out, WT.Source.from_model(model), want, embedding, parts=("tables",))
    got = WT.load_tables(out, want, embedding=emb)
    folded = D.Folded(model, embedding)
    ids = torch.arange(VOCAB)
    tg, tu = folded.correction_rows(ids)
    for name, rows in (("fusion", folded.fusion_rows(ids)), ("gate", tg), ("up", tu)):
        assert torch.equal(got[name], rows.to(torch.bfloat16)), name
    assert not [p for p in (out / "tables").iterdir() if p.suffix != ".pt"], "nothing but the tables is left"
    # a table file whose own stamp is another table's is refused
    kept = torch.load(WT.table_path(out, "gate"), weights_only=True)
    torch.save(dict(kept, stamp=dict(kept["stamp"], table="up")), WT.table_path(out, "gate"))
    with pytest.raises(AssertionError, match="another table"):  # allow-pytest.raises: a host assertion, no device
        WT.load_tables(out, want, embedding=emb)


# ---------------------------------------------------------------------------------------------------------------
# stored formats (ttnn's host packing: mock only)
# ---------------------------------------------------------------------------------------------------------------
@needs_mock
@pytest.mark.parametrize("fmt", ("bfp8", "bfp4"))
def test_bfp_values_are_ttnns(fmt):
    import ttnn

    dtype = {"bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}[fmt]
    g = torch.Generator().manual_seed(0)
    for bf16_first in (False, True):
        # (1M values: the rounding after the shift differs from round-to-nearest of the value in a few per million)
        w = torch.randn(1024, 1024, generator=g) * torch.exp(2 * torch.randn(1024, 1, generator=g))
        w[3, :16] = 0.0  # (a run of zeros)
        w[5, 16:32] = 1e-40  # (denormals)
        w[7, 1] = 2.0**-126
        if bf16_first:
            w = w.to(torch.bfloat16).float()
        packed = ttnn.to_torch(ttnn.from_torch(w[None, None], dtype=dtype, layout=ttnn.TILE_LAYOUT)).float()[0, 0]
        assert torch.equal(packed, C.bfp_values(w, fmt)), (fmt, bf16_first)


def assert_within_bfp(stored: torch.Tensor, w: torch.Tensor, operand_bound: float):
    """|stored - w| <= bound * max|run| element by element, the runs of the right operand (w as [in, out])."""
    err = (stored - w).abs()
    assert (err <= operand_bound * run_max(w) * (1 + 1e-6)).all(), float((err / run_max(w).clamp(min=1e-30)).max())


@needs_mock
def test_half_streams_read_back(tmp_path):
    """Every chip's file of a hidden half holds BFP8 of the chip's operand of W exactly; W within BFP8's bound."""
    import ttnn

    g = torch.Generator().manual_seed(1)
    d = 6144
    halves = {name: torch.randn(d, d, generator=g) * (0.02 + 0.01 * k) for k, name in enumerate(WT.HALVES)}
    halves["down"][:, :192] *= 50  # (a chip whose columns are much larger)

    class Stub:
        def halves(self):
            return halves

    chips = (0, 1, 17, 31)
    nbytes = WT.prepare_halves(tmp_path, Stub(), chips=chips)
    per_chip = WT.sizes()["fusion hidden half H''"]["chip"]
    for name, w in halves.items():
        stored = C.stored_right(w, "bfp8")
        for chip in chips:
            path = WT.half_path(tmp_path, name, chip)
            back = ttnn.to_torch(ttnn.load_tensor(str(path))).float()[0, 0]
            assert tuple(back.shape) == (4608, 256)
            operand = WT.half_from_stream(back, d // WT.CHIPS, d)
            want = WT.half_operand(stored, chip)
            assert torch.equal(operand, want), (name, chip)
            assert_within_bfp(operand, WT.half_operand(w, chip), 2.0**-7)
            # the layout's inverse is the layout's: the fp32 stream maps back to the operand
            assert torch.equal(WT.half_from_stream(WT.half_stream(w, chip), d // WT.CHIPS, d), WT.half_operand(w, chip))
            assert 0 <= path.stat().st_size - per_chip < 4096, (path.stat().st_size, per_chip)
    assert nbytes == sum(WT.half_path(tmp_path, n, c).stat().st_size for n in halves for c in chips)


@needs_mock
def test_dense_container_read_back(tmp_path):
    """Draft layer i's dense FFN in fused/moe's tp32 container of layer DRAFT_SLOTS[i]: its stamp is fused/moe's for a
    dense layer, every chip's files hold the two BFP4 terms of its channels exactly and the weight within their bound.
    Full dims (the container's layout is fixed): one layer, random BF16 weights."""
    import ttnn

    from models.experimental.hy4_preview.fused.moe import layout as ML
    from models.experimental.hy4_preview.fused.moe import prepare as MP

    g = torch.Generator().manual_seed(2)
    d, inter, i = 6144, 18432, 3
    w = {
        f"{i}.mlp.gate_proj.weight": torch.randn(inter, d, generator=g) * 0.02,
        f"{i}.mlp.up_proj.weight": torch.randn(inter, d, generator=g) * 0.02,
        f"{i}.mlp.down_proj.weight": torch.randn(d, inter, generator=g) * 0.01,
    }
    w = {k: v.to(torch.bfloat16) for k, v in w.items()}

    class Stub:
        def get(self, name):
            return w[name]

    t0 = time.time()
    info = WT.prepare_dense(tmp_path, Stub(), i)
    seconds = time.time() - t0
    slot = WT.DRAFT_SLOTS[i]
    root = WT.dense_root(tmp_path)
    MP.check_stamp(str(root), slot, WT.SPLIT, dense=True, model=None)  # (the drafter's stamp covers the files)
    assert MP.RECORD not in info and MP.read_model(str(root), slot, WT.SPLIT) is None
    assert info["stamp"] == {k: v for k, v in WT.layout_stamp(D.Dfly2Config())["dense"].items() if k != "slots"}
    gate, up, down = (w[f"{i}.mlp.{n}_proj.weight"].float() for n in ("gate", "up", "down"))
    stored = {"gate": C.two_terms(gate), "up": C.two_terms(up), "down": C.two_terms(down)}
    share = MP.split_share(WT.SPLIT)
    I = ML.INTERMEDIATE
    n = inter // I
    for chip in (0, 31):
        c0, c1 = chip * I // 32, (chip + 1) * I // 32
        files = [
            ttnn.to_torch(ttnn.load_tensor(str(p))).float()[0, 0]
            for p in MP.stream_paths(str(root), slot, WT.SPLIT, chip)
        ]
        # the layouts are permutations: map each position of a stream back by streaming the element indices
        E, ch = 2 * n, c1 - c0
        idx_gu = torch.arange(1, 2 * E * ch * d + 1, dtype=torch.float32)
        gi, ui = idx_gu[: E * ch * d].reshape(E, ch, d), idx_gu[E * ch * d :].reshape(E, ch, d)
        pos = ML.gate_up_stream(gi, ui, share).flatten().long()
        values = torch.zeros(2 * E * ch * d + 1)
        values[pos] = files[0].flatten()
        g_terms, u_terms = values[1:].reshape(2, E, ch, d)
        idx_dn = torch.arange(1, E * d * ch + 1, dtype=torch.float32).reshape(E, d, ch)
        pos = ML.down_stream(idx_dn, share).flatten().long()
        dvals = torch.zeros(E * d * ch + 1)
        dvals[pos] = files[1].flatten()
        d_terms = dvals[1:].reshape(E, d, ch)
        # entries 2 j, 2 j + 1: the two terms of slice j (2048 channels); the chip holds channels [c0, c1) of each
        for name, terms, full in (("gate", g_terms, gate), ("up", u_terms, up)):
            value = terms.reshape(n, 2, ch, d).sum(1)  # [slice, ch, d]
            want = stored[name].reshape(n, I, d)[:, c0:c1]
            assert torch.equal(value, want), (name, chip)
            assert_within_bfp(value.transpose(1, 2), full.reshape(n, I, d)[:, c0:c1].transpose(1, 2), 2.0**-6)
        value = d_terms.reshape(n, 2, d, ch).sum(1)  # [slice, d, ch]
        want = stored["down"].reshape(d, n, I).permute(1, 0, 2)[:, :, c0:c1]
        assert torch.equal(value, want), ("down", chip)
        full = down.reshape(d, n, I).permute(1, 0, 2)[:, :, c0:c1]
        err = (value - full).abs()
        # (down's operand is [channel, hidden]: runs along hidden, i.e. along dim 1 of [slice, d, ch])
        bound = run_max(full.transpose(1, 2)).transpose(1, 2) * 2.0**-6
        assert (err <= bound * (1 + 1e-6)).all()
    per_chip = WT.sizes()["dense MLP (5 layers, two BFP4 terms)"]["chip"] // 5
    on_disk = sum(p.stat().st_size for p in root.glob(f"layer{slot}/{WT.SPLIT}/chip*.tensorbin")) // 32
    assert 0 <= on_disk - per_chip < 8192, (on_disk, per_chip)
    print(f"\nHY4_DFLY2 dense layer {i} -> layer{slot}/{WT.SPLIT}: {info['bytes']} B on 32 chips in {seconds:.0f} s")


@needs_mock
def test_control_rounds_the_chips_operands():
    """The control's attention values are BFP8 of the operands the projection programs read (fused/projections
    layout.chip_weights of the layer's LayerWeights), at full dims, for two chips."""
    from models.experimental.hy4_preview.fused.projections import layout as L

    torch.manual_seed(4)
    c = AttentionConfig(norm_eps=1e-5)
    a = Hy4Attention(c)
    with torch.no_grad():
        for p in a.parameters():
            if p.ndim == 1:
                p.copy_(1 + 0.1 * torch.randn_like(p))
            p.copy_(p.to(torch.bfloat16).float())
    attention = {n: getattr(a, n).detach().clone() for n in Hy4Attention.PARAMETER_NAMES}
    lw = L.layer_weights(attention, None, None, cfg=c)
    C.control_attention(a, c)
    rounded = {n: getattr(a, n).detach() for n in Hy4Attention.PARAMETER_NAMES}
    lw_c = L.layer_weights(rounded, None, None, cfg=c)  # (q_a_layernorm is ones in the control: q_b as stored)
    for chip in (0, 31):
        want, got = L.chip_weights(lw, chip, False), L.chip_weights(lw_c, chip, False)
        for k in ("q_a", "gate", "o", "pool"):
            if k not in want:  # (the pool's tile columns are on chips 0 .. 17)
                continue
            assert torch.equal(got[k], C.bfp_values(want[k], "bfp8")), (k, chip)
        for k in ("q_b", "w_k", "w_v"):
            for x, y in zip(got[k], want[k]):
                assert torch.equal(x, C.bfp_values(y, "bfp8")), (k, chip)


# ---------------------------------------------------------------------------------------------------------------
# the host control against the fp32 reference
# ---------------------------------------------------------------------------------------------------------------
def test_control_against_fp32_small():
    model = small_model()
    embedding, lm_head = tables()
    result = C.agreement(model, embedding, lm_head, blocks=64, anchors=(TOPK + 2, 60), seed=1)
    print(
        f"\nHY4_DFLY2 host control, small dims, {result['slots']} slots: the row's own scalar {result['own']:.4f} "
        f"{result['own_by_slot']}; one constant (r(h) {result['fusion_constant']:.4f}, r(z) "
        f"{result['correction_constant']:.4f}) {result['const']:.4f} {result['const_by_slot']}"
    )
    # The toy drafter's margins are thin (vocab 101, every weight x 20): its figure is 0.85 (2026-12-08: tables alone
    # 0.98, the halves alone 0.94, the five layers alone 0.89). This bound is a smoke test of the machinery and
    # proves nothing about the formats (spec revision 3, ruling (c)); WP2's proof is test_shard_control's tensor
    # bound. Here the bound's id rule holds too: no id differs at a margin the logit error does not explain.
    assert result["own"] >= 0.8, result
    bound = C.tensor_bound(model, embedding, lm_head, blocks=16, anchors=(TOPK + 2, 60), seed=1)
    own = bound["own"]
    print(
        f"HY4_DFLY2 tensor bound, small dims: z PCC min {own['z_pcc_min']:.6f} mean {own['z_pcc_mean']:.6f}; c PCC "
        f"(prev forced) min {own['c_pcc_min']:.6f}; {len(own['differing'])} of {own['slots']} ids differ, "
        f"unexplained {own['unexplained']}; free-running equal {own['free_equal']:.4f}"
    )
    assert not own["unexplained"], own


def test_sizes_against_the_estimates():
    s = WT.sizes()
    MB = 1e6
    print(
        "\nHY4_DFLY2 sizes (mesh MB, chip MB): "
        + "; ".join(f"{k} {v['mesh'] / MB:.1f}, {v['chip'] / MB:.2f}" for k, v in s.items())
    )
    estimates = {  # spec 3.3, mesh MB
        "attention (5 layers, BFP8)": 5 * 282,
        "dense MLP (5 layers, two BFP4 terms)": 5 * 382,
        "fusion hidden half H''": 40,
        "correction halves G_h', U_h', D": 120,
        "fusion table T'": 1485,
        "correction tables TG, TU": 2970,
    }
    for k, mb in estimates.items():
        assert abs(s[k]["mesh"] / MB - mb) <= 0.05 * mb, (k, s[k]["mesh"] / MB, mb)


@needs_mock
@pytest.mark.skipif(
    os.environ.get("HY4_DFLY2_FULL_TEST") != "1",
    reason="full-dims conversion (7 GB of random weights): HY4_DFLY2_FULL_TEST=1",
)
def test_convert_full_dims(tmp_path):
    """The conversion of a whole drafter at Hy4's dims (random BF16 weights, not the shard): the dense FFN of all five
    layers and the four halves on all 32 chips; every loader's stamp check passes, fused/moe's own included."""
    from models.experimental.hy4_preview.fused.moe import prepare as MP

    cfg = D.Dfly2Config()
    g = torch.Generator().manual_seed(9)
    tensors = {
        name: (
            0.02 * torch.randn(shape, generator=g) if len(shape) == 2 else 1 + 0.1 * torch.randn(shape, generator=g)
        ).to(torch.bfloat16)
        for name, shape in WT.expected_shapes(cfg).items()
    }
    source = WT.Source(cfg, tensors=tensors)
    shard = WT.shard_stamp(fake_shard(tmp_path / WT.SHARD_FILE), samples=4, chunk=1024)
    want = WT.drafter_stamp(HY4_CONFIG, shard, drafter_revision="r" * 40, backbone_revision="r" * 40, cfg=cfg)
    out = tmp_path / "out"
    rec = WT.convert(out, source, want, parts=("dense", "halves"))
    print(f"\nHY4_DFLY2 full-dims conversion: {rec['bytes_written']} in {rec['seconds']} s")
    WT.check(out, want, "dense")
    WT.check(out, want, "halves")
    for i, slot in enumerate(WT.DRAFT_SLOTS):
        MP.check_stamp(str(WT.dense_root(out)), slot, WT.SPLIT, dense=True, model=None)
    assert len(list((out / "halves").rglob("*.tensorbin"))) == 4 * WT.CHIPS
    s = WT.sizes(cfg)
    assert 0 <= rec["bytes_written"]["halves"] - 4 * s["fusion hidden half H''"]["mesh"] < 4 * WT.CHIPS * 4096
    assert 0 <= rec["bytes_written"]["dense"] - s["dense MLP (5 layers, two BFP4 terms)"]["mesh"] < 5 * 64 * 8192


# ---------------------------------------------------------------------------------------------------------------
# shard 245 (not on this host: skipped)
# ---------------------------------------------------------------------------------------------------------------
def backbone_tables(cfg):
    """(embedding, lm_head) fp32: the backbone's from $HY4_DFLY2_BACKBONE (a checkpoint directory with an index:
    tencent/Hy4's shards 53 and 61 on this host), else random ones of the checkpoint's size."""
    root = os.environ.get("HY4_DFLY2_BACKBONE")
    if root:
        import safetensors

        weight_map = json.loads((Path(root) / "model.safetensors.index.json").read_text())["weight_map"]
        out = []
        for name in (WT.EMBEDDING, "lm_head.weight"):
            with safetensors.safe_open(str(Path(root) / weight_map[name]), framework="pt") as f:
                out.append(f.get_tensor(name).float())
        return out[0], out[1], f"{root}'s embed_tokens and lm_head"
    g = torch.Generator().manual_seed(0)
    embedding = (torch.randn(cfg.vocab_size, cfg.hidden_size, generator=g) * 0.02).to(torch.bfloat16).float()
    lm_head = (torch.randn(cfg.vocab_size, cfg.hidden_size, generator=g) * 0.02).to(torch.bfloat16).float()
    return embedding, lm_head, "a random embedding and head"


def test_shard_control():
    """WP2's proof (spec revision 3, ruling (c)): the host control against the fp32 reference on shard 245's weights,
    random latents / picks / hidden, 12 blocks, as a TENSOR bound: z PCC >= 0.998 every block and >= 0.999 in the
    mean; c PCC >= 0.997 on every slot with prev forced to the reference's ids; no id that differs at a top-1 /
    top-2 gap of at least twice the control's logit error. The free-running fraction of equal ids and the
    constant-scalar control's figures are printed and gate nothing (the 95 % id gate is WP9's, on real rows)."""
    if not SHARD or not Path(SHARD).is_file():
        pytest.skip(f"{WT.SHARD_ENV} does not name shard 245 ({WT.SHARD_FILE})")
    available_gb = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) / 2**20
    if available_gb < 60:
        pytest.skip(f"only {available_gb:.0f} GB of host memory available (two drafters of 13 GB in fp32 and tables)")
    source = WT.Source.from_shard(SHARD)
    stamp = WT.shard_stamp(SHARD)
    assert stamp["file"] == WT.SHARD_FILE and stamp["bytes"] > 6_582_933_122  # (the tensor data + the header)
    model = D.Hy4Dfly2.from_shard(SHARD)
    assert sum(p.numel() for p in model.parameters()) == 3_291_466_561 - 6_145
    parts = WT.Parts(source)
    folded = D.Folded(model, torch.zeros(1, model.cfg.hidden_size))
    for name, want in zip(WT.HALVES, (folded.H2, folded.Gh, folded.Uh, folded.D)):
        assert torch.equal(parts.halves()[name], want), name
    embedding, lm_head, which = backbone_tables(model.cfg)
    t0 = time.time()
    result = C.tensor_bound(model, embedding, lm_head, blocks=12, anchors=(2100, 3000), hidden_scale=1.0, seed=0)
    brief = {
        k: {f: (v if not isinstance(v, float) else round(v, 6)) for f, v in result[k].items()} for k in ("own", "const")
    }
    print(
        f"\nHY4_DFLY2 WP2 tensor bound, shard 245, {which}, {result['blocks']} blocks in {time.time() - t0:.0f} s: "
        f"{json.dumps(brief)}; constants r(h) {result['fusion_constant']:.4f} r(z) {result['correction_constant']:.4f}"
    )
    failures = C.bound_failures(result)
    assert not failures, failures
