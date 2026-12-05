# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The oracles on the REAL checkpoint, CPU only: the n-gram hash reproduces the stored tensors (small tensors only),
and single layers of each type load and run on a handful of tokens (one-layer slices; no full-model forward)."""

import torch

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import LM
from models.demos.blackhole.qwen4_35b_a3b.reference import build_ngram_hash_spec, ngram_token_ids
from models.demos.blackhole.qwen4_35b_a3b.tt.layer import DecoderLayer
from models.demos.blackhole.qwen4_35b_a3b.tt.model import text_rope
from models.demos.blackhole.qwen4_35b_a3b.tt.mtp import Mtp
from models.demos.blackhole.qwen4_35b_a3b.tt.ple import HostPLEEmbedding, derive_hash_spec
from models.demos.blackhole.qwen4_35b_a3b.tt.qsa import causal_mask

PLE = f"{LM}.layers.1.ple"


def test_ngram_hash_reproduces_the_stored_multipliers_vocab_sizes_and_offsets(checkpoint, real_config):
    stored = {
        n: checkpoint.tensor(f"{PLE}.ple_embedding.{n}")
        for n in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
    }
    spec = derive_hash_spec(real_config)
    assert torch.equal(stored["layer_multipliers"], spec.layer_multipliers)
    assert torch.equal(stored["ngram_heads_vocab_sizes"], spec.head_vocab_sizes)
    assert torch.equal(stored["ngram_heads_offsets"], spec.head_offsets)
    assert stored["layer_multipliers"].tolist() == [23703573157769, 20109073645365, 8052911324071]
    assert (
        stored["ngram_heads_vocab_sizes"].tolist()[0] == 10000019
        and stored["ngram_heads_offsets"].tolist()[-1] == 150002747
    )
    # convention check (PLE layer index): the hash index is the position in ple_layer_ids (0), NOT the decoder layer (1)
    other = build_ngram_hash_spec(
        real_config.vocab_size, 3, 8, 10_000_000, 1, real_config.ple_seed, real_config.ngram_divisible_by
    )
    assert not torch.equal(stored["layer_multipliers"], other.layer_multipliers)
    assert not torch.equal(stored["ngram_heads_vocab_sizes"], other.head_vocab_sizes)
    # the table: 128 equal shards that exactly cover the padded vocabulary
    rows = {checkpoint.metadata(f"{PLE}.ple_embedding.ngram_embedding.shard_{k}.weight").shape for k in range(128)}
    assert rows == {(1250028, 128)} and 128 * 1250028 == spec.padded_vocab_size == 160003584


def test_real_table_lookup_reads_exactly_the_hashed_rows(checkpoint, real_config):
    embedding = HostPLEEmbedding(checkpoint, real_config)  # verifies the stored hash tensors on construction
    ids = torch.tensor([[17, 248043, real_config.eos_token_id, 5]])
    rows, context = embedding.lookup(ids)
    assert rows.shape == (1, 4, 2048) and rows.dtype == torch.bfloat16 and torch.equal(context, ids[:, -2:])
    head_ids, _ = ngram_token_ids(ids, None, real_config.eos_token_id, embedding.spec)
    per_shard = embedding.rows_per_shard
    for t in (0, 3):
        want = [
            checkpoint.tensor_slice(embedding.table_names[i // per_shard], (i % per_shard, slice(None)))
            for i in head_ids[0, t].tolist()
        ]
        assert torch.equal(rows[0, t], torch.cat(want))


def _bf16_inputs(config, tokens, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, tokens, config.residual_width, generator=g).bfloat16()


def test_real_gdn_layer_with_ple_decode_matches_prefill(checkpoint, real_config):
    layer = DecoderLayer.load(checkpoint, real_config, layer=1)  # a GDN layer that also carries the PLE
    assert layer.ple is not None and layer.kind == "linear_attention"
    ids = torch.tensor([[11, 22, 33, 44, 55, 66]])
    hidden = _bf16_inputs(real_config, 6, 0)
    full, state_full, aux = layer.forward(hidden, input_ids=ids)
    assert full.shape == hidden.shape and full.dtype == torch.bfloat16 and torch.isfinite(full.float()).all()
    assert aux.routing.indices.shape == (6, 8) and aux.selected_tokens is None
    assert torch.equal(layer.forward(hidden, input_ids=ids)[0], full)
    out, state, _ = layer.forward(hidden[:, :4], input_ids=ids[:, :4])
    rows = [out]
    for t in (4, 5):
        step, state, _ = layer.forward(hidden[:, t : t + 1], input_ids=ids[:, t : t + 1], state=state)
        rows.append(step)
    got = torch.cat(rows, 1).float()
    relative = (got - full.float()).norm() / full.float().norm()
    assert relative < 0.005, f"bf16 chunk-vs-step relative L2 {relative:.4f}"
    assert state.attention.recurrent.shape == (1, 32, 128, 128) and state.attention.recurrent.dtype == torch.float32
    assert state.ple.conv.shape == (1, 8192, 9) and state_full.ple.token_context.tolist() == [[55, 66]]


def test_real_qsa_layer_and_mtp_layer_load_and_run(checkpoint, real_config):
    hidden = _bf16_inputs(real_config, 5, 1)
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    positions = text_rope(real_config, batch=1, length=5, dtype=torch.bfloat16)
    mask = causal_mask(1, 5)
    for kwargs in ({"layer": 3}, {"mtp": 0}):  # backbone QSA layer and the MTP layer share the layer code and layout
        layer = DecoderLayer.load(checkpoint, real_config, **kwargs)
        assert layer.kind == "full_attention" and layer.ple is None
        out, state, aux = layer.forward(hidden, input_ids=ids, position_embeddings=positions, attention_mask=mask)
        assert out.shape == hidden.shape and torch.isfinite(out.float()).all()
        assert state.attention.keys.shape == (1, 2, 5, 256) and aux.selected_tokens.shape == (1, 1, 5, 5)
        assert torch.equal(aux.selected_tokens[0, 0], mask[0, 0])  # 5 tokens < budget: dense
    mtp = Mtp.load(checkpoint, real_config)
    embedding = torch.randn(1, 3, 2048).bfloat16()
    stream = mtp.fuse(embedding, hidden[:, :3], hidden_norm="stream")
    global_ = mtp.fuse(embedding, hidden[:, :3], hidden_norm="global")
    assert stream.shape == global_.shape == (1, 3, 8192)
    assert torch.isfinite(stream.float()).all() and torch.isfinite(global_.float()).all()
    assert not torch.equal(stream, global_)  # both granularities run on the real weights; which one is right is open
