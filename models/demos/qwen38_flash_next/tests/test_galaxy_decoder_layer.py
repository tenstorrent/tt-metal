# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Flash-Next decoder layer on Galaxy (8, 4) vs the official HF Qwen4ExpTextDecoderLayer
(random weights, real Flash-Next dims except 64 experts and a small n-gram vocabulary).

Three layers: 0 (GDN), 3 (gated attention) and 1 (GDN + PLE). Each test checks a prefill, then
QWEN38_DECODE_STEPS single-token decode steps from its state (0: prefill only). Each mesh row gets its own
residual streams and tokens; every chip must match its row's reference, for the new residual and for the outputs
of the layer's two blocks (the GDN / attention mixer and the MoE): the blocks add a few percent to the residual, so
the residual PCC on its own would hide a broken block.

The blocks are checked on their outputs, not on the update new - old residual: the residual is bf16 with streams
scaled up to 4x, whose rounding step (~0.016 at 4) is as large as an attention update, so the update PCC stays
below 0.99 even for an exact device (bf16-rounding the HF output alone gives ~0.98 in prefill, ~0.965 in decode).
The MoE reference is routed to the experts the device picked, as in test_galaxy_moe.py: bf16 router logits may
legitimately swap experts whose logits tie within rounding.

Reference vs device: the HF reference is ONE causal pass over the whole sequence (prefill + decode tokens) with no
cache, while the TT layer runs stateful: a prefill, then one token per decode step from the state the previous
step left (GDN recurrent and conv state or the attention KV cache, and the PLE n-gram context and conv history).
Causality makes the full-pass output at position t the exact target for decode step t, so every decode step checks
the carried state; with QWEN38_DECODE_STEPS >= 2 that includes state written by the decode path itself, not only
by the prefill.

The reference is computed when the test runs (no golden files). The PLE layer runs host n-gram hashing and
lookup (here from the HF layer's small random table), one token stream per mesh row, and the device PLE.
"""

import os
from functools import partial

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import assert_rows_match, parametrize_galaxy, pcc, per_device, to_rows
from models.demos.qwen38_flash_next.tt.decoder_layer import Qwen38FlashNextDecoderLayer
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.ngram_embedding import NGramConfig, Qwen38NGramEmbedding
from models.demos.qwen38_flash_next.tt.slot_attention import PrefillChunk
from models.demos.qwen38_flash_next.tt.slots import (
    SKIP,
    DecodeKeep,
    SlotPass,
    per_chip,
    per_chip_local,
    per_chip_positions,
)
from models.tt_transformers.tt.ccl import TT_CCL

PCC = 0.99
N_EXPERTS = 64
STREAM_SCALES = (0.5, 1.0, 2.0, 4.0)
# Decoder layer per variant and its prefill length (GDN prefill runs in chunks of 128).
LAYERS = {"gdn": (0, 128), "attention": (3, 64), "ple": (1, 128)}
# Consecutive decode steps checked after the prefill (QWEN38_DECODE_STEPS; 0 checks the prefill only). The default
# runs several, so the state each decode step writes is read by the next one.
DECODE_STEPS = int(os.environ.get("QWEN38_DECODE_STEPS", "3"))
# Decode steps of the one-user-per-chip test: enough for several pause / resume cycles of each user.
SLOT_DECODE_STEPS = max(DECODE_STEPS, 7)
# The SDPA kernel packs with L1 accumulation in its softmax row reductions regardless of the compute config, and
# ttsim does not model it (Disable_pack_zero_flags): the attention layer runs on hardware only.
VARIANTS = [
    "gdn",
    pytest.param(
        "attention",
        marks=pytest.mark.skipif(ON_SIMULATOR, reason="SDPA uses packer L1 accumulation, which ttsim does not model"),
    ),
    "ple",
]


class _HFNgramTable:
    """Checkpoint stand-in for Qwen38NGramEmbedding: rows of the HF layer's (small, random) n-gram table."""

    def __init__(self, hf_layer):
        self.weight = hf_layer.ple.ple_embedding.ngram_embedding.weight.detach().to(torch.bfloat16)

    def ngram_table(self):
        return lambda rows: self.weight[torch.as_tensor(rows, dtype=torch.long)]


def _ngram(mesh_device, cfg, hf_layer):
    e = hf_layer.ple.ple_embedding
    ngram_cfg = NGramConfig(
        vocab_size=e.unigram_vocab_size,
        ngram_vocab_size_base=e.ngram_vocab_size_base,
        seed=e.seed,
        eos_token_id=e.eos_token_id,
        ngram_size=e.ngram_size,
        heads_per_ngram=e.heads_per_ngram,
        embed_dim=cfg.ple_embed_dim,
        ple_layer_index=e.ple_layer_index,
    )
    return Qwen38NGramEmbedding(mesh_device, ngram_cfg, _HFNgramTable(hf_layer))


def _args(mesh_device):
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=256)
    assert (args.tp, args.tp_axis, args.is_2d_tp) == (4, 1, True)
    args.moe_num_experts = N_EXPERTS
    return args


def _inputs(rows, tokens, cfg, seed):
    g = torch.Generator().manual_seed(seed)
    scales = torch.tensor(STREAM_SCALES).repeat_interleave(cfg.hidden_size)
    h = (torch.randn(rows, tokens, cfg.hc_count * cfg.hidden_size, generator=g) * scales).to(torch.bfloat16)
    ids = torch.randint(0, cfg.vocab_size, (rows, tokens), generator=g)
    return h, ids


def _assert_same_bf16_weights(hf_layer, sd):
    """Every HF parameter (attention / GDN, both hyper-connections, the whole MoE, the PLE) is bf16-rounded and
    handed to the TT layer unchanged: sd holds exactly the values the HF reference runs with."""
    for name, p in hf_layer.named_parameters():
        assert name in sd, f"{name} is not passed to the TT layer"
        assert sd[name].dtype == torch.bfloat16, f"{name}: passed as {sd[name].dtype}, expected bf16"
        assert torch.equal(sd[name].float(), p.float()), f"{name}: HF runs with values that are not bf16-rounded"


def _upload_rows(mesh_device, x):
    """Upload x [rows, 1, N, 4H], one row per mesh row; check the rows differ and every chip holds its own row."""
    for r in range(x.shape[0]):
        for s in range(r + 1, x.shape[0]):
            assert not torch.equal(x[r], x[s]), f"input rows {r} and {s} are identical"
    x_tt = to_rows(mesh_device, x)
    on_chip = per_device(mesh_device, x_tt)
    for r in range(mesh_device.shape[0]):
        for c in range(mesh_device.shape[1]):
            assert torch.equal(on_chip[r, c], x[r, 0].float()), f"chip (row {r}, col {c}) does not hold row {r}'s input"
    return x_tt


def _per_chip(mesh_device, t):
    """t read back as [rows, cols, N, H]; also takes the [1, N, H] output some GDN paths return."""
    rows, cols = mesh_device.shape
    out = ttnn.to_torch(
        t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, 1))
    )
    return out.reshape(rows, cols, -1, t.shape[-1]).float()


def _record_blocks(mesh_device, layer):
    """Wrap the layer's mixer (GDN / attention) and MoE so each forward records, per chip, the mixer output, the
    MoE output and the experts the device router picked, read back before the layer frees them."""
    got = {}

    def record(fn, key, read):
        def wrapped(*args, **kwargs):
            out = fn(*args, **kwargs)
            got[key] = read(out)
            return out

        return wrapped

    def read_indices(routed):
        idx = ttnn.typecast(routed[0], ttnn.uint32)
        out = per_device(mesh_device, idx).long()  # [rows, cols, N, k]
        ttnn.deallocate(idx)
        return out

    for name in ("forward_prefill", "forward_decode"):
        setattr(layer.attention, name, record(getattr(layer.attention, name), "mixer", partial(_per_chip, mesh_device)))
    layer.moe.route = record(layer.moe.route, "experts", read_indices)
    layer.moe.forward = record(layer.moe.forward, "moe", partial(_per_chip, mesh_device))
    return got


def _hf_blocks(hf_layer, cfg, h, ids):
    """One causal pass of the HF layer -> (new residual [B, T, 4H], mixer output [B, T, H], MoE input [B, T, H])."""
    mixer = hf_layer.linear_attn if hf_layer.layer_type == "linear_attention" else hf_layer.self_attn
    got = {}

    def keep_mixer_out(module, args, out):
        got["mixer"] = (out[0] if isinstance(out, tuple) else out).detach().clone()

    def keep_moe_in(module, args):
        got["moe_in"] = args[0].detach().clone()

    hooks = [mixer.register_forward_hook(keep_mixer_out), hf_layer.mlp.register_forward_pre_hook(keep_moe_in)]
    try:
        out = ref.run_decoder_layer(hf_layer, cfg, h, ids)
    finally:
        for hook in hooks:
            hook.remove()
    return out, got["mixer"], got["moe_in"]


def _check(mesh_device, layer, hf_layer, out_tt, dev, reference, mixer_ref, moe_in, what):
    """New residual, mixer output and MoE output, every chip vs its own row's reference. The MoE reference runs
    on the HF MoE input, routed to the experts the device picked (columns of a row route identically: column 0)."""
    out = per_device(mesh_device, out_tt)
    ttnn.deallocate(out_tt)
    assert out.shape[-1] == reference.shape[-1], f"{what}: residual width {out.shape[-1]} != {reference.shape[-1]}"
    full = assert_rows_match(out, reference, PCC, f"{what} residual")
    mixer_name = "GDN" if layer.is_linear else "attention"
    mixer = assert_rows_match(dev["mixer"], mixer_ref, PCC, f"{what} {mixer_name} output")
    moe_ref = torch.stack(
        [ref.run_moe(hf_layer.mlp, moe_in[r], indices=dev["experts"][r, 0]) for r in range(moe_in.shape[0])]
    )
    moe = assert_rows_match(dev["moe"], moe_ref, PCC, f"{what} MoE output")
    print(f"{what}: PCC residual {full:.6f}, {mixer_name} {mixer:.6f}, MoE {moe:.6f}")


@torch.no_grad()
@parametrize_galaxy()
# A whole layer takes ~55 min on the simulator (the GDN layer prefill), over run_sim.sh's default 30 min.
@pytest.mark.timeout(5400)
@pytest.mark.parametrize("variant", VARIANTS)
def test_decoder_layer_matches_hf(mesh_device, variant):
    layer_idx, seq_len = LAYERS[variant]
    args = _args(mesh_device)
    cfg = ref.text_config(num_experts=N_EXPERTS, ngram_vocab_size_base=ref.TEST_NGRAM_VOCAB_BASE)
    assert args.attention_type_list[layer_idx] == cfg.layer_types[layer_idx]
    assert (layer_idx in args.ple_layer_ids) == (variant == "ple")
    hf_layer = ref.decoder_layer(cfg, layer_idx)
    ngram = _ngram(mesh_device, cfg, hf_layer) if variant == "ple" else None
    sd = ref.state_dict(hf_layer)
    _assert_same_bf16_weights(hf_layer, sd)
    layer = Qwen38FlashNextDecoderLayer(mesh_device, args, sd, layer_idx, TT_CCL(mesh_device), ngram=ngram)
    layer.reset_state()
    dev = _record_blocks(mesh_device, layer)

    h, ids = _inputs(mesh_device.shape[0], seq_len + DECODE_STEPS, cfg, seed=layer_idx + 1)
    # One causal pass gives the target of the prefill and of every decode step (see the module docstring).
    reference, mixer_ref, moe_in = _hf_blocks(hf_layer, cfg, h, ids if variant == "ple" else None)
    check = partial(_check, mesh_device, layer, hf_layer)

    rope = {}
    if not layer.is_linear:
        rope["cos"], rope["sin"] = args.rope_tables.prefill(mesh_device, seq_len)
    h_tt = _upload_rows(mesh_device, h[:, None, :seq_len])
    # TEN-39: asynchronous N-gram lookup.
    pending_ngram = None
    if layer.ple is not None:
        pending_ngram = layer.ngram.start_lookup(
            ids[:, :seq_len],
            previous_context=layer.ple_state.token_context,
        )

    out = layer.forward(
        h_tt,
        mode="prefill",
        ple_input_ids=ids[:, :seq_len],
        pending_ngram=pending_ngram,
        **rope,
    )
    ttnn.deallocate(h_tt)
    prefill = slice(0, seq_len)
    check(
        out,
        dev,
        reference[:, prefill],
        mixer_ref[:, prefill],
        moe_in[:, prefill],
        f"layer {layer_idx} ({variant}) S={seq_len}",
    )

    for step in range(DECODE_STEPS):
        t = seq_len + step
        if not layer.is_linear:
            pos = torch.tensor([t], dtype=torch.int32)
            rope["cos"], rope["sin"] = args.rope_tables.decode(mesh_device, pos)
            rope["position_tensor"] = ttnn.from_torch(
                pos, dtype=ttnn.int32, device=mesh_device, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device)
            )
        h_tt = _upload_rows(mesh_device, h[:, None, t : t + 1])
        pending_ngram = None
        if layer.ple is not None:
            pending_ngram = layer.ngram.start_lookup(
                ids[:, t : t + 1],
                previous_context=layer.ple_state.token_context,
            )

        out = layer.forward(
            h_tt,
            mode="decode",
            ple_input_ids=ids[:, t : t + 1],
            pending_ngram=pending_ngram,
            **rope,
        )
        ttnn.deallocate(h_tt)
        token = slice(t, t + 1)
        check(
            out,
            dev,
            reference[:, token],
            mixer_ref[:, token],
            moe_in[:, token],
            f"layer {layer_idx} ({variant}) decode {step}",
        )
    print(f"layer {layer_idx} ({variant}): prefill S={seq_len} + {DECODE_STEPS} decode step(s) checked")


# ------------------------------------------------------------------------------------------- one user per chip
SLOT_CHUNK = 128


def _slot_lengths(n_users):
    """Prompt lengths of the users: most span two chunks, one ends exactly at the first chunk's end, one inside it."""
    lengths = 130 + (torch.arange(n_users) * 7) % 127
    lengths[1], lengths[2] = SLOT_CHUNK, 40
    return lengths


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(5400)
@pytest.mark.skipif(ON_SIMULATOR, reason="one user per chip runs sparse_sdpa: hardware only")
@pytest.mark.parametrize("variant", ["gdn", "attention", "ple"])
def test_decoder_layer_slots_matches_hf(mesh_device, variant):
    """The layer with one user per chip (slot_users): user i on chip (i // cols, i % cols), 32 users with prompts of
    different lengths prefilled together in chunks of 128 (GDN and PLE with per-row valid tokens, attention per chip),
    then decode steps at their own positions. Every user's new residual and block (GDN / attention) output must match
    HF on its own sequence. Users sit out decode steps in a rotating pattern (every third user per step, a different
    third each step, all users in the last one): every user pauses and resumes several times, at different positions
    from its neighbours, and must resume from unchanged state (GDN recurrent state and conv window, PLE history and
    n-gram context, KV cache)."""
    layer_idx, _ = LAYERS[variant]
    rows, cols = mesh_device.shape
    n_users = rows * cols
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=3 * SLOT_CHUNK)
    args.moe_num_experts = N_EXPERTS
    cfg = ref.text_config(num_experts=N_EXPERTS, ngram_vocab_size_base=ref.TEST_NGRAM_VOCAB_BASE)
    hf_layer = ref.decoder_layer(cfg, layer_idx)
    ngram = _ngram(mesh_device, cfg, hf_layer) if variant == "ple" else None
    layer = Qwen38FlashNextDecoderLayer(
        mesh_device, args, ref.state_dict(hf_layer), layer_idx, TT_CCL(mesh_device), ngram=ngram, slot_users=cols
    )
    layer.restart_users(torch.ones(rows, cols, dtype=torch.bool))
    lengths = _slot_lengths(n_users)
    grid = lengths.reshape(rows, cols)
    h, ids = _inputs(n_users, 2 * SLOT_CHUNK + SLOT_DECODE_STEPS, cfg, seed=layer_idx + 11)
    reference, mixer_ref, _ = _hf_blocks(hf_layer, cfg, h, ids if variant == "ple" else None)

    mixer = {}
    attend = layer._attend_slots

    def keep_mixer(x, slots):
        y = attend(x, slots)
        mixer["out"] = per_device(mesh_device, y)  # [rows, cols, cols * N, H] (the same on a row's chips)
        return y

    layer._attend_slots = keep_mixer
    got = {i: ([], []) for i in range(n_users)}  # user -> (residual parts, mixer parts)
    for start in range(0, 2 * SLOT_CHUNK, SLOT_CHUNK):
        n = SLOT_CHUNK
        valid = (grid - start).clamp(0, n)
        ends = (grid > start) & (grid <= start + n)
        h_row = torch.zeros(rows, 1, cols * n, h.shape[-1])
        chunk_ids = torch.zeros(rows, cols, n, dtype=torch.long)
        for i in range(n_users):
            r, c = divmod(i, cols)
            v = int(valid[r, c])
            h_row[r, 0, c * n : c * n + v] = h[i, start : start + v].float()
            chunk_ids[r, c, :v] = ids[i, start : start + v]
        piece = PrefillChunk.build(mesh_device, start, n, valid, ends, 4)
        cos, sin = args.rope_tables.prefill(mesh_device, n, start=start)
        step = SlotPass("prefill", chunk_ids, valid, cos=cos, sin=sin, chunk=piece)
        out = per_device(
            mesh_device, layer.forward(to_rows(mesh_device, h_row.to(torch.bfloat16)), mode="prefill", slots=step)
        )
        piece.free()
        for i in range(n_users):
            r, c = divmod(i, cols)
            v = int(valid[r, c])
            got[i][0].append(out[r, 0, c * n : c * n + v])
            got[i][1].append(mixer["out"][r, 0, c * n : c * n + v])
    for i in range(n_users):
        L = int(lengths[i])
        for what, parts, expected in (("residual", got[i][0], reference), ("block", got[i][1], mixer_ref)):
            p = pcc(torch.cat(parts), expected[i, :L])
            assert p >= PCC, f"layer {layer_idx} ({variant}) user {i} prefill {L} {what}: PCC {p:.6f}"
    print(
        f"layer {layer_idx} ({variant}): {n_users} users of {int(lengths.min())}..{int(lengths.max())} tokens match HF"
    )

    taken = torch.zeros(rows, cols, dtype=torch.long)  # decode steps each user has taken
    for s in range(SLOT_DECODE_STEPS):
        active = torch.ones(rows, cols, dtype=torch.bool)
        if s < SLOT_DECODE_STEPS - 1:
            active.view(-1)[s % 3 :: 3] = False  # paused this step; they decode the same position on their next
        positions = grid + taken
        h_row = torch.zeros(rows, 1, cols, h.shape[-1])
        tok = torch.zeros(rows, cols, 1, dtype=torch.long)
        for i in range(n_users):
            r, c = divmod(i, cols)
            h_row[r, 0, c] = h[i, int(positions[r, c])].float()
            tok[r, c, 0] = ids[i, int(positions[r, c])]
        cos_h, sin_h = args.rope_tables.host(positions.flatten())
        shape = (rows, cols, 1, cos_h.shape[-1])
        cos, sin = (
            per_chip(mesh_device, t.reshape(shape), ttnn.bfloat16, layout=ttnn.TILE_LAYOUT) for t in (cos_h, sin_h)
        )
        write = per_chip_positions(mesh_device, torch.where(active, positions, torch.tensor(SKIP)))
        keep = DecodeKeep(**{k: per_chip_local(mesh_device, v, dt) for k, (v, dt) in DecodeKeep.host(active).items()})
        ngram_in = {layer_idx: layer.decode_ngram(tok[..., 0], active)} if variant == "ple" else None
        step = SlotPass(
            "decode",
            tok,
            active.long(),
            cos=cos,
            sin=sin,
            rows=write,
            positions=positions,
            active=active,
            ngram=ngram_in,
            keep=keep,
        )
        out = per_device(
            mesh_device, layer.forward(to_rows(mesh_device, h_row.to(torch.bfloat16)), mode="decode", slots=step)
        )
        for t in [cos, sin, write, *(getattr(keep, k) for k in DecodeKeep.NAMES), *(ngram_in or {}).values()]:
            ttnn.deallocate(t)
        for i in range(n_users):
            r, c = divmod(i, cols)
            if not active[r, c]:
                continue
            t = int(positions[r, c])
            for what, value, expected in (
                ("residual", out[r, 0, c], reference),
                ("block", mixer["out"][r, 0, c], mixer_ref),
            ):
                p = pcc(value, expected[i, t])
                assert p >= PCC, f"layer {layer_idx} ({variant}) user {i} decode at {t} {what}: PCC {p:.6f}"
        taken += active.long()
    assert int(taken.min()) >= 2, "every user must decode across its pauses"
    print(f"layer {layer_idx} ({variant}): {SLOT_DECODE_STEPS} decode steps of {n_users} users match HF")
