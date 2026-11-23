# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The fused input projections (QWEN38_FUSED_PROJ, RunConfig.fused_projections): the GDN's [qkv | z | a | b] weight
and the one-user-per-chip attention's [q | k | v | gate] weight, one matmul each.

- Host (no device): the fused weights' columns are the separate projections' columns, so x @ fused, split, equals the
  separate products exactly (fp32).
- Galaxy: the bounded random-weight stack of test_galaxy_slots (layers 0-3: GDN, GDN + PLE, GDN, attention) built
  from the same weights with the projections separate, run, its outputs copied to the host and the model freed; then
  built fused and run the same way (only one model on the mesh at a time). Four users of different rows and columns
  are prefilled together and decode teacher-forced. Compared, fused vs separate: the last-prompt-token and every
  decode step's logits (PCC, same argmax) and every layer's block output (the GDN's or the attention's, after its
  all-reduce, before the hyper-connection) for every prompt token and decode step. Prompt outputs are compared per
  GDN prefill chunk, so a divergence that starts at a chunk boundary is not averaged away by the rest of the prompt.
  The cases (CASES) put prompt ends and decode positions on and around the GDN prefill chunk (PREFILL_CHUNK), the
  prefill pass (SLOT_PREFILL_CHUNK_TOKENS), the QSA dense / sparse switch and a QSA decode-width change;
  test_cases_cross_their_boundaries checks on the host that they do. "long" is marked slow.
  Not bit-exact: the bfloat8_b weights share an exponent per 16 values, and the fused weights group the columns
  (GDN: the small a / b; attention: q / gate de-interleaved) with different neighbours.
"""

import gc
import os
from dataclasses import dataclass, replace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen36.tt import tp_common as tpc
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc

# Logits, fused vs separate.
PCC = 0.999
# Block outputs, fused vs separate, per GDN prefill chunk of a prompt and per decode step. The only difference between
# the two models is the bfloat8_b rounding of the regrouped projection columns (a shared exponent per 16 values): a
# relative error of about 2^-7 on some weights, so a block output's PCC stays above 0.9999 in one layer. The thresholds
# leave room for that error carried through four layers' residual.
# - attention: q / k / v / gate are plain projections of the token's input; the error does not accumulate over tokens.
ATTENTION_PCC = 0.999
# - GDN: a / b set each token's decay and write strength, and the recurrent state carries their error into every
#   later token of the prompt and the decode: twice the attention's room.
GDN_PCC = 0.998
# The QSA key-block size of the checkpoint (text config indexer_compress_ratio): the dense / sparse switch and the
# decode widths below are counted in these blocks.
QSA_BLOCK_TOKENS = 4


def test_fused_attention_weight_is_the_separate_projections():
    """prepare_attn_qkv_deint [q | k | v | gate] (every head on the chip) vs q_proj (q / gate interleaved per head),
    k_proj, v_proj."""
    g = torch.Generator().manual_seed(0)
    nh, nkv, hd, dim, n = 4, 2, 64, 96, 5
    q_proj = torch.randn(nh * 2 * hd, dim, generator=g)
    k_proj = torch.randn(nkv * hd, dim, generator=g)
    v_proj = torch.randn(nkv * hd, dim, generator=g)
    x = torch.randn(n, dim, generator=g)
    fused = tpc.prepare_attn_qkv_deint(q_proj, k_proj, v_proj, nh, hd, nkv * hd, 1)
    y = x @ fused.T
    qg = (x @ q_proj.T).reshape(n, nh, 2, hd)
    q, gate = qg[:, :, 0].reshape(n, nh * hd), qg[:, :, 1].reshape(n, nh * hd)
    k, v = x @ k_proj.T, x @ v_proj.T
    expected = torch.cat([q, k, v, gate], dim=-1)
    assert torch.equal(y, expected)


@pytest.mark.parametrize("tp", [1, 4])
def test_fused_gdn_weight_is_the_separate_projections(tp):
    """load_gdn_weights_tp's [qkv | z | a | b] per device (the fused branch) vs the separate qkvz and ab weights."""
    g = torch.Generator().manual_seed(1)
    dim, n = 64, 3
    qkv_per, z_per, nv_per = 48, 32, 2
    qkv_re = torch.randn(tp * qkv_per, dim, generator=g)
    z_w = torch.randn(tp * z_per, dim, generator=g)
    a_w = torch.randn(tp * nv_per, dim, generator=g)
    b_w = torch.randn(tp * nv_per, dim, generator=g)
    x = torch.randn(n, dim, generator=g)

    def per_device(*blocks):
        return torch.cat([torch.cat([w[d * s : (d + 1) * s] for w, s in blocks], dim=0) for d in range(tp)], dim=0)

    fused = per_device((qkv_re, qkv_per), (z_w, z_per), (a_w, nv_per), (b_w, nv_per))
    qkvz = per_device((qkv_re, qkv_per), (z_w, z_per))
    ab = per_device((a_w, nv_per), (b_w, nv_per))
    w_f, w_qkvz, w_ab = fused.shape[0] // tp, qkvz.shape[0] // tp, ab.shape[0] // tp
    for d in range(tp):  # device d's slice of the fused output is its qkvz slice then its ab slice
        y = x @ fused[d * w_f : (d + 1) * w_f].T
        assert torch.equal(y[:, :w_qkvz], x @ qkvz[d * w_qkvz : (d + 1) * w_qkvz].T)
        assert torch.equal(y[:, w_qkvz:], x @ ab[d * w_ab : (d + 1) * w_ab].T)


# ------------------------------------------------------------------------------------------- Galaxy scenario
def _gdn_chunk():
    from models.demos.qwen38_flash_next.tt.model import PREFILL_CHUNK

    return PREFILL_CHUNK


def _prefill_pass():
    from models.demos.qwen38_flash_next.tt.model import SLOT_PREFILL_CHUNK_TOKENS

    return SLOT_PREFILL_CHUNK_TOKENS


@dataclass(frozen=True)
class Case:
    """prompts {slot: prompt length} (slots 0, 5, 18, 31: rows 0, 1, 4, 7, columns 0, 1, 2, 3), decode steps of every
    user after the prefill, max_seq_len of the model; covers: the boundaries the case crosses (_boundaries_crossed)."""

    prompts: dict
    decode_steps: int
    max_seq_len: int
    covers: frozenset


# Decode steps of every case: enough for each decode crossing of CASES (test_cases_cross_their_boundaries).
DECODE_STEPS = 8


def _cases():
    from models.demos.qwen38_flash_next.tests.test_galaxy_slots import MAX_SEQ_LEN

    gdn, pass_ = _gdn_chunk(), _prefill_pass()
    return {
        # One prefill pass. Slot 18 ends on a GDN chunk boundary and is the longest: its decode crosses from the QSA
        # indexer's dense rows into the sparse ones and widens the decode width; slot 0's decode crosses that chunk
        # boundary, slot 5's the first one; slot 31 ends one token into its second chunk.
        "short": Case(
            prompts={0: 2 * gdn - 2, 5: gdn - 2, 18: 2 * gdn, 31: gdn + 1},
            decode_steps=DECODE_STEPS,
            max_seq_len=MAX_SEQ_LEN,
            covers=frozenset({"gdn_chunk_prefill", "gdn_chunk_decode", "qsa_dense_to_sparse", "qsa_width_decode"}),
        ),
        # Two prefill passes. Slot 0's decode crosses the pass boundary; slot 5 ends one token into the second pass;
        # slot 18 ends inside a GDN chunk of the second pass; slot 31 ends in the first pass and waits in the second.
        "long": Case(
            prompts={0: pass_ - DECODE_STEPS // 2, 5: pass_ + 1, 18: pass_ + 2 * gdn + gdn // 2, 31: pass_ // 2},
            decode_steps=DECODE_STEPS,
            max_seq_len=2 * pass_,  # room for two passes
            covers=frozenset({"gdn_chunk_prefill", "gdn_chunk_decode", "pass_prefill", "pass_decode", "pass_wait"}),
        ),
    }


def _decode_widths(case):
    """QSA decode width (slot_attention.decode_width of the longest active prefix) of each decode step of the case."""
    from models.demos.qwen38_flash_next.tests.test_galaxy_slots import BUDGET
    from models.demos.qwen38_flash_next.tt.slot_attention import decode_width

    block_topk = BUDGET // QSA_BLOCK_TOKENS
    # The block cache holds max_seq_len rounded up to whole tiles of blocks (Qwen38QSAIndexer.reset_state).
    align = QSA_BLOCK_TOKENS * ttnn.TILE_SIZE
    cache_rows = -(-case.max_seq_len // align) * align // QSA_BLOCK_TOKENS
    longest = max(case.prompts.values())
    return [
        decode_width((longest + t + 1) // QSA_BLOCK_TOKENS, block_topk, cache_rows) for t in range(case.decode_steps)
    ]


def _boundaries_crossed(case):
    """The boundaries the case's prompts end on or decode across -> set of names (Case.covers)."""
    from models.demos.qwen38_flash_next.tests.test_galaxy_slots import BUDGET
    from models.demos.qwen38_flash_next.tt.model import prefill_passes

    gdn, pass_ = _gdn_chunk(), _prefill_pass()
    # Queries below this position see at most block_topk complete blocks and keep every token (IndexerConfig).
    dense_rows = BUDGET + QSA_BLOCK_TOKENS - 1
    crossed = set()
    for n in case.prompts.values():
        decoded = range(n, n + case.decode_steps)  # positions of the decoded tokens
        if n % gdn in (0, 1) and n > 1:  # ends on a chunk boundary or one token past it
            crossed.add("gdn_chunk_prefill")
        if any(p % gdn == 0 for p in decoded[1:]):
            crossed.add("gdn_chunk_decode")
        if n > pass_ and n % pass_ <= gdn:  # its last pass holds at most one GDN chunk
            crossed.add("pass_prefill")
        if any(p % pass_ == 0 for p in decoded[1:]):
            crossed.add("pass_decode")
        if n - 1 < dense_rows <= n + case.decode_steps - 1:
            crossed.add("qsa_dense_to_sparse")
    if len(prefill_passes(max(case.prompts.values()), pass_)) > len(prefill_passes(min(case.prompts.values()), pass_)):
        crossed.add("pass_wait")  # a user that ended in an earlier pass waits while the longest one continues
    if len(set(_decode_widths(case))) > 1:
        crossed.add("qsa_width_decode")
    return crossed


@pytest.mark.parametrize("name", ["short", "long"])
def test_cases_cross_their_boundaries(name):
    """Host: every case crosses the boundaries it claims, its sequences fit the model, and the two together cover
    every boundary."""
    cases = _cases()
    case = cases[name]
    assert case.covers <= _boundaries_crossed(case), f"{name}: misses {sorted(case.covers - _boundaries_crossed(case))}"
    assert max(case.prompts.values()) + case.decode_steps < case.max_seq_len, f"{name}: does not fit max_seq_len"
    every = {"gdn_chunk_prefill", "gdn_chunk_decode", "pass_prefill", "pass_decode", "pass_wait"}
    every |= {"qsa_dense_to_sparse", "qsa_width_decode"}
    assert set().union(*(c.covers for c in cases.values())) == every


def _user_rows(chip_rows, valid, n_tokens, slots, cols):
    """The rows of a block output that are the slots' tokens of one pass. chip_rows(i) -> host [M, dim] of mesh chip i
    (row-major mesh order); valid int [rows, cols]: tokens of the pass that are the user's (decode: 1 if active);
    user c's tokens are rows c * n_tokens .. of its chip (decode: n_tokens 1, row c). -> {slot: [valid, dim]}, only the
    slots with a token in the pass."""
    out = {}
    for s in slots:
        r, c = divmod(s, cols)
        v = int(valid[r, c])
        if v:
            out[s] = chip_rows(r * cols + c)[c * n_tokens : c * n_tokens + v].clone()
    return out


def test_user_rows_take_each_users_segment():
    """Host: _user_rows reads slot s from its own chip, its own segment, its valid tokens only."""
    rows, cols, n, dim = 2, 4, 3, 5
    chips = [torch.full((cols * n, dim), float(i)) + torch.arange(cols * n)[:, None] for i in range(rows * cols)]
    valid = torch.tensor([[3, 0, 0, 0], [0, 0, 2, 1]])
    out = _user_rows(lambda i: chips[i], valid, n, [0, 1, 6, 7], cols)
    assert sorted(out) == [0, 6, 7]  # slot 1 takes no part
    assert torch.equal(out[0], chips[0][0:3])
    assert torch.equal(out[6], chips[6][6:8])
    assert torch.equal(out[7], chips[7][9:10])


def _record_block_outputs(model, slots, store):
    """Copy every layer's block output (Qwen38FlashNextDecoderLayer._attend_slots: the GDN's or the attention's, before
    the hyper-connection) of the slots' tokens to the host: store[(layer, slot, mode)] gets one [tokens, dim] per pass.
    Eager passes only (a host read inside a traced step would not run on replay)."""
    cols = model.cols
    for i, layer in enumerate(model.layers):

        def attend(x, step, attend_slots=layer._attend_slots, i=i):
            y = attend_slots(x, step)
            chips = ttnn.get_device_tensors(y)
            dim = y.shape[-1]
            rows = _user_rows(
                lambda k: ttnn.to_torch(chips[k]).reshape(-1, dim), step.valid, step.n_tokens, slots, cols
            )
            for s, t in rows.items():
                store.setdefault((i, s, step.mode), []).append(t)
            return y

        layer._attend_slots = attend


def _stack(mesh_device, hf_model, cfg, fused, max_seq_len):
    from models.demos.qwen38_flash_next.tests import hf_reference as ref
    from models.demos.qwen38_flash_next.tests.test_galaxy_slots import BUDGET, N_EXPERTS, N_LAYERS
    from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
    from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
    from models.demos.qwen38_flash_next.tt.qsa_indexer import IndexerConfig
    from models.demos.qwen38_flash_next.tt.run_config import RunConfig
    from models.demos.qwen38_flash_next.tt.weight_mapping import StateDictCheckpoint

    args = Qwen38FlashNextModelArgs(
        mesh_device,
        max_batch_size=1,
        max_seq_len=max_seq_len,
        run_config=replace(RunConfig.from_env(), fused_projections=fused),
    )
    args.moe_num_experts = N_EXPERTS
    return Qwen38FlashNextModel(
        mesh_device,
        args,
        StateDictCheckpoint(ref.state_dict(hf_model)),
        n_layers=N_LAYERS,
        text_config=cfg,
        indexer_cfg=replace(IndexerConfig.from_args(args), budget=BUDGET),
        slot_users=True,
    )


def _run(mesh_device, hf_model, cfg, fused, case, prompts):
    """Build the stack (projections fused or separate), run the case and return its host outputs: logits
    {"prefill": {slot: [vocab]}, "decode": [{slot: [vocab]}] per step}, block outputs {(layer, slot, mode): [tokens,
    dim]}, the decode widths, and which layers are GDN. The model is not kept: its device tensors are freed when the
    caller collects it."""
    model = _stack(mesh_device, hf_model, cfg, fused, case.max_seq_len)
    layers = [l.attention for l in model.layers]
    assert all(bool(a._fuse_ab) == fused for a in layers if hasattr(a, "_fuse_ab"))
    assert all(bool(a._fused_qkv) == fused for a in layers if hasattr(a, "kv_caches"))
    assert not any(getattr(a, "_fuse_agmm", False) for a in layers), "the fused all-gather matmul must stay off"
    assert model.prefill_chunk == _prefill_pass(), f"prefill pass {model.prefill_chunk}"

    blocks = {}
    _record_block_outputs(model, list(case.prompts), blocks)
    rows, cols = model.rows, model.cols
    last = model.prefill_slots({s: prompts[s][:n] for s, n in case.prompts.items()})
    logits = {"prefill": {s: l.clone() for s, l in last.items()}, "decode": []}  # not views of every chip's logits
    widths = []
    for t in range(case.decode_steps):  # teacher-forced decode of every user
        grid = torch.zeros(rows, cols, dtype=torch.long)
        active = torch.zeros(rows, cols, dtype=torch.bool)
        for s, n in case.prompts.items():
            grid[divmod(s, cols)], active[divmod(s, cols)] = prompts[s][n + t], True
        widths.append(model.decode_width(active))
        step = model.decode_slots(grid, active)
        logits["decode"].append({s: step[divmod(s, cols)].clone() for s in case.prompts})
    blocks = {k: torch.cat(parts) for k, parts in blocks.items()}
    is_gdn = [l.is_linear for l in model.layers]
    return logits, blocks, widths, is_gdn


def _compare_blocks(blocks, is_gdn, case, failed):
    """Every layer's block output, fused vs separate: per GDN prefill chunk of each prompt and per decode step."""
    gdn = _gdn_chunk()
    for i, linear in enumerate(is_gdn):
        kind, threshold = ("GDN", GDN_PCC) if linear else ("attention", ATTENTION_PCC)
        for s, n in case.prompts.items():
            a, b = blocks[False][i, s, "prefill"], blocks[True][i, s, "prefill"]
            assert a.shape == b.shape == (n, a.shape[-1]), f"layer {i} slot {s}: prefill outputs {a.shape} / {b.shape}"
            chunks = [(pcc(a[k : k + gdn], b[k : k + gdn]), k) for k in range(0, n, gdn)]
            worst, at = min(chunks)
            print(f"layer {i} ({kind}) slot {s} prefill {n}: worst chunk PCC {worst:.6f} (tokens {at}..)")
            if worst < threshold or not (torch.isfinite(a).all() and torch.isfinite(b).all()):
                failed.append(f"layer {i} ({kind}) slot {s} prefill tokens {at}..: PCC {worst:.6f} < {threshold}")
            a, b = blocks[False][i, s, "decode"], blocks[True][i, s, "decode"]
            assert a.shape[0] == b.shape[0] == case.decode_steps, f"layer {i} slot {s}: {a.shape[0]} decode steps"
            steps = [pcc(a[t], b[t]) for t in range(case.decode_steps)]
            print(
                f"layer {i} ({kind}) slot {s} decode {n}..{n + case.decode_steps - 1}: worst step PCC {min(steps):.6f}"
            )
            for t, p in enumerate(steps):
                if p < threshold or not (torch.isfinite(a[t]).all() and torch.isfinite(b[t]).all()):
                    failed.append(f"layer {i} ({kind}) slot {s} decode position {n + t}: PCC {p:.6f} < {threshold}")


def _compare_logits(logits, case, failed):
    """The last prompt token's and every decode step's logits, fused vs separate: PCC and argmax."""
    a_steps, b_steps = ([logits[f]["prefill"]] + logits[f]["decode"] for f in (False, True))
    for t, (a, b) in enumerate(zip(a_steps, b_steps)):
        for s, n in case.prompts.items():
            what = f"slot {s} " + ("prefill" if t == 0 else f"decode position {n + t - 1}")
            p = pcc(a[s], b[s])
            same = int(a[s].argmax()) == int(b[s].argmax())
            print(f"{what}: logits PCC {p:.6f} (fused vs separate), same argmax {same}")
            if p < PCC or not same:
                failed.append(f"{what}: logits PCC {p:.6f}, same argmax {same}")


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(2 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.parametrize("name", ["short", pytest.param("long", marks=pytest.mark.slow)])
def test_fused_projections_match_separate(mesh_device, name):
    from models.demos.qwen38_flash_next.tests import hf_reference as ref
    from models.demos.qwen38_flash_next.tests.test_galaxy_slots import BUDGET, N_EXPERTS, N_LAYERS

    case = _cases()[name]
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    cfg = ref.text_config(num_experts=N_EXPERTS, ngram_vocab_size_base=ref.TEST_NGRAM_VOCAB_BASE, indexer_budget=BUDGET)
    assert cfg.indexer_compress_ratio == QSA_BLOCK_TOKENS, f"QSA blocks of {cfg.indexer_compress_ratio} tokens"
    hf_model = ref.causal_lm(cfg, N_LAYERS)
    g = torch.Generator().manual_seed(7)
    prompts = {
        s: torch.randint(0, cfg.vocab_size, (n + case.decode_steps,), generator=g) for s, n in case.prompts.items()
    }
    logits, blocks = {}, {}
    for fused in (False, True):  # one model on the mesh at a time: the first is freed before the second is built
        logits[fused], blocks[fused], widths, is_gdn = _run(mesh_device, hf_model, cfg, fused, case, prompts)
        gc.collect()
        ttnn.synchronize_device(mesh_device)
        print(f"{name}, fused {fused}: decode widths {widths}")
        assert widths == _decode_widths(case), f"decode widths {widths}, expected {_decode_widths(case)}"
    failed = []
    _compare_logits(logits, case, failed)
    _compare_blocks(blocks, is_gdn, case, failed)
    assert not failed, f"{len(failed)} check(s) failed: " + "; ".join(failed)
