# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Flash-Next model (embedding -> decoder layers -> final mixer -> lm_head) on Galaxy (8, 4), in the layout the vLLM
server runs: one user per chip (Qwen38FlashNextModel(slot_users=True), tt/slots.py).

test_model_matches_hf: a bounded stack with random weights (real Flash-Next dims except 64 experts and a small
n-gram vocabulary) vs the official HF Qwen4ExpForCausalLM cut to the same layers, run on each user's own sequence.
One user per mesh row, each with its own prompt length (prefill_len - 8 r on row r), prefilled together; logits of
every prefill token (or the last one, for long prompts) and of QWEN38_DECODE_STEPS decode steps, every user at its own
position, must match (PCC >= 0.99). Stacks:
- "gdn_ple":   layers 0-2 (GDN, GDN + PLE, GDN), prompts up to 128,
- "cycle":     layers 0-3, the first full cycle with the attention layer, prompts up to 128 (QSA off: dense),
- "cycle_qsa": layers 0-3 with the QSA budget lowered to 256 on both sides (HF and device), prompts up to 384, so the
               attention layer is sparse in prefill and decode. Each side runs its own indexer, and with random weights
               tied block scores may be selected differently (README [^sel]),
- "cycle_qsa_chunked": "cycle_qsa" prefilled in chunks of 128 (the state of every block carried across chunks; the
               QSA turns on in the third chunk),
- "cycle_chunked": layers 0-3 at the real budget, prompts up to 4096 in chunks of 1024 (the third chunk crosses the
               budget); the last prefill token and the decode steps compared (every token: ~32 GB of host logits).
Hardware only (sparse_sdpa).

test_padded_prefill_matches_hf (one user per mesh row, without slot_users): the same stacks for a prompt that is not
a multiple of the GDN chunk, right-padded to one and prefilled with valid_len: the real tokens' logits and the decode
steps after them must match HF on the unpadded prompt, i.e. the padding reaches neither the prompt nor the state
carried into decode. Prompts: 189 tokens (two chunks, the second partial), 3 tokens (one chunk, mostly padding) and,
for cycle_qsa, 323 tokens (80 complete blocks: sparse above the lowered budget); cycle_qsa_chunked prefills the same
323 tokens in chunks of 128, the padding in the last chunk.

test_repeated_sequences_match_hf (one user per mesh row): three sequences (384, 189 and 323 tokens, prefill and
decode each) one after the other on one cycle_qsa_chunked model. The KV and indexer caches are kept across
sequences, so the shorter second sequence runs with the first one's rows still in the caches past its end; each must
match HF on its own tokens.

test_model_real_weights (opt-in, QWEN38_REAL_WEIGHTS=1): the checkpoint at HF_MODEL, the first QWEN38_N_LAYERS layers
(default all 48), real text, one passage per mesh row. A self-consistency check, not a numerical reference: a prefill
of the first half and decode from carried state over the second half (QWEN38_REAL_DECODE_STEPS, default all 128
positions) must reproduce the logits of one prefill over the whole passage at the same positions (per user median
PCC >= 0.98, top-1 agreement >= 0.98). Errors shared by both paths pass it; for the full model, the next-token
perplexity of the text must be that of a working language model.

test_model_real_weights_serving (opt-in, QWEN38_REAL_WEIGHTS=1): all 48 layers with the checkpoint's weights in the
serving configuration: 32 concurrent users, one per chip, of mixed prompt lengths (130 to 2200 tokens: some cross the
1024-token prefill pass, two the 2048-token QSA budget). Half of the users are prefilled and decode, the other half
are prefilled while they wait, then all decode, some users skip a step, and four slots are freed and reused by new
users. Same self-consistency check as test_model_real_weights: each user's prefill and decode logits must reproduce
one prefill of its whole sequence (per user median PCC >= 0.98, top-1 agreement >= 0.98), and the next-token
perplexity must be that of a working language model.

test_model_real_weights_matches_hf (opt-in, QWEN38_REAL_WEIGHTS=1): the numerical reference with the checkpoint's
weights. The first QWEN38_HF_N_LAYERS layers (default 4: GDN, GDN + PLE, GDN, attention) against HF with the same
weights on the host, on the same text: a 128-token (dense), 1920-token (long_dense, below the QSA budget) or
2176-token (qsa, above it) prefill and 128 decode steps, per user median PCC >= 0.99. No top-1 check: after 4 of 48
layers the logits are flat, so near-ties flip the argmax.
"""

import json
import math
import os
import statistics
import time
from dataclasses import replace
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc
from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator
from models.demos.qwen38_flash_next.tt.model import PREFILL_CHUNK, Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.qsa_indexer import IndexerConfig
from models.demos.qwen38_flash_next.tt.weight_mapping import StateDictCheckpoint

PCC = 0.99
N_EXPERTS = 64
DECODE_STEPS = int(os.environ.get("QWEN38_DECODE_STEPS", "3"))
# Stack -> (layers, QSA budget (None: the model's), longest prompt, prefill chunk (None: the model's)).
STACKS = {
    "gdn_ple": (3, None, PREFILL_CHUNK, None),
    "cycle": (4, None, PREFILL_CHUNK, None),
    "cycle_qsa": (4, 256, 3 * PREFILL_CHUNK, None),
    "cycle_qsa_chunked": (4, 256, 3 * PREFILL_CHUNK, PREFILL_CHUNK),
    "cycle_chunked": (4, None, 32 * PREFILL_CHUNK, 8 * PREFILL_CHUNK),
}
# Above this prompt length only the last prefill token's logits are compared (all of them: ~1 MB per token and user).
ALL_LOGITS_MAX_LEN = 512
_HW = pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
# Real text for the real-weight tests (~3.5k tokens of prose).
TEXT = Path(__file__).resolve().parents[2] / "blackhole/qwen36/demo/sample_prompts/input_data_long_4k.json"
# Next-token perplexity a working 48-layer model stays well below on English prose (a broken one is >> 100).
MAX_PERPLEXITY = 20.0
# The reference pass runs other program configs than the checked one. Over 48 layers the rounding differences
# occasionally flip an MoE expert choice, which drops isolated (user, position) pairs far below the rest and recovers
# within a few positions, so the check is on the whole window, not on single positions. Against HF it is PCC.
REAL_MEDIAN_PCC = 0.98
REAL_TOP1 = 0.98


def _row_users(mesh_device):
    """One user per mesh row, on column 0: the slots."""
    rows, cols = mesh_device.shape
    return [r * cols for r in range(rows)]


def _decode(model, slots, tokens):
    """One decode step of the given users: tokens [users] -> logits [users, vocab]."""
    grid = torch.zeros(model.rows, model.cols, dtype=torch.long)
    active = torch.zeros(model.rows, model.cols, dtype=torch.bool)
    for s, t in zip(slots, tokens):
        grid[divmod(s, model.cols)] = t
        active[divmod(s, model.cols)] = True
    logits = model.decode_slots(grid, active)
    return torch.stack([logits[divmod(s, model.cols)] for s in slots])


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(4 * 3600)
@_HW
@pytest.mark.parametrize("stack", list(STACKS))
def test_model_matches_hf(mesh_device, stack):
    n_layers, budget, prefill_len, chunk = STACKS[stack]
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=prefill_len + PREFILL_CHUNK)
    args.moe_num_experts = N_EXPERTS
    qsa = {} if budget is None else {"indexer_budget": budget}
    cfg = ref.text_config(num_experts=N_EXPERTS, ngram_vocab_size_base=ref.TEST_NGRAM_VOCAB_BASE, **qsa)
    indexer_cfg = None if budget is None else replace(IndexerConfig.from_args(args), budget=budget)
    hf_model = ref.causal_lm(cfg, n_layers)
    model = Qwen38FlashNextModel(
        mesh_device,
        args,
        StateDictCheckpoint(ref.state_dict(hf_model)),
        n_layers=n_layers,
        text_config=cfg,
        indexer_cfg=indexer_cfg,
        prefill_chunk=chunk,
        slot_users=True,
    )
    slots = _row_users(mesh_device)
    lengths = [prefill_len - 8 * r for r in range(len(slots))]
    g = torch.Generator().manual_seed(n_layers)
    tokens = torch.randint(0, cfg.vocab_size, (len(slots), prefill_len + DECODE_STEPS), generator=g)
    every = prefill_len <= ALL_LOGITS_MAX_LEN

    # HF on each user's own sequence: every position, or (long prompts) from the last prompt token on.
    reference = []
    for u, n in enumerate(lengths):
        seq = tokens[u : u + 1, : n + DECODE_STEPS]
        keep = {} if every else {"logits_to_keep": DECODE_STEPS + 1}
        reference.append(hf_model(input_ids=seq, use_cache=False, **keep).logits.float()[0])
    first = [0 if every else n - 1 for n in lengths]  # reference[u][i] is position first[u] + i

    out = model.prefill_slots({s: tokens[u, :n] for u, (s, n) in enumerate(zip(slots, lengths))}, all_logits=every)
    for u, (s, n) in enumerate(zip(slots, lengths)):
        what = f"{stack} user {u} prefill {n}" + ("" if chunk is None else f" in chunks of {chunk}")
        expected = reference[u][:n] if every else reference[u][0]
        _assert_pcc(out[s], expected, what)
    for step in range(DECODE_STEPS):
        logits = _decode(model, slots, [tokens[u, n + step] for u, n in enumerate(lengths)])
        for u, n in enumerate(lengths):
            _assert_pcc(logits[u], reference[u][n + step - first[u]], f"{stack} user {u} decode {step} at {n + step}")
    print(
        f"{stack} ({n_layers} layers): {len(slots)} users of {min(lengths)}..{max(lengths)} tokens + "
        f"{DECODE_STEPS} decode step(s) match HF"
    )


def _assert_pcc(actual, expected, what, min_pcc=PCC):
    p = pcc(actual, expected)
    assert p >= min_pcc, f"{what}: PCC {p:.6f} < {min_pcc}"
    print(f"{what}: PCC {p:.6f}")
    return p


def _assert_rows_pcc(actual, expected, what, min_pcc=PCC):
    """actual / expected [rows, ...]: every row must match its own reference."""
    worst = min((pcc(actual[r], expected[r]), r) for r in range(actual.shape[0]))
    assert worst[0] >= min_pcc, f"{what}: PCC {worst[0]:.6f} < {min_pcc} on row {worst[1]}"
    print(f"{what}: worst-row PCC {worst[0]:.6f}")
    return worst[0]


# The two tests below run the one-user-per-row layout (Qwen38FlashNextModel without slot_users) that the demo
# generator and the single-request path still use.
# (stack, prompt length) of the padded-prefill test: no length is a multiple of PREFILL_CHUNK.
PADDED_VARIANTS = [
    ("gdn_ple", PREFILL_CHUNK + 61),
    pytest.param("cycle", 3, marks=_HW),
    pytest.param("cycle", PREFILL_CHUNK + 61, marks=_HW),
    pytest.param("cycle_qsa", 3 * PREFILL_CHUNK - 61, marks=_HW),
    pytest.param("cycle_qsa_chunked", 3 * PREFILL_CHUNK - 61, marks=_HW),
]


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(4 * 5400)
@pytest.mark.parametrize(("stack", "prompt_len"), PADDED_VARIANTS)
def test_padded_prefill_matches_hf(mesh_device, stack, prompt_len):
    n_layers, budget, _, chunk = STACKS[stack]
    rows = mesh_device.shape[0]
    padded = -(-prompt_len // PREFILL_CHUNK) * PREFILL_CHUNK
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=padded + PREFILL_CHUNK)
    args.moe_num_experts = N_EXPERTS
    qsa = {} if budget is None else {"indexer_budget": budget}
    cfg = ref.text_config(num_experts=N_EXPERTS, ngram_vocab_size_base=ref.TEST_NGRAM_VOCAB_BASE, **qsa)
    indexer_cfg = None if budget is None else replace(IndexerConfig.from_args(args), budget=budget)
    hf_model = ref.causal_lm(cfg, n_layers)
    model = Qwen38FlashNextModel(
        mesh_device,
        args,
        StateDictCheckpoint(ref.state_dict(hf_model)),
        n_layers=n_layers,
        text_config=cfg,
        indexer_cfg=indexer_cfg,
        **({} if chunk is None else {"prefill_chunk": chunk}),
    )

    g = torch.Generator().manual_seed(prompt_len)
    tokens = torch.randint(0, cfg.vocab_size, (rows, prompt_len + DECODE_STEPS), generator=g)
    # HF sees only the prompt and the decoded tokens, never the padding.
    reference = ref.run_causal_lm(hf_model, tokens)
    prompt = torch.zeros(rows, padded, dtype=torch.long)
    prompt[:, :prompt_len] = tokens[:, :prompt_len]

    logits = model.prefill(prompt, last_only=False, valid_len=prompt_len)
    assert model.position == prompt_len
    _assert_rows_pcc(
        logits[:, :prompt_len], reference[:, :prompt_len], f"{stack} prefill logits {prompt_len} of {padded}"
    )
    for step in range(DECODE_STEPS):
        t = prompt_len + step
        logits = model.decode(tokens[:, t])
        _assert_rows_pcc(logits, reference[:, t], f"{stack} padded decode {step} logits")
    print(f"{stack} ({n_layers} layers): {prompt_len}-token prompt padded to {padded} + {DECODE_STEPS} decode match HF")


# Prompt lengths of the sequences test_repeated_sequences_match_hf runs one after the other on one model: the second
# is shorter, so the caches still hold the first sequence's rows past its end; the third is right-padded.
REPEATED_LENGTHS = (3 * PREFILL_CHUNK, PREFILL_CHUNK + 61, 3 * PREFILL_CHUNK - 61)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(4 * 5400)
@pytest.mark.parametrize("stack", [pytest.param("cycle_qsa_chunked", marks=_HW)])
@pytest.mark.parametrize("enable_async_tp_reduce", [False, True])
def test_repeated_sequences_match_hf(mesh_device, stack, enable_async_tp_reduce):
    """Several sequences on one model instance, each a new prefill (which resets the state) followed by decode. The
    attention KV and indexer caches are kept across sequences, not cleared: every sequence must still match HF on
    its own tokens, i.e. no query reads rows an earlier, longer sequence left behind."""
    n_layers, budget, _, chunk = STACKS[stack]
    rows = mesh_device.shape[0]
    longest = -(-max(REPEATED_LENGTHS) // PREFILL_CHUNK) * PREFILL_CHUNK
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=longest + PREFILL_CHUNK)
    args.moe_num_experts = N_EXPERTS
    cfg = ref.text_config(num_experts=N_EXPERTS, ngram_vocab_size_base=ref.TEST_NGRAM_VOCAB_BASE, indexer_budget=budget)
    hf_model = ref.causal_lm(cfg, n_layers)
    model = Qwen38FlashNextModel(
        mesh_device,
        args,
        StateDictCheckpoint(ref.state_dict(hf_model)),
        n_layers=n_layers,
        text_config=cfg,
        indexer_cfg=replace(IndexerConfig.from_args(args), budget=budget),
        prefill_chunk=chunk,
        enable_async_tp_reduce=enable_async_tp_reduce,
    )

    for i, prompt_len in enumerate(REPEATED_LENGTHS):
        padded = -(-prompt_len // PREFILL_CHUNK) * PREFILL_CHUNK
        g = torch.Generator().manual_seed(1000 + i)
        tokens = torch.randint(0, cfg.vocab_size, (rows, prompt_len + DECODE_STEPS), generator=g)
        reference = ref.run_causal_lm(hf_model, tokens)
        prompt = torch.zeros(rows, padded, dtype=torch.long)
        prompt[:, :prompt_len] = tokens[:, :prompt_len]

        what = f"{stack} sequence {i} ({prompt_len} tokens)"
        logits = model.prefill(prompt, last_only=False, valid_len=prompt_len)
        assert model.position == prompt_len
        _assert_rows_pcc(logits[:, :prompt_len], reference[:, :prompt_len], f"{what} prefill logits")
        for step in range(DECODE_STEPS):
            t = prompt_len + step
            _assert_rows_pcc(model.decode(tokens[:, t]), reference[:, t], f"{what} decode {step} logits")
    print(f"{stack} ({n_layers} layers): sequences of {REPEATED_LENGTHS} tokens on one model match HF")


def _assert_window(actual, expected, what, top1=True, min_pcc=REAL_MEDIAN_PCC):
    """actual / expected [users, positions, vocab]: per-user median PCC over the positions (>= min_pcc) and, with top1,
    top-1 agreement."""
    users, n = actual.shape[:2]
    pos_pcc = torch.tensor([[pcc(actual[u, i], expected[u, i]) for i in range(n)] for u in range(users)])
    worst = int(pos_pcc.argmin())
    median = pos_pcc.median(dim=1).values
    agree = (actual.argmax(-1) == expected.argmax(-1)).float().mean().item()
    print(
        f"{what}, {n} positions: worst-user median PCC {median.min():.4f}, top-1 agreement {agree:.3f}, "
        f"worst PCC {pos_pcc.min():.4f} (user {worst // n}, position {worst % n})"
    )
    assert median.min() >= min_pcc, f"{what}: median PCC {median.min():.4f} < {min_pcc} on user {int(median.argmin())}"
    if top1:
        assert agree >= REAL_TOP1, f"{what}: top-1 agreement {agree:.3f} < {REAL_TOP1}"


def _text_rows(users, length):
    """One distinct passage of the real text per user: token ids [users, length]."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(os.environ["HF_MODEL"])
    ids = tokenizer(json.loads(TEXT.read_text())[0]["prompt"], return_tensors="pt").input_ids[0]
    stride = (ids.numel() - length) // max(users - 1, 1)
    assert stride > 0, f"text has {ids.numel()} tokens, too short for {users} users of {length}"
    return torch.stack([ids[u * stride : u * stride + length] for u in range(users)])


def _prefill_all(model, slots, tokens):
    """Every prompt token's logits of one prefill of the users: [users, T, vocab]."""
    out = model.prefill_slots({s: tokens[u] for u, s in enumerate(slots)}, all_logits=True)
    return torch.stack([out[s] for s in slots])


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(4 * 3600)
@_HW
@pytest.mark.skipif(os.environ.get("QWEN38_REAL_WEIGHTS") != "1", reason="opt-in: QWEN38_REAL_WEIGHTS=1 (~360 GB)")
def test_model_real_weights(mesh_device):
    n_layers = int(os.environ.get("QWEN38_N_LAYERS", "48"))
    full_len = 2 * PREFILL_CHUNK
    decode_steps = int(os.environ.get("QWEN38_REAL_DECODE_STEPS", full_len - PREFILL_CHUNK))
    assert 0 < decode_steps <= full_len - PREFILL_CHUNK, f"QWEN38_REAL_DECODE_STEPS={decode_steps} out of range"
    generator = Qwen38FlashNextGenerator.from_pretrained(mesh_device, n_layers=n_layers, max_seq_len=512)
    model = generator.model
    slots = _row_users(mesh_device)
    tokens = _text_rows(len(slots), full_len)

    # Reference: every position of one prefill over the whole passage.
    full = _prefill_all(model, slots, tokens)
    assert torch.isfinite(full).all(), "non-finite logits"

    # Prefill the first half, then decode the rest of the passage token by token from the carried state.
    half = _prefill_all(model, slots, tokens[:, :PREFILL_CHUNK])
    _assert_window(half, full[:, :PREFILL_CHUNK], "prefill")
    decoded = torch.stack(
        [_decode(model, slots, tokens[:, PREFILL_CHUNK + step]) for step in range(decode_steps)], dim=1
    )
    _assert_window(decoded, full[:, PREFILL_CHUNK : PREFILL_CHUNK + decode_steps], "decode")

    nll = torch.nn.functional.cross_entropy(full[:, :-1].reshape(-1, full.shape[-1]), tokens[:, 1:].reshape(-1))
    perplexity = math.exp(nll.item())
    top1 = (full[:, :-1].argmax(-1) == tokens[:, 1:]).float().mean().item()
    print(f"{n_layers} layers: perplexity {perplexity:.2f}, top-1 next-token accuracy {top1:.3f}")
    # A truncated stack is not a language model: only the full one has a perplexity bound.
    if n_layers == model.args.hf_config.get_text_config().num_hidden_layers:
        assert perplexity < MAX_PERPLEXITY, f"perplexity {perplexity:.2f} >= {MAX_PERPLEXITY}"


@torch.no_grad()
@parametrize_galaxy()
# The HF reference runs on the host CPU: ~30 GB of weights (the n-gram table is memory-mapped, not loaded); its QSA
# indexer loops over the queries, which dominates the long prefill.
@pytest.mark.timeout(2 * 3600)
@_HW
@pytest.mark.skipif(os.environ.get("QWEN38_REAL_WEIGHTS") != "1", reason="opt-in: QWEN38_REAL_WEIGHTS=1")
# 1920 tokens: a long prefill that stays below the 2048-token QSA budget, so attention is dense on both sides.
# 2176 tokens: 544 complete blocks, 512 kept by the QSA indexer, so the attention layer is sparse from the prefill on.
@pytest.mark.parametrize(
    "prefill_len", [PREFILL_CHUNK, 15 * PREFILL_CHUNK, 17 * PREFILL_CHUNK], ids=["dense", "long_dense", "qsa"]
)
def test_model_real_weights_matches_hf(mesh_device, prefill_len):
    n_layers = int(os.environ.get("QWEN38_HF_N_LAYERS", "4"))
    decode_steps = PREFILL_CHUNK
    generator = Qwen38FlashNextGenerator.from_pretrained(
        mesh_device, n_layers=n_layers, max_seq_len=max(512, prefill_len + decode_steps)
    )
    model = generator.model
    slots = _row_users(mesh_device)
    tokens = _text_rows(len(slots), prefill_len + decode_steps)

    hf_model = ref.real_causal_lm(model.args.CKPT_DIR, n_layers, repo_id=model.args.hf_repo_id)
    reference = ref.run_causal_lm(hf_model, tokens)
    del hf_model

    _assert_window(
        _prefill_all(model, slots, tokens[:, :prefill_len]),
        reference[:, :prefill_len],
        f"prefill {prefill_len} vs HF",
        top1=False,
        min_pcc=PCC,
    )
    decoded = torch.stack([_decode(model, slots, tokens[:, prefill_len + step]) for step in range(decode_steps)], dim=1)
    _assert_window(decoded, reference[:, prefill_len:], "decode vs HF", top1=False, min_pcc=PCC)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(4 * 5400)
def test_model_ngram_overlap_matches_sequential(mesh_device):
    """TEN-39: model-level correctness and warmed overlap benchmark."""
    n_layers = STACKS["gdn_ple"][0]
    rows = mesh_device.shape[0]

    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")

    args = Qwen38FlashNextModelArgs(
        mesh_device,
        max_batch_size=1,
        max_seq_len=256,
    )
    args.moe_num_experts = N_EXPERTS

    cfg = ref.text_config(
        num_experts=N_EXPERTS,
        ngram_vocab_size_base=ref.TEST_NGRAM_VOCAB_BASE,
    )

    hf_model = ref.causal_lm(cfg, n_layers)

    model = Qwen38FlashNextModel(
        mesh_device,
        args,
        StateDictCheckpoint(ref.state_dict(hf_model)),
        n_layers=n_layers,
        text_config=cfg,
    )

    assert model.layers[1].ple is not None
    assert model.layers[1].ngram is not None

    generator = torch.Generator().manual_seed(39)
    tokens = torch.randint(
        0,
        cfg.vocab_size,
        (rows, PREFILL_CHUNK + 1),
        generator=generator,
    )

    repeats = int(os.environ.get("QWEN38_NGRAM_BENCH_REPEATS", "5"))
    assert repeats >= 2

    samples = {
        "sequential": {"prefill": [], "decode": []},
        "overlap": {"prefill": [], "decode": []},
    }

    reference = {}

    def run(mode, measured):
        model.enable_ngram_overlap = mode == "overlap"

        # Each run starts from a clean model state.
        ttnn.synchronize_device(mesh_device)

        start = time.perf_counter()
        prefill_logits = model.prefill(
            tokens[:, :PREFILL_CHUNK],
            last_only=True,
        )
        ttnn.synchronize_device(mesh_device)
        prefill_s = time.perf_counter() - start

        start = time.perf_counter()
        decode_logits = model.decode(tokens[:, PREFILL_CHUNK])
        ttnn.synchronize_device(mesh_device)
        decode_s = time.perf_counter() - start

        if mode not in reference:
            reference[mode] = (
                prefill_logits.detach().clone(),
                decode_logits.detach().clone(),
            )
        else:
            expected_prefill, expected_decode = reference[mode]
            _assert_rows_pcc(
                prefill_logits,
                expected_prefill,
                f"{mode} repeated prefill",
            )
            _assert_rows_pcc(
                decode_logits,
                expected_decode,
                f"{mode} repeated decode",
            )

        if measured:
            samples[mode]["prefill"].append(prefill_s)
            samples[mode]["decode"].append(decode_s)

    # Untimed warmup of both arms, including decode.
    run("sequential", measured=False)
    run("overlap", measured=False)

    # Verify both modes produce equivalent results.
    for expected, actual, label in zip(
        reference["sequential"],
        reference["overlap"],
        ("prefill", "decode"),
    ):
        _assert_rows_pcc(
            actual,
            expected,
            f"TEN-39 {label}: overlap vs sequential",
        )

    # Alternate execution order to reduce order-related bias.
    for iteration in range(repeats):
        order = ("sequential", "overlap") if iteration % 2 == 0 else ("overlap", "sequential")
        for mode in order:
            run(mode, measured=True)

    for phase in ("prefill", "decode"):
        seq_ms = 1000 * statistics.median(samples["sequential"][phase])
        overlap_ms = 1000 * statistics.median(samples["overlap"][phase])

        speedup = seq_ms / overlap_ms

        print(
            f"TEN-39 model {phase}: "
            f"sequential={seq_ms:.3f} ms, "
            f"overlap={overlap_ms:.3f} ms, "
            f"speedup={speedup:.3f}x, "
            f"repeats={repeats}"
        )


# Serving test: prompt lengths of the 32 users (slot -> length). Mixed lengths, mostly not a multiple of PREFILL_CHUNK,
# some above the 1024-token prefill pass, two above the 2048-token QSA budget (sparse from the prefill on).
SERVING_LENGTHS = [130, 257, 383, 511, 640, 777, 900, 1023, 1025, 1200, 2200, 199, 300, 455, 512, 600] * 2
SERVING_LENGTHS[26] = 2176
SERVING_REUSED = (3, 10, 21, 28)  # slots freed and reused by new users
SERVING_REUSED_LENGTHS = (170, 1100, 420, 2048 - 64)
SERVING_STEPS = (4, 8, 4)  # decode steps: first half alone, all users, after the reuse
SERVING_SKIP_STEP = 2  # in the second phase, every fifth live user skips this step
# Users whose reference prefill runs together: bounds the host logits (~1 MB per token and user).
SERVING_REF_GROUP = 8


def _passage(ids, length, u):
    """A passage of `length` tokens of the text for user u: distinct users start at distinct offsets."""
    span = ids.numel() - length
    assert span > 0, f"text has {ids.numel()} tokens, too short for {length}"
    return ids[(u * 211) % span :][:length]


def _decode_users(model, tokens):
    """One decode step of the users {slot: token}: -> {slot: logits [vocab]}."""
    grid = torch.zeros(model.rows, model.cols, dtype=torch.long)
    active = torch.zeros(model.rows, model.cols, dtype=torch.bool)
    for s, t in tokens.items():
        grid[divmod(s, model.cols)] = t
        active[divmod(s, model.cols)] = True
    logits = model.decode_slots(grid, active)
    return {s: logits[divmod(s, model.cols)] for s in tokens}


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(4 * 3600)
@_HW
@pytest.mark.skipif(os.environ.get("QWEN38_REAL_WEIGHTS") != "1", reason="opt-in: QWEN38_REAL_WEIGHTS=1 (~360 GB)")
def test_model_real_weights_serving(mesh_device):
    from transformers import AutoTokenizer

    n_slots = mesh_device.shape[0] * mesh_device.shape[1]
    assert len(SERVING_LENGTHS) == n_slots
    steps = sum(SERVING_STEPS)
    longest = max(*SERVING_LENGTHS, *SERVING_REUSED_LENGTHS) + steps
    generator = Qwen38FlashNextGenerator.from_pretrained(
        mesh_device, max_seq_len=-(-(longest + 1) // PREFILL_CHUNK) * PREFILL_CHUNK
    )
    model = generator.model
    tokenizer = AutoTokenizer.from_pretrained(os.environ["HF_MODEL"])
    text = tokenizer(json.loads(TEXT.read_text())[0]["prompt"], return_tensors="pt").input_ids[0]

    # Users: (slot, prompt length, sequence of prompt + every decode token it may take). The reused slots' new users
    # are listed after the first 32.
    users = [(s, n, _passage(text, n + steps, s)) for s, n in enumerate(SERVING_LENGTHS)]
    users += [
        (s, n, _passage(text, n + steps, n_slots + i))
        for i, (s, n) in enumerate(zip(SERVING_REUSED, SERVING_REUSED_LENGTHS))
    ]

    # Reference: every position of one prefill over each user's whole sequence, kept from its last prompt token on.
    reference = []
    for g in range(0, len(users), SERVING_REF_GROUP):
        group = users[g : g + SERVING_REF_GROUP]
        by_slot = {}
        for i, (s, n, seq) in enumerate(group):
            by_slot.setdefault(s, []).append((g + i, n, seq))
        # A slot holds one user per prefill: the reused slots' two users go in separate passes.
        while by_slot:
            batch = {s: v.pop(0) for s, v in by_slot.items()}
            by_slot = {s: v for s, v in by_slot.items() if v}
            out = model.prefill_slots({s: seq for s, (_, _, seq) in batch.items()}, all_logits=True)
            for s, (u, n, _) in batch.items():
                assert torch.isfinite(out[s]).all(), f"user {u}: non-finite reference logits"
                reference.append((u, out[s][n - 1 :].clone()))
            del out
    reference = [r for _, r in sorted(reference, key=lambda x: x[0])]

    got = [[] for _ in users]  # per user: logits of its last prompt token, then of each decode step it took
    pos = [n for _, n, _ in users]  # per user: the position of its next token
    live = {}  # slot -> user index

    def prefill(us):
        out = model.prefill_slots({users[u][0]: users[u][2][: users[u][1]] for u in us})
        for u in us:
            got[u].append(out[users[u][0]])
            live[users[u][0]] = u

    def decode(n_steps, skip_step=None):
        for step in range(n_steps):
            take = [u for u in live.values() if not (step == skip_step and u % 5 == 0)]
            out = _decode_users(model, {users[u][0]: users[u][2][pos[u]] for u in take})
            for u in take:
                got[u].append(out[users[u][0]])
                pos[u] += 1

    first, second = list(range(n_slots // 2)), list(range(n_slots // 2, n_slots))
    prefill(first)
    decode(SERVING_STEPS[0])
    prefill(second)  # the first half waits
    decode(SERVING_STEPS[1], skip_step=SERVING_SKIP_STEP)
    for s in SERVING_REUSED:
        model.slots.free(s)
        del live[s]
    prefill(list(range(n_slots, len(users))))
    decode(SERVING_STEPS[2])

    worst_median, agree, total = 1.0, 0, 0
    for u, ((s, n, _), logits) in enumerate(zip(users, got)):
        actual = torch.stack(logits)
        expected = reference[u][: actual.shape[0]]
        p = torch.tensor([pcc(actual[i], expected[i]) for i in range(actual.shape[0])])
        median = p.median().item()
        print(
            f"user {u} (slot {s}, {n} tokens, {actual.shape[0] - 1} steps): median PCC {median:.4f}, worst {p.min():.4f}"
        )
        assert (
            median >= REAL_MEDIAN_PCC
        ), f"user {u} (slot {s}, {n} tokens): median PCC {median:.4f} < {REAL_MEDIAN_PCC}"
        worst_median = min(worst_median, median)
        agree += (actual.argmax(-1) == expected.argmax(-1)).sum().item()
        total += actual.shape[0]
    print(f"{len(users)} users: worst median PCC {worst_median:.4f}, top-1 agreement {agree / total:.3f}")
    assert agree / total >= REAL_TOP1, f"top-1 agreement {agree / total:.3f} < {REAL_TOP1}"

    # Perplexity of the reference windows on the text they predict.
    logits = torch.cat([r[:-1] for r in reference])
    targets = torch.cat([seq[n : n + reference[u].shape[0] - 1] for u, (_, n, seq) in enumerate(users)])
    perplexity = math.exp(torch.nn.functional.cross_entropy(logits, targets).item())
    print(f"perplexity {perplexity:.2f}")
    assert perplexity < MAX_PERPLEXITY, f"perplexity {perplexity:.2f} >= {MAX_PERPLEXITY}"
