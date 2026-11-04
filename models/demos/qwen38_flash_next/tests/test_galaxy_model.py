# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Flash-Next model (embedding -> decoder layers -> final mixer -> lm_head) on Galaxy (8, 4).

test_model_matches_hf: a bounded stack with random weights (real Flash-Next dims except 64 experts and a small
n-gram vocabulary) vs the official HF Qwen4ExpForCausalLM cut to the same layers. Logits of every prefill token and
of QWEN38_DECODE_STEPS consecutive decode steps must match per mesh row (PCC >= 0.99). Stacks:
- "gdn_ple":   layers 0-2 (GDN, GDN + PLE, GDN), prefill 128; runs on the simulator,
- "cycle":     layers 0-3, the first full cycle with the attention layer, prefill 128 (QSA off: dense attention);
               hardware only (SDPA, see the layer test),
- "cycle_qsa": layers 0-3 with the QSA budget lowered to 256 on both sides (HF and device) and a 384-token prefill,
               so the attention layer is sparse in prefill and decode; hardware only. Each side runs its own indexer,
               and with random weights tied block scores may be selected differently (README [^sel]).
- "cycle_qsa_chunked": "cycle_qsa" prefilled in chunks of 128 (chunked prefill: GDN, attention, indexer and PLE state
               carried across chunks; the QSA turns on in the third chunk); every prefill token compared.
- "cycle_chunked": layers 0-3 at the real budget, a 4096-token prefill in chunks of 1024 (the third chunk crosses the
               budget); the last prefill token and the decode steps compared (all 4096 would be ~32 GB of host logits).
As in the layer test, the HF reference is one cache-free causal pass, the TT model decodes from carried state.

test_padded_prefill_matches_hf: the same stacks and check for a prompt that is not a multiple of the GDN chunk,
right-padded to one and prefilled with valid_len (as the vLLM wrapper serves it): the real tokens' logits and the
decode steps after them must match HF on the unpadded prompt, i.e. the padding reaches neither the prompt nor the
state carried into decode. Prompts: 189 tokens (two chunks, the second partial), 3 tokens (one chunk, mostly padding)
and, for cycle_qsa, 323 tokens (80 complete blocks: sparse above the lowered budget); cycle_qsa_chunked
prefills the same 323 tokens in chunks of 128, the padding in the last chunk.

test_repeated_sequences_match_hf: three sequences (384, 189 and 323 tokens, prefill and decode each) one after the
other on one cycle_qsa_chunked model. The KV and indexer caches are kept across sequences, so the shorter second
sequence runs with the first one's rows still in the caches past its end; each must match HF on its own tokens.

test_model_real_weights (opt-in, QWEN38_REAL_WEIGHTS=1, hardware only): the checkpoint at HF_MODEL, the first
QWEN38_N_LAYERS layers (default all 48), real text, one passage per mesh row. A self-consistency check, not a numerical
reference: a prefill of the first half and decode from carried state over the second half (QWEN38_REAL_DECODE_STEPS,
default all 128 positions) must reproduce the logits of one TT prefill over the whole passage at the same positions
(per row median PCC >= 0.98, top-1 agreement >= 0.98). Errors shared by both paths (weight mapping, RoPE, a wrong op
in a block) pass it; for the full model, the next-token perplexity of the text must be that of a working language model.

test_model_real_weights_matches_hf (opt-in, QWEN38_REAL_WEIGHTS=1, hardware only): the numerical reference with the
checkpoint's weights. The first QWEN38_HF_N_LAYERS layers (default 4: GDN, GDN + PLE, GDN, attention) against the
official HF model with the same weights on the host, on the same text: a 128-token (dense), 1920-token (long_dense,
below the QSA budget) or 2176-token (qsa, above it, so the attention layer is sparse) prefill and 128 decode steps, per
row median PCC >= 0.99. No top-1 check: after 4 of 48 layers the logits are flat, so near-ties flip the argmax.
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
# Stack -> (layers, QSA budget (None: the model's), prefill length, prefill chunk (None: the model's)).
STACKS = {
    "gdn_ple": (3, None, PREFILL_CHUNK, None),
    "cycle": (4, None, PREFILL_CHUNK, None),
    "cycle_qsa": (4, 256, 3 * PREFILL_CHUNK, None),
    "cycle_qsa_chunked": (4, 256, 3 * PREFILL_CHUNK, PREFILL_CHUNK),
    "cycle_chunked": (4, None, 32 * PREFILL_CHUNK, 8 * PREFILL_CHUNK),
}
# Above this prefill length only the last prefill token's logits are compared (all of them: ~1 MB per token and row).
ALL_LOGITS_MAX_LEN = 512
_SDPA_SKIP = pytest.mark.skipif(ON_SIMULATOR, reason="SDPA uses packer L1 accumulation, which ttsim does not model")
VARIANTS = ["gdn_ple"] + [
    pytest.param(s, marks=_SDPA_SKIP) for s in ("cycle", "cycle_qsa", "cycle_qsa_chunked", "cycle_chunked")
]
# Real text for the real-weight test (~3.5k tokens of prose).
TEXT = Path(__file__).resolve().parents[2] / "blackhole/qwen36/demo/sample_prompts/input_data_long_4k.json"
# Next-token perplexity a working 48-layer model stays well below on English prose (a broken one is >> 100).
MAX_PERPLEXITY = 20.0
# The reference pass runs other program configs than the checked one. Over 48 layers the rounding differences
# occasionally flip an MoE expert choice, which drops isolated (row, position) pairs far below the rest (worst seen in
# decode: 0.517) and recovers within a few positions, so the check is on the whole window, not on single positions.
# Decode over 128 steps: median per row seen >= 0.988, top-1 agreement 0.990. Against HF the threshold is PCC.
REAL_MEDIAN_PCC = 0.98
REAL_TOP1 = 0.98


def _assert_rows_pcc(actual, expected, what, min_pcc=PCC):
    """actual / expected [rows, ...]: every row must match its own reference."""
    worst = min((pcc(actual[r], expected[r]), r) for r in range(actual.shape[0]))
    assert worst[0] >= min_pcc, f"{what}: PCC {worst[0]:.6f} < {min_pcc} on row {worst[1]}"
    print(f"{what}: worst-row PCC {worst[0]:.6f}")
    return worst[0]


@torch.no_grad()
@parametrize_galaxy()
# The simulator runs a GDN layer prefill in ~1 h; the stack has three.
@pytest.mark.timeout(4 * 5400)
@pytest.mark.parametrize("stack", VARIANTS)
def test_model_matches_hf(mesh_device, stack):
    n_layers, budget, prefill_len, chunk = STACKS[stack]
    rows = mesh_device.shape[0]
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
        **({} if chunk is None else {"prefill_chunk": chunk}),
    )

    g = torch.Generator().manual_seed(n_layers)
    total = prefill_len + DECODE_STEPS
    tokens = torch.randint(0, cfg.vocab_size, (rows, total), generator=g)
    assert all(not torch.equal(tokens[r], tokens[s]) for r in range(rows) for s in range(r))
    # One causal pass gives the target of every prefill token and of every decode step. A long prefill keeps only the
    # logits from its last token on (one row at a time), reference[:, i] being position first + i.
    all_logits = prefill_len <= ALL_LOGITS_MAX_LEN
    if all_logits:
        first, reference = 0, ref.run_causal_lm(hf_model, tokens)
    else:
        first = prefill_len - 1
        reference = torch.cat(
            [
                hf_model(input_ids=tokens[r : r + 1], use_cache=False, logits_to_keep=total - first).logits.float()
                for r in range(rows)
            ]
        )

    what = f"{stack} prefill logits T={prefill_len}" + ("" if chunk is None else f" in chunks of {chunk}")
    if all_logits:
        _assert_rows_pcc(model.prefill(tokens[:, :prefill_len], last_only=False), reference[:, :prefill_len], what)
    else:
        _assert_rows_pcc(model.prefill(tokens[:, :prefill_len]), reference[:, 0], f"{what}, last token")
    for step in range(DECODE_STEPS):
        t = prefill_len + step
        logits = model.decode(tokens[:, t])
        _assert_rows_pcc(logits, reference[:, t - first], f"{stack} decode {step} logits")
    print(f"{stack} ({n_layers} layers): prefill {prefill_len} + {DECODE_STEPS} decode step(s) match HF")


# (stack, prompt length) of the padded-prefill test: no length is a multiple of PREFILL_CHUNK.
PADDED_VARIANTS = [
    ("gdn_ple", PREFILL_CHUNK + 61),
    pytest.param("cycle", 3, marks=_SDPA_SKIP),
    pytest.param("cycle", PREFILL_CHUNK + 61, marks=_SDPA_SKIP),
    pytest.param("cycle_qsa", 3 * PREFILL_CHUNK - 61, marks=_SDPA_SKIP),
    pytest.param("cycle_qsa_chunked", 3 * PREFILL_CHUNK - 61, marks=_SDPA_SKIP),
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
@pytest.mark.parametrize("stack", [pytest.param("cycle_qsa_chunked", marks=_SDPA_SKIP)])
def test_repeated_sequences_match_hf(mesh_device, stack):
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
    """actual / expected [rows, positions, vocab]: per-row median PCC over the positions (>= min_pcc) and, with top1,
    top-1 agreement."""
    rows, n = actual.shape[:2]
    pos_pcc = torch.tensor([[pcc(actual[r, i], expected[r, i]) for i in range(n)] for r in range(rows)])
    worst = int(pos_pcc.argmin())
    median = pos_pcc.median(dim=1).values
    agree = (actual.argmax(-1) == expected.argmax(-1)).float().mean().item()
    print(
        f"{what}, {n} positions: worst-row median PCC {median.min():.4f}, top-1 agreement {agree:.3f}, "
        f"worst PCC {pos_pcc.min():.4f} (row {worst // n}, position {worst % n})"
    )
    assert median.min() >= min_pcc, f"{what}: median PCC {median.min():.4f} < {min_pcc} on row {int(median.argmin())}"
    if top1:
        assert agree >= REAL_TOP1, f"{what}: top-1 agreement {agree:.3f} < {REAL_TOP1}"


def _text_rows(rows, length):
    """One distinct passage of the real text per mesh row: token ids [rows, length]."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(os.environ["HF_MODEL"])
    ids = tokenizer(json.loads(TEXT.read_text())[0]["prompt"], return_tensors="pt").input_ids[0]
    stride = (ids.numel() - length) // max(rows - 1, 1)
    assert stride > 0, f"text has {ids.numel()} tokens, too short for {rows} rows of {length}"
    return torch.stack([ids[r * stride : r * stride + length] for r in range(rows)])


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(4 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="real weights: hardware only")
@pytest.mark.skipif(os.environ.get("QWEN38_REAL_WEIGHTS") != "1", reason="opt-in: QWEN38_REAL_WEIGHTS=1 (~360 GB)")
def test_model_real_weights(mesh_device):
    n_layers = int(os.environ.get("QWEN38_N_LAYERS", "48"))
    rows = mesh_device.shape[0]
    full_len = 2 * PREFILL_CHUNK
    decode_steps = int(os.environ.get("QWEN38_REAL_DECODE_STEPS", full_len - PREFILL_CHUNK))
    assert 0 < decode_steps <= full_len - PREFILL_CHUNK, f"QWEN38_REAL_DECODE_STEPS={decode_steps} out of range"
    generator = Qwen38FlashNextGenerator.from_pretrained(mesh_device, n_layers=n_layers, max_seq_len=512)
    model = generator.model
    tokens = _text_rows(rows, full_len)

    # Reference: every position of one prefill over the whole passage.
    full = model.prefill(tokens, last_only=False)
    assert torch.isfinite(full).all(), "non-finite logits"

    # Prefill the first half, then decode the rest of the passage token by token from the carried state.
    _assert_window(model.prefill(tokens[:, :PREFILL_CHUNK], last_only=False), full[:, :PREFILL_CHUNK], "prefill")
    decoded = torch.stack(
        [generator.decode_forward(tokens[:, PREFILL_CHUNK + step]) for step in range(decode_steps)], dim=1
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
@pytest.mark.skipif(ON_SIMULATOR, reason="real weights: hardware only")
@pytest.mark.skipif(os.environ.get("QWEN38_REAL_WEIGHTS") != "1", reason="opt-in: QWEN38_REAL_WEIGHTS=1")
# 1920 tokens: a long prefill that stays below the 2048-token QSA budget, so attention is dense on both sides.
# 2176 tokens: 544 complete blocks, 512 kept by the QSA indexer, so the attention layer is sparse from the prefill on.
@pytest.mark.parametrize(
    "prefill_len", [PREFILL_CHUNK, 15 * PREFILL_CHUNK, 17 * PREFILL_CHUNK], ids=["dense", "long_dense", "qsa"]
)
def test_model_real_weights_matches_hf(mesh_device, prefill_len):
    n_layers = int(os.environ.get("QWEN38_HF_N_LAYERS", "4"))
    rows = mesh_device.shape[0]
    decode_steps = PREFILL_CHUNK
    generator = Qwen38FlashNextGenerator.from_pretrained(
        mesh_device, n_layers=n_layers, max_seq_len=max(512, prefill_len + decode_steps)
    )
    model = generator.model
    tokens = _text_rows(rows, prefill_len + decode_steps)

    hf_model = ref.real_causal_lm(model.args.CKPT_DIR, n_layers, repo_id=model.args.hf_repo_id)
    reference = ref.run_causal_lm(hf_model, tokens)
    del hf_model

    _assert_window(
        model.prefill(tokens[:, :prefill_len], last_only=False),
        reference[:, :prefill_len],
        f"prefill {prefill_len} vs HF",
        top1=False,
        min_pcc=PCC,
    )
    decoded = torch.stack(
        [generator.decode_forward(tokens[:, prefill_len + step]) for step in range(decode_steps)], dim=1
    )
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
