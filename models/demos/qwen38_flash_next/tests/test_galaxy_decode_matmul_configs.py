# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""QWEN38_DECODE_MATMUL_CONFIGS (tt/matmul_configs.py) against the default programs on the serving decode path: the
selections that feed a top-k, i.e. the router's expert choice and the QSA indexer's selected blocks.

test_decode_configs_keep_router_and_qsa_selections (Galaxy, opt-in QWEN38_REAL_WEIGHTS=1): the checkpoint at HF_MODEL,
the first QWEN38_N_LAYERS layers (default 4: GDN, GDN + PLE, GDN, attention), one user per chip (the serving layout),
real text. The users (one, or all 32) are prefilled with a prompt above the QSA budget (QSA_PROMPT tokens: every decode
step takes the sparse selection), then decode DECODE_STEPS teacher-forced tokens with the switch off (the default
programs). The same users are prefilled again (prefill keeps its programs either way, so both passes start from the
same state) and decode the same tokens with the switch on. At every decode step both passes record, per MoE layer, the
router's fp32 logits and its top-k experts for every active user, and per attention layer every active chip's block
scores and selected tokens.

Checks: for every (step, layer, user), the set of experts and the set of selected QSA blocks must be the same in both
passes, except for a swap that rounding explains (selection_flip_explained): the default pass ranked the dropped entry
above the added one by no more than the two programs' scores differ, plus one bf16 step (both top-ks run on bf16
copies of the fp32 scores). Every comparison is counted and printed (identical / explained / unexplained), with the
final logits' PCC between the passes.

The host tests below check selection_flip_explained.
"""

import os
from dataclasses import replace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc, per_device
from models.demos.qwen38_flash_next.tt.model import PREFILL_CHUNK
from models.demos.qwen38_flash_next.tt.moe import COMPUTE_HIFI4

# 17 prefill chunks of 128 = 2176 tokens: 544 complete blocks of 4, above the 512 the QSA indexer keeps (budget 2048),
# so every decode step selects (as test_galaxy_model's "qsa" case).
QSA_PROMPT = 17 * PREFILL_CHUNK
DECODE_STEPS = 16
N_LAYERS = int(os.environ.get("QWEN38_N_LAYERS", "4"))
# Both selections run a top-k on a bf16 copy of fp32 scores (tt/moe.py _select_router_logits_standard,
# tt/slot_attention.py _block_tokens_keep_sentinels): values within one bf16 step of each other may round to the same
# bf16 value, where the order is the top-k's tie order.
BF16_RELATIVE_STEP = torch.finfo(torch.bfloat16).eps
# Index rows read back as float (per_device): a valid token index is below 2^31, a SENTINEL (0xFFFFFFFF) above it.
SENTINEL_FLOOR = 1 << 31


def selection_flip_explained(default_scores, tuned_scores, dropped, added):
    """default_scores / tuned_scores: one selection's scores (1D, same candidates) in the two passes. dropped: the
    candidates the default pass selected and the tuned pass did not; added: the reverse. True when every
    (dropped, added) pair is within what rounding moves: the default pass ranked d above a by at most twice the largest
    score difference between the passes (each of the two scores may move by it, in opposite directions) plus one bf16
    step of the larger score."""
    if not dropped and not added:
        return True
    if len(dropped) != len(added):
        return False
    finite = torch.isfinite(default_scores) & torch.isfinite(tuned_scores)
    moved = float((tuned_scores[finite] - default_scores[finite]).abs().max()) if finite.any() else 0.0
    for d in dropped:
        for a in added:
            gap = float(default_scores[d] - default_scores[a])
            step = BF16_RELATIVE_STEP * max(abs(float(default_scores[d])), abs(float(default_scores[a])))
            if gap > 2 * moved + step:
                return False
    return True


class _Recorder:
    """Wraps the router and the QSA decode of every layer of model to record, while `on`, what each decode step
    selected (host tensors): router {layer: [(logits [rows, N, E], experts [rows, N, k])]} and qsa {layer: [(scores
    [rows, cols, width], index rows [rows, cols, index_width])]}."""

    def __init__(self, model):
        self.mesh = model.mesh
        self.on = False
        self.router = {i: [] for i, layer in enumerate(model.layers)}
        self.qsa = {i: [] for i, layer in enumerate(model.layers) if not layer.is_linear}
        for i, layer in enumerate(model.layers):
            self._wrap_router(i, layer.moe)
            if not layer.is_linear:
                self._wrap_qsa(i, layer.attention.indexer)

    def _host(self, t):
        return per_device(self.mesh, t)

    def _wrap_router(self, i, moe):
        route = moe.route

        def recorded(x):
            indices, weights = route(x)
            if self.on:
                # The logits route() ranked: the same call (the program config of the switch moe.cfg holds now).
                logits = ttnn.linear(
                    x,
                    moe.w_router,
                    program_config=moe._decode_config("router", x, moe.w_router),
                    compute_kernel_config=COMPUTE_HIFI4,
                    dtype=ttnn.float32,
                )
                ids = ttnn.typecast(indices, ttnn.uint32)
                # The columns of a mesh row hold the same tokens: column 0.
                self.router[i].append((self._host(logits)[:, 0], self._host(ids)[:, 0].long()))
                ttnn.deallocate(logits)
                ttnn.deallocate(ids)
            return indices, weights

        moe.route = recorded

    def _wrap_qsa(self, i, indexer):
        block_scores, decode_static = indexer._block_scores, indexer.decode_static
        step = {}

        def scores(q, block_k):
            out = block_scores(q, block_k)
            if self.on:
                step["scores"] = self._host(out)[:, :, 0]  # [rows, cols, width]
            return out

        def decode(x, inputs):
            step.clear()
            out = decode_static(x, inputs)
            if self.on:
                assert "scores" in step, "the QSA decode took the dense row: the prompt must exceed the budget"
                self.qsa[i].append((step["scores"], self._host(out)[:, :, 0].long()))
            return out

        indexer._block_scores = scores
        indexer.decode_static = decode

    def clear(self):
        for records in (*self.router.values(), *self.qsa.values()):
            records.clear()


def _set_decode_configs(model, enabled):
    """The switch on every MoE and QSA indexer of model (each reads its cfg at every call)."""
    for layer in model.layers:
        layer.moe.cfg = replace(layer.moe.cfg, decode_matmul_configs=enabled)
        if not layer.is_linear:
            indexer = layer.attention.indexer
            indexer.cfg = replace(indexer.cfg, decode_matmul_configs=enabled)


def _decode_pass(model, recorder, slots, prompts, tokens, enabled):
    """Prefill slots with prompts, then decode tokens [users, steps] with the switch set to enabled; -> the logits of
    every step [steps, users, vocab]. The recorder records the decode steps only."""
    _set_decode_configs(model, False)  # prefill: one tile row is never reached, but keep both passes identical
    for s in slots:
        model.slots.free(s)
    model.prefill_slots({s: prompts[u] for u, s in enumerate(slots)})
    _set_decode_configs(model, enabled)
    recorder.clear()
    recorder.on = True
    logits = []
    try:
        for step in range(tokens.shape[1]):
            grid = torch.zeros(model.rows, model.cols, dtype=torch.long)
            active = torch.zeros(model.rows, model.cols, dtype=torch.bool)
            for u, s in enumerate(slots):
                grid[divmod(s, model.cols)] = tokens[u, step]
                active[divmod(s, model.cols)] = True
            out = model.decode_slots(grid, active)
            logits.append(torch.stack([out[divmod(s, model.cols)] for s in slots]))
    finally:
        recorder.on = False
    router = {i: list(r) for i, r in recorder.router.items()}
    qsa = {i: list(r) for i, r in recorder.qsa.items()}
    return torch.stack(logits), router, qsa


def _compare_router(default, tuned, chips):
    """chips: the active users' (row, col): the token of user (r, c) is row r's token c. -> counts."""
    counts = {"identical": 0, "explained": 0, "unexplained": []}
    for layer, steps in default.items():
        for step, ((logits_d, experts_d), (logits_t, experts_t)) in enumerate(zip(steps, tuned[layer])):
            for r, c in chips:
                d, t = set(experts_d[r, c].tolist()), set(experts_t[r, c].tolist())
                if d == t:
                    counts["identical"] += 1
                elif selection_flip_explained(logits_d[r, c], logits_t[r, c], sorted(d - t), sorted(t - d)):
                    counts["explained"] += 1
                else:
                    counts["unexplained"].append(
                        f"layer {layer} step {step} user ({r}, {c}): {sorted(d)} vs {sorted(t)}"
                    )
    return counts


def _blocks(index_row, budget, ratio):
    """The QSA blocks of an index row's sparse part (its first budget tokens; SENTINEL = none)."""
    tokens = index_row[:budget]
    return set((tokens[tokens < SENTINEL_FLOOR] // ratio).tolist())


def _compare_qsa(default, tuned, chips, budget, ratio):
    counts = {"identical": 0, "explained": 0, "unexplained": []}
    for layer, steps in default.items():
        for step, ((scores_d, rows_d), (scores_t, rows_t)) in enumerate(zip(steps, tuned[layer])):
            for r, c in chips:
                d, t = _blocks(rows_d[r, c], budget, ratio), _blocks(rows_t[r, c], budget, ratio)
                same_tail = torch.equal(rows_d[r, c, budget:], rows_t[r, c, budget:])
                if d == t and same_tail:
                    counts["identical"] += 1
                elif same_tail and selection_flip_explained(
                    scores_d[r, c], scores_t[r, c], sorted(d - t), sorted(t - d)
                ):
                    counts["explained"] += 1
                else:
                    counts["unexplained"].append(
                        f"layer {layer} step {step} chip ({r}, {c}): {len(d - t)} blocks dropped, {len(t - d)} added, "
                        f"tail {'same' if same_tail else 'different'}"
                    )
    return counts


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(2 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.skipif(os.environ.get("QWEN38_REAL_WEIGHTS") != "1", reason="opt-in: QWEN38_REAL_WEIGHTS=1")
@pytest.mark.parametrize("batch", [1, 32], ids=["batch1", "batch32"])
def test_decode_configs_keep_router_and_qsa_selections(mesh_device, batch):
    from models.demos.qwen38_flash_next.tests.test_galaxy_model import _text_rows
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator

    max_seq_len = -(-(QSA_PROMPT + DECODE_STEPS) // PREFILL_CHUNK) * PREFILL_CHUNK
    model = Qwen38FlashNextGenerator.from_pretrained(mesh_device, n_layers=N_LAYERS, max_seq_len=max_seq_len).model
    assert model.slots is not None and any(not layer.is_linear for layer in model.layers), "needs an attention layer"
    slots = list(range(batch))  # slot s is chip divmod(s, cols)
    chips = [divmod(s, model.cols) for s in slots]
    text = _text_rows(batch, QSA_PROMPT + DECODE_STEPS)
    prompts, tokens = text[:, :QSA_PROMPT], text[:, QSA_PROMPT:]
    recorder = _Recorder(model)

    logits_d, router_d, qsa_d = _decode_pass(model, recorder, slots, prompts, tokens, enabled=False)
    logits_t, router_t, qsa_t = _decode_pass(model, recorder, slots, prompts, tokens, enabled=True)

    indexer = next(layer.attention.indexer for layer in model.layers if not layer.is_linear)
    router = _compare_router(router_d, router_t, chips)
    qsa = _compare_qsa(qsa_d, qsa_t, chips, indexer.cfg.budget, indexer.cfg.compress_ratio)
    worst = min(pcc(logits_t[s, u], logits_d[s, u]) for s in range(DECODE_STEPS) for u in range(batch))
    for what, counts in (("router experts", router), ("QSA blocks", qsa)):
        print(
            f"batch {batch}, {DECODE_STEPS} steps, {what}: {counts['identical']} identical, {counts['explained']} "
            f"rounding swaps, {len(counts['unexplained'])} unexplained"
        )
    print(f"batch {batch}: final logits configs vs default, worst PCC {worst:.6f}")
    unexplained = router["unexplained"] + qsa["unexplained"]
    assert not unexplained, f"{len(unexplained)} selections differ beyond rounding, e.g. {unexplained[:5]}"


# ---------------------------------------------------------------------------------------------- host checks
def test_identical_selection_is_explained():
    scores = torch.tensor([3.0, 2.0, 1.0])
    assert selection_flip_explained(scores, scores, [], [])


def test_swap_within_the_scores_difference_is_explained():
    default = torch.tensor([3.0, 2.0005, 2.0, 1.0])
    tuned = torch.tensor([3.0, 2.0, 2.0005, 1.0])  # entries 1 and 2 trade places by 0.0005
    assert selection_flip_explained(default, tuned, [1], [2])


def test_swap_within_one_bf16_step_is_explained():
    default = torch.tensor([4.0, 2.0 + 2.0 * BF16_RELATIVE_STEP / 2, 2.0])
    assert selection_flip_explained(default, default.clone(), [1], [2])


def test_swap_far_beyond_rounding_is_not_explained():
    default = torch.tensor([3.0, 2.5, 1.0])
    tuned = torch.tensor([3.0, 2.5001, 1.0])
    assert not selection_flip_explained(default, tuned, [1], [2])


def test_unequal_swap_counts_are_not_explained():
    scores = torch.tensor([3.0, 2.0, 1.0])
    assert not selection_flip_explained(scores, scores, [1], [])
