# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The decode model with the attention sublayer taking the users as rows against the same model,
over the same caches, with attention run one user at a time (TtHy4Model.decode_step
``users_one_by_one``, which is how a step ran before attention took a batch).

Six layers with checkpoint weights, eight users prefilled by the prefill stack: users 0, 2, 4, 6
hold the 1022-token prompt and 1, 3, 5, 7 the 5118-token one, as in
tests/test_model_prefill_decode.py test_users_and_latency. Every step is run twice at the same
positions, batched and one by one (a step rewrites the rows it appends, so the second run sees
the cache the first saw), and every recorded stage of every layer is compared row by row.

What is asserted is the attention sublayer on equal input: where a user's ``attn_in`` of a layer
is bit-equal in the two runs, a full layer picks the same positions and lists them at the same
places, and ``attn_out`` is bit-equal. The layers around attention are the same code on the same
rows in both runs, so that makes the two runs one computation: the first stage that differs, if
any, is logged per user, and every recorded stage and the logits are expected bit-equal.
"""

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.tests.common import pcc
from models.experimental.hy4_preview.tests.test_model_prefill_decode import (
    FULL,
    LAYERS,
    MAX_SEQ,
    _build_model,
    _decode_cache,
    _golden,
    galaxy,
)
from models.experimental.hy4_preview.tt import prefill_bridge as pb
from models.experimental.hy4_preview.tt.model import RECORDED

SOURCE = [max(n for n in FULL if n <= layer) for layer in range(LAYERS)]


@galaxy
@pytest.mark.timeout(0)
def test_batched_attention_against_one_user_at_a_time(mesh_device):
    users, steps = 8, 3
    goldens = [_golden(1022), _golden(5118)]
    golden_of = [goldens[u % 2] for u in range(users)]
    lengths = [g["meta"]["prompt_len"] for g in golden_of]
    label = "batch vs one by one"

    bridge = pb.PrefillBridge(mesh_device, num_layers=LAYERS, num_users=users, max_seq_len=MAX_SEQ)
    try:
        bridge.build()
        cache = _decode_cache(mesh_device, users)
        model = _build_model(mesh_device, cache, {}, label)
        for user in range(users):
            bridge.prefill(golden_of[user]["input_ids"][: lengths[user]], user=user)
        host = None
        for user in range(users):
            if host is None and not bridge.device_latents():
                host = bridge.read_host()
            bridge.hand_over(cache, user, host=host, on_device=True)

        failures = []
        for j in range(steps):
            positions = [n - 1 + j for n in lengths]
            tokens = [int(golden_of[u]["input_ids"][positions[u]]) for u in range(users)]
            batch, loop = [], []
            logits_b = model.lm_head.to_torch(model.decode_step(tokens, positions, record=batch))
            logits_l = model.lm_head.to_torch(model.decode_step(tokens, positions, record=loop, users_one_by_one=True))
            for row in range(users):
                what = f"{label} step {j} user {row} P{positions[row]}"
                first, alike, lowest = None, {}, 1.0
                for layer in range(LAYERS):
                    b, a = batch[layer], loop[layer]
                    in_equal = torch.equal(b["attn_in"][row], a["attn_in"][row])
                    if "picks" in b:
                        (b_pos, b_valid), (a_pos, a_valid) = b["picks"][row], a["picks"][row]
                        differ = set(b_pos[b_valid].tolist()) ^ set(a_pos[a_valid].tolist())
                        alike[layer] = torch.equal(b_valid, a_valid) and torch.equal(b_pos[b_valid], a_pos[a_valid])
                        logger.info(
                            f"{what} L{layer} picks: {int(b_valid.sum())} in the batch, {len(differ) // 2} other ids than "
                            f"one by one, {'listed alike' if alike[layer] else 'listed in another order'}; "
                            f"attn_in {'bit-equal' if in_equal else 'differs'}"
                        )
                        if in_equal and differ:
                            failures.append(f"{what} L{layer}: equal input, {len(differ) // 2} other picks")
                        if in_equal and not alike[layer]:
                            failures.append(f"{what} L{layer}: equal input, the picks are listed in another order")
                    out_equal = torch.equal(b["attn_out"][row], a["attn_out"][row])
                    if in_equal and alike[SOURCE[layer]] and not out_equal:
                        delta = (b["attn_out"][row] - a["attn_out"][row]).abs().max().item()
                        failures.append(f"{what} L{layer}: equal input and list, attn_out max|Δ|={delta:.2e}")
                    for key in RECORDED:
                        x, y = b[key][row].float(), a[key][row].float()
                        if not torch.equal(x, y):
                            lowest = min(lowest, pcc(y, x))
                            if first is None:
                                first = f"L{layer} {key} (max|Δ|={(x - y).abs().max().item():.2e})"
                spread = (logits_b[row] - logits_l[row]).abs().max().item()
                logger.info(
                    f"{what}: "
                    + ("every recorded stage bit-equal" if first is None else f"first difference at {first}")
                    + f"; lowest pcc of a stage between the two runs {lowest:.6f}; logits max|Δ|={spread:.2e}, "
                    f"argmax {int(logits_b[row].argmax())} / {int(logits_l[row].argmax())}"
                )
        assert not failures, failures
    finally:
        bridge.close()
