# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Tracy harnesses for the language model on the driving prompt, without the vision tower.

``test_prefill_perf``: the first prefill compiles the kernels and is the PCC gate. The prefill
is then captured as a trace and replayed once between Tracy's ``start`` and ``stop`` signposts,
so the ops report covers already-compiled programs with no host dispatch in between; the
replay's logits are checked after the signposted region.

``test_decode_perf``: after an untraced prefill, the first decode step compiles and is the PCC
gate, the next one captures the trace, and ``DECODE_STEPS`` steps replay it between the
signposts, each at the next cache index on the token the step before drew on device.

Run under ``python -m tracy -p -r -v -m pytest ...`` with ``-k`` for one of them, and report the
ops CSV with ``tt-perf-report --tracing-mode``.
"""

import pytest
import torch

import ttnn
from models.experimental.alpamayo2_edge.host.generation import TEMPERATURE, TOP_P
from models.experimental.alpamayo2_edge.host.mrope import decode_position
from models.experimental.alpamayo2_edge.tests.common import assert_pcc, driving_prompt, prompt_config, text_config
from models.experimental.alpamayo2_edge.tests.text_common import (
    LOGITS_PCC,
    cache_len,
    lm_head_state_dict,
    mode_rows,
    prompt_and_next_token,
    prompt_chunks,
    reference_input_embeddings,
    reference_lm,
    rows_to_device,
    text_state_dict,
)
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel
from models.experimental.alpamayo2_edge.tt.text.model_config import prefill_rows
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope
from models.experimental.alpamayo2_edge.tt.text.sampling import TtTokenSampler
from models.experimental.alpamayo2_edge.tt.text.traced_decode import TtTracedDecode

DECODE_STEPS = 8
# Decode steps before the timed ones: the PCC gate, which compiles, and the trace capture.
UNTIMED_STEPS = 2
# Headroom for the prefill's recorded commands, not a measured size.
DEVICE_PARAMS = pytest.mark.parametrize("device_params", [{"trace_region_size": 256 << 20}], indirect=True)


@torch.no_grad()
def expected_logits() -> torch.Tensor:
    """The reference's logits after the prompt and after the decoded token, ``[2, vocab]``."""
    inputs = prompt_and_next_token()
    hidden = reference_lm().model(reference_input_embeddings(), inputs.positions)
    return reference_lm().lm_head(hidden[inputs.prompt_len - 1 :])


def model_and_prefill_inputs(device) -> tuple[TtLanguageModel, ttnn.Tensor, list, ttnn.Tensor]:
    """The model and the prompt's prefill inputs on device: embeddings, chunks and last-token selector."""
    prompt_len = prompt_and_next_token().prompt_len
    tt_model = TtLanguageModel(device, text_config(), text_state_dict(), lm_head_state_dict(), cache_len(prompt_len))
    x = rows_to_device(mode_rows(reference_input_embeddings(), "prefill"), device, "prefill")
    selector = ttnn.to_device(TtLanguageModel.host_last_token_selector(prompt_len, prefill_rows(prompt_len)), device)
    return tt_model, x, prompt_chunks(device, prompt_len), selector


@torch.no_grad()
@pytest.mark.timeout(1500)
@DEVICE_PARAMS
def test_prefill_perf(device):
    # Imported here: only the perf harness runs under Tracy.
    from tracy import signpost

    expected = expected_logits()[0]
    tt_model, x, chunks, selector = model_and_prefill_inputs(device)

    # The prefill consumes its input embeddings, so each run takes a copy. The copy is part of the
    # trace, so the ops report shows a clone the model itself does not run.
    def prefill():
        return tt_model.prefill(ttnn.clone(x), chunks, selector)

    logits = prefill()
    assert_pcc(expected, TtLanguageModel.logits_to_torch(logits), LOGITS_PCC)
    ttnn.deallocate(logits)

    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    logits = prefill()
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    try:
        ttnn.synchronize_device(device)
        # Empties the device profiler buffers so the signposted replay starts from a clean budget.
        ttnn.ReadDeviceProfiler(device)
        signpost("start")
        ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
        signpost("stop")
        assert_pcc(expected, TtLanguageModel.logits_to_torch(logits), LOGITS_PCC)
    finally:
        ttnn.release_trace(device, trace_id)


@torch.no_grad()
@pytest.mark.timeout(1500)
@DEVICE_PARAMS
def test_decode_perf(device):
    from tracy import signpost

    inputs = prompt_and_next_token()
    prompt_len = inputs.prompt_len
    token = int(inputs.ids[prompt_len])
    expected = expected_logits()[1]
    tt_model, x, chunks, selector = model_and_prefill_inputs(device)
    assert prompt_len + UNTIMED_STEPS + DECODE_STEPS <= cache_len(prompt_len), "the decode steps run past the cache"
    ttnn.deallocate(tt_model.prefill(x, chunks, selector))

    rope_delta = driving_prompt().rope_delta
    rope = TtDecodeRope(device, text_config(), prompt_len + UNTIMED_STEPS + DECODE_STEPS)
    decode = TtTracedDecode(device, tt_model, rope, TtTokenSampler(device, prompt_config(), tt_model.vocab))

    def step(index: int, **kwargs) -> tuple[torch.Tensor | None, int]:
        # Any seed works; the cache index gives each step its own.
        return decode(
            index, decode_position(index, rope_delta), seed=index, temperature=TEMPERATURE, top_p=TOP_P, **kwargs
        )

    assert_pcc(expected, step(prompt_len, token=token, read_logits=True)[0], LOGITS_PCC)
    # The timed steps decode the tokens drawn on device, as a chain of thought does.
    step(prompt_len + 1)
    try:
        ttnn.synchronize_device(device)
        ttnn.ReadDeviceProfiler(device)
        signpost("start")
        for i in range(DECODE_STEPS):
            step(prompt_len + UNTIMED_STEPS + i)
        signpost("stop")
    finally:
        decode.release()
