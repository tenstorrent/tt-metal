# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from models.common.utility_functions import run_for_blackhole
from models.demos.sentence_bert.runner.performant_runner import SentenceBERTPerformantRunner


@run_for_blackhole()
@pytest.mark.parametrize(
    "device_params", [{"l1_small_size": 79104, "trace_region_size": 23887872, "num_command_queues": 2}], indirect=True
)
def test_sentencebert_trace_replays_updated_input(device, model_location_generator):
    runner = SentenceBERTPerformantRunner(device=device, model_location_generator=model_location_generator)
    runner._capture_sentencebert_trace_2cqs()
    try:
        infra = runner.runner_infra
        for input_ids in (infra.input_ids, infra.input_ids.roll(1, dims=-1)):
            with torch.no_grad():
                expected = infra.torch_model(
                    input_ids,
                    extended_attention_mask=infra.extended_mask,
                    attention_mask=infra.attention_mask,
                    token_type_ids=infra.token_type_ids,
                    position_ids=infra.position_ids,
                )
            output = runner.run(input_ids=input_ids)
            infra.validate(output_tensor=(output,), torch_output_tensor=expected)
    finally:
        runner.release()
