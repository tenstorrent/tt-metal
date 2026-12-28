# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.demos.vision.segmentation.segformer.runner.performant_runner_infra import create_test_infra


class SegformerTrace2CQ:
    def __init__(self):
        ...

    def initialize_segformer_trace_2cqs_inference(
        self,
        device,
        model_location_generator,
        device_batch_size=1,
    ):
        self.test_infra = create_test_infra(device, model_location_generator, device_batch_size)
        self.device = device
        self.tt_inputs_host, sharded_mem_config_DRAM, self.input_mem_config = self.test_infra.setup_dram_sharded_input(
            device
        )
        self.tt_image_res = self.tt_inputs_host.to(device, sharded_mem_config_DRAM)
        self.op_event = ttnn.record_event(device, 0)

        # First run configures convs JIT
        ttnn.wait_for_event(1, self.op_event)
        ttnn.copy_host_to_device_tensor(self.tt_inputs_host, self.tt_image_res, 1)
        self.write_event = ttnn.record_event(device, 1)
        ttnn.wait_for_event(0, self.write_event)
        self.test_infra.input_tensor = self._model_input()
        spec = self.test_infra.input_tensor.spec
        self.op_event = ttnn.record_event(device, 0)
        self.test_infra.run()
        self.test_infra.validate()
        self.test_infra.output_tensor.logits.deallocate(force=True)

        # Optimized run
        ttnn.wait_for_event(1, self.op_event)
        ttnn.copy_host_to_device_tensor(self.tt_inputs_host, self.tt_image_res, 1)
        self.write_event = ttnn.record_event(device, 1)
        ttnn.wait_for_event(0, self.write_event)
        self.test_infra.input_tensor = self._model_input()
        self.op_event = ttnn.record_event(device, 0)
        self.test_infra.run()
        self.test_infra.validate()

        # Capture
        ttnn.wait_for_event(1, self.op_event)
        ttnn.copy_host_to_device_tensor(self.tt_inputs_host, self.tt_image_res, 1)
        self.write_event = ttnn.record_event(device, 1)
        ttnn.wait_for_event(0, self.write_event)
        self.test_infra.input_tensor = self._model_input()
        self.op_event = ttnn.record_event(device, 0)
        self.test_infra.output_tensor.logits.deallocate(force=True)
        trace_input_addr = self.test_infra.input_tensor.buffer_address()
        self.tid = ttnn.begin_trace_capture(device, cq_id=0)
        self.test_infra.run()
        self.input_tensor = ttnn.allocate_tensor_on_device(spec, device)
        ttnn.end_trace_capture(device, self.tid, cq_id=0)
        assert trace_input_addr == self.input_tensor.buffer_address()

    def _model_input(self, input_tensor=None):
        """The staged image in the model's input memory config, written into input_tensor when given: resharded into
        L1, or copied when the model reads it from DRAM, as the model deallocates its input."""
        if self.input_mem_config.is_sharded():
            if input_tensor is None:
                return ttnn.to_memory_config(self.tt_image_res, self.input_mem_config)
            return ttnn.reshard(self.tt_image_res, self.input_mem_config, input_tensor)
        if input_tensor is None:
            return ttnn.clone(self.tt_image_res, memory_config=self.input_mem_config)
        return ttnn.copy(self.tt_image_res, input_tensor)

    def execute_segformer_trace_2cqs_inference(self, tt_inputs_host=None):
        ttnn.wait_for_event(1, self.op_event)
        ttnn.copy_host_to_device_tensor(tt_inputs_host, self.tt_image_res, 1)
        self.write_event = ttnn.record_event(self.device, 1)
        ttnn.wait_for_event(0, self.write_event)
        self.input_tensor = self._model_input(self.input_tensor)
        self.op_event = ttnn.record_event(self.device, 0)
        ttnn.execute_trace(self.device, self.tid, cq_id=0, blocking=False)
        return self.test_infra.output_tensor.logits

    def release_segformer_trace_2cqs_inference(self):
        ttnn.release_trace(self.device, self.tid)

    def run(self, torch_input_tensor=None):
        tt_inputs_host, _ = self.test_infra.setup_l1_sharded_input(self.device, torch_input_tensor)
        output = self.execute_segformer_trace_2cqs_inference(tt_inputs_host)
        return output
