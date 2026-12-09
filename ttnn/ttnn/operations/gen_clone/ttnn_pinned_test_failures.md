# ttnn tests that fail with gen_clone swapped in (tests of tt-metal 110f5ad9536, run of 2026-12-09, shim with fallback off)

These pass with ttnn's own op (checked). 12 tests. First error of each kind, then every test id.

## 12 tests: ttnn.operations._op_contract.UnsupportedAxisValue: gen_clone: dtype=DataType.BFLOAT4_B not in SUPPORTED [DataType.FLOAT32, DataType.BFLOAT16, DataType.INT32, DataType.UINT32, DataType.UINT16, DataType.BFLOAT8_B]

- tests/ttnn/nightly/unit_tests/operations/experimental/deepseek_prefill/test_moe_fused_swiglu.py::test_moe_fused_swiglu_bias[situglu-live=none]
- tests/ttnn/nightly/unit_tests/operations/experimental/deepseek_prefill/test_moe_fused_swiglu.py::test_moe_fused_swiglu_bias[situglu-live=gate]
- tests/ttnn/nightly/unit_tests/operations/experimental/deepseek_prefill/test_moe_fused_swiglu.py::test_moe_fused_swiglu_bias[situglu-live=up]
- tests/ttnn/nightly/unit_tests/operations/experimental/deepseek_prefill/test_moe_fused_swiglu.py::test_moe_fused_swiglu_bias[situglu-live=down]
- tests/ttnn/nightly/unit_tests/operations/experimental/deepseek_prefill/test_moe_fused_swiglu.py::test_moe_fused_swiglu_bias[situglu-live=all]
- tests/ttnn/nightly/unit_tests/operations/experimental/deepseek_prefill/test_moe_fused_swiglu.py::test_moe_fused_swiglu_bias[swigluoai-live=none]
- tests/ttnn/nightly/unit_tests/operations/experimental/deepseek_prefill/test_moe_fused_swiglu.py::test_moe_fused_swiglu_bias[swigluoai-live=gate]
- tests/ttnn/nightly/unit_tests/operations/experimental/deepseek_prefill/test_moe_fused_swiglu.py::test_moe_fused_swiglu_bias[swigluoai-live=up]
- tests/ttnn/nightly/unit_tests/operations/experimental/deepseek_prefill/test_moe_fused_swiglu.py::test_moe_fused_swiglu_bias[swigluoai-live=down]
- tests/ttnn/nightly/unit_tests/operations/experimental/deepseek_prefill/test_moe_fused_swiglu.py::test_moe_fused_swiglu_bias[swigluoai-live=all]
- tests/ttnn/nightly/unit_tests/operations/experimental/deepseek_prefill/test_moe_fused_swiglu.py::test_moe_fused_swiglu_cached_multicast_args[x_rm]
- tests/ttnn/nightly/unit_tests/operations/experimental/deepseek_prefill/test_moe_fused_swiglu.py::test_moe_fused_swiglu_cached_multicast_args[x_tile]
