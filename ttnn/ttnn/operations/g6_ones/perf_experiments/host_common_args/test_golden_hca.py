# Re-run of the g6_ones golden suite (golden + regression) through the variant chosen by conftest.py.
from eval.golden_tests.g6_ones.test_golden import *  # noqa: F401,F403
from eval.golden_tests.g6_ones.test_regression import *  # noqa: F401,F403

import importlib as _il
import os as _os


def test_zz_variant_was_active():
    """Proves the run above went through the variant descriptor (not the op's own)."""
    v = _os.environ.get("HCA_VARIANT", "derive")
    op_mod = _il.import_module("ttnn.operations.g6_ones.g6_ones")
    hca = _il.import_module("ttnn.operations.g6_ones.perf_experiments.host_common_args.hca_program_descriptor")
    if v == "apply":
        ap = _il.import_module(
            "ttnn.operations.g6_ones.perf_experiments.host_common_args.apply.g6_ones_program_descriptor"
        )
        assert op_mod.get_program_descriptor is ap.get_program_descriptor and len(ap._DESCRIPTOR_CACHE) >= 4
        for desc, kernels in ap._DESCRIPTOR_CACHE.values():
            for k in kernels:
                assert "host_common_args/apply/kernels" in k.kernel_source
                assert len(k.common_runtime_args) == 1 and len(k.runtime_args) == 0
        return
    if v == "baseline":
        assert op_mod.get_program_descriptor is not hca.get_program_descriptor
        return
    assert op_mod.get_program_descriptor is hca.get_program_descriptor
    assert hca.MODE == v and len(hca._DESCRIPTOR_CACHE) >= 4, (hca.MODE, len(hca._DESCRIPTOR_CACHE))
    for desc, kernels in hca._DESCRIPTOR_CACHE.values():
        for k in kernels:
            assert k.kernel_source.endswith("g6_ones_writer_hca.cpp")
            assert len(k.common_runtime_args) == 1
            assert (len(k.runtime_args) == 0) == (v == "derive")
