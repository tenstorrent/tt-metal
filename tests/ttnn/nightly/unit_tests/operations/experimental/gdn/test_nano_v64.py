import pytest
from tests.ttnn.nightly.unit_tests.operations.experimental.gdn import test_gdn_decode_step as base
from tests.ttnn.nightly.unit_tests.operations.experimental.gdn import gdn_decode_step_test_utils as utils
from tt_py_test_utils_common.utility_functions import run_for_blackhole

pytestmark = [run_for_blackhole(), pytest.mark.use_module_device]


def test_nano_v64_all_modes(device):
    base.NV, base.NK, base.DK, base.DV = 6, 2, 128, 64
    utils.DK = 128
    utils.DV = 64
    utils.KD = utils.NK * utils.DK
    utils.VD = utils.NV * utils.DV
    utils.C = 2 * utils.KD + utils.VD
    utils.AZ = utils.C + utils.VD
    utils.W = utils.AZ + 32
    utils.KV = (utils.DK // 32) * (utils.DV // 32)
    utils.SCALE = utils.DK**-0.5
    base.C, base.AZ, base.W, base.KV, base.SCALE = utils.C, utils.AZ, utils.W, utils.KV, utils.SCALE
    for fast_mode, fp32_state in utils.MODES:
        base.test_gdn_decode_step_vs_reference(device, fast_mode, fp32_state)
