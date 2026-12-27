# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import sys

sys.path.insert(
    0,
    "/localdev/bbradel/tt-metal/models/experimental/ops/quasar/tests/tier1_ops/_inventory/tools/extract_generators/tt_dit",
)
sys.path.insert(0, "/tmp/claude-1211405880/s/892938608155/scratchpad/ttdit_vae")
import common
from common import *
import wan_drv

parts = [a for a in sys.argv[1:] if not a.startswith("--")] or ["wan"]
if "wan" in parts:
    wan_drv.do_unit_tests()
    wan_drv.do_pipelines()
for p in parts:
    if p != "wan":
        __import__(p).run()
common.note(
    "COVERED: wan2_2/test_vae_wan2_1.py (tier-1 -k on wh_galaxy/bh_sc1/bh_quietbox_2), Wan pipeline VAE decode + I2V encode (test_pipeline_wan/test_performance_wan presets), flux2/test_vae_flux2.py (decoder 1x1/2x2/4x8, encoder 2x2/4x8), Flux.2 pipeline decode (QB 2x2, sc1 4x8), Flux.1 pipeline VAE decode (QB 2x2, sc1 2x4), ltx/test_vae_ltx.py (decoder_2k + encoder_prod @4x8h0w1nl2_line), ltx/test_latent_upsampler.py (@4x8h0w1nl2_line), ltx/test_audio_ltx.py stage_a, unit/test_conv2d.py, test_conv3d.py (noshard), test_normalization.py, test_planar_concat.py (device test only). SKIPPED: test_audio_ltx stage_b vocoder (not traced), test_conv3d sharded test (pytest.skip), host-only tests."
)
OUT = "/localdev/bbradel/tt-metal/models/experimental/ops/quasar/tests/tier1_ops/_inventory/extract/tt_dit_vae.json"
n = dump(
    OUT if "--write" in sys.argv else "/tmp/claude-1211405880/s/892938608155/scratchpad/ttdit_vae/out.json",
    cluster="tt_dit_vae",
)
print("records", n)
from collections import Counter

print(Counter(r["op"] for r in common.RECORDS.values()).most_common())
