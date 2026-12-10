# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""One estimator step under the device profiler.

python -m tracy -r -p -v -o /work/tracy_out -n est models/demos/audio/chatterbox_vc/tests/profile_estimator.py /work/est_io.pt
"""

import sys

import torch

import ttnn
from models.demos.audio.chatterbox_vc.tests.test_estimator_pcc import build_input
from models.demos.audio.chatterbox_vc.tt.estimator import TtCfmEstimator


def main(path, t_pad=1024):
    from chatterbox.vc import ChatterboxVC

    est = ChatterboxVC.from_pretrained("cpu").s3gen.flow.decoder.estimator.eval()
    rec = torch.load(path)["rec"]
    dev = ttnn.open_device(device_id=0)
    try:
        tt = TtCfmEstimator(dev, est, t_pad)
        tt.set_length(rec[0]["inp"]["x"].shape[-1])
        temb = tt.time_embeddings([rec[1]["inp"]["t"][0].item()])
        xin = ttnn.from_torch(build_input(rec[1]["inp"], t_pad), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        for _ in range(2):
            y = tt.forward(xin, temb[0])
            ttnn.synchronize_device(dev)
        ttnn.ReadDeviceProfiler(dev)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main(sys.argv[1])
