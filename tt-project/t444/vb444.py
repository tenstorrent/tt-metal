# t444: per-clip VBench (the 5 LTX gate dimensions, CPU) for one mp4; prints one JSON line. Same calls as
# models/tt_dit/utils/vbench.py assert_vbench_quality, without the threshold assert.
import json
import os
import sys
import tempfile
import typing

import torch
from vbench import VBench

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
torch.serialization.add_safe_globals([typing.OrderedDict])
DIMS = ["subject_consistency", "background_consistency", "motion_smoothness", "dynamic_degree", "imaging_quality"]
path, tag = sys.argv[1], sys.argv[2]
with tempfile.TemporaryDirectory() as tmp:
    VBench(device="cpu", full_info_dir="", output_path=tmp).evaluate(
        videos_path=path, name="eval", dimension_list=DIMS, prompt_list=[], mode="custom_input"
    )
    raw = json.load(open(os.path.join(tmp, "eval_eval_results.json")))
print("VB " + json.dumps({"tag": tag, **{k: v[0] for k, v in raw.items()}}), flush=True)
