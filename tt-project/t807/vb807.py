# t807: per-clip VBench on CPU for one mp4 and a list of dimensions (from t444/vb444.py); prints one "VB {json}" line.
#   vb807.py <mp4> <tag> <dim>[,<dim>...]
import json
import os
import sys
import tempfile
import typing

import torch
from vbench import VBench

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
torch.serialization.add_safe_globals([typing.OrderedDict])
path, tag, dims = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
with tempfile.TemporaryDirectory() as tmp:
    VBench(device="cpu", full_info_dir="", output_path=tmp).evaluate(
        videos_path=path, name="eval", dimension_list=dims, prompt_list=[], mode="custom_input"
    )
    raw = json.load(open(os.path.join(tmp, "eval_eval_results.json")))
print("VB " + json.dumps({"tag": tag, **{k: v[0] for k, v in raw.items()}}), flush=True)
