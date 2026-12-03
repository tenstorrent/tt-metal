"""The host float32 time embedding as the branch computes it, against the authors' (task #1202 step 2).

Run isolated from another folder, after embed_authors.py:
  cd /tmp && fasth3-cpu <root>/python_env/bin/python -I embed_host.py <worktree>
A device-less MiniMaxH3TurboPipeline (the pattern of test_minimax_h3_adaln_precompute.py) set up as the rule
jobs 335 and 342 ran it: base checkpoint, LightX2V v1.3 adapter at strength 1.0, shifts 6.0 / 3.0,
num_inference_steps 5, AdaLN tables off. The values go through the pipeline's own calls: _read_host_time_states,
_build_schedulers, slot_levels and _timestep_inputs, on the 256-row stacked call (what prepare_modulation gets,
forward k = rows 3(k-1)..3(k-1)+2) and on the per-step call (what norm_out gets). No model, no forward.
"""
import hashlib
import importlib.abc
import importlib.util
import json
import sys
from pathlib import Path

import torch

TREE = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(TREE))


class _TreeComparison(importlib.abc.MetaPathFinder):  # as harness/checks/fasth3_ltx_unit_fixtures.py
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "ttnn.comparison":
            return None
        return importlib.util.spec_from_file_location(fullname, str(TREE / "ttnn" / "ttnn" / "comparison.py"))


sys.meta_path.append(_TreeComparison())

from safetensors import safe_open  # noqa: E402

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.packing import MINIMAX_H3_KEYFRAME_NOISE_AUG, slot_levels  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline  # noqa: E402

MODEL = Path("/home/smarton/models/minimax-h3")
LORA = Path("/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors")
AUTHORS = Path("/home/smarton/fasth3/data/t1202/authors-temb.pt")
DEVICE_T0 = Path("/home/smarton/fasth3/data/t1161/out/lx.d/lx.d-embedder-t0.pt")  # blx04 job 301, fix off, t = 0
OUT = Path("/home/smarton/fasth3/data/t1202/embed-compare.json")
ROLES = ("video", "audio", "condition_video")  # the pipeline's slots for both clips (c4 has 0 condition rows)
FORWARDS = 4


def sha(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def rel(ours, theirs):
    return float((ours.double() - theirs.double()).pow(2).mean().sqrt() / theirs.double().pow(2).mean().sqrt())


pipeline = object.__new__(MiniMaxH3TurboPipeline)
pipeline.lora_path, pipeline.lora_strength = LORA, 1.0
pipeline.hyperflow = pipeline.vsa_config = pipeline.transformer_file = None
pipeline.weights_dir, pipeline.transformer_subfolder, pipeline.dit_fsdp = MODEL, "transformer", False
pipeline.video_shift, pipeline.audio_shift = 6.0, 3.0
pipeline._pdd, pipeline._warming, pipeline._adaln_t_table = None, False, None
pipeline._host_time_states = pipeline._read_host_time_states()
state = pipeline._host_time_states["time_embedder"]

authors = torch.load(AUTHORS, weights_only=True, map_location="cpu")
result = {"weights": {}, "rows": [], "adapter": {}}
for key in pm.TIME_EMBEDDER_KEYS:
    same = sha(state[key]) == authors["weights_sha256"][key]
    result["weights"][key] = {"dtype": str(state[key].dtype), "bit_equal_to_authors": same}
with safe_open(str(LORA), framework="pt") as adapter:
    names = list(adapter.keys())
result["adapter"] = {"keys": len(names), "time_embedder_keys": [n for n in names if "time_embed" in n or "time_proj" in n]}
result["base_timesteps"] = pipeline.base_timesteps

scheduler, audio_scheduler = pipeline._build_schedulers(FORWARDS + 1)
timesteps, audio_timesteps = scheduler.timesteps, audio_scheduler.timesteps
result["host_video_timesteps"] = [repr(float(t)) for t in timesteps]
result["host_audio_timesteps"] = [repr(float(t)) for t in audio_timesteps]
result["timestep_dtype"] = str(timesteps.dtype)


def step_levels(i):  # the pipeline's own step_levels, without endpoints
    t = float(timesteps[i])
    return slot_levels(
        ROLES,
        video_timestep=t,
        audio_timestep=float(audio_timesteps[i]),
        condition_video_timestep=max(t, MINIMAX_H3_KEYFRAME_NOISE_AUG),
    )


levels = [step_levels(i) for i in range(FORWARDS)]
rows = torch.cat([lv.reshape(-1) for lv in levels])
stacked_in = torch.nn.functional.pad(rows, (0, pm.ADALN_PREPARED_ROWS - rows.numel()))
stacked, endpoint = pipeline._timestep_inputs((stacked_in, None))
assert endpoint is None and stacked.shape == (1, 1, pm.ADALN_PREPARED_ROWS, state["linear_2.bias"].numel())
result["stacked_shape"], result["stacked_dtype"] = list(stacked.shape), str(stacked.dtype)

device_t0 = torch.load(DEVICE_T0, weights_only=True, map_location="cpu")["linear_2"].reshape(-1).float()

for clip, saved in authors["clips"].items():
    for k in range(FORWARDS):
        theirs_t, theirs = saved[k]["timestep"], saved[k]["temb"]
        per_step, _ = pipeline._timestep_inputs((levels[k], None))
        # The authors' timestep tensor holds each distinct noise level once, ascending: video, audio, condition.
        slots = {"video": 0, "audio": 0 if k == 0 else 1}
        if clip == "ex4":
            slots["condition_video"] = theirs_t.numel() - 1
        for slot, role in enumerate(ROLES):
            if role not in slots:
                continue
            a = slots[role]
            host_t = levels[k][slot]
            from_stack = stacked[0, 0, k * len(ROLES) + slot]
            row = {
                "clip": clip,
                "forward": k + 1,
                "embedder": role,
                "authors_timestep": repr(float(theirs_t[a])),
                "host_timestep": repr(float(host_t)),
                "timestep_bit_equal": bool(host_t == theirs_t[a]) and host_t.dtype == theirs_t.dtype,
                "host_stacked_rel_rms": rel(from_stack, theirs[a]),
                "host_per_step_rel_rms": rel(per_step[0, 0, slot], theirs[a]),
                "host_max_abs_diff": float((from_stack - theirs[a]).abs().max()),
                "authors_max_abs": float(theirs[a].abs().max()),
                "stacked_equals_per_step": bool(torch.equal(from_stack, per_step[0, 0, slot])),
                "host_dtype": str(from_stack.dtype),
                "device_fix_off_rel_rms": rel(device_t0, theirs[a]) if float(theirs_t[a]) == 0.0 else "not saved",
            }
            result["rows"].append(row)

OUT.write_text(json.dumps(result, indent=1))
print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))
head = "clip fwd embedder        authors t            host t               t bits  host/authors rel rms  per-step rel rms  max abs diff  stack==step  device (fix off) rel rms"
print(head)
for r in result["rows"]:
    dev = r["device_fix_off_rel_rms"]
    dev = dev if isinstance(dev, str) else f"{dev:.5f}"
    print(
        f"{r['clip']:<4} {r['forward']:<3} {r['embedder']:<15} {r['authors_timestep']:<20} {r['host_timestep']:<20} "
        f"{'equal' if r['timestep_bit_equal'] else 'DIFFER':<7} {r['host_stacked_rel_rms']:<21.3e} "
        f"{r['host_per_step_rel_rms']:<17.3e} {r['host_max_abs_diff']:<13.3e} {str(r['stacked_equals_per_step']):<12} {dev}"
    )
print("wrote", OUT)
