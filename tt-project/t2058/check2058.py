# Task 2058: import check of what drive2058.py uses in each tree; opens no device.
import inspect, os, sys
stack = sys.argv[1]
if stack == "his":
    from models.tt_dit.models.transformers.minimax_h3.sol_attn import MiniMaxH3SolConfig
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import FLASH_REPO_ID, FLASH_SNAPSHOT, FLASH_SUBFOLDERS, MiniMaxH3FlashPipeline
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3HyperFlowPipeline
    from models.tt_dit.pipelines.minimax_h3.weights_minimax_h3 import resolve_snapshot
    from models.tt_dit.tests.models.minimax_h3.common_av import sol_kwargs_from_env, weights_dir
    print("sol", sol_kwargs_from_env(), MiniMaxH3SolConfig.from_env())
    print("flash", resolve_snapshot(FLASH_REPO_ID, FLASH_SUBFOLDERS["t2va"], **FLASH_SNAPSHOT))
    P = (MiniMaxH3FlashPipeline, MiniMaxH3HyperFlowPipeline)
else:
    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as pf, pipeline_minimax_h3_turbo as pt
    from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
    from models.tt_dit.utils import cache
    from models.tt_dit.utils.test import ring_params
    print("publish", hasattr(cache, "_publish_cache"), sorted(ring_params))
    P = (pf.MiniMaxH3FlashPipeline, pt.MiniMaxH3TurboPipeline)
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
print("mesh", GALAXY_MESHES[:1])
for p in P:
    c = inspect.signature(p.create_pipeline).parameters
    k = inspect.signature(p.__call__).parameters
    need_c = {"mesh_device", "weights_dir", "task", "dit_fsdp", "vae_output_type", "warmup"}
    need_k = {"image", "last_image", "num_frames", "height", "width", "num_inference_steps", "seed", "on_event"}
    print(p.__name__, "create missing", sorted(need_c - set(c)), "var_kw", any(v.kind == v.VAR_KEYWORD for v in c.values()),
          "| call missing", sorted(need_k - set(k)), "| extra create", sorted(set(c) & {"flash_path", "lora_path", "lora_strength", "video_shift", "audio_shift", "sol_config", "dynamic_length", "trace_denoise"}))
print("weights", weights_dir("text_encoder", "vae", "audio_vae"))
