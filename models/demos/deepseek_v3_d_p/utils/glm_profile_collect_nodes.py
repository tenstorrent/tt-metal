#!/usr/bin/env python3
"""Run on prepared Linux only. Retain real collection output; never synthesize IDs."""
import json
import os
from pathlib import Path
import subprocess
import sys

FILES = [
    "models/demos/deepseek_v3_d_p/tests/test_prefill_transformer.py",
    "models/demos/deepseek_v3_d_p/tests/test_prefill_transformer_chunked.py",
    "models/demos/deepseek_v3_d_p/tests/perf/test_glm_production_depth_profile.py",
    "models/demos/deepseek_v3_d_p/tests/perf/test_glm_random_row_read.py",
    "models/demos/deepseek_v3_d_p/tests/perf/test_glm_profile_calibration.py",
    "models/demos/deepseek_v3_d_p/tests/moe_block/test_moe_block_models.py",
    "models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py",
    "tests/didt/test_minimal_matmul.py",
    "tests/nightly/blackhole/sdpa/test_sparse_sdpa_kv_push.py",
    "tests/ttnn/unit_tests/operations/experimental/moe_block/flat_routed_expert/test_flat_routed_expert_checks.py",
    "tests/ttnn/unit_tests/operations/experimental/moe_block/routed_experts_combine/test_experts_combine_checks.py",
]


def main():
    out=Path(os.environ["GLM_PROFILE_OUT"])
    out.mkdir(parents=True,exist_ok=True)
    all_nodes=[]
    commands=[]
    for i,source in enumerate(FILES):
        if not Path(source).is_file():
            raise RuntimeError(f"missing source {source}")
        argv=[sys.executable,"-m","pytest","-o","addopts=--import-mode=importlib","--collect-only","-q"]
        if os.getenv("GLM_PROFILE_MOCK_COLLECTION") == "1":
            argv += ["-p","models.demos.deepseek_v3_d_p.utils.glm_profile_collect_plugin"]
        argv.append(source)
        result=subprocess.run(argv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=300)
        (out/f"collection-{i:02d}.log").write_text(result.stdout)
        commands.append(dict(argv=argv,returncode=result.returncode,source=source))
        nodes=[line.strip() for line in result.stdout.splitlines() if line.startswith(source+"::")]
        if result.returncode or not nodes or len(nodes)!=len(set(nodes)):
            raise RuntimeError(f"collection failed/empty/duplicate: {source}")
        all_nodes.extend(nodes)
    (out/"collected-node-ids.json").write_text(json.dumps(all_nodes,indent=2)+"\n")
    (out/"collection-provenance.json").write_text(json.dumps(dict(commands=commands,
        mock_collection=os.getenv("GLM_PROFILE_MOCK_COLLECTION") == "1",
        mock_descriptor=os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH"),
        requires_hardware_recollection=os.getenv("GLM_PROFILE_MOCK_COLLECTION") == "1"),indent=2)+"\n")
    print("CASE OK")


if __name__=="__main__":
    main()
