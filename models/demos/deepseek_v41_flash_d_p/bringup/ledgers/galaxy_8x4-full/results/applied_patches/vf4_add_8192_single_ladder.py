"""Pending tasks.yaml patch (overseer, 2026-12-02): add the single-request 8192 ladder (steady + resumed) to VF.4,
as CL.4 ran it. Apply only while the orchestrator is stopped: python models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/pending/vf4_add_8192_single_ladder.py"""
import yaml

p = "models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/tasks.yaml"
s = open(p).read()
i = s.index("- id: VF.4\n")
j = s.find("\n- id: ", i + 1)
j = len(s) if j < 0 else j + 1
vf = yaml.safe_load(s[i:j])[0]
seg = (
    "BRINGUP_CHUNK=8192 DS41_PACKED=on DS41_PACKED_MOE=on DS41_PACKED_GATHER_HIDE=on DS41_PACKED_ATTN_ONECALL=on "
    "DS41_PACKED_HOST_FAST=on DS41_PACKED_LANE_BALANCE=on DS41_PACKED_LONG_HIDE=on DS41_PACKED_GLUED=on "
    "DS41_PACKED_GLUED_ONECALL=on DS41_PACKED_GLUED_DYNAMIC=on DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident "
    "BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode SKIP_POS=51200,131072,139264,262144,524288,786432,1024000 "
    "scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_skip_positions.py"
)
if "test_skip_positions.py" not in vf["gate"]["cmd"]:
    vf["gate"]["cmd"] += " && " + seg
    vf["gate"]["metrics"].update({"steady_tok_s_p*": "> 0", "resumed_tok_s_p*": "> 0"})
    vf["title"] += "; the single 8192 ladder (steady AND resumed)"
open(p, "w").write(s[:i] + yaml.safe_dump([vf], sort_keys=False, width=120, allow_unicode=True) + s[j:])
print("VF.4 patched")
