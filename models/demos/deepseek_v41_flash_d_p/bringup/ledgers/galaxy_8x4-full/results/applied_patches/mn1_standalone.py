"""Pending tasks.yaml patch (overseer, 2026-12-02): MN.1 / MN.1P (DS4.1 independent of the llk_helper_library
branch's additions) between CU.2P and VF.1. Apply only while the orchestrator is stopped, after CU.2P passed:
python models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/pending/mn1_standalone.py"""
import yaml

p = "models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/tasks.yaml"
t = yaml.safe_load(open(p))
tasks = t if isinstance(t, list) else t["tasks"]
ids = {x["id"] for x in tasks}
if "MN.1" in ids:
    raise SystemExit("MN.1 already queued")
cu1 = next(x for x in tasks if x["id"] == "CU.1")
cu2p = next(x for x in tasks if x["id"] == "CU.2P")
A = "models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results/analysis_20261202"
mn1 = dict(
    id="MN.1",
    title="OWNER 2026-12-02: a standalone DS4.1: its forks and native ops depend on nothing the llk_helper_library "
    "branch added (rms_norm: fork-local reduce subset + tilize dataflow helper; mhc_pre: matmul without "
    "matmul_block_helpers, as the MoE kernels do; ckv_bfp4_rows: its own packer address modes); helper library and "
    "LLK files untouched",
    step="perf",
    role="fix",
    precheck=False,
    device=True,
    ab_mode="none",
    deps=["CU.2P"],
    paths=[
        "ttnn/ttnn/bringup/rms_norm_ttnn",
        "ttnn/ttnn/bringup/mhc_pre_ttnn",
        "ttnn/ttnn/bringup/ckv_bfp4_ttnn",
        "ttnn/cpp/ttnn/operations/ckv_bfp4_rows",
        "ttnn/ttnn/bringup",
        "models/demos/deepseek_v41_flash_d_p/tt",
        "models/demos/deepseek_v41_flash_d_p/bringup/BREADCRUMBS.md",
        "models/demos/deepseek_v41_flash_d_p/bringup/repo_map.md",
        "models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/results/MN.1_report.md",
    ],
    gate={"cmd": cu1["gate"]["cmd"].replace("bt_cu1_5120", "bt_mn1_5120"), "metrics": dict(cu1["gate"]["metrics"])},
    brief={
        "prior_work": f"{A}/kernel_lib_audit.md, {A}/ds41_true_deps.md (sections on rms_norm, mhc_pre, ckv_bfp4_rows, 4a).",
        "details": (
            "OWNER (binding): DO NOT revert, remove or edit anything of the llk_helper_library branch: ttnn/cpp/ttnn/kernel_lib/* "
            "and tt_metal (LLK) files stay exactly as they are. The goal is only that DS4.1's own code (its ttnn.bringup forks, "
            "its native ops, tt/) uses nothing that branch ADDED relative to main (compare with origin/main's kernel_lib and LLK). "
            "(1) rms_norm_ttnn: copy ONLY the reduce functions its kernels really call (the AccumulateViaAdd datapath, the "
            "CopySeedSfpuAdd / CopySeedPairs reload, the enum and Accumulate types; ~380 lines) and the tilize_helpers_dataflow "
            "pieces it uses into a fork-local header in the fork's own folder; drop its partial-width branch if DS4.1 never takes "
            "it (all widths multiples of 32) rather than copy the dataflow scaler helpers. (2) mhc_pre_ttnn: replace "
            "matmul_block_helpers with direct compute-API calls the way the MoE block's kernels do their matmuls (no helper "
            "library); no copy of matmul_block_helpers. (3) ckv_bfp4_rows (native op and the ckv_bfp4_ttnn fork copy): set the "
            "packer address modes it needs in its own kernel instead of relying on the branch's pack-untilize LLK edit "
            "(_llk_pack_untilize_configure_addrmod_ and the PACR modes; ckv_bfp4_compute.cpp ~lines 40-80). (4) grep every "
            "DS4.1 fork / native op kernel and host file for any other kernel_lib or LLK symbol main lacks; fix the same way or "
            "list it with the reason. Everything stays BIT-IDENTICAL (the gate's cross-branch check: 0 diffs; determinism 0); if "
            "the mhc_pre rewrite cannot stay bit-identical, stop and report the accuracy and speed numbers for the owner. Owner "
            "rules: at most 110 cores run matmul at once; native C++; do not touch the MoE. No fork regression suites on the 8x4 "
            "and no single-card device jobs (rule 19); the gate's model-level checks only. The commit message lists what moved "
            "where."
        ),
    },
)
mn1p = dict(cu2p)
mn1p.update(
    id="MN.1P",
    deps=["MN.1"],
    title="OWNER 2026-12-02: standalone DS4.1 check at 8192 / packed: cross-branch 8192, packed fast tier, strict no-rebuild (gate only)",
    gate={"cmd": cu2p["gate"]["cmd"].replace("bt_cu2_8192", "bt_mn1_8192"), "metrics": dict(cu2p["gate"]["metrics"])},
    brief={"prior_work": "CU.2P", "details": "Gate only, on the tree after MN.1. A failure goes to the overseer."},
)
s = open(p).read()
i = s.index("- id: VF.1\n")
j = s.index("- id: VF.2\n")
vf1 = yaml.safe_load(s[i:j])[0]
vf1["deps"] = ["MN.1P"]
s = s[:i] + yaml.safe_dump([vf1], sort_keys=False, width=120, allow_unicode=True) + s[j:]
open(p, "w").write(s + yaml.safe_dump([mn1, mn1p], sort_keys=False, width=120, allow_unicode=True))
print("MN.1 / MN.1P queued; VF.1 deps -> MN.1P")
