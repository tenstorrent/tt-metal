# grouped_matmul (fork)

- Source: `ttnn/cpp/ttnn/operations/experimental/nomic_embed_text_v2_moe/grouped_matmul`
- Source SHA: `37178622051a06321789c9962d1c4b9b753a8131`
- Python: `ttnn.bringup.*` (was `ttnn.experimental.nomic_embed_text_v2_moe.*`)
- Forked for: nemotron_3_5_lightning_30b_a3b agentic-models QB2 vLLM (tt-metal uplift past #67187)
- Used by: nemotron_3_5_lightning_30b_a3b

Mechanical fork changes (fork_op.py): namespace `ttnn::operations::bringup`, CMake target `ttnn_op_bringup_grouped_matmul`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.`.

## Changes

<!-- One entry per change, newest last:
### <short title>
- What: the change, and the switch or argument that turns it on (default = source behaviour).
- Why: the symptom it fixes or the feature it adds.
- Needed by: <model> <task>
- Files: <paths inside this folder>
-->

### Vendored after upstream removal (tt-metal #67187)
- What: an unchanged copy of the op at 37178622, the last agentic-models pin that had it; upstream deleted
  `experimental/nomic_embed_text_v2_moe` in #67187 (8c1e116451). fork_op.py's steps were run with the source namespace
  `ttnn::experimental::nomic_embed_text_v2_moe` given explicitly (fork_op.py derives `ttnn::operations::...` from the
  path); the CMake alias was fixed by hand to `TTNN::Ops::Bringup::GroupedMatmul`. Host `#include`s of deprecated
  tt-metalium paths (#67012) point at their new paths. No behaviour change versus the source.
- Why: the models call it; the pinned tt-metal no longer has it.
- Needed by: nemotron_3_5_lightning_30b_a3b (agentic-models QB2 vLLM)
- Files: every file (copy); CMakeLists.txt

### per_expert_lanes for any expert count (Nemotron bring-up a9ed158d)
- What: `per_expert_lanes=True` no longer requires num_experts <= grid rows: lanes = min(experts, grid rows) and
  expert e runs on lane e % lanes (each lane multiplies its experts one after another). With
  `per_expert_lanes=False`, or no more experts than rows, the schedule is the source's. The bring-up's BFP4-weight
  change is not included.
- Why: NVIDIA-Nemotron-3.5-Lightning-30B-A3B runs 128 experts with per_expert_lanes=True, which TT_FATALed.
- Needed by: nemotron_3_5_lightning_30b_a3b
- Files: device/grouped_matmul_device_operation.cpp, device/kernels/dataflow/expert_schedule.hpp,
  grouped_matmul_nanobind.cpp
