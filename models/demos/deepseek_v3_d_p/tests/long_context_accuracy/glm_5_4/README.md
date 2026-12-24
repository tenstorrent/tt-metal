# GLM-5.4 MTP prefill on SC1

Use the released text checkpoint and the corresponding prepared 8×4 cache. A single rank handles
one request in 5,120-token chunks. Five slots fit the existing SC1 layout. After 106 trunk visits,
the coda and the greedy lookahead feed one cache-only MTP level. Decode levels 1–4 share the
history. This check ends at the prefill handoff. The looped model still has no migration table.

## CPU products

From an activated tt-metal environment, set the paths to the same checkpoint generation on both
hosts. The default registry is shared. For a private run, point `TT_ACCURACY_GOLDEN_ROOT` at a
writable directory visible to the producer and the consuming rank. The two machines can also use
local copies of the same completed artifact.

```bash
base=/mnt/weka/model-cache/scratch/zai-org
export GLM54_HF_MODEL=$base/GLM-5.4-Cache/checkpoint-cd20088d
export TT_GLM54_PREFILL_TTNN_CACHE=$base/GLM-5.4-Cache/GLM-5.4-Cache-prefill
export HF_HUB_OFFLINE=1
trace=$base/GLM-5.3-Cache/golden_traces/glm53-1020k-last5120
export TT_METAL_MOCK_CLUSTER_DESC_PATH=$PWD/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_galaxy.yaml
python -m models.demos.deepseek_v3_d_p.tests.mtp_prefill.glm54_reference
producer=(python -u -m models.demos.deepseek_v3_d_p.tests.long_context_accuracy.glm_5_4.golden_producer
          --checkpoint "$GLM54_HF_MODEL" --cache "$TT_GLM54_PREFILL_TTNN_CACHE/glm_5_4_bh_32dev/8x4"
          --trace "$trace" --threads 28)
export PREFILL_GLM54_GOLDEN_5120=glm54-cd20088d-5120-prefix-v1
"${producer[@]}" --rows 5120 --golden-id "$PREFILL_GLM54_GOLDEN_5120" --retain-prefix
for rows in 5119 5121; do
    "${producer[@]}" --rows "$rows" --golden-id "glm54-cd20088d-$rows-v1" --prefix-id "$PREFILL_GLM54_GOLDEN_5120"
done
```

The component fixture uses seeded input tensors. The request reference takes only prompt IDs from
the GLM-5.3 trace. It computes every expected value from GLM-5.4 weights with FP64 arithmetic.
The retained prefix includes each pass's natural cache rows and the normalized coda. A shorter
request recomputes the greedy token and MTP. Appending a token also runs its trunk visits against
the prefix. Restart an interrupted producer with the same arguments and ID. Use one writer per ID.
The reader rejects incomplete references. Use a fresh ID when the input, code, threading or
requested products change.

Longer runs require substantial CPU time and scratch space. For the padded schedule use
`--rows 15360 --hidden-rows 15360 --retain-prefix`. For the warm case use
`--rows 56320 --hidden-rows 5120 --retain-prefix`. Give each an explicit `--golden-id` and
export it as `PREFILL_GLM54_GOLDEN_15360` or `PREFILL_GLM54_GOLDEN_56320`. A held-out case
uses a separate trace whose `input/prompt_token_ids.safetensors` contains the last 5,120 prompt
IDs as a new sequence starting at zero. Generate it with `--rows 5120` and export
`PREFILL_GLM54_HELDOUT_ID`. It does not exercise a long prefix.

## Device checks

```bash
unset TT_METAL_MOCK_CLUSTER_DESC_PATH
tests=models/demos/deepseek_v3_d_p/tests
export DS_PREFILL_REUSE_MODEL=1
bash scripts/run_safe_pytest.sh --run-all "$tests/mtp_prefill/test_mtp.py::test_glm54_mtp_predictor_pcc" -vv -rs
bash scripts/run_safe_pytest.sh --run-all "$tests/mtp_prefill/test_mtp.py::test_glm54_mtp_multiturn_pcc" -vv -rs
bash scripts/run_safe_pytest.sh --run-all "$tests/glm54/test_glm54_mtp_device.py" -vv -rs
```

The `sharing` case runs the first 5,120 tokens twice on fresh traced runtimes, with one
physical level and either one or four logical levels. It checks the 107 and 110 completion
records respectively. The physical KVPE rows and the BFP8_B index plane must match byte for
byte, including the tile exponents on all 32 chips. The D=4 run also checks the FP64 reference
selected by `PREFILL_GLM54_GOLDEN_5120`.

On a configured SC1 runner the following commands run a single request per launch. Use the
normal host file, runtime environment and device lock for that host. Leave the trace and
registry paths visible to every process.

```bash
runner=models/demos/common/prefill/runners/ci/run_multirank_pcc.sh
for rows in 5119 5120 5121; do
    golden=glm54-cd20088d-$rows-v1
    if [ "$rows" = 5120 ]; then golden=$PREFILL_GLM54_GOLDEN_5120; fi
    for trace_mode in 0 1; do
        PREFILL_GLM54_GOLDEN_ID="$golden" PREFILL_GLM54_ROWS="$rows" PREFILL_USE_TRACE="$trace_mode" \
            bash "$runner" glm54 sc1 || exit 1
    done
done
```

A short run checks rank 0, ordered chunk retirements, 110 distinct completion IDs per chunk,
the prompt digest, the last real token's greedy prediction, scaled FP8 KVPE, the resident
pass-2 windows and the rotated index keys. Inspect `rank0.json` under the launcher's PCC
directory for metrics and failures. Missing fields and a missing report fail the launch.
A traced run without a golden ID times the 1,044,480-token request and checks finite
output. For independent 1M validation, first compute a complete CPU artifact with
`--rows 1044480` under a separate ID and supply that ID to the traced runner. The retained
tail begins at 1,039,360. Missing or failed accuracy cannot be inferred from timing.

The explicit CI selection `glm54_mtp_sc1` covers the release predictor, eight K=1 schedules
and both 5,120-token launches. `glm54_mtp_1m` requires the separately generated
`glm54-cd20088d-1044480-v1`. CPU generation runs outside CI.
