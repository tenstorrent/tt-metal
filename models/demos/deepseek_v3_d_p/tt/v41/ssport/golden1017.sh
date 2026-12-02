#!/bin/bash
# golden1017.sh (12-02, ssport accuracy check): model.py's prefill of the needle4096 golden prompt's first 1,536 tokens over all 40
# layers on the 1017 checkpoint (the existing _L40 golden is from the pre-1017 V4.1 checkpoint), CPU only, host 34.
OUT=/mnt/tt-data/sdawle/dsv41_golden/prefill_trace_n4096_1536_L40_1017
cd /tmp && exec env PYTHONPATH=/mnt/tt-data/sdawle/pod_v41/cpu_stub_m1017 /home/ttuser/sdawle/tt-metal-v41-main/python_env/bin/python \
  -m blaze.models.deepseek_v4_1_flash_4_GLX.golden.prefill_trace --prompt-ids /mnt/tt-data/sdawle/pod_v41/prompts/needle4096_golden_prompt.ids \
  --max-tokens 1536 --layers 40 --out $OUT --threads 48 --expert-cache-gb 40 --model-dir /mnt/tt-data/sdawle/models/DeepSeek-V4.1-Flash-1017 > $OUT.log 2>&1
