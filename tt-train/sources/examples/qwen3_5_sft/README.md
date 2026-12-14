# Qwen3.5 full-parameter SFT (GSM8K)

Full-parameter supervised fine-tuning of an HF Qwen3.5 checkpoint (`ttml.models.qwen3_5`) on GSM8K, with FSDP over
the devices of one host. Qwen3.5 interleaves Gated DeltaNet linear attention (24 of 32 layers in the 9B) with gated
full attention; the DeltaNet layers use `ttml.ops.chunk_gated_delta_rule`, `ttml.ops.conv.qkv_causal_conv1d_silu`
and `ttml.ops.rmsnorm.gated_rmsnorm`.

## Run

```bash
export TT_METAL_RUNTIME_ROOT=<tt-metal checkout>
# LoudBox (8 x Blackhole p150) as a 1x8 line:
export TT_MESH_GRAPH_DESC_PATH=$TT_METAL_RUNTIME_ROOT/tt-train/configs/mgd/bh_1_8_line_line.textproto
python tt-train/sources/examples/qwen3_5_sft/train_gsm8k.py \
    --model Qwen/Qwen3.5-9B --mesh 1 8 --seq 1024 --pack --lr 1e-5 --steps 0 --save
```

`--steps 0` trains one epoch. `--save` writes an HF checkpoint (safetensors in the source checkpoint's dtypes, with the source checkpoint's
vision tower, MTP head, config and tokenizer copied through) to `runs/qwen3_5_gsm8k/hf_step_<N>/`.

| Option | Meaning |
| --- | --- |
| `--precision fp32-master` (default) | fp32 master weights and AdamW moments; gradient sums as set by `--block-reduce`, bf16 for an untied embedding and LM head, fp32 for the rest (a tied embedding, norms, DeltaNet gates) |
| `--precision bf16` | bf16 weights and moments with stochastic rounding: about half the weight and optimizer memory (estimated to fit the 9B on 4 chips; not yet run) |
| `--pack` | several examples per sequence, isolated from each other (block-diagonal attention mask, DeltaNet state reset and zeroed conv input at example boundaries); `ttml.models.qwen3_5.packing` |
| `--block-reduce bf16` (default) | decoder layers reduce-scatter gradients in bf16 (`fp32` to keep them at the master precision); an untied embedding and LM head reduce in bf16 either way, a tied embedding at the master precision |

Constraints: one sequence per device (the DeltaNet causal conv op), sequence length a multiple of 64
(`chunk_gated_delta_rule`), and gradient accumulation is not used (FSDP re-gathers accumulated gradients to full
size each micro-step, which does not fit for the 9B).

## Measured (Qwen3.5-9B, LoudBox, fp32 master weights, one GSM8K epoch)

| Setup | Steps x examples/step | Train time | Eval loss |
| --- | --- | --- | --- |
| Unpacked, 512 tokens, LR 7e-6 | 934 x 8 | 65 min | 0.340 |
| `--pack --seq 1024`, LR 1e-5 | 195 x ~38 | ~13 min | 0.340 |
| `--pack --seq 2048`, LR 1e-5 | 92 x ~81 | ~9 min | 0.347 |

Packing changes speed, not quality, when the learning rate is kept low (higher rates were worse at every packing
size). A second epoch overfits (eval loss rises while training loss falls).

GSM8K test accuracy, scored with tt-metal's Qwen3.5 inference model (`models/demos/blackhole/qwen36`) on the same
1,318 problems: the base model answers 87.3% correctly, the fine-tuned one 85.5% (difference not significant,
p = 0.14). Fine-tuning teaches GSM8K's answer format (`#### <answer>` in 99% of answers, half the length) rather
than better arithmetic: the base model is already strong at this task.
