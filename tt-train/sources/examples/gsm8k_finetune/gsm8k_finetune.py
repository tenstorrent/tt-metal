#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
GSM8K Fine-tuning Script
Fine-tunes GPT-2 small on the GSM8K math word problems dataset using TT-Metal.
"""

import os
from functools import partial

import datasets
import numpy as np
import ttnn
from transformers import AutoTokenizer
from huggingface_hub import hf_hub_download

import ttml
from ttml.common.config import (
    TrainingConfig,
    DeviceConfig,
    SpeedrunSchedulerConfig,
    load_config,
    yaml_deep_update,
)
from ttml.common.model_factory import TransformerModelFactory
from ttml.common.schedulers import SpeedrunScheduler
from ttml.common.utils import (
    round_up_to_tile,
    initialize_device,
    build_logits_mask,
    build_causal_mask,
    no_grad,
    get_tt_metal_runtime_root,
)
from ttml.datasets import Batch, InMemoryDataloader
from ttml.trainers import SFTConfig, SFTTrainer, TrainerCallback

# Configuration
CONFIG = "training_gsm8k_gpt2s.yaml"


def gsm8k_collate_fn(
    batch: list,
    eos_token_id: int,
    max_sequence_length: int,
) -> Batch:
    """Collate (question_tokens, answer_tokens) pairs into a :class:`Batch`.

    ``eos_token_id`` is appended to each answer, so the last trained target is EOS.
    Loss is computed only on answer (completion) tokens; question (prompt) tokens
    and padding are masked out via ``Batch.loss_mask``. ``labels`` are the
    inputs shifted left by one and ``loss_mask`` is aligned with ``labels``.
    """
    X, Y = map(list, zip(*batch))
    batch_size = len(X)

    data_np = np.full((batch_size, max_sequence_length), eos_token_id, dtype=np.uint32)
    prompt_lens = []
    seq_lens = []

    for i, (x_tokens, y_tokens) in enumerate(zip(X, Y)):
        # The answer ends with EOS so the model learns to stop after it.
        y_tokens = list(y_tokens) + [eos_token_id]
        x_len = len(x_tokens)
        y_len = len(y_tokens)
        total_len = x_len + y_len

        if total_len > max_sequence_length:
            available_space = max_sequence_length - y_len
            if available_space > 0:
                # Truncate question, keep full answer
                x_tokens = x_tokens[:available_space]
                x_len = available_space
                data_np[i, :x_len] = x_tokens
                data_np[i, x_len : x_len + y_len] = y_tokens
            else:
                # Answer alone is too long: keep only (part of) the answer
                y_tokens = y_tokens[:max_sequence_length]
                y_len = max_sequence_length
                data_np[i, :y_len] = y_tokens
                x_len = 0
        else:
            data_np[i, :x_len] = x_tokens
            data_np[i, x_len : x_len + y_len] = y_tokens

        prompt_lens.append(x_len)
        seq_lens.append(x_len + y_len)

    # input_ids: [B, 1, 1, T]
    input_ids_np = data_np.reshape(batch_size, 1, 1, max_sequence_length)

    # labels: shift left by 1 for next-token prediction
    labels_np = np.full((batch_size, max_sequence_length), eos_token_id, dtype=np.uint32)
    labels_np[:, :-1] = input_ids_np[:, 0, 0, 1:]

    # loss_mask lives in label space: position t scores labels[t] = input[t + 1].
    # Train the positions whose label is an answer token, i.e. t in
    # [prompt_len - 1, seq_len - 2]. Position prompt_len - 1 predicts the first
    # answer token and position seq_len - 2 predicts the appended EOS; prompt,
    # padding and the final real position (whose label is filler) get zero weight.
    loss_mask_np = np.zeros((batch_size, 1, max_sequence_length, 1), dtype=np.float32)
    for i, (prompt_len, seq_len) in enumerate(zip(prompt_lens, seq_lens)):
        loss_mask_np[i, :, max(prompt_len - 1, 0) : max(seq_len - 1, 0), :] = 1.0

    total_weight = loss_mask_np.sum()
    if total_weight > 0:
        loss_mask_np *= (batch_size * max_sequence_length) / total_weight

    return Batch(
        input_ids=ttml.autograd.Tensor.from_numpy(input_ids_np, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32),
        labels=ttml.autograd.Tensor.from_numpy(labels_np, ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32),
        loss_mask=ttml.autograd.Tensor.from_numpy(loss_mask_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16),
    )


def generate_text_tt(
    model,
    tokenizer: AutoTokenizer,
    question: str,
    max_sequence_length: int,
    causal_mask: ttml.autograd.Tensor,
    temperature: float,
    logits_mask_tensor: ttml.autograd.Tensor,
    max_gen_tokens: int = 576,
    pad_token_id: int = None,
    return_with_prompt: bool = False,
):
    """
    Greedy/temperature=0 generation that prints the *full* text once at the end.
    Uses a sliding window if prompt exceeds max_sequence_length.

    model: TT model
    tokenizer: HuggingFace tokenizer
    question: input question string
    max_sequence_length: maximum sequence length
    causal_mask: causal mask tensor
    temperature: sampling temperature (0.0 for greedy)
    logits_mask_tensor: logits mask tensor (mask that keeps answer tokens)
    max_gen_tokens: maximum number of tokens to generate
    pad_token_id: padding token id
    return_with_prompt: if True, return full text including prompt
    """
    model.eval()

    # --- Tokenize once ---
    prompt_tokens = tokenizer.encode(question)
    if pad_token_id is None:
        # Try tokenizer.pad_token_id, else fall back to 0
        pad_token_id = getattr(tokenizer, "pad_token_id", None) or 0

    generated_tokens = []

    device = ttml.autograd.AutoContext.get_instance().get_device()
    composer = ttml.core.distributed.concat_mesh_to_tensor_composer(device, 0)

    # Preallocate once
    padded_prompt_tokens = np.full((1, 1, 1, max_sequence_length), pad_token_id, dtype=np.uint32)

    with no_grad():
        for _ in range(max_gen_tokens):
            # Sliding window for long prompts
            if len(prompt_tokens) > max_sequence_length:
                start_idx = len(prompt_tokens) - max_sequence_length
                window = prompt_tokens[start_idx:]
            else:
                start_idx = 0
                window = prompt_tokens

            # Refill buffer (fully) to avoid stale ids
            padded_prompt_tokens[...] = pad_token_id
            padded_prompt_tokens[0, 0, 0, : len(window)] = np.asarray(window, dtype=np.uint32)

            # [1,1,1,T] -> TT tensor
            padded_prompt_tensor = ttml.autograd.Tensor.from_numpy(
                padded_prompt_tokens,
                ttnn.Layout.ROW_MAJOR,
                ttnn.DataType.UINT32,
            )

            # Forward: logits [1,1,T,V]
            logits = model(padded_prompt_tensor, causal_mask)

            # Sample: next tokens for all positions [1,1,T,1]
            # With temperature=0.0 this behaves like argmax/greedy.
            next_token_tensor = ttml.ops.sample.sample_op(logits, 0.0, np.random.randint(low=1e7), logits_mask_tensor)

            # Take the token at the last active position in the current window
            next_token_idx = max_sequence_length - 1 if len(prompt_tokens) > max_sequence_length else len(window) - 1
            next_token = int(next_token_tensor.to_numpy(composer=composer).reshape(-1, 1)[next_token_idx][0])

            if next_token == tokenizer.eos_token_id:
                break

            generated_tokens.append(next_token)
            prompt_tokens.append(next_token)

        # Decode once at the end
        out = tokenizer.decode(prompt_tokens if return_with_prompt else generated_tokens)

    model.train()

    return out


def validate(
    tt_model,
    tokenizer: AutoTokenizer,
    val_batch_generator,
    testing_data,
    loss_fn,
    causal_mask: ttml.autograd.Tensor,
    logits_mask_tensor: ttml.autograd.Tensor,
    max_sequence_length: int,
    current_step: int,
):
    """
    Validation function that computes loss and generates answers for a few samples.

    tt_model: TT model
    tokenizer: HuggingFace tokenizer
    val_batch_generator: generator yielding validation batches (from get_batch_generator)
    testing_data: tokenized testing dataset
    loss_fn: loss function
    causal_mask: causal mask tensor
    logits_mask_tensor: logits mask tensor (mask that keeps answer tokens)
    max_sequence_length: maximum sequence length
    current_step: current training step
    """
    reduce = ttml.ops.ReduceType.NONE

    tt_model.eval()

    with no_grad():
        eval_batch_count = 4
        cur_val_losses = []
        for _ in range(eval_batch_count):
            val_X, val_y, val_loss_scaler = next(val_batch_generator)
            val_logits = tt_model(val_X, causal_mask)

            # Compute validation loss
            val_loss = loss_fn(val_logits, val_y, reduce)
            val_loss = val_loss * val_loss_scaler
            val_loss = ttml.ops.unary.mean(val_loss)
            cur_val_losses.append(get_loss_over_devices(val_loss))

        checks_count = 4

    with open("validation.txt", "a+") as val_file:
        val_file.write(f"Validation at step {current_step}\n")
        for check in range(checks_count):
            val_file.write(f"Validation check: {check}\n")
            val_file.write("====================================\n")

            tokenized_question, tokenized_answer = testing_data[check]
            question = tokenizer.decode(tokenized_question, skip_special_tokens=True)

            val_file.write(f"Question: {question}\n")
            val_file.write("====================================\n")

            gen_text = generate_text_tt(
                tt_model,
                tokenizer,
                question,
                max_sequence_length,
                causal_mask,
                0.0,
                logits_mask_tensor,
            )

            val_file.write(f"Generated Answer: {gen_text}\n")
            val_file.write("\n====================================\n")

        val_file.write(f"Last validation loss: {float(np.mean(cur_val_losses)):.4f}\n\n\n")

    tt_model.train()
    return np.mean(cur_val_losses)


class TokenizedDataset:
    """
    A simple Dataset class for tokenized data.

    X: list of tokenized questions
    y: list of tokenized answers
    """

    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.len = len(X)

    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def tokenize_dataset(data, tokenizer: AutoTokenizer) -> TokenizedDataset:
    """
    Tokenizes the questions and answers in the dataset using the provided tokenizer.

    data: dataset with "question" and "answer" fields
    tokenizer: HuggingFace tokenizer
    """
    X = [sample["question"] for sample in data]
    y = [sample["answer"] for sample in data]

    tok = lambda texts: tokenizer(texts, return_tensors="np", add_special_tokens=False)["input_ids"]
    return TokenizedDataset(tok(X), tok(y))


class DashboardLogger(TrainerCallback):
    """Write the output.txt and validation.txt files that streamlit_finetune_app.py reads."""

    def __init__(self, output_path: str = "output.txt", validation_path: str = "validation.txt"):
        self.output_path = output_path
        self.validation_path = validation_path
        self._val_loss = None
        self._step_values = None

    def on_train_begin(self, trainer):
        # Drop the previous run's metrics, and evaluate once so the first steps have a validation loss.
        open(self.output_path, "w").close()
        open(self.validation_path, "w").close()
        self._val_loss = None
        self._step_values = None
        val_loss = trainer._eval()
        # Newer trainers also call on_eval_end from _eval itself.
        if self._val_loss is None:
            self.on_eval_end(trainer, 0, val_loss)

    def on_step_end(self, trainer, step, loss, lr):
        epoch = trainer.train_dataloader.get_state_dict().get("epoch", 0) + 1
        self._step_values = (step, loss, lr, epoch)
        eval_interval = trainer.config.eval_interval
        # On an eval step, wait for on_eval_end to supply this step's validation loss.
        if eval_interval <= 0 or step % eval_interval != 0:
            self._write_step()

    def on_eval_end(self, trainer, step, eval_loss):
        self._val_loss = eval_loss
        self._write_validation(step)
        if self._step_values is not None and self._step_values[0] == step:
            self._write_step()

    def _write_step(self):
        step, loss, lr, epoch = self._step_values
        self._step_values = None
        # The dashboard counts steps from 0.
        with open(self.output_path, "a") as f:
            f.write(
                f"LR: {lr:.3e}, training_loss: {loss:.4f}, val_loss: {self._val_loss:.4f}, step: {step - 1}, epoch: {epoch}\n"
            )

    def _write_validation(self, step):
        with open(self.validation_path, "a") as f:
            f.write(f"Validation loss at step {step}: {self._val_loss:.4f}\n")


def train():
    """
    Main training loop for fine-tuning on GSM8K dataset.
    """

    print("Loading tokenizer and config...")
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    # Disable tokenizer parallelism to avoid conflicts with DataLoader multiprocessing
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    yaml_config = load_config(CONFIG, f"{get_tt_metal_runtime_root()}/tt-train/configs/training_configs")
    model_config = load_config(yaml_config["training_config"]["model_config"])

    override_config_path = f"{get_tt_metal_runtime_root()}/tt-train/configs/training_overrides.yaml"

    if os.path.isfile(override_config_path):
        print("Applying training overrides...")

        override_config = load_config(override_config_path)

        yaml_config = yaml_deep_update(yaml_config, override_config)
        model_config = yaml_deep_update(model_config, override_config)

        # pretty output of yaml config
        import yaml

        print("Loaded YAML config:")
        print(yaml.dump(yaml_config, sort_keys=False, default_flow_style=False))
        print("*********************************\n\n")

    training_config = TrainingConfig(yaml_config)
    scheduler_config = SpeedrunSchedulerConfig.from_yaml(yaml_config)

    batch_size = training_config.batch_size

    # initialize device
    device_config = DeviceConfig(yaml_config)
    # A single device needs neither a parallelism context (it rejects ddp=False, tp=False) nor a mesh.
    if device_config.total_devices() > 1:
        ttml.autograd.AutoContext.get_instance().initialize_parallelism_context(
            ttml.autograd.DistributedConfig(enable_ddp=device_config.enable_ddp, enable_tp=device_config.enable_tp)
        )
        initialize_device(yaml_config)

    # Download safetensors
    print("Downloading safetensors...")
    safetensors_path = hf_hub_download(
        repo_id="gpt2",
        filename="model.safetensors",
    )

    safetensors_path = safetensors_path.replace("model.safetensors", "")
    print(f"Safetensors path: {safetensors_path}")

    # Setup model
    print("Setting up model...")
    orig_vocab_size = tokenizer.vocab_size
    tt_model_factory = TransformerModelFactory(model_config)
    tt_model_factory.transformer_config.vocab_size = orig_vocab_size
    print("Created Model Factory")

    max_sequence_length = tt_model_factory.transformer_config.max_sequence_length

    print("Creating model...")
    tt_model = tt_model_factory.create_model()
    print("Loading from safetensors...")
    tt_model.load_from_safetensors(safetensors_path)

    padded_vocab_size = round_up_to_tile(orig_vocab_size, 32)

    # Load dataset
    print("Loading GSM8K dataset...")
    training_data = datasets.load_dataset("openai/gsm8k", "main", split="train", verification_mode="no_checks")
    testing_data = datasets.load_dataset("openai/gsm8k", "main", split="test", verification_mode="no_checks")

    training_data = tokenize_dataset(training_data, tokenizer)
    testing_data = tokenize_dataset(testing_data, tokenizer)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    collate = partial(
        gsm8k_collate_fn,
        eos_token_id=tokenizer.eos_token_id,
        max_sequence_length=max_sequence_length,
    )

    num_devices = device_config.total_devices()
    train_loader = InMemoryDataloader(training_data, collate, batch_size, shuffle=True)
    eval_loader = InMemoryDataloader(
        testing_data,
        collate,
        training_config.validation_batch_size * num_devices,
    )

    tokens_per_batch = batch_size * max_sequence_length
    print("Tokens per micro-batch:", tokens_per_batch)
    print(
        "Tokens per accumulated batch:",
        tokens_per_batch * training_config.gradient_accumulation_steps,
    )

    sft_config = SFTConfig(
        max_steps=training_config.steps,
        gradient_accumulation_steps=training_config.gradient_accumulation_steps,
        eval_interval=training_config.eval_every,
        save_interval=training_config.save_every,
        checkpoint_dir=training_config.checkpoint_dir,
        max_seq_len=max_sequence_length,
        learning_rate=scheduler_config.max_lr,
        warmup_steps=scheduler_config.warmup_steps,
    )

    optimizer_cfg = {
        "type": "AdamW",
        "lr": scheduler_config.max_lr,
    }

    sched = SpeedrunScheduler(scheduler_config)

    causal_mask = None
    if device_config.enable_tp:
        mask_np = build_causal_mask(max_sequence_length)
        causal_mask = ttml.autograd.Tensor.from_numpy(mask_np, layout=ttnn.Layout.TILE, new_type=ttnn.DataType.BFLOAT16)

    trainer = SFTTrainer(
        model=tt_model,
        train_dataloader=train_loader,
        eval_dataloader=eval_loader,
        config=sft_config,
        optimizer=optimizer_cfg,
        # SpeedrunScheduler uses a 0-based step index; the optimizer's lr is max_lr, so lr_at / max_lr is the factor.
        lr_lambda=lambda step: sched.lr_at(step) / scheduler_config.max_lr,
        attention_mask=causal_mask,
        precision=training_config.precision,
        callbacks=[DashboardLogger()],
    )

    print(f"Starting training for max {training_config.steps} steps...")
    trainer.train()
    print("Training completed!")


if __name__ == "__main__":
    train()
