# LoRA GRPO on a Blackhole Galaxy

The device side of a GRPO reinforcement learning run on Llama 3.2 1B Instruct with a rank-16 LoRA
adapter: a trainer that turns scored rollouts into an optimizer step, and the policy head an
inference worker samples those rollouts with. The loop around them — rollout queue, grading,
inference workers, checkpoint publication, launch — lives outside this repository and drives these
modules as a library.

## Trainer

`trainer.py` holds `GRPOLoraTrainer`. It opens a 4x4 `('dp', 'tp')` mesh, builds the policy,
installs the adapter from a checkpoint, restores AdamW, and then takes groups of scored
trajectories:

```python
from grpo_lora.trainer import GRPOLoraTrainer
from grpo_lora.trajectory import pack

with GRPOLoraTrainer(torch.load(start_state, weights_only=True)) as trainer:
    update = trainer.update(max_groups=16)
    for key, group, version in requests:            # group = pack(prompt, answers, logprobs, rewards)
        update.accumulate(key, group, version)
    step = update.commit()
    snapshot = trainer.export()                     # the adapter, as a checkpoint
    trainer.save(path)                              # + the AdamW moments, to restart from
```

One group is one prompt with four sampled answers. `trainer.update` sums their policy gradients;
`commit` averages over the four data-parallel rows, rescales to a mean over the window's trained
tokens, clips the gradient norm to 1.0 and steps AdamW. The denominator of that rescaling counts the
masked-in tokens of every accumulated group, before the IPO cutoff rejects any of them, and the two
losses are logged under names that say which is which: `scaled_sum` is what the backward pass left in
the gradient, `token_mean` the comparable per-token loss.

`commit` returns the new step, or `None` where the window held nothing to train on: every token
rejected by the cutoff, or every group scored uniformly. That is a skip and not a failure. AdamW does
not step, the adapter keeps its version, and the caller refills and opens another update. A gradient
that is zero or nonfinite for any other reason still raises. So does committing an update no
group was accumulated into.

The learning rate is the checkpoint's own, or 1e-5 for a start state; `learning_rate=` overrides either.

* `trajectory.py` packs a prompt's answers into a padded batch and computes the length-shaped
  group advantage.
* `objective.py` is the loss: a decoupled (IPO) importance ratio, capped at 1e4 and dropped where
  the token's probability moved by more than 0.3, taken chunk by chunk over the sequence so the
  vocabulary head never holds the whole batch of logits.
* `adapters.py` installs one independent rank-16 A and B factor per adapted projection, fused
  projections included, and reads the factors and the AdamW moments back as checkpoint tensors.

The adapter the trainer exports keeps the keys, order and shapes it was given, so a sampler loads a
snapshot exactly as it loads the run's start state.

## Policy head

`sampler/` is a decode-time head for a 1x2 mesh, free of any `ttml` dependency so that an inference
worker can import it on its own:

```python
from grpo_lora.sampler.policy_head import PolicyHead, TRAIN, HELDOUT

head = PolicyHead(mesh, model_path)
head.manual_seed(9257)
actions, logp = head(hidden)        # hidden: bfloat16 [rows, 2048], at most 32 rows
```

It norms the hidden states, projects them through the tied vocabulary matrix held in L1
(`projection.py`, `proj_*.cpp`), and draws one token per row from the full vocabulary in fixed
point (`draw.py`, `tables.py`, `blocks_one.cpp`, `finish_rng.cpp`). The random words are generated
on device, one MT19937 stream per shard, so a draw needs no host transfer.

The draw is not a softmax: it samples the integer distribution `sampler/oracle.py` writes out, whose
weights are truncated fixed point, and the log probability it returns is the token's score under that
distribution. That is the behaviour denominator of the trainer's importance ratio. `head(hidden,
check=True)` also returns the full logits and audits the draw against the oracle: the token must be the
one the oracle's coins pick and the score must match its fixed point, while the distance to an ideal
softmax is reported separately and bounded by the drawn token's integer mass.

## Tests

`test_trajectory.py`, `test_loss.py`, `test_checkpoint.py`, `sampler/test_tables.py` and
`sampler/test_oracle.py` run on the host, with no device:

```bash
pytest tt-train/sources/examples/grpo_lora
```

Everything else needs hardware: a Galaxy for the trainer (16 chips) and two chips for the policy
head.
