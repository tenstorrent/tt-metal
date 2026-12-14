# Async RL rollout implementation handoff

Last updated: 2026-09-07

## How to resume this work

Start a new chat in the `tt-metal` workspace and ask it to read this document before making changes. A suitable prompt is:

> Read `tt-train/docs/async_rl_rollout_handoff.md`, inspect the referenced implementation, and continue from the next-steps section. Preserve the documented design decisions, run the device-free tests first, and use Git plus Slurm for Exabox validation.

The working branch is `jmalone/async-rl`. The latest relevant commit at the time of writing is:

```text
609b77f1b8c Return rollout-side logprobs from async generation
```

There are unrelated untracked files in both the local and remote checkouts. Do not clean, reset, overwrite, or commit them.

## Goal and agreed architecture

The goal is a fully asynchronous RL rollout pipeline built around the existing tt-transformers generation process.

The agreed design is:

1. `RolloutEngine` is an abstract base class that owns the state machine and validates every transition.
2. Concrete engines, currently `TttRolloutEngine`, implement device-specific actions invoked by the base class.
3. The initial implementation supports one rollout worker, but the boundaries should remain suitable for adding multiple workers.
4. Weight synchronization uses a single staging slot. Only one policy version may be staged at a time; a larger general-purpose weight-buffer abstraction was intentionally avoided.
5. Rollout control and results are exchanged through transport interfaces. The MPI implementation moves ordinary serialized host data; the existing weight bridge remains responsible for model weights.
6. A rollout result contains the behavior-policy version, generated token sequences, and rollout-side per-token log probabilities.
7. Device-independent state, queue, coordinator, and failure semantics are tested using mocks and in-memory transports. TT hardware is only required for the sampling/logprob integration test and eventual end-to-end validation.

The intended policy cutover is conceptually:

```text
rollouts on version N
    -> quiesce worker for target version N+1
    -> allow in-flight rollout to drain
    -> receive and stage N+1 in the single staging slot
    -> activate N+1
    -> accept new rollout leases on N+1
```

The base engine emits typed events for completed results, staged weights, policy activation, and terminal failures. The coordinator tracks outstanding leases and orchestrates the cutover from the trainer side.

## Important accepted limitation

The rollout worker samples with `top_k=32`. The trainer-side logprob calculation must remain as it was before this work; do not change it to match the rollout distribution as part of the current task.

Consequently, rollout-side behavior logprobs and trainer-side logprobs are not probabilities under exactly the same distribution. This technically invalidates exact importance-sampling ratios. Comments have been added near the integration points to document the limitation. Treat reconciliation of the two distributions as later work, not as a current failure to fix.

## What has been implemented

### 1. Rollout engine state machine

Commit:

```text
5824963594d Adds the state machine for the rollout engine for async RL
```

Main files:

- `tt-train/sources/examples/grpo_remote_rollout/utils/rollout_engine.py`
- `tt-train/tests/python/grpo_remote_rollout/test_rollout_engine.py`

`RolloutEngine` defines the transitions and invokes abstract action hooks for generation, staging, activation, staged-weight discard, and shutdown. It tracks active and target policy versions, an optional staged version, the active lease, and terminal failure/stopped states.

The primary types are `EngineState`, `PromptGroupLease`, `RolloutOutput`, `RolloutResult`, `ResultReady`, `WeightsStaged`, `PolicyActivated`, `EngineFailed`, and `EngineSnapshot`.

### 2. tt-transformers engine adapter and single-slot staging

Commit:

```text
729e46dc4a7 Adds wrapper for rollout engine for TT-Transformers
```

Main files:

- `tt-train/sources/examples/grpo_remote_rollout/utils/ttt_rollout_engine.py`
- `tt-train/tests/python/grpo_remote_rollout/test_ttt_rollout_engine.py`

`TttRolloutEngine` implements the abstract actions against a generation worker and receiver-side weight bridge. `_StagedWeights` is deliberately a small internal single-slot value rather than a general buffer class.

For multiple workers, this engine can remain a per-worker object. Multi-worker scheduling and aggregation belong above it in the coordinator/service layer.

### 3. Transport and worker service

Commits:

```text
0af382316fd Adds async rollout communication layer
644d37dd0c8 Fixup previous compilation errors
```

Main files:

- `tt-train/sources/examples/grpo_remote_rollout/utils/rollout_transport.py`
- `tt-train/sources/examples/grpo_remote_rollout/utils/mpi_rollout_transport.py`
- `tt-train/sources/examples/grpo_remote_rollout/utils/rollout_service.py`
- `tt-train/sources/examples/grpo_remote_rollout/utils/weight_bridge.py`
- Corresponding `test_rollout_transport.py` and `test_mpi_rollout_transport.py`

`TrainerRolloutTransport` and `WorkerRolloutTransport` are ABCs. An in-memory pair provides deterministic device-free tests. The MPI pair has bounded command/event queues and background progress threads so application code is not forced into blocking send/receive sequencing.

Commands cover prompt submission, quiescing for a target version, and weight-staging intent. Engine events and `RolloutResult` objects flow back to the trainer. Weight payloads themselves continue through `WeightBridge`; the command channel coordinates when that transfer should happen.

### 4. Single-worker trainer coordinator and compatibility client

Commits:

```text
ee3369ad4ff Implement rollout coordinator and worker event forwarding
46e1967bfcf Adds coordinator rollout client and tests
```

Main files:

- `tt-train/sources/examples/grpo_remote_rollout/utils/rollout_coordinator.py`
- `tt-train/sources/examples/grpo_remote_rollout/utils/coordinator_rollout_client.py`
- `tt-train/sources/examples/grpo_remote_rollout/utils/rollout_service.py`
- Corresponding `test_rollout_coordinator.py` and `test_coordinator_rollout_client.py`

`SingleWorkerRolloutCoordinator` owns trainer-side lease accounting, policy cutover, and event/result validation. `CoordinatorRolloutClient` provides the generate/weight-update shape expected by the existing GRPO completer while exposing the richer last rollout result.

The class name intentionally identifies the current one-worker assumption. The multi-worker changes should introduce a coordinator above per-worker transports/state, rather than weakening the per-engine transition rules.

### 5. Rollout-side logprobs and one-step integration

Commit:

```text
609b77f1b8c Return rollout-side logprobs from async generation
```

Changed files:

- `models/common/modules/sampling/sampling_1d.py`
- `models/common/sampling/tt_log_probs.py`
- `models/common/sampling/tt_sampling.py`
- `models/common/tests/test_sampling.py`
- `tt-train/sources/examples/grpo_remote_rollout/gsm8k_onestep/gsm8k_onestep_training_example.py`
- `tt-train/sources/examples/grpo_remote_rollout/utils/qwen3_grpo_completer.py`
- `tt-train/sources/examples/grpo_remote_rollout/utils/rollout_engine.py`
- `tt-train/sources/examples/grpo_remote_rollout/utils/rollout_output_collector.py`
- `tt-train/sources/examples/grpo_remote_rollout/utils/ttt_generation_worker.py`
- `tt-train/tests/python/grpo_remote_rollout/test_rollout_output_collector.py`

Key behavior:

- `LogProbsCalculator` now permits a one-device mesh and bypasses cross-device all-gathers in that case.
- A real-device `(1, 1)` test compares returned values with Torch `log_softmax` using PCC.
- `TttGenerationWorker` has opt-in `return_logprobs`; it defaults to `False` to avoid changing legacy users.
- Its default rollout sampling is `top_k=32`.
- When logprobs are requested, prefill and decode scores are collected into `RolloutOutput`.
- `RolloutOutputCollector` keeps generated tokens and per-token logprobs aligned while handling EOS and padding. It accepts scalar sampled-token scores and top-k score/index output formats.
- Decode output is checked before normal reformatting so a missing device logprob cannot be silently replaced with a placeholder.
- The one-step GSM8K example now uses `MPIRolloutTrainerTransport`, `SingleWorkerRolloutCoordinator`, and `CoordinatorRolloutClient` on the trainer, and `MPIRolloutWorkerTransport`, `RolloutWorkerService`, and `TttRolloutEngine` on the worker.
- The completer exposes `last_rollout_result`, but current trainer loss code does not yet consume its rollout logprobs.

## Validation status

Local validation completed before commit `609b77f1b8c`:

- 55 device-free rollout tests passed.
- Pre-commit passed for all modified files.
- The repository hook requires the `expect_error` fixture instead of `pytest.raises`; preserve that convention in new tests.

The device-free suite is:

```bash
pytest -v \
  tt-train/tests/python/grpo_remote_rollout/test_rollout_output_collector.py \
  tt-train/tests/python/grpo_remote_rollout/test_rollout_engine.py \
  tt-train/tests/python/grpo_remote_rollout/test_ttt_rollout_engine.py \
  tt-train/tests/python/grpo_remote_rollout/test_rollout_transport.py \
  tt-train/tests/python/grpo_remote_rollout/test_mpi_rollout_transport.py \
  tt-train/tests/python/grpo_remote_rollout/test_rollout_coordinator.py \
  tt-train/tests/python/grpo_remote_rollout/test_coordinator_rollout_client.py
```

The focused TT hardware test is:

```bash
pytest -sv models/common/tests/test_sampling.py::test_log_probs_calculation_single_device
```

### Current Exabox state

Exabox configuration:

- Connect with `ssh exabox`.
- Checkout: `/data/jmalone/tt-metal`.
- Python environment: `source /data/jmalone/tt-metal/python_env/bin/activate`.
- Update the remote checkout only with Git (`git fetch`, `git status`, and a safe fast-forward pull). Do not use `rsync`.
- Submit builds and tests through Slurm; do not run them on the login node.
- Prefer available Blackhole compute partitions over `cpu_only`, because shared-filesystem operations on `cpu_only` have stalled before.

Jobs `79655` and `79656` were canceled after `bh_sc36_6` became fully allocated.

At the time this document was written, job `79658` (`async-rl-unit`) was running on `bh_sc36_2`, node `bh-glx-120-c02u14`. Check it with:

```bash
ssh exabox 'squeue -j 79658 -o "%.18i %.20j %.12P %.2t %.10M %R"'
```

Locate its output under `/data/jmalone/tt-metal/slurm-async-rl-79658.out` if that was the retained submission path. Confirm the path with `scontrol show job 79658` if necessary.

The one-device hardware logprob test still needs to be submitted on an idle hardware partition. Recent availability included `bh_sc36_2`, `bh_sc36_4`, `bh_qb2`, and `bh_lb_single`; always run `sinfo` immediately before choosing.

## Immediate next steps

1. Collect the result and log for Exabox job `79658`.
2. If the device-free tests fail remotely, distinguish environment/import failures from code failures. Fix code locally, run focused tests and pre-commit, commit and push, then update Exabox using Git and rerun.
3. Submit `test_log_probs_calculation_single_device` on an idle TT partition.
4. Scrutinize the one-device path in `models/common/sampling/tt_log_probs.py` for TTNN shape, layout, lifetime, and deallocation problems. The path has device-free review coverage but had not yet completed real-hardware validation when this document was created.
5. Once both jobs pass, add a true MPI/Slurm integration test that exercises the coordinator, service, weight bridge, and generation flow together.

## Remaining async-RL TODO list

### End-to-end validation

- Run the migrated GSM8K one-step path with two MPI ranks under Slurm.
- Exercise prompt submission, asynchronous result delivery, quiesce, stage, activate, subsequent generation on the new version, and clean shutdown.
- Verify the result reaching the trainer contains the exact behavior-policy version plus aligned tokens and rollout-side logprobs.
- Confirm that C++/TTML components are current. If a rebuild is required, run `./build_metal.sh --build-tt-train` inside a Slurm allocation, not on the login node.

### Trainer consumption and importance sampling

- Thread the returned rollout logprobs into the trainer’s batch/loss inputs. They are currently retained by the compatibility client/completer but are not used by the loss.
- Before enabling importance-sampling ratios in production, decide how to reconcile rollout `top_k=32` probabilities with the trainer’s existing untruncated logprobs.
- Add metrics for behavior-policy lag, ratio distribution, clipping rate, NaN/Inf values, and stale samples.

### Multiple rollout workers

The current code assumes one worker. The expected extension points are:

- Assign an engine/worker identity to commands, events, and results where transport topology does not already imply it.
- Maintain per-worker state, outstanding leases, active/staged versions, and weight acknowledgements.
- Add scheduling across READY workers and explicit queue/backpressure policy.
- Define whether policy activation is an all-worker barrier, quorum, or rolling cutover. The likely initial choice is an all-worker barrier for correctness.
- Handle a worker that fails or times out during generation or policy cutover without corrupting other workers’ state.
- Keep each `TttRolloutEngine` single-worker and put aggregation/routing in a new multi-worker coordinator.

### Weight lifecycle

- Exercise the single staging slot against real trainer tensors and the actual checkpoint/update lifecycle, not only mocks.
- Confirm staging can overlap useful trainer/rollout work while activation waits for the old policy’s in-flight lease to drain.
- Reject conflicting versions and stale acknowledgements deterministically.
- Decide retry/recovery semantics for partial weight transfer, worker restart, and activation failure.

### Queue and operational robustness

- Test bounded-queue backpressure under sustained trainer and worker load.
- Add timeout/cancellation behavior for stuck sends, receives, generation, staging, and activation.
- Test worker crash, trainer crash, transport closure, duplicate events, unknown lease IDs, and late/stale results.
- Define restart semantics and whether already-produced rollouts can be recovered or must be discarded.
- Add observability for queue depths, worker state, active/staged versions, rollout latency, weight-transfer latency, and failures.

## Design constraints to preserve

- Do not move state-transition authority out of the `RolloutEngine` base class.
- Concrete engines implement actions; they do not invent alternate transition rules.
- Keep one-slot staging until a demonstrated requirement justifies buffering more versions.
- Keep rollout results self-describing with their behavior-policy version.
- Keep rollout logprobs opt-in for legacy tt-transformers users.
- Do not change trainer-side logprob semantics in the current phase.
- Do not hide missing rollout logprobs with placeholder values.
- Prefer small, deterministic tests with mocks/in-memory transport, followed by focused TT and MPI integration tests.
- Preserve unrelated local and Exabox worktree changes.

## Commit sequence for orientation

```text
5824963594d Adds the state machine for the rollout engine for async RL
729e46dc4a7 Adds wrapper for rollout engine for TT-Transformers
0af382316fd Adds async rollout communication layer
644d37dd0c8 Fixup previous compilation errors
ee3369ad4ff Implement rollout coordinator and worker event forwarding
46e1967bfcf Adds coordinator rollout client and tests
609b77f1b8c Return rollout-side logprobs from async generation
```

Read these commits in order if the reason behind an interface is unclear. Start with the tests: they are the most concise statement of the intended transition and communication semantics.
