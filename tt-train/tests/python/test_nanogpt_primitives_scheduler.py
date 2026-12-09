# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Device-free test that nanogpt_primitives_example applies its warmup_linear LR schedule.

The example is a script, so its ``create_warmup_linear_scheduler`` and ``train_step`` are extracted from the
source and executed with a recording optimizer; the real ``LambdaScheduler`` is extracted from
``ttml/common/schedulers.py`` the same way. No device and no ttnn import.
"""

import ast
import os
import pickle
import time
import types

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
EXAMPLE = os.path.join(REPO_ROOT, "tt-train", "sources", "examples", "nano_gpt", "nanogpt_primitives_example.py")
SCHEDULERS = os.path.join(REPO_ROOT, "tt-train", "sources", "ttml", "ttml", "common", "schedulers.py")
BASE_LR = 3e-4


class RecordingOptimizer:
    def __init__(self, lr=BASE_LR):
        self.lr = lr
        self.lr_after_step = []
        self.set_group_lrs_calls = 0

    def get_initial_group_lrs(self):
        return [BASE_LR]

    def get_group_lrs(self):
        return [self.lr]

    def set_group_lrs(self, lrs):
        self.set_group_lrs_calls += 1
        self.lr = lrs[0]

    def step(self):
        self.lr_after_step.append(self.lr)

    def zero_grad(self):
        pass


class FakeLoss:
    def scale(self, factor):
        return self

    def backward(self, flag):
        pass

    def get_value(self):
        return types.SimpleNamespace(item=lambda: 0.5)


def _strip_annotations(mod):
    for node in ast.walk(mod):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.returns = None
            for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                a.annotation = None
            if node.args.vararg is not None:
                node.args.vararg.annotation = None
            if node.args.kwarg is not None:
                node.args.kwarg.annotation = None


@pytest.fixture(scope="module")
def example_ns():
    with open(EXAMPLE, "r", encoding="utf-8") as f:
        src = f.read()
    with open(SCHEDULERS, "r", encoding="utf-8") as f:
        sched_src = f.read()

    fns = {n.name: n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}
    classes = {n.name: n for n in ast.parse(sched_src).body if isinstance(n, ast.ClassDef)}
    bodies = [fns["create_warmup_linear_scheduler"], fns["train_step"]]
    bodies += [classes[n] for n in ("_SchedulerBase", "_ClosedFormScheduler", "LambdaScheduler")]
    mod = ast.Module(body=bodies, type_ignores=[])
    _strip_annotations(mod)
    ast.fix_missing_locations(mod)

    ttml = types.SimpleNamespace(
        ops=types.SimpleNamespace(
            loss=types.SimpleNamespace(cross_entropy_loss=lambda logits, target, reduce=None: FakeLoss()),
            ReduceType=types.SimpleNamespace(MEAN="mean"),
        ),
        core=types.SimpleNamespace(clip_grad_norm=lambda *a, **k: None),
    )
    ns = {
        "time": time,
        "types": types,
        "ttml": ttml,
        "get_loss_value": lambda loss: 0.5,
        "get_autograd_ctx": lambda: types.SimpleNamespace(reset_graph=lambda: None),
    }
    exec(compile(mod, EXAMPLE, "exec"), ns)
    return ns


def _run_step(ns, optimizer, scheduler):
    ns["train_step"](
        lambda idx, mask=None: object(),
        optimizer,
        scheduler,
        object(),
        object(),
        None,
        types.SimpleNamespace(
            should_zero_grad=lambda: False,
            scale=lambda x: x,
            update=lambda *a: None,
            should_step=lambda: True,
        ),
        False,
        1.0,
        batch_size=4,
    )


def test_warmup_linear_lr_follows_schedule(example_ns):
    optimizer = RecordingOptimizer()
    scheduler, warmup_steps, decay_steps = example_ns["create_warmup_linear_scheduler"](optimizer, 100)
    assert (warmup_steps, decay_steps) == (10, 90)
    assert optimizer.get_group_lrs() == [0.0]

    for _ in range(5):
        _run_step(example_ns, optimizer, scheduler)

    assert optimizer.lr_after_step == pytest.approx([0.0, 0.1 * BASE_LR, 0.2 * BASE_LR, 0.3 * BASE_LR, 0.4 * BASE_LR])
    assert optimizer.get_group_lrs() == pytest.approx([0.5 * BASE_LR])


def test_no_scheduler_keeps_base_lr(example_ns):
    optimizer = RecordingOptimizer()
    for _ in range(3):
        _run_step(example_ns, optimizer, None)
    assert optimizer.lr_after_step == pytest.approx([BASE_LR] * 3)
    assert optimizer.set_group_lrs_calls == 0


def test_resume_offsets_schedule(example_ns):
    optimizer = RecordingOptimizer()
    scheduler, _, _ = example_ns["create_warmup_linear_scheduler"](optimizer, 100, 20)
    # step 20 of the decay: 1 - 0.99 * 10 / 90
    assert optimizer.get_group_lrs() == pytest.approx([BASE_LR * 0.89])
    _run_step(example_ns, optimizer, scheduler)
    # step 21 of the decay: 1 - 0.99 * 11 / 90
    assert optimizer.get_group_lrs() == pytest.approx([BASE_LR * (1.0 - 0.99 * 11.0 / 90.0)])


def test_periodic_checkpoint_resumes_at_next_optimizer_step(example_ns, tmp_path):
    with open(EXAMPLE, encoding="utf-8") as source:
        module = ast.parse(source.read(), filename=EXAMPLE)
    loop = next(
        node
        for node in ast.walk(module)
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == "epoch"
    )
    save = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "save_checkpoint")
    harness = ast.Module(body=[save, loop], type_ignores=[])
    _strip_annotations(harness)

    optimizer = RecordingOptimizer()
    scheduler, _, _ = example_ns["create_warmup_linear_scheduler"](optimizer, 20)

    def train_step(*args, **kwargs):
        optimizer.step()
        scheduler.step()
        return 0.0, 0.0, True

    ns = dict(
        training_config=types.SimpleNamespace(
            num_epochs=1,
            use_clip_grad_norm=False,
            clip_grad_norm_max_norm=1.0,
            model_save_interval=2,
            max_steps=3,
        ),
        np=types.SimpleNamespace(random=types.SimpleNamespace(shuffle=lambda data: None)),
        dataset=[None] * 5,
        batch_size=1,
        sequence_length=1,
        collate_fn=lambda *args: (None, None),
        train_step=train_step,
        model=types.SimpleNamespace(parameters=dict),
        optimizer=optimizer,
        scheduler=scheduler,
        mask=None,
        gradient_accumulator=types.SimpleNamespace(average_loss=lambda: 0.0, reset=lambda: None),
        loss_meter=types.SimpleNamespace(update=lambda loss: None),
        checkpoint_save_path=str(tmp_path / "checkpoint"),
        global_step=0,
        tokenizer=None,
        model_config=None,
        pickle=pickle,
    )
    exec(compile(harness, EXAMPLE, "exec"), ns)

    assert ns["global_step"] == len(optimizer.lr_after_step) == 3
    (checkpoint_path,) = sorted(tmp_path.glob("*.pkl"))
    with checkpoint_path.open("rb") as checkpoint:
        completed_steps = pickle.load(checkpoint)["step"]
    assert completed_steps == 2

    resumed_optimizer = RecordingOptimizer()
    example_ns["create_warmup_linear_scheduler"](resumed_optimizer, 20, completed_steps)
    assert resumed_optimizer.lr == pytest.approx(optimizer.lr_after_step[2])
