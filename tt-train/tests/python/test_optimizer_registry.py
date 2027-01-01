# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the optimizer registry with Python-defined optimizers."""

import numpy as np
import pytest
import ttml
import ttnn
from ttml.common import muon_optimizer
from ttml.common.config import TrainingConfig
from ttml.common.utils import apply_precision, create_optimizer
from ttml.modules import AbstractModuleBase, Parameter

from tensor_helpers import stored_dtypes


def _make_python_optimizer_class():
    """Create a minimal Python optimizer subclass."""

    class PyOptimizer(ttml.optimizers.OptimizerBase):
        def __init__(self, params):
            super().__init__(params)
            self._lr = 0.042
            self._steps = 0

        def get_name(self):
            return "PyOptimizer"

        def step(self):
            self._steps += 1

        def zero_grad(self):
            pass

        def get_state_dict(self):
            return {}

        def set_state_dict(self, d):
            pass

        def get_steps(self):
            return self._steps

        def set_steps(self, s):
            self._steps = s

        def get_group_lrs(self):
            return [self._lr]

        def set_group_lrs(self, lrs):
            (self._lr,) = lrs

    return PyOptimizer


def test_register_and_create_python_optimizer():
    """Test registering a Python optimizer and creating it via create_optimizer."""
    PyOptimizer = _make_python_optimizer_class()

    ttml.optimizers.register_optimizer("PyOpt", lambda config, params: PyOptimizer(params))

    params = ttml.NamedParameters()
    opt = ttml.optimizers.create_optimizer({"type": "PyOpt"}, params)

    assert opt.get_name() == "PyOptimizer"
    assert opt.get_group_lrs() == pytest.approx([0.042])


def test_python_optimizer_methods():
    """Test that virtual method dispatch works for Python optimizers."""
    PyOptimizer = _make_python_optimizer_class()

    ttml.optimizers.register_optimizer("PyOptMethods", lambda config, params: PyOptimizer(params))

    params = ttml.NamedParameters()
    opt = ttml.optimizers.create_optimizer({"type": "PyOptMethods"}, params)

    assert opt.get_steps() == 0
    opt.step()
    opt.step()
    assert opt.get_steps() == 2

    opt.set_group_lrs([0.1])
    assert opt.get_group_lrs() == pytest.approx([0.1])
    # get_initial_group_lrs is inherited: it records the LRs through the Python get_group_lrs.
    assert opt.get_initial_group_lrs() == pytest.approx([0.1])


def test_python_optimizer_receives_config():
    """Test that the Python creator receives the config dict."""
    received = {}

    def creator(config, params):
        received.update(config)
        PyOpt = _make_python_optimizer_class()
        opt = PyOpt(params)
        opt.set_group_lrs([config.get("lr", 0.001)])
        return opt

    ttml.optimizers.register_optimizer("PyOptConfig", creator)

    params = ttml.NamedParameters()
    opt = ttml.optimizers.create_optimizer({"type": "PyOptConfig", "lr": 0.05}, params)

    assert received["type"] == "PyOptConfig"
    assert received["lr"] == pytest.approx(0.05)
    assert opt.get_group_lrs() == pytest.approx([0.05])


def test_cpp_optimizer_still_works():
    """Test that C++ optimizers are unaffected by Python registrations."""
    params = ttml.NamedParameters()
    opt = ttml.optimizers.create_optimizer({"type": "AdamW", "lr": 0.001}, params)
    assert opt.get_name() == "AdamW"
    assert opt.get_group_lrs() == pytest.approx([0.001], abs=1e-6)


NO_DECAY_GROUPS = [{"modules": ["gamma", "bias"], "weight_decay": 0.0}]


def test_param_groups_reject_unsupported_keys(expect_error):
    params = ttml.NamedParameters()
    with expect_error(ValueError, "Unknown param group option 'weight_dacay'"):
        ttml.optimizers.create_optimizer(
            {"type": "AdamW", "param_groups": [{"modules": ["gamma"], "weight_dacay": 0.0}]}, params
        )


@pytest.mark.parametrize(
    "config, bad_key",
    [
        ({"type": "AdamW", "learning_rate": 2.0e-5}, "learning_rate"),
        ({"type": "AdamW", "kahan_summation": True}, "kahan_summation"),
        ({"type": "MorehAdamW", "stochastic_rounding": True}, "stochastic_rounding"),
        ({"type": "AdamWComposite", "learning_rate": 1e-4}, "learning_rate"),
        ({"type": "SGD", "learning_rate": 1e-2}, "learning_rate"),
        ({"type": "SGDComposite", "beta1": 0.9}, "beta1"),
        ({"type": "MuonComposite", "weight_decay": 0.01}, "weight_decay"),
    ],
    ids=[
        "adamw_typo",
        "adamw_kahan",
        "moreh_sr",
        "adamw_composite_typo",
        "sgd_typo",
        "sgd_composite_beta1",
        "muon_wd",
    ],
)
def test_builtin_optimizers_reject_unknown_top_level_keys(config, bad_key, expect_error):
    with expect_error(ValueError, rf"Unknown .* optimizer option\(s\):.*{bad_key}"):
        ttml.optimizers.create_optimizer(config, ttml.NamedParameters())


@pytest.mark.parametrize(
    "config, pattern",
    [
        ({"type": "AdamW", "lr": "not_a_number"}, r"Invalid AdamW optimizer option 'lr': expected number"),
        ({"type": "AdamW", "lr": ".nan"}, r"Invalid AdamW optimizer option 'lr': must be finite"),
        ({"type": "AdamW", "lr": ".inf"}, r"Invalid AdamW optimizer option 'lr': must be finite"),
        ({"type": "AdamW", "lr": float("nan")}, r"Invalid AdamW optimizer option 'lr': must be finite"),
        ({"type": "AdamW", "lr": True}, r"Invalid AdamW optimizer option 'lr': expected number"),
        ({"type": "AdamW", "amsgrad": "maybe"}, r"Invalid AdamW optimizer option 'amsgrad': expected boolean"),
        ({"type": "AdamW", "lr": [1e-3]}, r"Invalid AdamW optimizer option 'lr': expected a scalar value"),
        ({"type": "SGD", "nesterov": "maybe"}, r"Invalid SGD optimizer option 'nesterov': expected boolean"),
        (
            {"type": "MuonComposite", "ns_steps": 3.5},
            r"Invalid MuonComposite optimizer option 'ns_steps': expected integer",
        ),
        (
            {"type": "AdamW", "allow_empty_param_groups": "maybe"},
            r"Invalid AdamW optimizer option 'allow_empty_param_groups': expected boolean",
        ),
        ({"type": "AdamW", "param_groups": "oops"}, r"Optimizer option 'param_groups' must be a list"),
        ({"type": "AdamW", "param_groups": ["oops"]}, r"Every entry in 'param_groups' must be a mapping"),
        (
            {"type": "AdamW", "param_groups": [{"modules": [None]}]},
            r"Every entry in param group 'modules' must be a string",
        ),
        (
            {"type": "AdamW", "param_groups": [{"modules": [0]}]},
            r"Every entry in param group 'modules' must be a string",
        ),
        (
            {"type": "AdamW", "param_groups": [{"modules": [True]}]},
            r"Every entry in param group 'modules' must be a string",
        ),
    ],
    ids=[
        "adamw_lr_str",
        "adamw_lr_str_nan",
        "adamw_lr_str_inf",
        "adamw_lr_float_nan",
        "adamw_lr_bool",
        "adamw_amsgrad_str",
        "adamw_lr_list",
        "sgd_nesterov_str",
        "muon_ns_steps_float",
        "allow_empty_str",
        "param_groups_scalar",
        "param_groups_non_map_entry",
        "param_groups_null_module_elem",
        "param_groups_int_module_elem",
        "param_groups_bool_module_elem",
    ],
)
def test_builtin_optimizers_reject_invalid_option_types(config, pattern, expect_error):
    with expect_error(ValueError, pattern):
        ttml.optimizers.create_optimizer(config, ttml.NamedParameters())


def test_register_optimizer_rejects_builtin_duplicate_blank_and_non_callable(expect_error):
    saved = dict(ttml.optimizers._py_optimizer_registry)
    try:
        creator_a = lambda cfg, params: None
        creator_b = lambda cfg, params: None
        with expect_error(ValueError, "non-empty name"):
            ttml.optimizers.register_optimizer("   ", creator_a)
        with expect_error(TypeError, "callable creator"):
            ttml.optimizers.register_optimizer("BadOpt", 42)  # type: ignore[arg-type]
        with expect_error(ValueError, "already registered"):
            ttml.optimizers.register_optimizer("AdamW", creator_a)
        ttml.optimizers.register_optimizer("UniquePyOpt", creator_a)
        # Re-registering the identical callable is idempotent (e.g. muon_optimizer.register()); a different one fails.
        ttml.optimizers.register_optimizer("UniquePyOpt", creator_a)
        with expect_error(ValueError, "already registered"):
            ttml.optimizers.register_optimizer("UniquePyOpt", creator_b)
    finally:
        ttml.optimizers._py_optimizer_registry.clear()
        ttml.optimizers._py_optimizer_registry.update(saved)


def test_param_groups_reject_non_finite_and_bad_modules(expect_error):
    params = ttml.NamedParameters()
    for bad_lr in (".nan", ".inf", float("nan")):
        with expect_error(RuntimeError, "Param group option 'lr' must be a finite number"):
            ttml.optimizers.create_optimizer(
                {"type": "AdamW", "param_groups": [{"modules": ["gamma"], "lr": bad_lr}]}, params
            )
    for bad_modules in (None, "gamma", 123):
        with expect_error(RuntimeError, 'Every param group needs a "modules" list'):
            ttml.optimizers.create_optimizer({"type": "AdamW", "param_groups": [{"modules": bad_modules}]}, params)


def test_param_groups_reject_non_numeric_options(expect_error):
    params = ttml.NamedParameters()
    with expect_error(RuntimeError, "Param group option 'amsgrad' must be a number"):
        ttml.optimizers.create_optimizer(
            {"type": "AdamW", "param_groups": [{"modules": ["gamma"], "amsgrad": "yes"}]}, params
        )


def test_param_groups_require_modules(expect_error):
    params = ttml.NamedParameters()
    with expect_error(RuntimeError, 'Every param group needs a "modules" list'):
        ttml.optimizers.create_optimizer({"type": "AdamW", "param_groups": [{"weight_decay": 0.0}]}, params)


@pytest.mark.parametrize("optimizer_type", ["AdamW", "SGD", "MuonComposite"])
def test_param_groups_accepted_by_ported_optimizers(optimizer_type):
    params = ttml.NamedParameters()
    # "lr" is a per-group option of every ported optimizer (Muon has no weight_decay).
    groups = [{"modules": ["gamma", "bias"], "lr": 0.002}]
    opt = ttml.optimizers.create_optimizer({"type": optimizer_type, "param_groups": groups}, params)
    assert opt.get_name() == optimizer_type


def test_param_groups_ignored_by_no_op():
    """NoOp updates nothing, so a config with param_groups is accepted and the groups are ignored."""
    params = ttml.NamedParameters()
    opt = ttml.optimizers.create_optimizer({"type": "NoOp", "param_groups": NO_DECAY_GROUPS}, params)
    assert opt.get_name() == "NoOp"
    # Like every C++ optimizer it has one group (holding all params), with only an (unused) lr.
    assert opt.get_param_groups() == [{"params": [], "lr": 0.0}]


def test_python_optimizer_must_implement_group_lrs(expect_error):
    """A Python optimizer has no C++ param groups, so the plural LR API is its to implement."""

    class NoLrOptimizer(ttml.optimizers.OptimizerBase):
        def get_name(self):
            return "NoLrOptimizer"

    opt = NoLrOptimizer(ttml.NamedParameters())
    with expect_error(RuntimeError, "get_group_lrs"):
        opt.get_group_lrs()


def test_param_groups_rejected_for_python_optimizer(expect_error):
    PyOptimizer = _make_python_optimizer_class()
    ttml.optimizers.register_optimizer("PyOptNoDecay", lambda config, params: PyOptimizer(params))

    params = ttml.NamedParameters()
    with expect_error(RuntimeError, "param_groups is not supported by optimizer type: PyOptNoDecay"):
        ttml.optimizers.create_optimizer({"type": "PyOptNoDecay", "param_groups": NO_DECAY_GROUPS}, params)


@pytest.mark.parametrize("optimizer_type", ["AdamW", "SGD", "MuonComposite"])
@pytest.mark.parametrize("value", [True, False])
def test_removed_weight_decay_skip_1d_is_rejected(expect_error, optimizer_type, value):
    """yaml-cpp ignores unknown keys, so without an explicit check an old config would load and silently start
    decaying the 1-D params it used to exempt. Any value is rejected, so stale configs get cleaned up."""
    params = ttml.NamedParameters()
    with expect_error(RuntimeError, "weight_decay_skip_1d was removed"):
        ttml.optimizers.create_optimizer({"type": optimizer_type, "weight_decay_skip_1d": value}, params)


def test_removed_weight_decay_skip_1d_is_rejected_for_python_optimizer(expect_error):
    """Python-registered optimizers bypass OptimizerRegistry::create, so the binding rejects the key too."""
    PyOptimizer = _make_python_optimizer_class()
    ttml.optimizers.register_optimizer("PyOptSkip1d", lambda config, params: PyOptimizer(params))

    params = ttml.NamedParameters()
    with expect_error(RuntimeError, "weight_decay_skip_1d was removed"):
        ttml.optimizers.create_optimizer({"type": "PyOptSkip1d", "weight_decay_skip_1d": True}, params)


def test_adamw_config_param_groups_from_python(expect_error):
    defaults = ttml.optimizers.AdamWConfig.make(1e-3, 0.9, 0.999, 1e-8, 0.1)
    with expect_error(ValueError, "Param group 1 lists unknown param 'missing'"):
        ttml.optimizers.AdamW(
            ttml.NamedParameters(), defaults, param_groups=[{"params": ["missing"], "weight_decay": 0.0}]
        )


def test_muon_with_adamw_resolves_param_groups_in_both_sections(expect_error):
    """Both inner optimizers are built through the registry, so neither section's param_groups is dropped."""
    from ttml.common.muon_optimizer import MuonWithAdamW

    config = {
        "muon": {"lr": 0.02, "param_groups": [{"modules": ["block"], "lr": 0.04}]},
        "adamw": {"lr": 1e-3, "param_groups": [{"modules": ["gamma"], "weight_decay": 0.0}]},
    }
    opt = MuonWithAdamW(config, ttml.NamedParameters())
    assert opt.muon_optimizer().get_group_lrs() == pytest.approx([0.02, 0.04])
    assert opt.adamw_optimizer().get_param_groups()[1]["weight_decay"] == 0.0

    # Options an inner optimizer does not have are rejected rather than ignored.
    with expect_error(ValueError, "Unknown param group option 'weight_decay'"):
        MuonWithAdamW({"muon": {"param_groups": [{"modules": ["block"], "weight_decay": 0.0}]}}, ttml.NamedParameters())


def _param():
    w_np = np.random.randn(1, 1, 32, 32).astype(np.float32)
    return Parameter(ttml.autograd.Tensor.from_numpy(w_np, new_type=ttnn.DataType.BFLOAT16))


def _make_stage_model():
    """A pipeline stage's model: a ``weight`` and a ``bias``, but none of the other stages' modules (tok_emb, fc)."""

    class StageModule(AbstractModuleBase):
        def __init__(self) -> None:
            super().__init__()
            self.weight = _param()
            self.bias = _param()

        def forward(self, x):
            return ttml.ops.binary.mul(x, self.weight.tensor)

    return StageModule()


def _make_block_model():
    """A transformer-block-like model: attention/weight, norm/gamma, mlp/weight and mlp/bias."""

    class Leaf(AbstractModuleBase):
        def __init__(self, *names) -> None:
            super().__init__()
            for name in names:
                setattr(self, name, _param())

    class Block(AbstractModuleBase):
        def __init__(self) -> None:
            super().__init__()
            self.attention = Leaf("weight")
            self.norm = Leaf("gamma")
            self.mlp = Leaf("weight", "bias")

    return Block()


def _group_members(opt):
    """Each group's param names without the model's own name prefix, e.g. {"norm/gamma", "mlp/bias"}."""
    return [{name.split("/", 1)[1] for name in group["params"]} for group in opt.get_param_groups()]


def test_registry_resolves_param_groups_from_modules(expect_error):
    """``modules`` matches any "/"-separated segment of a param name, so module names (mlp) and tensor names (gamma,
    bias) both work. A param joins the first matching group, and params in no group form group 0 with the top-level
    values."""
    params = _make_block_model().parameters()
    config = {
        "type": "AdamW",
        "lr": 0.01,
        "weight_decay": 0.1,
        "param_groups": [
            {"modules": ["gamma", "bias"], "weight_decay": 0.0},
            {"modules": ["mlp"], "lr": 0.02},  # mlp/bias is already in the group above, so only mlp/weight
        ],
    }
    opt = ttml.optimizers.create_optimizer(config, params)

    assert _group_members(opt) == [{"attention/weight"}, {"norm/gamma", "mlp/bias"}, {"mlp/weight"}]
    groups = opt.get_param_groups()
    assert [group["weight_decay"] for group in groups] == pytest.approx([0.1, 0.0, 0.1])
    assert opt.get_group_lrs() == pytest.approx([0.01, 0.01, 0.02])

    # A group whose modules match nothing (here a typo) is an error, not a silently empty group.
    with expect_error(RuntimeError, r"Param group 1 \(modules: gama\) matches no parameters"):
        ttml.optimizers.create_optimizer({"type": "AdamW", "param_groups": [{"modules": ["gama"]}]}, params)


def test_muon_with_adamw_passes_allow_empty_param_groups_to_both_sections(expect_error):
    """The top-level allow_empty_param_groups reaches the inner sections, where the param groups are."""
    from ttml.common.muon_optimizer import MuonWithAdamW

    params = _make_stage_model().parameters()  # "weight" goes to Muon, "bias" to AdamW
    config = {
        "muon": {"param_groups": [{"modules": ["attention"], "lr": 0.04}]},
        "adamw": {"param_groups": [{"modules": ["tok_emb", "fc"], "weight_decay": 0.0}]},
    }
    with expect_error(RuntimeError, "matches no parameters"):
        MuonWithAdamW(config, params)
    opt = MuonWithAdamW({**config, "allow_empty_param_groups": True}, params)
    assert len(opt.get_param_groups()) == 4  # each section: the ungrouped group and the (empty) configured one


def test_muon_with_adamw_group_options_cover_both_inner_optimizers(expect_error):
    """Every per-group API of the wrapper works over Muon's groups followed by AdamW's."""
    from ttml.common.muon_optimizer import MuonWithAdamW

    opt = MuonWithAdamW({"muon": {"lr": 0.02}, "adamw": {"lr": 3e-4}}, ttml.NamedParameters())
    assert opt.get_group_options("lr") == pytest.approx([0.02, 3e-4])
    # An option only one inner optimizer has is an error, not a partial list.
    with expect_error(ValueError, "Unknown param group option 'weight_decay'"):
        opt.get_group_options("weight_decay")

    opt.set_group_options("lr", [0.01, 1e-4])
    assert opt.muon_optimizer().get_group_lrs() == pytest.approx([0.01])
    assert opt.adamw_optimizer().get_group_lrs() == pytest.approx([1e-4])
    with expect_error(ValueError, "MuonWithAdamW has 2 param groups, but got 3 values for 'lr'"):
        opt.set_group_options("lr", [0.1, 0.1, 0.1])
    # An option only Muon has is rejected before Muon is changed.
    with expect_error(ValueError, "Unknown param group option 'momentum'"):
        opt.set_group_options("momentum", [0.5, 0.5])
    assert opt.muon_optimizer().get_param_groups()[0]["momentum"] == pytest.approx(0.95)

    opt.set_param_group_option(0, "momentum", 0.9)  # Muon's group
    opt.set_param_group_option(1, "weight_decay", 0.05)  # AdamW's group
    assert opt.muon_optimizer().get_param_groups()[0]["momentum"] == pytest.approx(0.9)
    assert opt.adamw_optimizer().get_param_groups()[0]["weight_decay"] == pytest.approx(0.05)


def test_muon_with_adamw_steps_reach_both_inner_optimizers():
    """MuonWithAdamW.get_steps/set_steps forward to the C++ MuonComposite and AdamW, whose bindings they call."""
    from ttml.common.muon_optimizer import MuonWithAdamW

    opt = MuonWithAdamW({}, ttml.NamedParameters())
    opt.set_steps(5)
    assert opt.get_steps() == 5
    assert opt.muon_optimizer().get_steps() == 5
    assert opt.adamw_optimizer().get_steps() == 5


@pytest.mark.requires_device
def test_muon_with_adamw_rejects_fp32_master_weights(expect_error):
    """Muon updates bf16 parameters only: MuonComposite refuses fp32 master weights before MuonWithAdamW builds its AdamW
    half, with a message that names the parameter and points to fused AdamW."""
    from ttml.common.muon_optimizer import MuonWithAdamW

    model = _make_block_model()  # attention/weight and mlp/weight go to Muon
    MuonWithAdamW({}, model.parameters())

    ttml.core.apply_precision_config({"precision": {"master_dtype": "float32"}}, model.parameters())
    with expect_error(RuntimeError, "MuonComposite supports bf16 parameters only, but parameter .* is stored as"):
        MuonWithAdamW({}, model.parameters())


class _PythonSGD(ttml.optimizers.OptimizerBase):
    """A plain SGD written in Python, as a user registers one. Its update is bf16 math, so it casts fp32 gradients
    first, as the C++ bf16-only optimizers do."""

    def __init__(self, params):
        super().__init__(params)
        self._params = params

    def get_name(self):
        return "PythonSGD"

    def step(self):
        ttml.core.cast_fp32_gradients_to_bf16(self._params)
        for tensor in self._params.values():
            if tensor.is_grad_initialized():
                tensor.set_value(ttnn.subtract(tensor.get_value(), ttnn.multiply(tensor.get_grad(), 1e-3)))

    def zero_grad(self):
        pass

    def get_state_dict(self):
        return {}

    def set_state_dict(self, d):
        pass

    def get_steps(self):
        return 0

    def set_steps(self, s):
        pass

    def get_group_lrs(self):
        return [1e-3]

    def set_group_lrs(self, lrs):
        pass


@pytest.mark.requires_device
def test_every_registered_optimizer_steps_on_fp32_gradients():
    """With reduce_dtype float32 a parameter's gradient can reach any optimizer in fp32. Every type create_optimizer
    accepts, C++ or registered from Python, steps on fp32 gradients and leaves its bf16 parameters bf16."""
    muon_optimizer.register()  # what train.py does before it creates an optimizer
    ttml.optimizers.register_optimizer("PythonSGD", lambda config, params: _PythonSGD(params))
    types = ttml.optimizers.registered_optimizer_types()
    assert {"AdamW", "SGD", "MuonComposite", "MuonWithAdamW", "NoOp", "PythonSGD"} <= set(types)
    for optimizer_type in types:
        model = _make_block_model()
        parameters = model.parameters()
        for tensor in parameters.values():
            shape = tensor.get_value().shape
            values = np.random.default_rng(1).uniform(-1.0, 1.0, size=tuple(shape)).astype(np.float32)
            grad = ttml.autograd.Tensor.from_numpy(values, ttnn.Layout.TILE, ttnn.DataType.FLOAT32)
            tensor.set_grad(grad.get_value(ttml.autograd.PreferredPrecision.NATIVE))
            assert tensor.get_grad().dtype == ttnn.DataType.FLOAT32
        optimizer = ttml.optimizers.create_optimizer({"type": optimizer_type, "lr": 1e-3}, parameters)
        optimizer.step()
        assert stored_dtypes(model) == {ttnn.DataType.BFLOAT16}, optimizer_type


def test_module_parameters_are_marked_as_parameters():
    """Registering a tensor in a module marks it as a parameter, the tensors whose gradients add up in fp32 under
    reduce_dtype float32; a tensor no module registered isn't one. Empty tensors, so this needs no device."""
    model = AbstractModuleBase()
    model.weight = Parameter(ttml.autograd.Tensor())
    assert [tensor.is_parameter() for tensor in model.parameters().values()] == [True]
    assert not ttml.autograd.Tensor().is_parameter()


@pytest.mark.requires_device
def test_parameters_are_marked_however_they_reach_a_module(gradient_reduce_default):
    """Every way a tensor becomes a module's parameter marks it: materialized after a lazy build, assigned to a name
    that already holds a tensor (the module then overrides the one it has), or created by a LoRA wrapper. Under
    reduce_dtype float32 each trainable one adds its gradients in fp32 from the second add."""
    ttml.autograd.AutoContext.get_instance().get_device()
    with ttml.lazy_init():
        lazy = ttml.modules.LinearLayer(64, 32, has_bias=True)
    assert len(lazy.parameters()) == 0
    ttml.materialize_module(lazy)

    replaced = ttml.modules.LinearLayer(64, 32, has_bias=False)
    shape = tuple(replaced.weight.tensor.shape())
    fresh = ttml.autograd.Tensor.from_numpy(np.ones(shape, np.float32), new_type=ttnn.DataType.BFLOAT16)
    assert not fresh.is_parameter()
    replaced.weight = Parameter(fresh)
    assert fresh.is_parameter()

    lora = ttml.modules.LoraLinear(
        ttml.modules.LinearLayer(64, 32, has_bias=False), ttml.modules.LoraConfig(rank=4, alpha=8.0)
    )

    gradient_reduce_default(ttnn.DataType.FLOAT32)
    for module, trainable in ((lazy, 2), (replaced, 1), (lora, 2)):
        parameters = module.parameters()
        assert all(tensor.is_parameter() for tensor in parameters.values())
        accumulating = [tensor for tensor in parameters.values() if tensor.get_requires_grad()]
        assert len(accumulating) == trainable
        for tensor in accumulating:
            grad = ttnn.zeros_like(tensor.get_value())
            tensor.add_grad(grad)
            assert tensor.get_grad().dtype == ttnn.DataType.BFLOAT16
            tensor.add_grad(grad)
            assert tensor.get_grad().dtype == ttnn.DataType.FLOAT32


def test_registry_reads_variant_only_adamw_options():
    """Stochastic Rounding (AdamW) and Kahan Summation (AdamWComposite) are parsed only for the config that has the
    field, so a renamed field would silently drop its YAML key."""
    params = _make_stage_model().parameters()

    for stochastic_rounding in (True, False):
        opt = ttml.optimizers.create_optimizer({"type": "AdamW", "stochastic_rounding": stochastic_rounding}, params)
        assert opt.get_state_dict()["stochastic_rounding"] == stochastic_rounding

    for kahan_summation, num_buffers in ((True, len(params)), (False, 0)):
        opt = ttml.optimizers.create_optimizer({"type": "AdamWComposite", "kahan_summation": kahan_summation}, params)
        assert len(opt.get_state_dict()["kahan_compensation"]) == num_buffers


@pytest.mark.requires_device
@pytest.mark.parametrize(
    "precision, expected",
    [
        ({"master_dtype": "float32"}, ttnn.DataType.FLOAT32),
        (None, ttnn.DataType.BFLOAT16),
        ({}, ttnn.DataType.BFLOAT16),
        ({"master_dtype": None}, ttnn.DataType.BFLOAT16),
    ],
)
def test_create_optimizer_applies_master_dtype(precision, expected):
    """With a full config, create_optimizer first stores the trainable parameters in precision.master_dtype, so every
    runner that calls it gets fp32 master weights for float32; without the key they keep the model's dtype."""
    model = ttml.modules.LinearLayer(32, 32)
    training_config = {"optimizer": {"type": "AdamW"}}
    if precision is not None:
        training_config["precision"] = precision

    create_optimizer(model, {"training_config": training_config})

    assert stored_dtypes(model) == {expected}


class _ModelWithoutParameters:
    def parameters(self):
        return ttml.NamedParameters()


def test_create_optimizer_rejects_an_unknown_master_dtype(expect_error):
    """The name is checked before any parameter is touched, so this needs no device."""
    config = {"training_config": {"precision": {"master_dtype": "float16"}, "optimizer": {"type": "AdamW"}}}
    with expect_error(RuntimeError, "master_dtype"):
        create_optimizer(_ModelWithoutParameters(), config)


@pytest.mark.parametrize(
    "precision, expected",
    [
        ({"reduce_dtype": "float32"}, ttnn.DataType.FLOAT32),
        ({"reduce_dtype": "bfloat16"}, ttnn.DataType.BFLOAT16),
        ({}, None),
    ],
)
def test_create_optimizer_stores_the_reduce_dtype(gradient_reduce_default, precision, expected):
    """With a full config, create_optimizer also stores precision.reduce_dtype as the default the gradient syncs sum in:
    ttml.sync_gradients and the FSDP backward hook read it when a call passes none. A config without the key stores
    none, whatever was stored before. No parameter is touched, so this needs no device."""
    gradient_reduce_default(ttnn.DataType.FLOAT32 if expected is None else None)
    config = {"training_config": {"precision": precision, "optimizer": {"type": "AdamW"}}}

    create_optimizer(_ModelWithoutParameters(), config)

    assert ttml.autograd.AutoContext.get_instance().get_gradient_reduce_dtype() == expected


def test_create_optimizer_rejects_an_unknown_precision_key(expect_error):
    """A typo under precision stops the run instead of training in the model's dtype; checked before any parameter is
    touched, so this needs no device."""
    config = {"training_config": {"precision": {"params_dtype": "float32"}, "optimizer": {"type": "AdamW"}}}
    with expect_error(RuntimeError, "Unknown key precision.params_dtype"):
        create_optimizer(_ModelWithoutParameters(), config)


# The checks behind these bindings are covered case by case by ParameterDtypeTest in C++; Python adds the dict-to-YAML
# conversion and the exception type, so each binding keeps one valid and one invalid case.


def test_validate_precision_config_checks_without_applying(gradient_reduce_default, expect_error):
    """A runner checks the block right after loading its config; a valid block stores nothing, an invalid one raises
    what apply_precision_config would. No device needed."""
    gradient_reduce_default(ttnn.DataType.BFLOAT16)
    ttml.core.validate_precision_config({"precision": {"master_dtype": "float32", "reduce_dtype": "float32"}})
    assert ttml.autograd.AutoContext.get_instance().get_gradient_reduce_dtype() == ttnn.DataType.BFLOAT16

    with expect_error(RuntimeError, 'precision.reduce_dtype must be "bfloat16" or "float32"'):
        ttml.core.validate_precision_config({"precision": {"reduce_dtype": "float16"}})


def test_training_config_checks_the_precision_block_and_exposes_it(expect_error):
    """TrainingConfig, which the runners build right after loading the YAML, checks the precision block, so a typo stops
    the run before the model is built, and hands the block on as ``.precision``. No device needed."""
    precision = {"master_dtype": "float32", "reduce_dtype": "float32"}
    assert TrainingConfig({"training_config": {"precision": precision}}).precision == precision
    with expect_error(RuntimeError, "Unknown key precision.master_dtpye"):
        TrainingConfig({"training_config": {"precision": {"master_dtpye": "float32"}}})


def test_apply_precision_takes_ttnn_dtypes_and_none_means_no_block(gradient_reduce_default):
    """A ``ttnn.DataType`` value means what its YAML name does, as it does for ``fully_shard`` and
    ``ttml.sync_gradients``; ``None`` is no block and stores no reduce dtype, as ``create_optimizer`` does for a config
    without one. No parameter is touched, so this needs no device."""
    apply_precision(_ModelWithoutParameters(), {"reduce_dtype": ttnn.DataType.FLOAT32})
    assert ttml.autograd.AutoContext.get_instance().get_gradient_reduce_dtype() == ttnn.DataType.FLOAT32

    apply_precision(_ModelWithoutParameters(), None)
    assert ttml.autograd.AutoContext.get_instance().get_gradient_reduce_dtype() is None


@pytest.mark.parametrize("value", [ttnn.DataType.UINT32, 32])
def test_apply_precision_rejects_values_that_would_read_as_unset(expect_error, value):
    """Anything but a name, None or a bf16/fp32 ``ttnn.DataType`` would reach C++ as a YAML null and read as unset, so
    it raises naming the key. No device needed."""
    with expect_error(TypeError, "precision.reduce_dtype must be"):
        apply_precision(_ModelWithoutParameters(), {"reduce_dtype": value})


@pytest.mark.parametrize("block", [ttnn.DataType.FLOAT32, ("master_dtype", "float32"), "float32"])
def test_apply_precision_rejects_a_block_that_is_not_a_dict(gradient_reduce_default, expect_error, block):
    """A block that isn't a mapping could reach C++ as a YAML null and read as no block, clearing the stored reduce
    dtype without a word, so it raises. No device needed."""
    gradient_reduce_default(ttnn.DataType.FLOAT32)
    with expect_error(TypeError, "precision must be a dict"):
        apply_precision(_ModelWithoutParameters(), block)
    assert ttml.autograd.AutoContext.get_instance().get_gradient_reduce_dtype() == ttnn.DataType.FLOAT32


def test_create_optimizer_takes_ttnn_dtypes_in_a_whole_config(gradient_reduce_default, expect_error):
    """The block of a whole config goes through the same conversion as ``apply_precision``'s. No device needed."""
    gradient_reduce_default(None)
    config = {"training_config": {"precision": {"reduce_dtype": ttnn.DataType.FLOAT32}, "optimizer": {"type": "AdamW"}}}
    create_optimizer(_ModelWithoutParameters(), config)
    assert ttml.autograd.AutoContext.get_instance().get_gradient_reduce_dtype() == ttnn.DataType.FLOAT32

    config["training_config"]["precision"] = {"reduce_dtype": ttnn.DataType.UINT32}
    with expect_error(TypeError, "precision.reduce_dtype must be BFLOAT16 or FLOAT32"):
        create_optimizer(_ModelWithoutParameters(), config)


def test_training_config_checks_ttnn_dtypes_when_the_config_is_parsed(expect_error):
    """TrainingConfig's early check reads the block as ``apply_precision`` will, so a ``ttnn.DataType`` it can't take
    stops the run before the model is built, and one it can take passes. No device needed."""
    precision = {"reduce_dtype": ttnn.DataType.FLOAT32}
    assert TrainingConfig({"training_config": {"precision": precision}}).precision == precision
    with expect_error(TypeError, "precision.reduce_dtype must be BFLOAT16 or FLOAT32"):
        TrainingConfig({"training_config": {"precision": {"reduce_dtype": ttnn.DataType.UINT32}}})
