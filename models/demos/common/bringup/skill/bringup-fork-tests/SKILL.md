---
name: bringup-fork-tests
description: The test-update pass for derived bring-up ops (ttnn.bringup.*, ttnn/ttnn/bringup). Records every call a model makes to a fork (shapes, dtypes, layouts, memory placement, scalar arguments) and adds one random-input test case per distinct call to that fork's tests, checked against a torch reference. Use at the end of a model bring-up (task O.1), or whenever a model starts using a fork or a fork changes.
---

# Derived-op tests: one case per call a model makes

Each fork carries its own tests. A model's fork `ttnn/ttnn/bringup/<ns>/<op>/` (its spec's `forks.namespace`) is
that model's alone: its tests hold the model's cases, and they cover everything the model asks of it. A legacy flat
fork `ttnn/ttnn/bringup/<op>/` is shared by the models without `forks.namespace` that call it: each adds its cases,
so a change made for one model fails if it breaks another. Below, `<fork>` is the fork's folder under
`ttnn/ttnn/bringup`: `<ns>/<op>` or `<op>`.

Inputs are random: `torch.randn` for floating-point data. Never load a model's real activations, goldens, KV caches
or checkpoint weights.

## 1. Record the calls

For a framework bring-up, use the target-size ladder rung that task O.1 names:

```
BRINGUP_SPEC=<spec> BRINGUP_CAPTURE_FORKS=<bringup>/results/fork_calls.json BRINGUP_RUNG=<rung> \
  scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/common/bringup/tests/test_ladder.py \
  -p models.demos.common.bringup.testing.fork_capture
```

For a model outside the framework, run any device test of the whole model the same way: set
`BRINGUP_CAPTURE_FORKS`, and add `--no-precompile` and `-p models.demos.common.bringup.testing.fork_capture`. Pick
the test that runs the model at its serving chunk size.

`fork_calls.json` lists each distinct call once, as `{sig, count, op, args, kwargs}`:
- each tensor as `{shape` (per device), `dtype, layout, buffer, memory_layout, [shard_shape, shard_cores], mesh,
  devices}`;
- everything else by value; a program given to `ttnn.bringup.prepare_program` / `run_prepared` as its summary
  (kernels, defines, cores, CBs, a `digest`; never an address): one case per program, built as the model builds it,
  run by the plain `ttnn.generic_op` and prepared with the moved tensors at other addresses (bit-identical).
`device` records how the mesh was opened: the fabric config, plus the test's `device_params` when it has them. A case
uses the same values. `sig` names the call. Then list the calls with no case yet:

```
python -m models.demos.common.bringup.testing.fork_cases --capture <fork_calls.json> --spec <spec>   # or --model <name>
```

## 2. The test layout of a fork

```
ttnn/ttnn/bringup/<fork>/tests/
  __init__.py      empty
  cases.py         CASES = [ {...}, ... ]  one dict per captured call, every model's, appended
  reference.py     the op's semantics in torch, including the fork's own changes
  test_<fork>.py   one parametrized test over CASES
```

Create the files if the fork has none yet; otherwise append to `cases.py` only. In a legacy flat fork, never edit or
remove another model's case, and never loosen its tolerance. A model's own fork copied from another holds only this
model's cases (the copy drops the others). A case dict holds:

| key | value |
|---|---|
| `id` | `<model>-<short description>`, unique; the pytest id |
| `model`, `task`, `sig` | who made the call, and the captured signature it reproduces (the checker matches `model` + `sig`) |
| `sigs` | optional: further captured signatures the same case reproduces (a program's `prepare_program` call next to its `run_prepared` `sig`) |
| everything the call needs | tensor shapes, dtypes, layouts and memory placement exactly as captured, the scalar and enum arguments, the compute kernel config, the mesh shape |
| `seed` | the torch seed for its inputs |
| tolerance | e.g. `exact: True` for pure data movement, or `pcc` / `atol` / `rtol` for math |
| `determinism` | only when the op is nondeterministic by design: the reason the check is skipped (section 4b) |

Write values out literally. Do not import them from the model: the case must survive the model changing.

## 3. Inputs: random, but valid

- Floating-point data (activations, weights): `torch.randn(shape, generator=g)` with `g = torch.Generator().manual_seed(case["seed"])`, cast to the captured dtype. Scale it if
  the op needs a range, for example `randn * 0.1` to keep a SwiGLU out of saturation. Cut weights to bfp8 on device if
  the call had bfp8 weights, and compare against the reference on the same rounded values.
- Integer, index and metadata tensors (expert ids, offsets, counts, dispatch tables, page tables) must be valid for the
  op. Build them from random choices by the op's rules. For example: top-k expert ids from a random permutation per
  token, offsets and counts from a torch bincount / cumsum of those ids, the dispatch table from the mesh layout.
  When the model's own code builds such a table from the config (e.g. `ExpertMapping.create_dispatch_table`), call the
  same helper with the case's literal config values.
- An input that another op produces in the model (e.g. `offset_cumsum`'s output feeding `dispatch`) is built by the
  test in torch, not by running the model.

## 4. Reference and check

`reference.py` implements what the op computes, in torch, float32 or float64. It includes the fork's changes (e.g. the
GeluTanh activation of `unified_routed_expert_ffn`, or the no-fabric path of a 1-device dispatch axis). Take the
semantics from the op's docstring, its program factory and kernels, and the source op's existing tests. Do not take
them from the model's output.
- Data movement (dispatch, combine, gather, layout changes): compare exactly, over every valid output element. Say in
  the test which elements are don't-care (padding, slots routed elsewhere) and skip only those.
- Math: rel L2 (PCC as a diagnostic) against the torch reference in fp64, limit = calib x the same torch op at the
  op's real input dtypes and accumulation (bf16 / bfp8 / bfp4 inputs rounded, fp32 sums) vs fp64
  (`models.demos.common.bringup.testing.fork_cases.noise_limit(fn_ref, inputs, dtypes, out_dtype)`). The case
  declares those formats as `"noise": {"inputs": [...], "out": "bf16"}`, never a `pcc` / `rtol` of its own; never a
  number read off the device's own error (F139, owner). `fork_cases --lint` (task O.1) refuses a math case with a
  numeric tolerance and no `noise`.
- Check once, by hand, that the test can fail: temporarily corrupt the device output (scale it by 1.01, or zero one
  row) and see the case fail. Do not commit that change.

## 4b. Determinism (mandatory, every case)

Every case also checks that the op is bit-deterministic: run it on its inputs (A), once on other inputs of the same
shapes, dtypes and arguments (B, e.g. the same builder with `seed + 1`), then on A again until A has run 5 times;
every A output must be byte-identical to the first. A race (a semaphore, a circular buffer, a multicast counter) or
state left over from the previous call shows up here long before a tolerance does. Use the framework helper:

```python
from models.demos.common.bringup.testing import determinism

run_a = lambda: ttnn.bringup.<ns>.<op>(*inputs_a, **kwargs)     # returns ttnn tensors; every device's shard is compared
out = run_a()
# ... the reference check on out, as before ...
inputs_b = build_inputs(case, seed=case["seed"] + 1)       # built once, before the repeats
determinism.assert_deterministic(run_a, lambda: ttnn.bringup.<ns>.<op>(*inputs_b, **kwargs), first=out, label=case["id"])
```

- Keep it cheap: build A's and B's device inputs once and reuse them; no reference work inside the repeats. The
  check costs 5 extra op calls and the read-backs (`tests.determinism_repeats` in defaults.yaml sets the count).
- An op that writes into one of its inputs (a cache fill, an in-place update): restore that input before each call
  (or give each call a fresh copy) and compare the written tensor, not only the return value.
- An op that is nondeterministic by design (e.g. it orders near-ties by arrival): skip the check for that case only,
  with `determinism: "<reason>"` in the case dict, and say why in the test. Never skip it to make a failing case
  pass: a failure is a race to report (the differing output, element count, and whether it was right after B).

## 5. The test file

- One mesh per session: `ttnn.open_mesh_device(ttnn.MeshShape(*mesh))` with `ttnn.FabricConfig.FABRIC_2D`, the same
  device parameters the model uses (e.g. `l1_small_size`). Group cases by mesh shape.
- Build the inputs, run `ttnn.bringup.<ns>.<op>(...)` (`ttnn.bringup.<op>(...)` for a legacy flat fork) with the case's arguments, bring the result to torch, and compare it
  with `reference.py`.
- Parametrize over `CASES`, with `ids=[c["id"] for c in CASES]`.
- Load `cases.py` and `reference.py` by file path (`importlib.util.spec_from_file_location`), not with `import`. Every
  fork has a package named `tests`, and pytest runs with `--import-mode=importlib`, so the names clash (see
  `ttnn/ttnn/bringup/dispatch/tests/test_dispatch.py`).
- Build heavy inputs lean (weights one expert at a time), and give a case that needs more than pytest.ini's 300 s a
  `@pytest.mark.timeout`.
- Run on device only through `scripts/run_safe_pytest.sh`, in the foreground. For the model cases use
  `python -m models.demos.common.bringup.testing.fork_tests --fork <fork>`: it groups the cases by their `mesh` and
  runs each group with only the cards of this box that form that mesh visible (`testing/cards.py` probes them once
  per box and caches; never write card ids into a test). The unit suite: `scripts/run_safe_pytest.sh --run-all
  ttnn/ttnn/bringup/<fork>/tests/unit`.

## 6. Done when

```
python -m models.demos.common.bringup.testing.fork_cases --capture <fork_calls.json> --spec <spec> --run-tests
```

The run must report `fork_calls_uncovered == 0` and `fork_tests_failed == 0`; a case without the determinism check
(section 4b) counts as not done. This is the gate of task O.1.
`--run-tests` runs every case of every fork the model uses (a legacy flat fork's other models' cases included). Commit `fork_calls.json`
with the tests: it is the record of what the model needs from each fork.
