---
name: tensor-shape
description: >-
  Convert LLK lib/API tile-size args to ckernel::TensorShape and maintain TRISC
  TensorShape coverage. Use when adding TensorShape parameters, replacing
  face_r_dim/num_faces, editing LLK_VALIDATE_TENSOR_SHAPE_*, regenerating
  tensor_shape_coverage_*.h, or reviewing TensorShape PRs.
argument-hint: "[convert|coverage|review] [op-or-path]"
user_invocable: true
---

# /tensor-shape — TensorShape Plumbing & Coverage

## Usage

```
/tensor-shape convert unpack_A
/tensor-shape coverage harvest unpack_A
/tensor-shape review
```

## Mandatory First Step

Read the canonical reference and follow it:

```
Read(".claude/references/tensor-shape.md")
```

For metal-layer propagation after signature changes, also read `.claude/references/metal-integration.md`.

## Modes

### convert

Plumb `TensorShape` through an LLK op (lib → metal API → tests/fuser):

Follow "Converting an LLK LIB Entry Point", "Converting the Metal LLK API Wrapper" and
"Tests & Fuser" in the reference.

### coverage

Discover or regenerate TRISC allowlists:

Follow "Coverage Model" and its "Discovery workflow" in the reference.

### review

Apply the **Review Checklist** in `.claude/references/tensor-shape.md`. Especially correct the misconception that every new API must be listed in `coverage.h` ("Myth vs reality").

## Key Files

| Role | Path |
|------|------|
| Struct / helpers | `common/tensor_shape.h` |
| Macros / named shapes | `common/tensor_shape_coverage.h` |
| TRISC tables | `common/tensor_shape_coverage_{math,unpack,pack}.h` |
| Parser | `tests/python_tests/helpers/tensor_shape_coverage_parser.py` |
| Python TileShape | `tests/python_tests/helpers/tile_shape.py` |
| Metal operand helper | `tt_metal/hw/ckernels/{arch}/metal/llk_io/llk_operands.h` |
