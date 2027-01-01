---
name: port-kernel
description: Get structured porting guidance when moving a kernel between architectures. Studies the source implementation, the target conventions and the test harness.
user_invocable: true
---

# /port-kernel — Porting Guidance

## Usage

```
/port-kernel reduce --from wormhole --to quasar
/port-kernel pack_untilize --from blackhole --to quasar
/port-kernel eltwise_binary --from wormhole --to blackhole
```

## What to Do

1. Parse: kernel name, source architecture, target architecture.
   Derive `kernel_type` (sfpu/math/unpack/pack) by checking which subdirectory or header prefix the kernel lives under in the source architecture.
2. Study both sides with `arch-lookup`. You may use one subagent for each side.
   - **Source:** find the implementation of {kernel} on {source_arch}: algorithm, function
     signatures, template parameters, key constructs (MOP, replay buffer, address modifiers),
     data format handling, dependencies.
   - **Target:** find the conventions for {kernel_type} kernels on {target_arch}: closest
     existing kernel of the same type, file naming, instruction conventions, MOP and config
     write patterns, any partial implementation of {kernel}.

3. Read the **test harness** for the target architecture:
   - Search `tests/sources/` for matching test files
   - Extract `#ifdef ARCH_{TARGET}` sections for expected function signatures when present
   - If no `ARCH_{TARGET}` sections exist, fall back to unguarded/common signatures in the matching test files
   - Also consult `tests/helpers/include/*` for target-specific declarations/helpers (especially for Quasar), and if needed inspect target arch headers directly
   - Note template parameters and argument types

4. Aggregate into structured porting guidance:

```markdown
## Porting: {kernel} ({source} → {target})

### Algorithm Summary
[what the kernel does]

### Source Implementation
[Key functions, patterns, data format handling]

### Target Conventions
[how similar kernels are structured on target]

### API Contract (from test harness)
[Expected function signatures, template params from test files]

### Key Differences
[What changes between source and target — naming, instructions, patterns]

### Recommended Template
[Which existing target kernel to use as a starting point]

### Porting Checklist
- [ ] Function signatures match test harness expectations
- [ ] Uses target arch instruction conventions
- [ ] Init/uninit symmetry maintained
- [ ] All data format paths handled
```

5. Reference `.claude/references/porting-guide.md` for detailed methodology
