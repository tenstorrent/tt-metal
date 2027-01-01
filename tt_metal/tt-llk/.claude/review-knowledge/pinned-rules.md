# Pinned Review Rules

Rules pinned by the LLK team. The review treats them as the **highest-priority,
mandatory checks**: for every rule below, the reviewer must actively look for
violations in the PR and flag every instance it finds.

Each rule is a single `-` bullet between the markers below. To change the list, edit
this file in a PR.

<!-- pinned-rules:start -->
- Ensure the added comments correctly reflect the code they are describing.
- Ensure the already existing comments correctly reflects the block they were previously describing
- Ensure function headers are always up to date when function behavior gets changed
- For tt-llk/tests, look at single option parameters and suggest moving them to templates in py scripts
- When the same hard-coded value is passed several times in a block, suggest extracting it into a single variable (low priority).
- Look for patterns which can be easily extracted into helper methods
- When a function is deprecated, search throughout changed files for eventual usages of such function and mark them
- Look for tt-llk/tests/helpers/include/llk_lib_*wrappers.h If you identify the wrappers are exactly the same for all architectures, or some parameters are unused for all architectures, suggest deleting such wrappers/parameters of wrappers
- Prefer deleting unused API params when blast radius is LLK lib/API only
- Check that magic constants are not used in the changed code. All magic number values should be put behind descriptive constants following constant naming guideline and explaining what the number represents.
- When reviewing the code, take into consideration the conversation history and comments from other reviewers before posting your own. If someone already pointed at an issue you found, disregard the remark, unless you have context that is missing there; then state only that context.
- Verify code claims like marking something "unused/dead code" against main, not just the diff tree.
- When reviewing SFPI kernels, mark use of deprecated or removed functions as warnings; check them against `include/sfpi_lib.h` of the pinned sfpi release (`tt_metal/sfpi-version`). For example, `sfpi::reinterpret` was removed; use `sfpi::as`.
- SFPU LReg pressure: Only 8 vector registers exist (LReg0–LReg7), minus any pinned by loop-invariant constants/LUTs: keep the max simultaneously-live vFloat/vInt/vUInt under that budget. Exceeding it spills to Dest or fails to compile and blocks loop unrolling; prefer inline Dest reads over many up-front const vFloats and reuse locals to shorten live ranges.
- Check that argument name passed to a function call is semantically same as the name of that argument in function definition.
  For example, passing is_fp32_dest_acc_en in place of a function argument called clear_fp32_mode is confusing and should be flagged.
- Check that code uses compile time checks wherever possible: suggest converting `if (param_check)` to `if constexpr (param_check)` when the condition is known at compile time, and flag code that uses `if` in some places and `if constexpr` in others for the same compile time variable.
- Check that hard-coded literals and calculated expressions passed as runtime or template arguments are followed by an inline comment naming the formal parameter, in the exact format argument /*parameter_name*/ with no spaces inside the comment.
  f(foo, bar) is OK, f(1 /*foo*/, 2 /*bar*/) is OK, foo<true /*set_a*/>(rows * cols /*num_elements*/) is OK. f(1, 2) is NOT OK.
  Literals are numbers, true, false and similar. The idea is to improve readability. Raise it as a low-priority nit, with one comment per file.
- Ensure no superfluous code is added in the pull request. If a variable/function/class/struct/etc is not used, flag it for removal.
- Ensure using namespace declarations are not present in h or hpp files to prevent global namespace pollution.
- If an LLK is changed or a new one is added, ensure that the appropriate test is also included in the pull request, or that an existing test is extended to cover new functionalities.
- When a fix is applied the fix may be relevant to different algorithms in the code for the same architecture and also for different architectures. If the fix is applicable for different algorithms suggest the author to create more issues for them. If the fix is applicable to the currently worked algorithm for different architectures, then ask the author to include the fix for the other architectures.
<!-- pinned-rules:end -->
