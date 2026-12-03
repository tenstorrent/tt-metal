# Pinned Review Rules

Rules pinned by the LLK team directly from the dashboard. Unlike the rest of the
knowledge, these are **edited live** — added/removed from the PR-review board and
committed automatically — and the review treats them as the **highest-priority,
mandatory checks**: for every rule below, the reviewer must actively look for
violations in the PR and flag every instance it finds.

Each rule is a single `-` bullet between the markers below. The dashboard manages
this list; you can also hand-edit the file via the board's raw editor. Keep the
markers intact so the structured editor keeps working.

<!-- pinned-rules:start -->
- Ensure the added comments correctly reflect the code they are describing.
- Ensure the already existing comments correctly reflects the block they were previously describing
- Ensure function headers are always up to date when function behavior gets changed
- Check when it is possible to convert if (param_check) can be converted to if constexpr (param_check)
- For tt-llk/tests, look at single option parameters and suggest moving them to templates in py scripts
- Look for hard-coded parameters and suggest adding /* param_name */ - single comment per file
- Look for multiple instances of the same hard-coded parameter and suggest creating a single variable instead
- Look for unused variables, suggest erasing them
- Look for patterns which can be easily extracted into helper methods
- When a function is deprecated, search throughout changed files for eventual usages of such function and mark them
- Look for newly introduced function parameters passed by immediate value (hard-coded number). Such parameters should be followed by /* param_name */. If that's not the case, please leave a nit pick comment with low priority
- Look for newly introduced function parameters passed by immediate value (hard-coded number). If the same value is reused multiple times in a block, leave a comment with low priority to extract such a parameter in a variable instead.
- Look for tt-llk/tests/helpers/include/llk_lib_*wrappers.h If you identify the wrappers are exactly the same for all architectures, or some parameters are unused for all architectures, suggest deleting such wrappers/parameters of wrappers
- Prefer deleting unused API params when blast radius is LLK lib/API only
- Check that magic constants are not used in the changed code. All magic number values should be put behind descriptive constants following constant naming guideline and explaining what the number represents.
- When reviewing the code, take into consideration the conversation history and comments from other reviewers before posting your own. If someone already pointed at an issue you found, either disregard the remark or add a missing context in the thread that's related to that issue.
- Verify code claims like marking something "unused/dead code" against main, not just the diff tree.
- When reviewing SFPI kernels, mark use of deprecated functions as warnings. For example sfpi::reinterpret has been marked as deprecated which can be see in https://github.com/tenstorrent/sfpi/blob/main/include/sfpi_lib.h. There are a few other functions that are being deprecated and are still being actively added in new PRs. We'd like to avoid that.
- SFPU LReg pressure: Only 8 vector registers exist (LReg0–LReg7), minus any pinned by loop-invariant constants/LUTs: keep the max simultaneously-live vFloat/vInt/vUInt under that budget. Exceeding it spills to Dest or fails to compile and blocks loop unrolling; prefer inline Dest reads over many up-front const vFloats and reuse locals to shorten live ranges.
- Check that argument name passed to a function call is semantically same as the name of that argument in function definition.
  For example, passing is_fp32_dest_acc_en in place of a function argument called clear_fp32_mode is confusing and should be flagged.
- Check that generated code uses compile time checks wherever possible. For example, using if constexpr consistently, and not use if in some places and if constexpr in other places for the same compile time variable.
- Check functions are either not called with "magic" values or magic values are followed by a comment calling out the name of the function argument.
  f(foo, bar) is OK, f(1 /*foo*/, 2 /*bar*/) is OK. f(1, 2) is NOT OK.
  Magic values are numbers, true, false values and similar. The idea is to improve readability.
- For hard-coded literals or calculated expressions passed as runtime or template arguments, add an inline comment naming the corresponding formal parameter.
- Place the comment after the argument using the exact format argument /*parameter_name*/, with no spaces inside the comment. Example: foo<true /*set_a*/>(rows * cols /*num_elements*/);
- Ensure no superfluous code is added in the pull request. If a function/class/struct/etc is not used, flag it for removal.
- Ensure using namespace declarations are not present in h or hpp files to prevent global namespace pollution.
- If an LLK is changed or a new one is added, ensure that the appropriate test is also included in the pull request, or that an existing test is extended to cover new functionalities.
- When a fix is applied the fix may be relevant to different algorithms in the code for the same architecture and also for different architectures. If the fix is applicable for different algorithms suggest the author to create more issues for them. If the fix is applicable to the currently worked algorithm for different architectures, then ask the author to include the fix for the other architectures.
<!-- pinned-rules:end -->
