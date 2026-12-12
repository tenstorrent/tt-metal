# Commit

## Overview
Create a git commit with an appropriate commit message following the repo's `[Category] Subject` convention (see [PR categories](../../../CONTRIBUTING.md#pr-categories)).

## Steps
1. **Prepare changes**
   - Check what stages you got with `git status`
   - Stage proper changes with `git add`

2. **Write commit message**
   - Use the format `[Category] Subject`, e.g. `[Feature] Add new op`
   - Use imperative, present tense for subject
   - Include body if explanation needed
   - Reference issues in footer if applicable

3. **Address any issues surfaced by a precommit hook**
   - If clang format caused some files to change - re-add and commit again


**Categories** (pick exactly one; see [CONTRIBUTING.md](../../../CONTRIBUTING.md#pr-categories))
   - `[Feature]`: Implements new functionality
   - `[Performance]`: Only performance improves; no new functionality or bug fixes
   - `[Bug fix]`: Fixes an issue with existing functionality
   - `[Cleanup]`: Refactor, rename, restructure, or cosmetic change; no functional change
   - `[Test Only]`: Adds or modifies tests with no production code change

## Commit Template
- [ ] Changes are staged
- [ ] Commit message uses the `[Category] Subject` format
- [ ] No sensitive data in changes
