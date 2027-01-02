# 📘 Rules of Engagement: Changing LLKs

`tt-llk` lives in the `tt-metal` repository at `tt_metal/tt-llk/`. An LLK change and the `tt-metal` code it affects go in **one pull request**; there is no submodule pointer to update and no separate uplift.

## 🔒 Breaking Changes

A breaking change is any change that:

- Removes or alters public APIs, interfaces, or headers.
- Changes existing behavior in a non-backward-compatible way.
- Adds new build/runtime dependencies.
- Modifies file structure or exported symbols that code outside `tt_metal/tt-llk/` relies on.

**Prefer backward compatibility** when possible. Breaking changes are acceptable when they are coordinated:

1. **Localize the impact**
   - Favor additive over destructive changes.
   - If a destructive change is necessary, introduce it in a way that requires minimal modifications to the existing code. If larger or additional destructive changes are needed, split them into separate pull requests.

2. **Communicate early**
   - Tell the owners of the affected code what will break, why the change is needed, and when.
   - Allow time for feedback before implementing the change.

3. **Adapt `tt-metal` in the same pull request**
   - Update the layers that use the changed LLK: the LLK API, the Compute API, and TTNN operations that include LLK headers directly. The checklist is in [metal-integration.md](.claude/references/metal-integration.md).

4. **Test before merging**
   - The PR and merge gates run automatically. For a breaking change, also run the workflows that cover the affected code on your branch:
     - [Sanity tests](https://github.com/tenstorrent/tt-metal/actions/workflows/sanity-tests.yaml)
     - [L2 nightly tests](https://github.com/tenstorrent/tt-metal/actions/workflows/tt-metal-l2-nightly.yaml)
     - [Device perf tests](https://github.com/tenstorrent/tt-metal/actions/workflows/perf-device-models.yaml)
   - If your change affects TTNN operations, maintainers might require additional checks.
   - Merge only when all checks pass and the owners of the affected code have approved.

---

# 🛠️ Development Standards

`tt-llk` follows standard development practices for code quality and consistency.

## 🤝 Code of Conduct

This project and everyone participating in it is expected to adhere to our [Code of Conduct](CODE_OF_CONDUCT.md). Please read it to understand the standards of behavior we expect from all contributors and community members.

## Code Formatting and Style

This project has adopted C++ formatting and style as defined in `.clang-format`.
There are additional requirements such as license headers.

## Pre-commit Hook Integration for Formatting and Linting

As part of maintaining consistent code formatting across the project, we have integrated the [pre-commit](https://pre-commit.com/) framework into our workflow. The pre-commit hooks will help automatically check and format code before commits are made, ensuring that we adhere to the project's coding standards.

### What is Pre-commit?

Pre-commit is a framework for managing and maintaining multi-language pre-commit hooks. It helps catch common issues early by running a set of hooks before code is committed, automating tasks like:

- Formatting code (e.g., fixing trailing whitespace, enforcing end-of-file newlines)
- Running linters (e.g., `clang-format`, `black`, `pylint`)
- Fixing common spelling mistakes.
- Checking for merge conflicts or other common issues.

For more details on pre-commit, you can visit the [official documentation](https://pre-commit.com/).

### How to Set Up Pre-commit Locally

Pre-commit hooks are **automatically installed** when you run the testing environment setup:

```bash
cd tests
./setup_testing_env.sh
```

This script will install pre-commit and configure the git hooks for you.

#### Manual Setup (Alternative)

If you prefer to set up pre-commit manually or need to reinstall it, follow these steps:

1. **Install Pre-commit**:
   Ensure you have Python installed, then run:

   ```bash
   pip install pre-commit
   ```

   *Note:* pre-commit is already installed if you are using the Python virtual environment.
2. **Install the Git Hook Scripts**:
   In your local repository, run the following command to install the pre-commit hooks:

   ```bash
   pre-commit install
   ```

   This command will configure your local Git to run the defined hooks automatically before each commit.

3. **Commit Your Code**:
   When you run `git commit`, the pre-commit hooks will automatically execute. If any issues are found, the commit will be aborted, and you will see a message indicating what needs to be fixed. Simply correct the issues and re-commit.

   If a hook makes changes to your files (e.g., auto-formatting), you will need to `git add` the modified files before committing again.

4. **Run Pre-commit Hooks Manually (optional)**:
   You can also run the hooks manually against all files at any time with:

   ```bash
   pre-commit run --all-files
   ```

### `clangd` setup for IDE Integration

`tt-llk` headers are indexed directly alongside the rest of `tt-metal` (across Wormhole, Blackhole, and Quasar) via the root `clangd` CMake workflow. From the `tt-metal` repository root, run:

```bash
cmake --workflow --preset clangd
```

This configures the project with `compile_commands.json` export enabled, generates build-time headers, and symlinks `compile_commands.json` to the repository root. After running it, reload/restart `clangd` in your editor if it was already open.

### Spell Checking with `codespell`

We use `codespell` to automatically fix common spelling errors in our codebase and documentation. It runs on every commit and also checks commit messages for typos.

Use US English spelling (for example behavior, color, initialize, artifact) in documentation, comments and identifiers.

If `codespell` reports a false positive (a word that is correctly spelled but not in its dictionary), you can add it to our project's ignore list.

**How to Add a Word to the Ignore List:**

1. **Add the word**: The ignore list is located in the `.codespellignore` file in the root of the repository. Add the word you want to ignore to a new line in the file.

2. **Commit the change**: Commit the updated `.codespellignore` file along with your other changes.

### Ignoring formatting commits in git blame

In order to ignore specific commits from git blame, we need to configure git to use an ignore file when executing the git blame command.

```bash
# Set the blame.ignoreRevsFile configuration in your local git config
git config blame.ignoreRevsFile .git-blame-ignore-revs
```

This command tells git to reference the specified file for commits to ignore when you run git blame. This configuration can also be set globally or system-wide by using `--global` or `--system`.
Once you've configured git blame with the ignore-revs file, you can run git blame as you normally would:

```bash
git blame <file>
```

With the configuration set, `git blame` will skip over the commits listed in the `.git-blame-ignore-revs` file, giving you a clearer picture of who made meaningful changes to the file.
