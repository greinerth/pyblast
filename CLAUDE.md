# CLAUDE.md

Guidance for Claude Code when working in this repository. The sections below are
also rendered in the Sphinx docs (`docs/agent_workflow.md`), so keep them free
of relative links.

<!-- DOCS-START -->

## Scope

These rules apply to every task that takes more than one self-contained change
(new features, refactors, bug hunts, experiment pipelines, documentation
overhauls). Trivial edits such as a typo or a one-line fix may be done directly.
If it is unclear whether a task is trivial, treat it as non-trivial.

## 1. Clarify before acting

- If the intent, the expected result, or the acceptance criteria are unclear,
  ask the user (`AskUserQuestion`) instead of guessing.
- Subagents cannot ask the user. If a subagent runs into an ambiguity, it must
  stop and report it back. The main session then asks the user.

## 2. Break the task into atomic subtasks

- Split the task into subtasks that each have one goal, a bounded set of files,
  and a checkable acceptance criterion, such as a test that passes or a function
  that returns X for input Y.
- Write the acceptance criterion down before starting the subtask. The reviewer
  checks the work against it.
- Several tiny mechanical changes to a small, closely related set of files, such
  as a rename in a module and its tests, count as one subtask with one combined
  acceptance criterion. Do not split them into separate subagents and reviews.
- Order subtasks by dependency. Run independent subtasks in parallel.

## 3. One subagent per subtask, with minimal context

- Spawn a fresh subagent for each subtask. Give it only what it needs: the goal,
  the acceptance criterion, the relevant file paths, and any constraints. Leave
  out unrelated history.
- Pick the model and effort to fit the subtask:

| Subtask kind                                                                                                          | Model                  | Effort          |
| --------------------------------------------------------------------------------------------------------------------- | ---------------------- | --------------- |
| Mechanical: renames, formatting, moving code, running commands and summarising output, lookups                        | `haiku`                | `low`           |
| Well-specified implementation, tests, or docs within one module                                                       | `sonnet`               | `medium`        |
| Algorithmically or numerically subtle work (optimisation, SOCP, B-splines, dynamics), cross-module changes, debugging | `opus`                 | `high`          |
| Review (see below)                                                                                                    | most capable available | `high` or above |

- When in doubt, pick the next stronger model rather than the weaker one.

## 4. Independent, critical review after every subtask

- After each subtask, spawn a **new** reviewer subagent. Do not fork the current
  session, and do not reuse the implementer.
- Use the most capable model available, never a weaker one than the implementer
  used, at effort `high` or above.
- The reviewer gets no context from the implementation. Its brief contains only:
  - the subtask goal and the acceptance criterion as written before
    implementation,
  - how to see the change (for example `git diff` or the list of changed files).

  Do not pass on the implementer's summary, reasoning, or an expected verdict.

- The reviewer must be critical. It checks correctness, numerical robustness,
  edge cases, test coverage, and consistency with the surrounding code. It
  reports each finding with `file:line` and a concrete failure scenario, and
  ends with a pass or fail verdict.

## 5. Fix loop

- If the reviewer reports findings, spawn new subagents to fix them, chosen by
  the same rules as in section 3. Then spawn a new reviewer, again without
  context.
- If a subtask still fails review after two fix rounds, stop and ask the user
  how to proceed.

## 6. Deferred work goes into GitHub issues

- Anything that is found but should be solved later (out-of-scope bugs,
  follow-ups, TODOs) is filed as an issue on the remote repository. It is never
  left as a silent TODO.
- Each issue must make sense on its own: what the problem is, where it is
  (`file:line`), why it was deferred, and a suggested next step.
- List the created issues (number and title) in the final summary to the user.

## 7. Use `gh` for all GitHub interaction

Use the `gh` CLI for everything that touches GitHub, for example:

- issues: `gh issue create --title "..." --body "..."`, `gh issue list`,
  `gh issue view <n>`
- pull requests: `gh pr create`, `gh pr view`, `gh pr checks`
- CI: `gh run list`, `gh run view <id> --log-failed`

## 8. Token economy

- Search before reading. Locate code with Grep or Glob, then read only the
  relevant line ranges of large files. Do not re-read files that have not
  changed.
- Start Claude Code sessions at the repository root. Claude Code loads
  `.claude/settings.json` only from the directory a session starts in, so the
  block list below does not apply to sessions started in a subdirectory.
- Do not read generated data, figures, or build output into the context.
  `.claude/settings.json` blocks reading and editing these paths:
  - the folders `results/`, `images/`, `trajectory_images/` and `docs/_build/`
    in the repository root,
  - `results/` and `images/` folders and `*.svg`, `*.pdf` and `*.png` files
    anywhere under `experiments/`,
  - `*.svg`, `*.pdf`, `*.png`, `*.aux`, `*.dvi` and `*.log` files in the
    repository root.
- Do not try to read these files another way, for example with `cat`. Running
  project scripts that use them, such as plotting or table generation, is fine,
  as long as their output is kept short. If the contents of such a file are
  needed, or one of them has to be edited, ask the user. Subagents stop and
  report instead (see section 1).
- Keep command output short: filter it with `tail` or `grep`, and use quiet
  flags where the tool has them.
- Subagents report briefly: the result, findings with `file:line`, and open
  questions. Reviewers also give the failure scenario and verdict required by
  section 4. They do not paste file contents.
