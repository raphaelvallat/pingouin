<!--
Thank you for contributing to Pingouin! Please read the contributing guidelines first:
https://pingouin-stats.org/build/html/contributing.html

Every PR must state its user impact (P1 or P2), in the title and below. Please do not open PRs
for P3 changes (rare edge cases, clearer error messages, modest speed-ups) or P4 changes (refactors,
type hints, style, test-only changes): they will be closed without review.

You don't need to open an issue first, especially for a straightforward bug fix. Issues are most
useful to plan a large refactor or a new feature.

If you used an AI tool, please also follow the guidelines for AI-assisted pull requests:
https://github.com/raphaelvallat/pingouin/issues/558
PRs that don't follow these guidelines may be closed without review.
-->

## Summary

<!-- A short paragraph, written by you (not by an AI), explaining in plain English what this PR does and why. -->

<!-- If there is a related issue: "Closes #123" -->

<!-- If fixing a bug: add the exact code to reproduce the bug, and show the output before and after the fix. -->

## Impact

<!-- Pick one and justify it in one or two sentences. See "Assessing the impact of your change" in the contributing guidelines.
P1: critical (wrong statistic/p-value or crash for most users, broken install, incompatibility with a new NumPy/SciPy/pandas/statsmodels release)
P2: important (bug in a less common but legitimate option, well-established new test validated against R/SPSS/Matlab/JASP, misleading docs, benchmarked speed-up)
P3 (minor) and P4 (negligible): do not submit, unless the change is a natural part of a P1 or P2 PR touching the same code -->

**Rating:** P

**Why:**

## AI assistance

<!-- If you used an AI tool, report the exact model and its effort level (e.g. "Claude Opus 5.5 xhigh via Claude Code"). Otherwise, write "None". -->

**Model and effort level:**

<!-- Post a summary of the AI review (e.g. `/review` in Claude Code) as a comment on this PR: what it found, what you fixed, and anything you chose not to fix and why. -->

## Checklist

- [ ] The impact rating (P1 or P2) is stated in the title and justified above
- [ ] The branch is up to date with `main`, and I checked open PRs for conflicts
- [ ] The PR is small and focused, or stacked
- [ ] The description starts with my own summary
- [ ] Only necessary tests were added, and all tests pass
- [ ] The documentation is updated
- [ ] The changelog was **not** updated (the maintainer updates it once before each release)

If AI-assisted:

- [ ] The exact model and its effort level are reported
- [ ] An AI review was run, the issues were fixed, and a summary was posted
- [ ] `/simplify` was run (preferred, Claude Code)
