# Contributing

Thanks for contributing to LiDMaS+.

## Scope

This public repository is CLI-first and open-source focused:

- core simulation/decoder engine
- reproducible workflows in `examples/`
- hardware integration adapters and replay tooling
- public documentation in `docs/`

Enterprise UI/API code is maintained in a separate private track.

## Development Setup

1. Build:

```bash
cmake -S . -B build
cmake --build build -j
```

2. Sanity checks:

```bash
./build/lidmas --help
./build/lidmas --selftest
./build/lidmas --smoke
```

3. Docs check (if docs changed):

```bash
./.venv_docs/bin/mkdocs build --strict
```

## Pull Requests

Please include:

- clear problem statement
- concise change summary
- reproducible validation steps
- expected vs observed behavior for bug fixes

Keep PRs scoped. Avoid unrelated refactors in the same change.

## Contributor license agreement

Before we merge your first contribution, we ask you to sign our [contributor license agreement](https://gist.github.com/DennisWayo/19e14c3d93b8b6aa661bece373b53c98). You keep your copyright. A comment on your pull request links to the page where you read and sign it with your GitHub account.

One signature covers both LiDMaS+ and SchroSIM. You sign again only if the text changes.

## Coding Guidance

- Follow existing patterns and naming in nearby code.
- Keep changes narrowly scoped to the requested behavior.
- Prefer deterministic and reproducible defaults for experiments.
- Update docs when flags, workflows, or output contracts change.

## Credit and papers

Every merged contribution is named in the release notes, unless you ask us not to.

Some work on LiDMaS+ leads to research papers, and contributors can take part. We follow the usual authorship criteria of the [ICMJE](https://www.icmje.org/recommendations/browse/roles-and-responsibilities/defining-the-role-of-authors-and-contributors.html), and we count research software as a contribution.

**Co-author.** You are a co-author if you do all four of these:

1. Make a substantial contribution to the research: its design, its data or analysis, or software that its results depend on.
2. Help write the paper, or review it critically.
3. Approve the final version.
4. Take responsibility, with the other authors, for the work being correct.

If you have done the first, we will invite you to do the other three.

**Acknowledgement.** Smaller contributions, such as a bug fix, a test or a documentation change, are thanked by name in the paper when they helped it. We ask for your permission first.

**Agree early.** If you would like your work to become part of a paper, say so in the issue before you start. We will write down there what the contribution is and what credit it would bring. The order of authors is agreed before submission.

A merged pull request does not make someone a co-author by itself. AI tools cannot be authors. If you used one, say in your pull request which tool, for what, and that you checked the result.

## Security

Do not disclose vulnerabilities publicly in issues before coordination.
See `SECURITY.md` for responsible disclosure guidance.
