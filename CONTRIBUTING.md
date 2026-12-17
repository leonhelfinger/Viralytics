# Contributing to Viralytics

Thanks for helping improve the project. This guide covers the development
workflow, quality bar, and security expectations.

## Before you start

- Search existing issues and pull requests before opening a new one.
- For a substantial feature or behaviour change, open an issue first so the
  approach can be agreed before implementation.
- Follow the [Code of Conduct](CODE_OF_CONDUCT.md).
- Report security vulnerabilities privately as described in
  [SECURITY.md](SECURITY.md). Do not include exploit details or secrets in a
  public issue.

## Development setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
cp .env.example .env
```

`requirements-dev.txt` is the small, pinned unit-test and lint environment.
Install `requirements.txt` as well only when working on video/ML integrations
that need the full stack.

## Local checks

Run these before opening a pull request:

```bash
ruff check .
ruff format --check src utils tests scripts
OMP_NUM_THREADS=1 python -m pytest -m "not integration"
```

Format changed Python files with:

```bash
ruff format src utils tests scripts
```

Integration tests need the full ML dependencies plus local
`data/` artifacts:

```bash
python -m pytest -m integration
```

Tests or fixtures that need optional dependencies, network access, or private
artifacts must be marked `integration` and must not become required for the
unit-test job.

## Coding guidelines

- Follow PEP 8, Ruff, and the configured line length (100 characters).
- Use type hints on public functions and meaningful docstrings for new or
  substantially changed functions and classes.
- Prefer small functions with clear names and guard clauses over deeply nested
  control flow.
- Keep configuration environment-driven; never add organisation-specific
  defaults to source code. Add any new variable to `.env.example` and the README.
- Do not weaken validation, authentication, CORS, or video-path restrictions
  without tests and a documented threat-model justification.
- Preserve the feature-vector vocabulary and train-only normalisation semantics
  when refactoring training/inference code.

## Data, secrets, and notebooks

Never commit:

- API keys, service-account JSON files, cookies, tokens, or `.env` files
- raw datasets, private transcripts, or notebook outputs
- trained models or generated media unless their provenance and licence are
  explicitly cleared

Before committing notebook changes, clear outputs:

```bash
jupyter nbconvert --clear-output --inplace notebooks/*.ipynb
```

Run a secret scan (for example `gitleaks git .`) before opening a PR if you
touched notebooks, configuration, CI, or documentation. A leaked credential
must be revoked first; deleting the file is not sufficient.

## Commits and pull requests

Use focused commits. A descriptive type prefix is helpful:

```text
feat: add drift report persistence
fix: reject video paths outside the configured root
docs: document deployment settings
test: cover API request-size limits
chore: update pinned CI dependencies
```

Each pull request should:

- explain the problem, the change, and any behaviour changes
- link the relevant issue
- include tests for new behaviour and regression cases
- update documentation and `.env.example` when configuration changes
- make no unrelated formatting or refactoring changes in the same commit

## Review and release

Maintainers review for correctness, security, test coverage, and operational
impact. CI must pass before merge. Do not commit directly to `main`; use a
focused branch and a pull request.

By contributing, you agree that your contributions are licensed under the
project's [MIT License](LICENSE).
