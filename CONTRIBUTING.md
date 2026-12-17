# Contributing to RAMCheck

Thanks for helping improve the project. Small, focused changes are especially welcome.

## Before you start

1. Search the existing issues.
2. Open an issue for a large change so the idea can be discussed first.
3. Never include API keys, private model files, personal hardware identifiers, or benchmark data you do not have permission to share.

## Development setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check src tests
mypy src
```

On Windows, activate the environment with `.venv\\Scripts\\activate`.

## Pull requests

- Explain the problem and the change in plain language.
- Add or update tests when behavior changes.
- Keep platform-specific code isolated when possible.
- Label estimates as estimates and measured results as measured results.
- Update documentation for user-facing changes.

By contributing, you agree that your contribution may be distributed under the Apache 2.0 license.
