# Contributing to promptsep

Thanks for your interest in improving promptsep! This is a small project and
contributions of all sizes are welcome — bug reports, new sound concepts, docs,
and code.

## Development setup

```bash
git clone https://github.com/fayevans/promptsep
cd promptsep
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## Checks

The same three checks run in CI. Please make sure they pass locally:

```bash
ruff check .          # lint
ruff format .         # format
mypy                  # type-check
pytest                # tests
```

`pre-commit` runs ruff and mypy on staged files automatically.

## Guidelines

- **Keep the core NumPy-only.** New required dependencies are unlikely to be
  accepted; put anything heavier behind an optional extra and a backend.
- **Add a test with every change.** The synthetic sources in `promptsep.synth`
  make it easy to write deterministic, dataset-free tests.
- **Public functions get type hints and a docstring.** Comments explain *why*,
  not *what*.
- **Small, focused commits.** One concern per commit; a readable history matters.

## Adding a sound concept

Most feature requests are really "promptsep does not know about *X*". Adding a
concept is usually a one-line change to `promptsep/data/lexicon.json` plus a
test — see [docs/lexicon.md](docs/lexicon.md).

## Reporting bugs

Open an issue with a minimal snippet, the query you used, and the sample rate.
The [bug report template](.github/ISSUE_TEMPLATE/bug_report.md) prompts for the
details that help most.

## Code of conduct

By participating you agree to abide by the
[Code of Conduct](CODE_OF_CONDUCT.md).
