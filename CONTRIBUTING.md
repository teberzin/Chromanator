# Contributing to Chromanator

Thank you for helping. Chromanator is a measurement instrument, so the bar for
changes that touch numbers is higher than for changes to the interface.

## Reporting problems and asking for help

- **Bugs and wrong numbers:** open an issue with the *Bug report* template.
  Attach the run's `Data/manifest.json`: it records the version, settings,
  saliency backend and source encoding that produced the numbers.
- **Questions about using Chromanator in research:** open an issue with the
  *Question* template. There are no silly questions about methods.
- **Feature ideas:** open an issue with the *Feature request* template and
  describe the research question it serves.

## Development setup

```bash
git clone https://github.com/teberzin/Chromanator.git
cd Chromanator
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[gui,dev]"
chromanator weights download        # optional: U2Net and UNISAL weights
pytest
```

## Rules for changes

1. **Every change that can alter a measured value** (colour conversion,
   segmentation, weighting, aggregation) must:
   - add or update a test that pins the new behaviour,
   - bump the version in `src/chromanator/_version.py`,
   - add a `CHANGELOG.md` entry marked **[re-analyse]**.
2. Measurement settings that must match across groups are listed in
   `MEASUREMENT_KEYS` (`src/chromanator/core/config.py`). Do not add a setting
   that changes numbers without adding it there.
3. Keep the layers apart: `core/` measures, `saliency/` predicts attention,
   `analysis/` aggregates and tests, `gui/` only calls the other layers.
4. Run `ruff check src tests scripts` and `pytest` before opening a pull request.

## Pull requests

Open the pull request against `main`, describe what changes and why, and
state whether numbers change. CI runs the tests on Linux, Windows and macOS.

AI-assisted contributions are welcome. Say in the pull request which parts
an AI tool produced, and review and test them as you would your own code.

## Code of conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md).
