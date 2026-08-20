# Contributing

Changes should preserve explicit SI units, deterministic outputs, and the
separation between implemented physics and validation context.

1. Create a branch and install with `python -m pip install -e '.[dev]'`.
2. Add or update a focused test for every numerical or data-contract change.
3. Run `python -m pytest` and `ruff check .`.
4. Record changed formulas, defaults, or conventions in `CHANGELOG.md` and the
   relevant document under `docs/`.
5. Do not describe a screening approximation as validated physics. New
   empirical factors must be named, exposed as configuration, and justified.

Numerical changes should report grid/time-step sensitivity and compare both
waveform quantities and PLdB, because a similar peak pressure does not imply a
similar perceived level.
