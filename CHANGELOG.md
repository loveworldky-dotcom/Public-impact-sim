# Changelog

All notable changes to `policy-impact-sim` are recorded here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Rules for entries (see `prompts/periodic-improvement.md`):

- Every release gets a dated section. Every periodic-improvement round gets
  an entry under `Unreleased` first, then a version number when released.
- The empirical baseline (3,091 cases, 이기영 2026 박사학위논문 제3장) is
  never silently changed: any correction to an empirical figure gets its own
  entry with the source of the correction.
- Illustrative scenario numbers may change between versions; empirical counts
  may not change without a cited source.

## [Unreleased]

## [0.2.1] - 2026-12-12

### Added

- Continuous integration (`.github/workflows/ci.yml`): the test suite and
  `ruff check` now run on Python 3.10, 3.11 and 3.12 for every push to `main`
  and every pull request. The README Tests badge is restored now that CI
  exists.
- `CHANGELOG.md` (this file) and a reusable periodic-improvement prompt
  (`prompts/periodic-improvement.md`) so the project can be improved one
  small, tested round at a time.

### Fixed

- The CLI tests no longer print the scenario list and error messages to the
  test runner's stdout/stderr; CLI output is now captured inside the tests.

## [0.2.0] - 2026-12-07

### Added

- Empirical 3,091-case acceptance baseline built on the full population of
  regulatory reform proposals that Korean local governments submitted to
  central ministries in 2019-2021 (이기영 2026 박사학위논문 제3장):
  acceptance 410 cases (13.26%), with acceptance by legal form — statute
  12.64%, decree or ministerial rule 13.68%, administrative rule 14.25%.
- `empirical_3091` scenario comparing the same reform pursued through the
  three legal routes, priced with the observed acceptance rates.
- The dissertation's logistic estimates (`logit_effects`, `joint_tests`,
  `model_fit`) embedded beside the priors in `empirical_priors.py`.
- `policy-impact-sim --empirical-baseline` prints the baseline table.
- Tests grew from 38 to 66, covering the baseline's internal arithmetic and
  the empirical preset's behaviour.

## [0.1.0] - 2026-12-06

### Added

- Initial public release: Monte Carlo policy and regulatory impact simulator
  (standard library only), with four stakeholder groups, paired comparison
  against the status quo, compliance / administrative-burden / conflict-risk
  tracking, standalone offline HTML reports and JSON output.
- Three illustrative scenarios: local business regulation reform, regulatory
  sandbox pilot, digital platform penalty and co-regulation.
- 38 automated tests (distribution sampling, model validation, simulation,
  reports).
