# FelipeMSD/arm-benefit-net: Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## v0.2.0 - 2026-12-18

Adds a Nextflow pipeline, built from the [nf-core](https://nf-co.re/) template, around the
v0.1.0 analysis. Published results are unchanged.

### `Added`

- Nextflow DSL2 pipeline at the repository root: `PREPARE_COHORT` → `COHORT_SUMMARY` →
  `BENCHMARK_FOLD` (one task per repeat × fold) → `EVALUATE` / `EXPLAIN` → `MULTIQC`.
- nf-schema validation of parameters and of the cohort samplesheet (`geo` or `tidy` input).
- Profiles `test` (synthetic 4-arm trial, minutes on a laptop), `test_full` (I-SPY2 from GEO)
  and `laptop` (resource caps).
- Container image `ghcr.io/felipemsd/arm-benefit-net`, built and published by GitHub Actions.
- nf-test tests for every module and the whole pipeline; CI for nf-test and nf-core lint.
- `armbenefit` command-line tool (one subcommand per pipeline step) and the
  `armbenefit.pipeline` package that both the scripts and the pipeline call.
- Lesson 11: from a Python analysis to an nf-core-style pipeline.

### `Changed`

- Analysis logic moved from the numbered scripts into `src/armbenefit/pipeline/`; the scripts
  are now thin wrappers. Verified to reproduce the v0.1.0 tables exactly.

## v0.1.0 - 2026-11-15

First public release: I-SPY2 benchmark and benefit analysis, IMvigor210 transfer, report and
PyTorch course. Archived at Zenodo, doi:10.5281/zenodo.24246596.
