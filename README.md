# INDIA-AMR-2050

Research software repository for a genomic antimicrobial resistance study of *Escherichia coli* and *Klebsiella pneumoniae* in India, including historical indicator associations and conditional projections to 2050.

**Repository status: preparation.** The documentation and directory scaffold are present. The original analysis scripts, exact software environment, and approved source data have not yet been imported or independently reproduced. This repository does not yet constitute a complete reproducibility release.

## Organisation

| Directory | Purpose |
|---|---|
| [scripts/](scripts/README.md) | Reviewed analysis scripts, organised by analytical stage |
| [config/](config/README.md) | Local paths and verified analysis settings |
| [docs/](docs/WORKFLOW.md) | Execution order, provenance and release checklist |
| [data/](data/README.md) | Data availability and approved input manifests |
| [tests/](tests/README.md) | Reconciliation and reproducibility checks |

## Getting started

Clone this repository and review [the workflow](docs/WORKFLOW.md) and [the release checklist](docs/RELEASE_CHECKLIST.md). The dependency list in `requirements.in` is provisional; an exact environment snapshot and verified execution commands will be added after reviewing the original pipeline.

## Interpretation

Genomic ARG carriage is not equivalent to phenotypic resistance. Conditional mathematical projections are not causal estimates or independently validated forecasts of national clinical resistance.

## Attribution

The forecasting approach draws on the methodological framework described in [Baker et al., Nature Communications (2026)](https://doi.org/10.1038/s41467-026-78346-7) and the associated [SalmonellaChina repository](https://github.com/tan0101/SalmonellaChina). Exact upstream code provenance and licence compatibility must be reviewed before distributing adapted analysis scripts.

## Data and licensing

No unpublished results or raw data are included in this initial scaffold. See [data availability](data/README.md). A software licence and formal citation metadata will be added following author and upstream licence review.
