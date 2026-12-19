# INDIA-AMR-2050

Research software repository for a genomic antimicrobial resistance study of *Escherichia coli* and *Klebsiella pneumoniae* in India, including historical indicator associations and conditional projections to 2050.

This is a code-only distribution of the project's Python analysis scripts and supporting documentation. The figure directories contain scripts for generating figures, not rendered manuscript figures. The repository is not a standalone reproduction package.

## Script locations

| Directory | Contents |
|---|---|
| [04_historical_prevalence/](04_historical_prevalence/) | Historical ARG prevalence audit and visualization |
| [05_statistical_analysis/](05_statistical_analysis/) | Historical associations between indicators and ARG prevalence |
| [06_forecasting_2050/](06_forecasting_2050/) | Indicator extrapolation and conditional ARG forecasts through 2050 |
| [07_validation/](07_validation/) | Validation, sensitivity analyses, indicator clustering and principal component analysis |
| [08_main_figures/](08_main_figures/) | Python scripts for main figures |
| [09_supplementary_figures/](09_supplementary_figures/) | Python scripts for supplementary figures, forecast summaries and networks |

## Running the scripts

See the [workflow outline](docs/WORKFLOW.md), [script audit](docs/SCRIPT_AUDIT.md) and [data notes](data/README.md). The input data and a verified software environment are not bundled. Some scripts expect project-specific files and local Windows paths; configure those paths for your own copy of the inputs. The dependency list in `requirements.in` is provisional. End-to-end reproduction from raw inputs has not been verified.

## Interpretation

Genomic ARG carriage is not equivalent to phenotypic resistance. Conditional mathematical projections are not causal estimates or independently validated forecasts of national clinical resistance.

## Attribution

The forecasting approach draws on the methodological framework described in [Baker et al., Nature Communications (2026)](https://doi.org/10.1038/s41467-026-78346-7) and the associated [SalmonellaChina repository](https://github.com/tan0101/SalmonellaChina). Upstream code provenance and licence compatibility remain to be reviewed.
