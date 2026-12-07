import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from joblib import Parallel, delayed
from statsmodels.stats.multitest import multipletests

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(r"D:\India AMR")

FINAL = ROOT / "INDIA_AMR_FINAL_MANUSCRIPT"

STATS = FINAL / "06_STATISTICAL_RESULTS"

FORECAST = STATS / "FORECAST_2050"

PCA = STATS / "INDICATOR_CLUSTER_PCA"

OUT = FORECAST / "SENSITIVITY_ANALYSIS"

QC = FINAL / "10_QC_AND_LIMITATIONS"

SCRIPTS = FINAL / "07_PYTHON_SCRIPTS"

for folder in [OUT, QC, SCRIPTS]:
    folder.mkdir(parents=True, exist_ok=True)

THREADS = 16

N_PERM = 5000

SEED = 2026

SPECIES = ["ECO", "KPN"]

KEYS = [
    "Pathogen",
    "ARG",
    "Predictor"
]

# Reference paper does not specify a numerical
# cumulative variance cutoff.
#
# Main descriptive analysis: 80%.
# Sensitivity analyses: 70% and 90%.

PCA_THRESHOLDS = [0.70, 0.80, 0.90]

# =========================================================
# COMMON FUNCTIONS
# =========================================================

def read(path):

    assert path.is_file(), (
        f"Missing required file: {path}"
    )

    return pd.read_csv(
        path,
        sep="\t",
        low_memory=False
    )


def save(frame, name):

    frame.to_csv(
        OUT / name,
        sep="\t",
        index=False,
        na_rep="NA",
        encoding="utf-8"
    )

    print("SAVED:", name)


def agreement_status(values):

    values = set(values)

    if values == {"Increasing"}:
        return "Consistently increasing"

    if values == {"Decreasing"}:
        return "Consistently decreasing"

    if values == {"Unchanged"}:
        return "Consistently unchanged"

    if not values:
        return "No forecast"

    return "Mixed direction"


def add_fdr(frame, columns):

    frame = frame.copy()

    for column in columns:

        output = column.replace(
            "_P", "_FDR"
        )

        frame[output] = np.nan

        for species, group in frame.groupby(
            "Pathogen"
        ):

            valid = group[column].notna()

            if valid.any():

                ix = group.index[valid]

                frame.loc[ix, output] = (
                    multipletests(
                        frame.loc[ix, column],
                        method="fdr_bh"
                    )[1]
                )

    return frame


# =========================================================
# 1. ARG-LEVEL SUMMARY
# =========================================================

def summarize_arg(frame, prefix):

    records = []

    for (species, gene), group in frame.groupby([
        "Pathogen", "ARG"
    ]):

        records.append({

            "Pathogen": species,

            "ARG": gene,

            f"{prefix}_pairs": len(group),

            f"{prefix}_indicators":
                group.Predictor.nunique(),

            f"{prefix}_domains":
                group.Domain.nunique(),

            f"{prefix}_clusters":
                group.Cluster.nunique(),

            f"{prefix}_increasing":
                group.Direction.eq(
                    "Increasing"
                ).sum(),

            f"{prefix}_decreasing":
                group.Direction.eq(
                    "Decreasing"
                ).sum(),

            f"{prefix}_unchanged":
                group.Direction.eq(
                    "Unchanged"
                ).sum(),

            f"{prefix}_direction":
                agreement_status(
                    group.Direction
                ),

            f"{prefix}_forecast_period_direction":
                agreement_status(
                    group.Forecast_period_mean_direction
                ),

            f"{prefix}_minimum_2050":
                group.Forecast_2050.min(),

            f"{prefix}_maximum_2050":
                group.Forecast_2050.max(),

            f"{prefix}_high_ARG_clipping_pairs":
                group.High_ARG_clipping.sum(),

            f"{prefix}_high_indicator_clipping_pairs":
                group.High_indicator_clipping.sum()

        })

    return pd.DataFrame(records)


def select_representative(frame):

    # Same criterion as the preliminary cluster
    # analysis: highest absolute raw Pearson r.
    #
    # Alphabetical predictor name resolves ties.

    selected = frame.copy()

    selected["Absolute_raw_Pearson_R"] = (
        selected.Raw_Pearson_R.abs()
    )

    selected = selected.sort_values(

        [
            "Pathogen",
            "ARG",
            "Cluster",
            "Absolute_raw_Pearson_R",
            "Predictor"
        ],

        ascending=[
            True,
            True,
            True,
            False,
            True
        ]

    ).drop_duplicates([

        "Pathogen",
        "ARG",
        "Cluster"

    ])

    return selected


# =========================================================
# 2. PCA COMPONENT SPECIFICITY
#
# Squared loadings measure component contributions.
#
# Fraction captured:
# sum of squared loadings of ARG-associated indicators
# divided by the total squared loadings of that PC.
#
# Specificity:
# component fraction / sum of fractions across retained PCs.
#
# Permutations shuffle ARG labels across association
# records separately within each bacterial species.
#
# Each ARG's association count is preserved.
# =========================================================

def pca_permutation_analysis(
    species,
    edges,
    loadings,
    variance,
    threshold,
    seed
):

    rng = np.random.default_rng(seed)

    cumulative = (
        variance.Cumulative_variance_percent
        .to_numpy(dtype=float)
    )

    n_components = int(
        np.searchsorted(
            cumulative,
            threshold*100
        )+1
    )

    n_components = min(
        n_components,
        len(variance)
    )

    component_names = (
        variance.Component
        .iloc[:n_components]
        .tolist()
    )

    loading_matrix = (
        loadings[component_names]
        .to_numpy(dtype=float)
    )

    squared = loading_matrix**2

    denominators = squared.sum(axis=0)

    assert (denominators > 0).all()

    normalized = (
        squared / denominators
    )

    contribution = pd.DataFrame(

        normalized,

        index=loadings.index,

        columns=component_names

    )

    valid = edges.loc[
        edges.Predictor.isin(
            loadings.index
        )
    ].copy()

    if valid.empty:

        return (
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame()
        )

    genes = sorted(
        valid.ARG.unique()
    )

    gene_index = {
        g: i
        for i, g in enumerate(genes)
    }

    encoded = valid.ARG.map(
        gene_index
    ).to_numpy(dtype=int)

    weights = contribution.loc[
        valid.Predictor
    ].to_numpy(dtype=float)

    n_genes = len(genes)

    def calculate_profiles(labels):

        result = np.zeros(
            (n_genes, n_components),
            dtype=float
        )

        np.add.at(
            result,
            labels,
            weights
        )

        totals = result.sum(
            axis=1,
            keepdims=True
        )

        profiles = np.divide(

            result,

            totals,

            out=np.zeros_like(result),

            where=totals > 0

        )

        return result, profiles

    observed, profiles = calculate_profiles(
        encoded
    )

    maximum_specificity = profiles.max(
        axis=1
    )

    # Permutation exceedance counts.

    fraction_exceedances = np.zeros_like(
        observed,
        dtype=np.int64
    )

    profile_exceedances = np.zeros_like(
        profiles,
        dtype=np.int64
    )

    maximum_exceedances = np.zeros(
        n_genes,
        dtype=np.int64
    )

    for i in range(N_PERM):

        shuffled = rng.permutation(
            encoded
        )

        null_fraction, null_profile = (
            calculate_profiles(shuffled)
        )

        fraction_exceedances += (

            null_fraction >= observed-1e-12

        )

        profile_exceedances += (

            null_profile >= profiles-1e-12

        )

        maximum_exceedances += (

            null_profile.max(axis=1)

            >= maximum_specificity-1e-12

        )

    # Add-one correction avoids reporting
    # zero Monte Carlo permutation p-values.

    fraction_p = (

        fraction_exceedances+1

    )/(N_PERM+1)

    profile_p = (

        profile_exceedances+1

    )/(N_PERM+1)

    maximum_p = (

        maximum_exceedances+1

    )/(N_PERM+1)

    component_records = []

    gene_records = []

    for i, gene in enumerate(genes):

        original = edges.loc[
            edges.ARG.eq(gene)
        ]

        included = valid.loc[
            valid.ARG.eq(gene)
        ]

        strongest = int(
            np.argmax(profiles[i])
        )

        for j, component in enumerate(
            component_names
        ):

            component_records.append({

                "Pathogen": species,

                "ARG": gene,

                "Variance_threshold": threshold,

                "Retained_components": n_components,

                "Component": component,

                "Forecastable_indicators":
                    original.Predictor.nunique(),

                "PCA_mapped_indicators":
                    included.Predictor.nunique(),

                "Component_fraction_captured":
                    observed[i, j],

                "Relative_component_specificity":
                    profiles[i, j],

                "Component_fraction_P":
                    fraction_p[i, j],

                "Component_specificity_P":
                    profile_p[i, j]

            })

        gene_records.append({

            "Pathogen": species,

            "ARG": gene,

            "Variance_threshold": threshold,

            "Retained_components": n_components,

            "Cumulative_variance_percent":
                cumulative[n_components-1],

            "Forecastable_indicators":
                original.Predictor.nunique(),

            "PCA_mapped_indicators":
                included.Predictor.nunique(),

            "Unmapped_indicators":
                original.Predictor.nunique()
                - included.Predictor.nunique(),

            "Dominant_component":
                component_names[strongest],

            "Maximum_component_specificity":
                maximum_specificity[i],

            "Maximum_specificity_P":
                maximum_p[i],

            "Permutations": N_PERM

        })

    summary = pd.DataFrame([{

        "Pathogen": species,

        "Variance_threshold": threshold,

        "Retained_components": n_components,

        "Explained_variance_percent":
            cumulative[n_components-1],

        "Forecastable_ARGs":
            edges.ARG.nunique(),

        "PCA_mapped_ARGs":
            len(genes),

        "Forecasted_relationships":
            len(edges),

        "PCA_mapped_relationships":
            len(valid),

        "Unmapped_relationships":
            len(edges)-len(valid)

    }])

    return (

        pd.DataFrame(component_records),

        pd.DataFrame(gene_records),

        summary

    )


# =========================================================
# MAIN ANALYSIS
# =========================================================

def main():

    print("="*90)

    print("FINAL REFERENCE FORECAST SENSITIVITY ANALYSIS")

    print("="*90)

    all_associations = read(

        STATS /

        "06_Unique_significant_ARG_indicator_pairs.tsv"

    )

    endpoints = read(

        FORECAST /

        "15_ARG_forecast_endpoints.tsv"

    )

    clusters = read(

        PCA /

        "06_Indicator_cluster_memberships.tsv"

    )

    loadings = read(

        PCA /

        "11_PCA_all_component_loadings.tsv"

    ).set_index("Predictor")

    variance = read(

        PCA /

        "10_PCA_explained_variance.tsv"

    )

    diagnostics = read(

        PCA /

        "14_PCA_matrix_diagnostics.tsv"

    )

    assert len(all_associations) == 452

    assert len(endpoints) == 396

    assert len(clusters) == 67

    assert clusters.Predictor.is_unique

    assert loadings.index.is_unique

    assert not endpoints.duplicated(KEYS).any()

    assert not all_associations.duplicated(KEYS).any()

    assert np.isfinite(
        loadings.to_numpy(dtype=float)
    ).all()

    assert endpoints.groupby(
        "Pathogen"
    ).size().to_dict() == {

        "ECO": 238,

        "KPN": 158

    }

    assert endpoints.groupby(
        "Pathogen"
    ).ARG.nunique().to_dict() == {

        "ECO": 50,

        "KPN": 27

    }

    print("\nINPUT DATA VERIFIED")

    print("Original associations: 452")

    print("Forecasted associations: 396")

    print("Forecasted species-specific ARGs: 77")

    print("Indicator clusters:", clusters.Cluster.nunique())

    print("PCA indicators:", len(loadings))

    print("CPU workers:", THREADS)

    print("\nPCA MATRIX DIAGNOSTICS")

    print(
        diagnostics.to_string(index=False)
    )

    # =====================================================
    # 3. ASSIGN CLUSTER MEMBERSHIPS
    # =====================================================

    all_tagged = all_associations.merge(

        clusters[[

            "Predictor",

            "Cluster",

            "Cluster_size"

        ]],

        on="Predictor",

        how="left",

        validate="many_to_one"

    )

    tagged = endpoints.merge(

        clusters[[

            "Predictor",

            "Cluster",

            "Cluster_size"

        ]],

        on="Predictor",

        how="left",

        validate="many_to_one"

    )

    assert len(tagged) == 396

    assert tagged.Cluster.notna().all()

    assert all_tagged.Cluster.notna().all()

    save(

        tagged,

        "01_All_forecasts_with_indicator_clusters.tsv"

    )

    # =====================================================
    # 4. DOMAIN AND CLUSTER BREADTH
    # =====================================================

    full = summarize_arg(

        tagged,

        "Full"

    )

    full["Multiple_indicator_domains"] = (

        full.Full_domains.gt(1)

    )

    full["Multiple_indicator_clusters"] = (

        full.Full_clusters.gt(1)

    )

    full["Single_indicator_forecast"] = (

        full.Full_indicators.eq(1)

    )

    assert len(full) == 77

    save(

        full,

        "02_ARG_forecast_domain_and_cluster_breadth.tsv"

    )

    breadth_summary = full.groupby(

        "Pathogen"

    ).agg(

        Forecastable_ARGs=("ARG", "size"),

        Multiple_domains=(
            "Multiple_indicator_domains", "sum"
        ),

        Multiple_clusters=(
            "Multiple_indicator_clusters", "sum"
        ),

        Single_indicator_forecasts=(
            "Single_indicator_forecast", "sum"
        ),

        Median_domains=(
            "Full_domains", "median"
        ),

        Median_clusters=(
            "Full_clusters", "median"
        )

    ).reset_index()

    save(

        breadth_summary,

        "03_Domain_and_cluster_breadth_summary.tsv"

    )

    # =====================================================
    # 5. PRIMARY REPRESENTATIVE-INDICATOR ANALYSIS
    #
    # Choose one representative among all significant
    # associations BEFORE forecast eligibility.
    #
    # If the representative failed indicator forecasting,
    # the corresponding cluster remains unavailable.
    # =====================================================

    preselected = select_representative(
        all_tagged
    )

    save(

        preselected,

        "04_Representative_indicators_before_forecasting.tsv"

    )

    primary = tagged.merge(

        preselected[KEYS],

        on=KEYS,

        how="inner",

        validate="one_to_one"

    )

    save(

        primary,

        "05_Representative_indicator_forecasts.tsv"

    )

    assert not primary.duplicated([

        "Pathogen",

        "ARG",

        "Cluster"

    ]).any()

    primary_summary = summarize_arg(

        primary,

        "Representative"

    )

    comparison = full.merge(

        primary_summary,

        on=["Pathogen", "ARG"],

        how="left",

        validate="one_to_one"

    )

    count_columns = [

        c for c in comparison.columns

        if c.startswith("Representative_")

        and c.endswith((

            "_pairs",

            "_indicators",

            "_domains",

            "_clusters",

            "_increasing",

            "_decreasing",

            "_unchanged"

        ))

    ]

    comparison[count_columns] = (

        comparison[count_columns]

        .fillna(0)

        .astype(int)

    )

    for column in [

        "Representative_direction",

        "Representative_forecast_period_direction"

    ]:

        comparison[column] = (

            comparison[column]

            .fillna("No forecast")

        )

    comparison["ARG_retained"] = (

        comparison.Representative_pairs.gt(0)

    )

    comparison["Direction_agrees"] = (

        comparison.ARG_retained

        & comparison.Full_direction.eq(

            comparison.Representative_direction

        )

    )

    comparison["Forecast_period_direction_agrees"] = (

        comparison.ARG_retained

        & comparison.Full_forecast_period_direction.eq(

            comparison.Representative_forecast_period_direction

        )

    )

    comparison["Consistent_increase_retained"] = (

        comparison.Full_direction.eq(
            "Consistently increasing"
        )

        & comparison.Representative_direction.eq(
            "Consistently increasing"
        )

    )

    save(

        comparison,

        "06_Full_vs_representative_forecast_comparison.tsv"

    )

    # =====================================================
    # 6. SECONDARY REPRESENTATIVE-INDICATOR ANALYSIS
    #
    # Choose representatives only among indicators
    # that already passed forecasting.
    #
    # This isolates the effect of redundancy among
    # the 396 successful forecast relationships.
    # =====================================================

    postselected = select_representative(
        tagged
    )

    save(

        postselected,

        "07_Representatives_among_forecastable_indicators.tsv"

    )

    secondary = full.merge(

        summarize_arg(

            postselected,

            "Forecastable_representative"

        ),

        on=["Pathogen", "ARG"],

        how="left",

        validate="one_to_one"

    )

    secondary["Direction_agrees"] = (

        secondary.Full_direction.eq(

            secondary.Forecastable_representative_direction

        )

    )

    secondary["Forecast_period_direction_agrees"] = (

        secondary.Full_forecast_period_direction.eq(

            secondary.Forecastable_representative_forecast_period_direction

        )

    )

    assert len(secondary) == 77

    save(

        secondary,

        "08_Forecastable_only_representative_comparison.tsv"

    )

    # =====================================================
    # 7. REPRESENTATIVE-INDICATOR SUMMARY
    # =====================================================

    records = []

    for species in SPECIES:

        d = comparison.loc[

            comparison.Pathogen.eq(species)

        ]

        s = secondary.loc[

            secondary.Pathogen.eq(species)

        ]

        retained = int(d.ARG_retained.sum())

        agrees = int(d.Direction_agrees.sum())

        records.append({

            "Pathogen": species,

            "Original_ARGs": len(d),

            "Original_pairs":
                int(d.Full_pairs.sum()),

            "Primary_representative_pairs":
                int(d.Representative_pairs.sum()),

            "Primary_retained_ARGs": retained,

            "Primary_lost_ARGs":
                len(d)-retained,

            "Primary_direction_agrees": agrees,

            "Primary_agreement_percent":
                100*agrees/retained
                if retained else np.nan,

            "Primary_forecast_period_agrees":
                int(
                    d.Forecast_period_direction_agrees.sum()
                ),

            "Original_consistent_increases":
                int(
                    d.Full_direction.eq(
                        "Consistently increasing"
                    ).sum()
                ),

            "Consistent_increases_retained":
                int(d.Consistent_increase_retained.sum()),

            "Secondary_representative_pairs":
                int(s.Forecastable_representative_pairs.sum()),

            "Secondary_direction_agrees":
                int(s.Direction_agrees.sum()),

            "Secondary_agreement_percent":
                100*s.Direction_agrees.mean()

        })

    representative_summary = pd.DataFrame(
        records
    )

    save(

        representative_summary,

        "09_Representative_indicator_summary.tsv"

    )

    print("\nDOMAIN AND CLUSTER BREADTH")

    print(
        breadth_summary.to_string(index=False)
    )

    print("\nREPRESENTATIVE-INDICATOR SENSITIVITY")

    print(
        representative_summary.round(3)
        .to_string(index=False)
    )

    # =====================================================
    # 8. PCA MAPPING COVERAGE
    # =====================================================

    pca_mapping = tagged.copy()

    pca_mapping["PCA_available"] = (

        pca_mapping.Predictor.isin(

            loadings.index

        )

    )

    save(

        pca_mapping,

        "10_ARG_forecast_PCA_mapping_coverage.tsv"

    )

    print("\nPCA MAPPING COVERAGE")

    print(

        pca_mapping.groupby("Pathogen")

        .PCA_available.agg(["count", "sum"])

        .to_string()

    )

    # =====================================================
    # 9. PCA SPECIFICITY PERMUTATIONS
    # =====================================================

    tasks = [

        (species, threshold)

        for species in SPECIES

        for threshold in PCA_THRESHOLDS

    ]

    results = Parallel(

        n_jobs=min(THREADS, len(tasks)),

        backend="loky",

        verbose=10

    )(

        delayed(pca_permutation_analysis)(

            species,

            tagged.loc[

                tagged.Pathogen.eq(species)

            ].copy(),

            loadings,

            variance,

            threshold,

            SEED+i

        )

        for i, (species, threshold) in enumerate(tasks)

    )

    component_results = pd.concat(

        [r[0] for r in results],

        ignore_index=True

    )

    gene_results = pd.concat(

        [r[1] for r in results],

        ignore_index=True

    )

    pca_summary = pd.concat(

        [r[2] for r in results],

        ignore_index=True

    )

    assert not component_results.empty

    # Separate multiple-testing correction for each
    # cumulative-variance sensitivity analysis.

    component_results = pd.concat([

        add_fdr(

            group,

            [

                "Component_fraction_P",

                "Component_specificity_P"

            ]

        )

        for _, group in component_results.groupby(

            "Variance_threshold"

        )

    ], ignore_index=True)

    gene_results = pd.concat([

        add_fdr(

            group,

            ["Maximum_specificity_P"]

        )

        for _, group in gene_results.groupby(

            "Variance_threshold"

        )

    ], ignore_index=True)

    save(

        component_results,

        "11_PCA_component_specificity_all_thresholds.tsv"

    )

    save(

        gene_results,

        "12_ARG_PCA_specificity_all_thresholds.tsv"

    )

    save(

        pca_summary,

        "13_PCA_permutation_summary.tsv"

    )

    primary_pca = gene_results.loc[

        np.isclose(

            gene_results.Variance_threshold,

            0.80

        )

    ].copy()

    save(

        primary_pca,

        "14_Primary_PCA_specificity_80pct.tsv"

    )

    primary_components = component_results.loc[

        np.isclose(

            component_results.Variance_threshold,

            0.80

        )

    ].copy()

    save(

        primary_components,

        "15_Primary_PCA_component_fraction_80pct.tsv"

    )

    # =====================================================
    # 10. PCA COVERAGE AND SPECIFICITY SUMMARY
    #
    # FDR results are descriptive diagnostics.
    # They do not remove ARG forecasts.
    # =====================================================

    specificity_summary = primary_pca.groupby(

        "Pathogen"

    ).agg(

        PCA_mapped_ARGs=("ARG", "size"),

        Nominal_P_below_005=(

            "Maximum_specificity_P",

            lambda x: x.lt(0.05).sum()

        ),

        FDR_below_005=(

            "Maximum_specificity_FDR",

            lambda x: x.lt(0.05).sum()

        ),

        Median_specificity=(

            "Maximum_component_specificity",

            "median"

        )

    ).reset_index()

    save(

        specificity_summary,

        "16_PCA_specificity_significance_summary.tsv"

    )

    # =====================================================
    # 11. CHECK FORECAST MEAN DIRECTION VS
    #     DIRECTION DURING THE FORECAST PERIOD
    # =====================================================

    tagged["Endpoint_vs_forecast_period_agrees"] = (

        tagged.Direction.eq(

            tagged.Forecast_period_mean_direction

        )

    )

    direction_check = pd.crosstab(

        [

            tagged.Pathogen,

            tagged.Direction

        ],

        tagged.Forecast_period_mean_direction

    ).reset_index()

    save(

        direction_check,

        "17_Endpoint_vs_future_trend_direction.tsv"

    )

    # =====================================================
    # 12. INTEGRATED ARG-LEVEL FORECAST DIAGNOSTICS
    # =====================================================

    integrated = comparison.merge(

        primary_pca[[

            "Pathogen",

            "ARG",

            "PCA_mapped_indicators",

            "Dominant_component",

            "Maximum_component_specificity",

            "Maximum_specificity_P",

            "Maximum_specificity_FDR"

        ]],

        on=["Pathogen", "ARG"],

        how="left",

        validate="one_to_one"

    )

    assert len(integrated) == 77

    save(

        integrated,

        "18_Integrated_ARG_forecast_robustness.tsv"

    )

    # =====================================================
    # 13. METHODS AND LIMITATIONS
    # =====================================================

    report = f"""
REFERENCE-STYLE FORECAST SENSITIVITY ANALYSIS

Reference:
Baker et al., Nature Communications (2026)
DOI: 10.1038/s41467-026-78346-7

Original significant associations: 452
Original forecasted associations: 396
Original forecasted species-specific ARGs: 77

Indicator clusters derived from absolute
time-series-corrected Pearson correlations.

DOMAIN AND CLUSTER BREADTH

Number of distinct indicator domains and
indicator clusters represented among each
forecastable ARG's associated indicators.

A singleton cluster or multiple domain
assignments do not establish statistical
independence.

REPRESENTATIVE-INDICATOR SENSITIVITY

One indicator selected per ARG and cluster
using the highest absolute raw Pearson
correlation.

Primary representatives selected among
all 452 significant associations before
forecast eligibility is considered.

Secondary representatives selected among
the 396 forecastable associations only.

Existing independent indicator and ARG
model simulations reused. Refitting identical
models is unnecessary because the individual
projections do not depend on which other
indicator relationships are retained.

No combined multivariable model fitted.

ARG-level direction compared between full
and reduced indicator sets.

PCA SPECIFICITY

Existing adjusted correlation-matrix PCA
loadings used without recalculation.

Squared loadings normalized by each
component's total squared loadings.

Component fractions calculated by summing
normalized squared loadings of associated
indicators.

Relative specificity calculated by normalizing
component fractions across retained components.

The original article does not specify an exact
cumulative variance cutoff or full specificity
implementation.

80% cumulative variance used for the primary
descriptive analysis, with 70% and 90%
sensitivity analyses.

5000 permutations within each species,
shuffling ARG labels across existing
association records.

This preserves ARG association counts and
indicator frequencies across the complete
set of association records.

Repeated ARG-indicator combinations can
occur under the shuffled-label null, so
permutation statistics are weighted by
association records rather than deduplicated
null indicator sets.

This is an explicitly documented adaptation
of the published permutation description,
not verified reproduction of author PCA code.

Empirical p-values calculated using the
add-one Monte Carlo correction.

BH-adjusted results reported descriptively,
separately within species and cumulative
variance analysis.

No significance threshold applied as an
additional forecast eligibility gate.

Indicators excluded from the original PCA
are not silently imputed or assigned zero
loadings.

PCA mapping coverage reported for all
forecastable relationships and ARGs.

PCA matrix diagnostics:

{diagnostics.to_string(index=False)}

The correlation-based PCA uses an adjusted
positive-semidefinite matrix constructed
from pairwise time-series correlations.

If adjustment is substantial, interpretation
of component specificity requires caution.

ENDPOINT DIRECTION

Primary increasing/decreasing classification
compares the projected mean in 2050 against
the last matched historical prevalence.

Forecast-period direction compares the
projected mean in 2050 against 2026.

These are not identical definitions.

No assertion of monotonicity is made.

All primary ARG forecasts retained.
No new primary statistical eligibility criteria.
No original regression coefficients modified.
No Monte Carlo trajectories recalculated.
No additional genomic data downloaded.
"""

    (

        QC /

        "Forecast_representative_indicator_PCA_sensitivity.txt"

    ).write_text(

        report.strip(),

        encoding="utf-8"

    )

    destination = SCRIPTS / Path(__file__).name

    if destination.resolve() != Path(__file__).resolve():

        shutil.copy2(

            Path(__file__),

            destination

        )

    # =====================================================
    # FINAL SUMMARY
    # =====================================================

    print("\n"+"="*90)

    print("FINAL FORECAST SENSITIVITY ANALYSIS COMPLETED")

    print("="*90)

    print("\nDOMAIN AND CLUSTER BREADTH")

    print(

        breadth_summary.round(3)

        .to_string(index=False)

    )

    print("\nREPRESENTATIVE-INDICATOR RESULTS")

    print(

        representative_summary.round(3)

        .to_string(index=False)

    )

    print("\nPCA PERMUTATION SUMMARY")

    print(

        pca_summary.round(3)

        .to_string(index=False)

    )

    print("\nPCA SPECIFICITY — PRIMARY 80% VARIANCE")

    print(

        specificity_summary.round(4)

        .to_string(index=False)

    )

    print("\nENDPOINT VS FORECAST-PERIOD DIRECTIONS")

    print(

        direction_check.to_string(index=False)

    )

    print("\nTOP 15 PCA SPECIFICITY RESULTS")

    print(

        primary_pca.sort_values(

            "Maximum_specificity_P"

        )[[

            "Pathogen",

            "ARG",

            "PCA_mapped_indicators",

            "Dominant_component",

            "Maximum_component_specificity",

            "Maximum_specificity_P",

            "Maximum_specificity_FDR"

        ]].head(15).round(5)

        .to_string(index=False)

    )

    print("\nTOTAL RESULTS")

    print("Primary forecast associations: 396")

    print("Primary forecast ARGs: 77")

    print(

        "Representative forecast relationships:",

        len(primary)

    )

    print(

        "Representative forecast ARGs:",

        primary[

            ["Pathogen", "ARG"]

        ].drop_duplicates().shape[0]

    )

    print(

        "Forecastable-only representative relationships:",

        len(postselected)

    )

    print(

        "PCA-mapped relationships:",

        pca_mapping.PCA_available.sum()

    )

    print(

        "PCA-mapped ARGs:",

        len(primary_pca)

    )

    print(

        "Endpoint/future-direction agreement:",

        round(

            100*tagged.Endpoint_vs_forecast_period_agrees.mean(),

            3

        ),

        "%"

    )

    print("PCA permutations per analysis:", N_PERM)

    print("PCA cumulative variance thresholds: 70%, 80%, 90%")

    print("Original primary forecasts modified: NO")

    print("Additional forecast eligibility filters: NONE")

    print("Monte Carlo recalculation: NO")

    print("\nOUTPUT DIRECTORY:", OUT)


if __name__ == "__main__":

    main()