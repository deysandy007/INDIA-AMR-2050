import os

# Prevent excessive nested CPU usage.
# 16 parallel workers, one numerical thread each.

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from pathlib import Path
import hashlib
import shutil
import re
import warnings

import numpy as np
import pandas as pd
import scipy
import statsmodels
import statsmodels.api as sm

from scipy.stats import pearsonr

from statsmodels.tsa.stattools import (
    adfuller,
    coint
)

from statsmodels.stats.multitest import multipletests

from joblib import Parallel, delayed

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(r"D:\India AMR")

FINAL = ROOT / "INDIA_AMR_FINAL_MANUSCRIPT"

OLD = ROOT / "INDIA_ECOLI_KLEBSIELLA_PAPER"

MASTER = (
    FINAL / "00_MASTER_DATABASE"
    / "01_INDIA_ECOLI_KPN_FINAL_MASTER_2025.tsv"
)

DETAIL = (
    ROOT / "07_AMR_MASTER_India"
    / "INDIA_AMR_FINAL_DETAILED_HITS.tsv"
)

HISTORICAL = Path('D:\\India AMR\\INDIA_AMR_FINAL_MANUSCRIPT\\05_FIGURE_SOURCE_DATA\\02_Expanded_historical_master.tsv')

REGISTRY = Path('D:\\India AMR\\INDIA_AMR_FINAL_MANUSCRIPT\\05_FIGURE_SOURCE_DATA\\01_Indicator_source_registry.tsv')

OUT = FINAL / "06_STATISTICAL_RESULTS"

SOURCE = FINAL / "05_FIGURE_SOURCE_DATA"

SCRIPTS = FINAL / "07_PYTHON_SCRIPTS"

QC = FINAL / "10_QC_AND_LIMITATIONS"

# Use the existing final manuscript structure.

SPECIES = ["ECO", "KPN"]

NAMES = {
    "ECO": "Escherichia coli",
    "KPN": "Klebsiella pneumoniae"
}

EXPECTED_GENOMES = {
    "ECO": 2475,
    "KPN": 2507
}

EXPECTED_ARGS = {
    "ECO": 180,
    "KPN": 205
}

# =========================================================
# REFERENCE METHODOLOGY: LOCKED PARAMETERS
# =========================================================

CUTOFF = 2025

MIN_GENOMES = 6

MIN_OVERLAP = 6

PEARSON_R = 0.5

PEARSON_P = 0.05

ADF_ALPHA = 0.05

COINTEGRATION_ALPHA = 0.05

HAC_LAG = 1

N_PERMUTATIONS = 1000

FDR_ALPHA = 0.10

THREADS = 16

SEED = 2026

# NO HC3.
# NO BIOPROJECT WEIGHTING.
# NO GLOBAL FDR.
# NO MINIMUM ARG PREVALENCE.
# NO MINIMUM POSITIVE GENOME COUNT.
# NO MINIMUM NEGATIVE GENOME COUNT.
# NO ADDITIONAL PREDICTIVE PERFORMANCE FILTER.

EMPTY = {
    "",
    "nan",
    "none",
    "na",
    "n/a",
    "null",
    "not provided"
}

# =========================================================
# COMMON FUNCTIONS
# =========================================================

def save(frame, folder, filename):

    frame.to_csv(
        folder / filename,
        sep="\t",
        index=False,
        encoding="utf-8"
    )

    print("SAVED:", filename)


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as handle:

        for block in iter(
            lambda: handle.read(1024*1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


def tokens(value, pattern=r";"):

    if pd.isna(value):
        return []

    return sorted({

        item.strip()

        for item in re.split(
            pattern,
            str(value)
        )

        if item.strip().lower() not in EMPTY

    })


# =========================================================
# 1. REFERENCE REGRESSION FUNCTION
# =========================================================

def analyse_pair(
    pathogen,
    arg,
    predictor,
    domain,
    years,
    genome_counts,
    prevalence,
    exposure,
    seed
):

    result = {

        "Pathogen": pathogen,
        "ARG": arg,
        "Predictor": predictor,
        "Domain": domain,

        "Status": "Not fitted",

        "Pearson_screen_pass": False,

        "Overlap_years": 0,

        "Years": "",

        "Genomes": 0,

        "Calendar_gap_present": False,

        "Raw_Pearson_R": np.nan,

        "Raw_Pearson_P": np.nan,

        "Last_observed_year": np.nan,

        "Last_observed_prevalence": np.nan,

        "Last_observed_indicator": np.nan,

        "ARG_ADF_P": np.nan,

        "Indicator_ADF_P": np.nan,

        "Both_stationary": False,

        "Cointegration_P": np.nan,

        "Is_differenced": False,

        "Differencing_across_calendar_gap": False,

        "Model_observations": 0,

        "Model_Pearson_R": np.nan,

        "Model_Pearson_P": np.nan,

        "Intercept": np.nan,

        "Intercept_HAC_SE": np.nan,

        "Intercept_HAC_P": np.nan,

        "Slope_per_SD": np.nan,

        "Slope_per_original_unit": np.nan,

        "Slope_HAC_SE": np.nan,

        "Slope_HAC_P": np.nan,

        "Slope_HAC_CI_low": np.nan,

        "Slope_HAC_CI_high": np.nan,

        "R_squared": np.nan,

        "Permutation_P": np.nan,

        "Permutation_exceedances": np.nan,

        "Indicator_mean": np.nan,

        "Indicator_SD": np.nan,

        "Error": ""

    }

    # -----------------------------------------------------
    # MATCH AVAILABLE INDICATOR AND GENOMIC YEARS
    # -----------------------------------------------------

    keep = (

        np.isfinite(prevalence)

        & np.isfinite(exposure)

        & (genome_counts >= MIN_GENOMES)

    )

    yr = years[keep]

    n = genome_counts[keep]

    y = prevalence[keep].astype(float)

    x = exposure[keep].astype(float)

    result["Overlap_years"] = len(yr)

    result["Years"] = ";".join(
        map(str, yr)
    )

    result["Genomes"] = int(n.sum())

    result["Calendar_gap_present"] = bool(
        np.any(np.diff(yr) != 1)
    )

    if len(yr):

        result["Last_observed_year"] = int(yr[-1])

        result["Last_observed_prevalence"] = float(y[-1])

        result["Last_observed_indicator"] = float(x[-1])

    if len(yr) < MIN_OVERLAP:

        result["Status"] = "Insufficient overlap"

        return result

    if np.unique(y).size <= 1:

        result["Status"] = "Constant ARG prevalence"

        return result

    if np.unique(x).size <= 1:

        result["Status"] = "Constant indicator"

        return result

    # -----------------------------------------------------
    # PEARSON CORRELATION SCREENING
    # -----------------------------------------------------

    try:

        r, p = pearsonr(y, x)

        result["Raw_Pearson_R"] = float(r)

        result["Raw_Pearson_P"] = float(p)

        if not (
            np.isfinite(r)
            and np.isfinite(p)
            and abs(r) > PEARSON_R
            and p < PEARSON_P
        ):

            result["Status"] = "Pearson screen failed"

            return result

        result["Pearson_screen_pass"] = True

        # -------------------------------------------------
        # INDICATOR STANDARDISATION
        #
        # Matched historical observations.
        # Preserve mean and SD for future reconstruction.
        # -------------------------------------------------

        xmean = float(np.mean(x))

        xsd = float(np.std(x, ddof=1))

        if not np.isfinite(xsd) or xsd <= 0:

            result["Status"] = "Constant indicator"

            return result

        result["Indicator_mean"] = xmean

        result["Indicator_SD"] = xsd

        x = (x-xmean)/xsd

        # -------------------------------------------------
        # ADF STATIONARITY TEST
        # -------------------------------------------------

        with warnings.catch_warnings():

            warnings.simplefilter("ignore")

            try:

                py = float(adfuller(y)[1])

                px = float(adfuller(x)[1])

            except Exception as exc:

                result["Status"] = "ADF unavailable"

                result["Error"] = str(exc)

                return result

        result["ARG_ADF_P"] = py

        result["Indicator_ADF_P"] = px

        stationary = (

            py < ADF_ALPHA

            and px < ADF_ALPHA

        )

        result["Both_stationary"] = bool(
            stationary
        )

        # -------------------------------------------------
        # ENGLE-GRANGER COINTEGRATION
        # -------------------------------------------------

        if not stationary:

            with warnings.catch_warnings():

                warnings.simplefilter("ignore")

                pc = float(coint(y, x)[1])

            result["Cointegration_P"] = pc

            # Follow reference implementation.

            if pc >= COINTEGRATION_ALPHA:

                y = np.diff(y)

                x = np.diff(x)

                result["Is_differenced"] = True

                result[
                    "Differencing_across_calendar_gap"
                ] = bool(

                    np.any(np.diff(yr) != 1)

                )

        result["Model_observations"] = len(y)

        # Reference requires >=6 observations
        # after the time-series transformation.

        if len(y) < MIN_OVERLAP:

            result["Status"] = (
                "Insufficient observations after transformation"
            )

            return result

        if (

            np.unique(y).size <= 1

            or np.unique(x).size <= 1

        ):

            result["Status"] = "Constant transformed series"

            return result

        # -------------------------------------------------
        # LINEAR REGRESSION
        # -------------------------------------------------

        X = sm.add_constant(
            x,
            has_constant="add"
        )

        ordinary = sm.OLS(
            y, X
        ).fit()

        model = sm.OLS(

            y, X

        ).fit(

            cov_type="HAC",

            cov_kwds={
                "maxlags": HAC_LAG
            }

        )

        rr, pp = pearsonr(y, x)

        result["Model_Pearson_R"] = float(rr)

        result["Model_Pearson_P"] = float(pp)

        result["Intercept"] = float(
            model.params[0]
        )

        result["Intercept_HAC_SE"] = float(
            model.bse[0]
        )

        result["Intercept_HAC_P"] = float(
            model.pvalues[0]
        )

        result["Slope_per_SD"] = float(
            model.params[1]
        )

        result["Slope_per_original_unit"] = float(
            model.params[1]/xsd
        )

        result["Slope_HAC_SE"] = float(
            model.bse[1]
        )

        result["Slope_HAC_P"] = float(
            model.pvalues[1]
        )

        ci = model.conf_int(alpha=0.05)

        result["Slope_HAC_CI_low"] = float(
            ci[1, 0]
        )

        result["Slope_HAC_CI_high"] = float(
            ci[1, 1]
        )

        result["R_squared"] = float(
            ordinary.rsquared
        )

        # -------------------------------------------------
        # 1000 PERMUTATIONS
        #
        # Randomly permute the response.
        #
        # Simple OLS with intercept has R² = Pearson r².
        # Vectorisation avoids fitting 1000 separate models.
        # -------------------------------------------------

        rng = np.random.default_rng(seed)

        xc = x-x.mean()

        yc = y-y.mean()

        denominator = (

            np.sum(xc**2)

            * np.sum(yc**2)

        )

        if denominator <= 0:

            result["Status"] = (
                "Permutation variance unavailable"
            )

            return result

        observed_r2 = (

            np.dot(xc, yc)**2

            / denominator

        )

        null_y = np.array([

            rng.permutation(yc)

            for _ in range(N_PERMUTATIONS)

        ])

        null_r2 = (

            (null_y @ xc)**2

            / denominator

        )

        exceedances = int(

            np.sum(

                null_r2 >= observed_r2-1e-12

            )

        )

        # Preserve original empirical p-value convention.

        result["Permutation_exceedances"] = exceedances

        result["Permutation_P"] = (

            exceedances/N_PERMUTATIONS

        )

        result["Status"] = "Fitted"

        return result

    except Exception as exc:

        result["Status"] = "Model error"

        result["Error"] = str(exc)

        return result


# =========================================================
# 2. PROCESS ONE ARG AGAINST ALL INDICATORS
# =========================================================

def analyse_gene(
    pathogen,
    arg,
    years,
    counts,
    prevalence,
    predictor_names,
    domains,
    exposures,
    task_id
):

    results = []

    for i, predictor in enumerate(
        predictor_names
    ):

        seed = np.random.SeedSequence([
            SEED,
            task_id,
            i
        ])

        result = analyse_pair(

            pathogen,

            arg,

            predictor,

            domains[predictor],

            years,

            counts,

            prevalence,

            exposures[:, i],

            seed

        )

        results.append(result)

    return results


# =========================================================
# MAIN PIPELINE
# =========================================================

def main():

    for folder in [
        OUT, SOURCE, SCRIPTS, QC
    ]:

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

    print("="*90)

    print("FINAL NATURE COMMUNICATIONS REFERENCE ANALYSIS")

    print("="*90)

    print("CPU workers:", THREADS)

    for path in [

        MASTER,

        DETAIL,

        HISTORICAL,

        REGISTRY

    ]:

        assert path.is_file(), (
            f"Missing input: {path}"
        )

    # =====================================================
    # 3. LOAD FINAL GENOMIC MASTER
    # =====================================================

    master = pd.read_csv(

        MASTER,

        sep="\t",

        low_memory=False

    )

    required = {

        "Assembly_Accession",

        "Pathogen",

        "Collection_Year",

        "AMR_Genes"

    }

    assert required.issubset(
        master.columns
    )

    assert master.Assembly_Accession.notna().all()

    master["Assembly_Accession"] = (

        master.Assembly_Accession
        .astype(str)
        .str.strip()

    )

    assert master.Assembly_Accession.is_unique

    assert master.Assembly_Accession.ne("").all()

    assert len(master) == 4982

    assert master.Pathogen.value_counts().to_dict() == (
        EXPECTED_GENOMES
    )

    master["Year"] = pd.to_numeric(

        master.Collection_Year,

        errors="raise"

    )

    assert master.Year.notna().all()

    assert (master.Year % 1 == 0).all()

    master["Year"] = master.Year.astype(int)

    assert master.Year.le(CUTOFF).all()

    print("\nVERIFIED FINAL MASTER")

    print(
        master.Pathogen.value_counts().to_string()
    )

    print("Total:", len(master))

    print("Earliest year:", master.Year.min())

    print("Latest year:", master.Year.max())

    print("Pre-2005 genomes:", master.Year.lt(2005).sum())

    # =====================================================
    # 4. EXTRACT INDIVIDUAL ARG SYMBOLS
    # =====================================================

    genes = master[[

        "Assembly_Accession",

        "Pathogen",

        "Year",

        "AMR_Genes"

    ]].copy()

    genes["ARG"] = genes.AMR_Genes.apply(tokens)

    genes = genes.explode("ARG")

    genes = genes.dropna(
        subset=["ARG"]
    )

    genes = genes.drop_duplicates([

        "Assembly_Accession",

        "ARG"

    ])

    genes = genes.drop(
        columns="AMR_Genes"
    )

    gene_counts = (

        genes.groupby("Pathogen")
        .ARG.nunique()
        .to_dict()

    )

    assert gene_counts == EXPECTED_ARGS, gene_counts

    if "Unique_AMR_Gene_Symbol_Count" in master.columns:

        observed = (

            genes.groupby("Assembly_Accession")
            .ARG.nunique()

        )

        expected = pd.to_numeric(

            master.Unique_AMR_Gene_Symbol_Count,

            errors="raise"

        )

        actual = (

            master.Assembly_Accession
            .map(observed)
            .fillna(0)

        )

        assert actual.eq(expected).all()

    print("\nVERIFIED ARG INVENTORY")

    print(gene_counts)

    print(

        "Species-specific ARG symbols:",

        sum(gene_counts.values())

    )

    print(

        "Unique symbols across both species:",

        genes.ARG.nunique()

    )

    # =====================================================
    # 5. RECONSTRUCT ARG-ANTIBIOTIC CLASS MAPPING
    #
    # Use original AMRFinderPlus detailed results.
    # Include the 27 newly retained historical genomes.
    # =====================================================

    hit_columns = [

        "Assembly_Accession",

        "Element symbol",

        "Class",

        "Included_Core_AMR"

    ]

    mappings = []

    wanted_accessions = set(

        master.Assembly_Accession

    )

    print("\nRECONSTRUCTING ARG CLASS MEMBERSHIPS")

    for chunk in pd.read_csv(

        DETAIL,

        sep="\t",

        usecols=hit_columns,

        chunksize=200000,

        dtype=str

    ):

        chunk["Assembly_Accession"] = (

            chunk.Assembly_Accession
            .astype(str)
            .str.strip()

        )

        chunk = chunk.loc[

            chunk.Assembly_Accession.isin(
                wanted_accessions
            )

        ].copy()

        core = (

            chunk.Included_Core_AMR
            .astype(str)
            .str.strip()
            .str.lower()

        )

        chunk = chunk.loc[

            core.isin([
                "true",
                "1",
                "1.0",
                "yes",
                "y"
            ])

        ].copy()

        chunk = chunk.rename(columns={

            "Element symbol": "ARG"

        })

        chunk["ARG"] = (

            chunk.ARG
            .astype(str)
            .str.strip()

        )

        mappings.append(

            chunk[[
                "Assembly_Accession",
                "ARG",
                "Class"
            ]]

        )

    hits = pd.concat(
        mappings,
        ignore_index=True
    )

    hits = hits.merge(

        genes[[
            "Assembly_Accession",
            "Pathogen",
            "ARG"
        ]],

        on=[
            "Assembly_Accession",
            "ARG"
        ],

        how="inner"

    )

    hits["Antibiotic_class"] = (

        hits.Class.apply(

            lambda x: [

                value.upper()

                for value in tokens(
                    x, r"[;/]"
                )

            ]

        )

    )

    hits = hits.explode(
        "Antibiotic_class"
    )

    hits = hits.dropna(

        subset=["Antibiotic_class"]

    )

    class_map = hits[[

        "Pathogen",

        "ARG",

        "Antibiotic_class"

    ]].drop_duplicates()

    class_map = class_map.sort_values([

        "Pathogen",

        "Antibiotic_class",

        "ARG"

    ]).reset_index(drop=True)

    inventory = genes[[

        "Pathogen",

        "ARG"

    ]].drop_duplicates()

    unmapped = inventory.merge(

        class_map[[
            "Pathogen", "ARG"
        ]].drop_duplicates(),

        on=["Pathogen", "ARG"],

        how="left",

        indicator=True

    )

    unmapped = unmapped.loc[

        unmapped["_merge"].eq("left_only")

    ]

    save(

        class_map,

        OUT,

        "01_ARG_antibiotic_class_mapping.tsv"

    )

    if not unmapped.empty:

        print(unmapped.to_string(index=False))

        raise RuntimeError(

            "ARG class mapping incomplete. "
            "No artificial antibiotic classes assigned."

        )

    print("Class memberships:", len(class_map))

    print(

        "Antibiotic classes:",

        class_map.Antibiotic_class.nunique()

    )

    # =====================================================
    # 6. RECALCULATE ALL ANNUAL ARG PREVALENCES
    #
    # Denominator:
    # All genomes of corresponding species and year.
    #
    # No annual sampling restriction for source data.
    # Statistical eligibility applied later.
    # =====================================================

    annual_counts = (

        master.groupby([
            "Pathogen",
            "Year"
        ]).size()

        .rename("Genomes")

        .reset_index()

    )

    positive_counts = (

        genes.groupby([
            "Pathogen",
            "ARG",
            "Year"
        ]).Assembly_Accession.nunique()

        .rename("Positive_genomes")

        .reset_index()

    )

    annual_tables = []

    for species in SPECIES:

        arg_names = sorted(

            genes.loc[
                genes.Pathogen.eq(species),
                "ARG"
            ].unique()

        )

        species_counts = annual_counts.loc[

            annual_counts.Pathogen.eq(species)

        ]

        years = sorted(
            species_counts.Year.unique()
        )

        grid = pd.MultiIndex.from_product(

            [
                [species],
                arg_names,
                years
            ],

            names=[
                "Pathogen",
                "ARG",
                "Year"
            ]

        ).to_frame(index=False)

        grid = grid.merge(

            species_counts,

            on=["Pathogen", "Year"],

            validate="many_to_one"

        )

        grid = grid.merge(

            positive_counts,

            on=["Pathogen", "ARG", "Year"],

            how="left",

            validate="one_to_one"

        )

        grid["Positive_genomes"] = (

            grid.Positive_genomes
            .fillna(0)
            .astype(int)

        )

        grid["Negative_genomes"] = (

            grid.Genomes

            - grid.Positive_genomes

        )

        grid["Genome_prevalence"] = (

            100

            * grid.Positive_genomes

            / grid.Genomes

        )

        grid["Reference_eligible_year"] = (

            grid.Genomes.ge(MIN_GENOMES)

        )

        annual_tables.append(grid)

    annual = pd.concat(

        annual_tables,

        ignore_index=True

    )

    assert annual.Genome_prevalence.between(
        0, 100
    ).all()

    save(

        annual,

        SOURCE,

        "01_Annual_individual_ARG_prevalence.tsv"

    )

    print("\nREFERENCE-ELIGIBLE YEARS")

    for species in SPECIES:

        d = annual_counts.loc[

            annual_counts.Pathogen.eq(species)

            & annual_counts.Genomes.ge(
                MIN_GENOMES
            )

        ]

        print(

            species,

            "Years:", len(d),

            "Genomes:", d.Genomes.sum(),

            "Year list:", d.Year.tolist()

        )

    # =====================================================
    # 7. LOAD EXISTING HISTORICAL INDIATORS
    # =====================================================

    indicator = pd.read_csv(

        HISTORICAL,

        sep="\t",

        low_memory=False

    )

    registry = pd.read_csv(

        REGISTRY,

        sep="\t",

        low_memory=False

    )

    assert {"Predictor", "Domain"}.issubset(

        registry.columns

    )

    indicator["Year"] = pd.to_numeric(

        indicator.Year,

        errors="raise"

    )

    assert indicator.Year.notna().all()

    assert (indicator.Year % 1 == 0).all()

    indicator["Year"] = indicator.Year.astype(int)

    indicator = indicator.loc[

        indicator.Year.le(CUTOFF)

    ].sort_values("Year")

    assert indicator.Year.is_unique

    registry["Predictor"] = (

        registry.Predictor
        .astype(str)
        .str.strip()

    )

    registry["Domain"] = (

        registry.Domain
        .fillna("Unspecified")
        .astype(str)

    )

    registered = registry.loc[

        registry.Predictor.isin(
            indicator.columns
        )

    ].copy()

    conflict = (

        registered.groupby("Predictor")
        .Domain.nunique()
        .gt(1)

    )

    assert not conflict.any(), (

        "Conflicting indicator domain assignments"

    )

    domains = (

        registered.drop_duplicates("Predictor")

        .set_index("Predictor")

        .Domain.to_dict()

    )

    predictors = sorted(domains)

    assert predictors, "No registered indicators found"

    for column in predictors:

        indicator[column] = pd.to_numeric(

            indicator[column],

            errors="coerce"

        ).replace(

            [np.inf, -np.inf],

            np.nan

        )

    print("\nHISTORICAL INDICATORS")

    print("Available indicators:", len(predictors))

    print("Indicator domains:", len(set(domains.values())))

    print("No new indicator downloaded.")

    print("No missing values imputed in this analysis.")

    # =====================================================
    # 8. INDICATOR ELIGIBILITY AUDIT
    #
    # No additional screening criteria.
    # Only overlapping observations and variability.
    # =====================================================

    eligibility = []

    species_inputs = {}

    for species in SPECIES:

        yearly = annual_counts.loc[

            annual_counts.Pathogen.eq(species)

            & annual_counts.Genomes.ge(
                MIN_GENOMES
            )

        ].sort_values("Year")

        joined = yearly.merge(

            indicator[["Year"]+predictors],

            on="Year",

            how="left",

            validate="one_to_one"

        )

        species_inputs[species] = joined

        for predictor in predictors:

            values = joined[predictor].dropna()

            eligibility.append({

                "Pathogen": species,

                "Predictor": predictor,

                "Domain": domains[predictor],

                "Overlapping_years": len(values),

                "Unique_values": values.nunique(),

                "Eligible": (

                    len(values) >= MIN_OVERLAP

                    and values.nunique() > 1

                )

            })

    eligibility = pd.DataFrame(
        eligibility
    )

    save(

        eligibility,

        OUT,

        "02_Indicator_eligibility.tsv"

    )

    print("\nELIGIBLE INDICATORS BY SPECIES")

    print(

        eligibility.groupby("Pathogen")
        .Eligible.sum()
        .to_string()

    )

    # =====================================================
    # 9. RUN ALL ARG-INDICATOR ASSOCIATIONS
    # =====================================================

    tasks = []

    task_id = 0

    for species in SPECIES:

        joined = species_inputs[species]

        years = joined.Year.to_numpy(
            dtype=int
        )

        counts = joined.Genomes.to_numpy(
            dtype=int
        )

        exposures = joined[predictors].to_numpy(
            dtype=float
        )

        matrix = (

            annual.loc[
                annual.Pathogen.eq(species)
            ]

            .pivot(

                index="ARG",

                columns="Year",

                values="Genome_prevalence"

            )

            .reindex(columns=years)

            .sort_index()

        )

        for arg, values in matrix.iterrows():

            tasks.append(

                delayed(analyse_gene)(

                    species,

                    arg,

                    years,

                    counts,

                    values.to_numpy(dtype=float),

                    predictors,

                    domains,

                    exposures,

                    task_id

                )

            )

            task_id += 1

    planned = len(tasks)*len(predictors)

    print("\n" + "="*90)

    print("REFERENCE REGRESSION ANALYSIS")

    print("="*90)

    print("ARG tasks:", len(tasks))

    print("Planned associations:", planned)

    print("Parallel workers:", THREADS)

    nested = Parallel(

        n_jobs=THREADS,

        backend="loky",

        verbose=10

    )(tasks)

    results = pd.DataFrame([

        row

        for group in nested

        for row in group

    ])

    assert len(results) == planned

    key = [

        "Pathogen",

        "ARG",

        "Predictor"

    ]

    assert not results.duplicated(key).any()

    save(

        results,

        OUT,

        "03_All_unique_ARG_indicator_tests.tsv"

    )

    print("\nASSOCIATION STATUS")

    print(

        results.Status.value_counts().to_string()

    )

    # =====================================================
    # 10. ANTIBIOTIC-CLASS-SPECIFIC FDR
    #
    # BH applied separately within species and class.
    # Only fitted reference-screened models.
    # =====================================================

    fitted = results.loc[

        results.Status.eq("Fitted")

    ].copy()

    assert not fitted.empty, (

        "No fitted association models."

    )

    membership = fitted.merge(

        class_map,

        on=["Pathogen", "ARG"],

        how="inner",

        validate="many_to_many"

    )

    membership["Class_FDR"] = np.nan

    for _, group in membership.groupby([

        "Pathogen",

        "Antibiotic_class"

    ]):

        q = multipletests(

            group.Permutation_P.to_numpy(),

            alpha=FDR_ALPHA,

            method="fdr_bh"

        )[1]

        membership.loc[

            group.index,

            "Class_FDR"

        ] = q

    membership["Reference_significant"] = (

        membership.Class_FDR.le(
            FDR_ALPHA
        )

    )

    assert membership.Class_FDR.notna().all()

    save(

        membership,

        OUT,

        "04_Classwise_FDR_all_fitted_models.tsv"

    )

    significant = membership.loc[

        membership.Reference_significant

    ].copy()

    significant = significant.sort_values([

        "Pathogen",

        "Class_FDR",

        "Permutation_P",

        "ARG",

        "Predictor"

    ])

    save(

        significant,

        OUT,

        "05_Reference_significant_associations.tsv"

    )

    # =====================================================
    # 11. UNIQUE SIGNIFICANT RELATIONSHIPS
    #
    # A gene can belong to multiple resistance classes.
    #
    # Retain all significant memberships above.
    # Avoid duplicate ARG-indicator forecasts below.
    # =====================================================

    class_lists = (

        significant.groupby(key)
        .Antibiotic_class

        .agg(

            lambda x: ";".join(
                sorted(set(x))
            )

        )

        .rename("Significant_classes")

        .reset_index()

    )

    unique = (

        significant.sort_values([

            "Class_FDR",

            "Permutation_P",

            "Antibiotic_class"

        ])

        .drop_duplicates(key)

        .merge(

            class_lists,

            on=key,

            validate="one_to_one"

        )

    )

    unique["Direction"] = np.where(

        unique.Slope_per_SD.gt(0),

        "Positive",

        "Negative"

    )

    save(

        unique,

        OUT,

        "06_Unique_significant_ARG_indicator_pairs.tsv"

    )

    # =====================================================
    # 12. ANTIBIOTIC CLASS SUMMARY
    # =====================================================

    class_summary = []

    for (species, resistance_class), group in (

        membership.groupby([
            "Pathogen",
            "Antibiotic_class"
        ])

    ):

        selected = group.loc[

            group.Reference_significant

        ]

        class_summary.append({

            "Pathogen": species,

            "Antibiotic_class": resistance_class,

            "Fitted_pairs": len(group),

            "Significant_pairs": len(selected),

            "Associated_ARGs":

                selected.ARG.nunique(),

            "Associated_indicators":

                selected.Predictor.nunique(),

            "Positive_pairs":

                selected.Slope_per_SD.gt(0).sum(),

            "Negative_pairs":

                selected.Slope_per_SD.lt(0).sum()

        })

    class_summary = pd.DataFrame(
        class_summary
    )

    save(

        class_summary,

        OUT,

        "07_Antibiotic_class_summary.tsv"

    )

    # =====================================================
    # 13. INDICATOR DOMAIN SUMMARY
    # =====================================================

    domain_summary = []

    for species in SPECIES:

        for domain in sorted(
            set(domains.values())
        ):

            d = unique.loc[

                unique.Pathogen.eq(species)

                & unique.Domain.eq(domain)

            ]

            domain_summary.append({

                "Pathogen": species,

                "Domain": domain,

                "Significant_pairs": len(d),

                "Associated_ARGs": d.ARG.nunique(),

                "Associated_indicators":

                    d.Predictor.nunique(),

                "Positive_pairs":

                    d.Slope_per_SD.gt(0).sum(),

                "Negative_pairs":

                    d.Slope_per_SD.lt(0).sum()

            })

    domain_summary = pd.DataFrame(
        domain_summary
    )

    save(

        domain_summary,

        OUT,

        "08_Domain_summary.tsv"

    )

    # =====================================================
    # 14. SPECIES SUMMARY
    # =====================================================

    summaries = []

    for species in SPECIES:

        all_models = results.loc[

            results.Pathogen.eq(species)

        ]

        fitted_models = fitted.loc[

            fitted.Pathogen.eq(species)

        ]

        selected = unique.loc[

            unique.Pathogen.eq(species)

        ]

        summaries.append({

            "Pathogen": species,

            "Organism": NAMES[species],

            "Genomes": EXPECTED_GENOMES[species],

            "Detected_ARGs": EXPECTED_ARGS[species],

            "Planned_pairs": len(all_models),

            "Pearson_pass":

                all_models.Pearson_screen_pass.sum(),

            "Fitted_pairs": len(fitted_models),

            "Level_models":

                (~fitted_models.Is_differenced).sum(),

            "Differenced_models":

                fitted_models.Is_differenced.sum(),

            "Significant_unique_pairs":

                len(selected),

            "Associated_ARGs":

                selected.ARG.nunique(),

            "Associated_indicators":

                selected.Predictor.nunique(),

            "Positive_associations":

                selected.Direction.eq("Positive").sum(),

            "Negative_associations":

                selected.Direction.eq("Negative").sum(),

            "Significant_calendar_gap_models":

                selected.Differencing_across_calendar_gap.sum()

        })

    summary = pd.DataFrame(summaries)

    save(

        summary,

        OUT,

        "09_Final_species_association_summary.tsv"

    )

    # =====================================================
    # 15. REPRODUCIBILITY DOCUMENTATION
    # =====================================================

    associated_species_args = (

        unique[["Pathogen", "ARG"]]

        .drop_duplicates()

        .shape[0]

    )

    report = f"""
FINAL INDIA AMR ASSOCIATION ANALYSIS

REFERENCE

Baker et al.
High-risk antimicrobial resistance genomic traits in
multidrug-resistant Salmonella across China's food
chain: projections to 2050.

Nature Communications 17, 10744 (2026).

DOI:
10.1038/s41467-026-78346-7

Reference repository:
https://github.com/tan0101/SalmonellaChina

Reference scripts:
get_linear_regression_analysis_withtimeseriescorrection.py
get_finalselectedfeatures.py

GENOMIC MASTER

{MASTER}

SHA256:
{sha256(MASTER)}

Genomes: {len(master)}
Escherichia coli: {EXPECTED_GENOMES["ECO"]}
Klebsiella pneumoniae: {EXPECTED_GENOMES["KPN"]}

Species-specific ARG symbols:
{sum(gene_counts.values())}

Combined unique ARG symbols:
{genes.ARG.nunique()}

Historical cutoff: 31 December 2025
Lower collection-year cutoff: NONE

INDICATOR DATA

Historical master:
{HISTORICAL}

SHA256:
{sha256(HISTORICAL)}

Indicator registry:
{REGISTRY}

Available indicators: {len(predictors)}

Existing harmonised indicator data retained.
No additional indicator downloads.
No additional imputation.

REFERENCE PARAMETERS

Minimum genomes per year: 6
Minimum overlapping observations: 6
Minimum transformed observations: 6

Absolute Pearson r > 0.5
Pearson p < 0.05

ADF significance threshold: 0.05
Cointegration threshold: 0.05

First differencing when required.

OLS with HAC correction.
HAC maximum lag: 1.

Permutations: 1000
Response randomly permuted.

Permutation p-value:
Number of null R-squared values greater than
or equal to observed R-squared divided by 1000.

Benjamini-Hochberg correction within each
species-specific antibiotic class.

FDR threshold: <=0.10

No HC3 eligibility requirement.
No BioProject-balanced eligibility requirement.
No global FDR.
No additional minimum prevalence requirement.
No additional positive or negative genome threshold.
No additional predictive benchmark requirement.

ADAPTATIONS

Phenotypic AST data unavailable.

All annotated ARG symbols considered rather than
phenotype-based machine-learning-selected traits.

Annual prevalence calculated from all available
genomes of corresponding species and year.

Indicators standardised within matched historical
observations. Scaling parameters retained for
forecast reconstruction.

Permutation R-squared calculated using squared
Pearson correlation, mathematically equivalent
to simple OLS with an intercept.

Floating-point tolerance: 1e-12.

Random seed: {SEED}

An identical ARG-indicator test is reused across
multiple antibiotic-class memberships, rather
than generating independent random permutation
samples for each duplicate membership.

RESULTS

Planned unique relationships: {len(results)}

Pearson-screened relationships:
{int(results.Pearson_screen_pass.sum())}

Fitted relationships: {len(fitted)}

Class-specific fitted memberships:
{len(membership)}

Significant class memberships:
{len(significant)}

Significant unique relationships:
{len(unique)}

Associated species-specific ARG symbols:
{associated_species_args}

Associated unique ARG symbols:
{unique.ARG.nunique()}

Associated unique indicators:
{unique.Predictor.nunique()}

Zero permutation exceedances:
{int(fitted.Permutation_exceedances.eq(0).sum())}

Model errors:
{int(results.Status.eq("Model error").sum())}

LIMITATIONS

The original article used phenotype-associated
genomic traits. This analysis is a genomic
adaptation and does not reproduce that initial
phenotype-based selection stage.

Genomic ARG prevalence is not equivalent to
clinical phenotypic resistance prevalence.

The reference permutation convention can produce
zero empirical p-values. These are finite-simulation
estimates, not proof of an exactly zero null
probability.

Differencing across nonconsecutive calendar
years follows the original implementation and
is recorded in the model audit.

Ordinary response permutations may not preserve
temporal dependence.

Pearson screening and subsequent testing use
the same historical data.

Class-wise FDR selection does not establish
causal relationships or guarantee global
false-discovery control.

Prior alternative robustness analyses preserved.
They are not used as new eligibility thresholds.

Indicator clustering, PCA and representative-
indicator sensitivity will be evaluated in the
subsequent reference-method stage.

No 2050 forecasts generated by this script.

SOFTWARE

NumPy: {np.__version__}
pandas: {pd.__version__}
SciPy: {scipy.__version__}
statsmodels: {statsmodels.__version__}

Parallel workers: {THREADS}
"""

    (QC / "Figure_2_reference_methods_and_limitations.txt").write_text(

        report.strip(),

        encoding="utf-8"

    )

    destination = SCRIPTS / Path(__file__).name

    if Path(__file__).resolve() != destination.resolve():

        shutil.copy2(

            Path(__file__),

            destination

        )

    # =====================================================
    # 16. FINAL CONSOLE SUMMARY
    # =====================================================

    print("\n" + "="*90)

    print("FINAL ASSOCIATION RESULTS")

    print("="*90)

    print(

        summary.to_string(index=False)

    )

    print("\nASSOCIATIONS BY INDICATOR DOMAIN")

    print(

        domain_summary.to_string(index=False)

    )

    print("\nANTIBIOTIC CLASS SUMMARY")

    print(

        class_summary.to_string(index=False)

    )

    print("\nTOP REFERENCE ASSOCIATIONS")

    columns = [

        "Pathogen",

        "ARG",

        "Predictor",

        "Raw_Pearson_R",

        "Model_Pearson_R",

        "Slope_per_SD",

        "Permutation_P",

        "Class_FDR",

        "Is_differenced"

    ]

    print(

        unique.sort_values([

            "Class_FDR",

            "R_squared"

        ], ascending=[True, False])

        [columns]

        .head(30)

        .round(5)

        .to_string(index=False)

    )

    print("\n" + "="*90)

    print("FINAL NATURE REFERENCE ANALYSIS COMPLETED")

    print("="*90)

    print("Genomes:", len(master))

    print("Species-specific ARGs:", sum(gene_counts.values()))

    print("Available indicators:", len(predictors))

    print("Planned pairs:", len(results))

    print("Fitted pairs:", len(fitted))

    print("Significant class memberships:", len(significant))

    print("Significant unique associations:", len(unique))

    print("Associated species-specific ARGs:", associated_species_args)

    print("Associated unique ARGs:", unique.ARG.nunique())

    print("Associated unique indicators:", unique.Predictor.nunique())

    print(

        "Model errors:",

        results.Status.eq("Model error").sum()

    )

    print("Additional eligibility thresholds: NONE")

    print("HC3 used: NO")

    print("BioProject balancing used: NO")

    print("AST used: NO")

    print("2050 forecasts generated: NO")

    print("Figure 1 modified: NO")

    print("Previous analyses modified: NO")

    print("\nOUTPUT:", OUT)


if __name__ == "__main__":

    main()