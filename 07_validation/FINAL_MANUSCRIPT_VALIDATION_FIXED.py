import os

# Avoid excessive nested threading.
for variable in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
]:
    os.environ[variable] = "1"

from pathlib import Path, PureWindowsPath
import hashlib
import shutil
import warnings
import zlib

import numpy as np
import pandas as pd

from scipy.stats import pearsonr
from scipy.optimize import curve_fit

from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.stats.multitest import multipletests

from joblib import Parallel, delayed, parallel_config

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(r"D:\India AMR")

FINAL = ROOT / "INDIA_AMR_FINAL_MANUSCRIPT"

STATS = FINAL / "06_STATISTICAL_RESULTS"
FORECAST = STATS / "FORECAST_2050"
SENS = FORECAST / "SENSITIVITY_ANALYSIS"

SOURCE4 = FINAL / "05_FIGURE_SOURCE_DATA" / "FIGURE_04"

OUT = STATS / "FINAL_VALIDATION"

FIG = (
    FINAL / "03_SUPPLEMENTARY_FIGURES"
    / "FINAL_VALIDATION"
)

EXCEL = (
    FINAL / "04_SUPPLEMENTARY_TABLES"
    / "FINAL_VALIDATION"
)

QC = FINAL / "10_QC_AND_LIMITATIONS"
SCRIPTS = FINAL / "07_PYTHON_SCRIPTS"

REPRO = FINAL / "FINAL_REPRODUCIBILITY_CANDIDATES"

for folder in [
    OUT, FIG, EXCEL, QC, SCRIPTS, REPRO
]:
    folder.mkdir(parents=True, exist_ok=True)

N_JOBS = 16
N_PERM = 1000
SEED = 20261207

KEY = ["Pathogen", "ARG", "Predictor"]
GKEY = ["Pathogen", "ARG"]

SPECIES = ["ECO", "KPN"]

NAMES = {
    "ECO": "E. coli",
    "KPN": "K. pneumoniae"
}

COLORS = {
    "ECO": "#83BD87",
    "KPN": "#12645B"
}

YEARS = list(range(2026, 2051))

# Nonoverlapping retrospective validation periods.
ORIGINS = [2020, 2022, 2024]

PCA_YEARS = list(range(2014, 2026))

# Optional explicit historical source override.
# Leave as None for automatic source verification.
HISTORICAL_OVERRIDE = None

DPI = 600
MM = 1 / 25.4

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Arial", "Liberation Sans", "DejaVu Sans"
    ],
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 8,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})

STATUS = []

# =========================================================
# GENERAL FUNCTIONS
# =========================================================

def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, **kwargs):

    path = Path(path)

    check(
        path.is_file(),
        f"Missing required file: {path}"
    )

    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path, **kwargs)

    sep = "," if path.suffix.lower() == ".csv" else "\t"

    return pd.read_csv(
        path,
        sep=sep,
        low_memory=False,
        **kwargs
    )


def save(d, name):

    d.to_csv(
        OUT / name,
        sep="\t",
        index=False,
        na_rep="NA"
    )

    print("SAVED:", name, flush=True)


def savefig(fig, name):

    for ext in ["jpg", "pdf", "svg"]:

        options = {}

        if ext == "jpg":
            options = {
                "dpi": DPI,
                "pil_kwargs": {
                    "quality": 96,
                    "subsampling": 0
                }
            }

        fig.savefig(
            FIG / f"{name}.{ext}",
            bbox_inches="tight",
            pad_inches=0.08,
            **options
        )

    plt.close(fig)

    print("SAVED FIGURE:", name, flush=True)


def run_stage(name, function, *args):

    print("\n" + "=" * 80)
    print(name)
    print("=" * 80)

    try:

        result = function(*args)

        STATUS.append({
            "Stage": name,
            "Status": "Completed",
            "Details": ""
        })

        return result

    except Exception as exc:

        print("BLOCKER:", repr(exc), flush=True)

        STATUS.append({
            "Stage": name,
            "Status": "Incomplete",
            "Details": repr(exc)
        })

        return None


def sha256(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def direction(value):

    if not np.isfinite(value):
        return "Unavailable"

    if value > 0:
        return "Increasing"

    if value < 0:
        return "Decreasing"

    return "Unchanged"


def valid_r(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if (
        len(x) < 3
        or np.std(x) == 0
        or np.std(y) == 0
    ):
        return np.nan

    return float(np.corrcoef(x, y)[0, 1])


# =========================================================
# 1. LOAD AND VERIFY PRIMARY RESULTS
# =========================================================

def load_primary():

    annual = read(
        FORECAST / "14_All_ARG_forecasts_2026_2050.tsv"
    )

    endpoints = read(
        FORECAST / "15_ARG_forecast_endpoints.tsv"
    )

    prevalence = read(
        FINAL / "05_FIGURE_SOURCE_DATA"
        / "01_Annual_individual_ARG_prevalence.tsv"
    )

    significant = read(
        STATS / "06_Unique_significant_ARG_indicator_pairs.tsv"
    )

    classes = read(
        STATS / "01_ARG_antibiotic_class_mapping.tsv"
    )

    if "ARG" not in prevalence.columns:

        check(
            "Feature" in prevalence.columns,
            "Annual prevalence ARG column unavailable"
        )

        prevalence = prevalence.rename(
            columns={"Feature": "ARG"}
        )

    required = [
        "Pathogen", "ARG", "Year",
        "Genomes", "Positive_genomes"
    ]

    check(
        set(required).issubset(prevalence.columns),
        "Incorrect annual prevalence schema"
    )

    prevalence = prevalence.loc[
        prevalence.Year.le(2025)
    ].copy()

    prevalence = prevalence.loc[
        prevalence.Genomes.gt(0)
    ].copy()

    prevalence["Prevalence"] = (
        100 * prevalence.Positive_genomes
        / prevalence.Genomes
    )

    check(len(annual) == 9900, "Expected 9900 forecasts")
    check(len(endpoints) == 396, "Expected 396 relationships")
    check(len(significant) == 452, "Expected 452 associations")

    check(
        not annual.duplicated(KEY + ["Year"]).any(),
        "Duplicate annual forecasts"
    )

    check(
        not endpoints.duplicated(KEY).any(),
        "Duplicate endpoint records"
    )

    check(
        not prevalence.duplicated(GKEY + ["Year"]).any(),
        "Duplicate prevalence records"
    )

    check(
        annual.groupby(KEY).size().eq(25).all(),
        "Incomplete forecast series"
    )

    check(
        set(annual.Year) == set(YEARS),
        "Incorrect forecast years"
    )

    check(
        endpoints.groupby("Pathogen").size().to_dict()
        == {"ECO": 238, "KPN": 158},
        "Unexpected forecast species counts"
    )

    check(
        endpoints.groupby("Pathogen").ARG.nunique().to_dict()
        == {"ECO": 50, "KPN": 27},
        "Unexpected forecast ARG counts"
    )

    check(
        prevalence[GKEY].drop_duplicates().shape[0] == 385,
        "Expected 385 historical species-specific ARGs"
    )

    denominators = prevalence[
        ["Pathogen", "Year", "Genomes"]
    ].drop_duplicates()

    check(
        not denominators.duplicated(
            ["Pathogen", "Year"]
        ).any(),
        "Conflicting annual genome denominators"
    )

    check(
        denominators.groupby("Pathogen").Genomes.sum().to_dict()
        == {"ECO": 2475, "KPN": 2507},
        "Historical genome denominator mismatch"
    )

    print("PRIMARY DATABASE VERIFIED")
    print("Genomes: 4982")
    print("Historical ARGs: 385")
    print("Significant associations: 452")
    print("Forecast relationships: 396")

    return annual, endpoints, prevalence, significant, classes


# =========================================================
# 2. MEDIAN DIRECTION AND REPRESENTATIVE SENSITIVITY
# =========================================================

def summarize_directions(d):

    rows = []

    for (species, gene), g in d.groupby(GKEY):

        n = len(g)

        inc = int(
            g.ARG_Trend_95.eq("Increasing").sum()
        )

        dec = int(
            g.ARG_Trend_95.eq("Decreasing").sum()
        )

        if inc == n:
            category = "All increasing"

        elif dec == n:
            category = "All decreasing"

        elif inc > 0 and dec > 0:
            category = "Mixed"

        else:
            category = "Other"

        rows.append({
            "Pathogen": species,
            "ARG": gene,
            "Relationships": n,
            "Increasing": inc,
            "Decreasing": dec,
            "Other": n - inc - dec,
            "Any_increasing": inc > 0,
            "Category": category
        })

    return pd.DataFrame(rows)


def median_audit(annual, endpoints):

    trend_file = (
        SOURCE4 / "31_Final_heatmap_median_trend_inventory.tsv"
    )

    trends = read(trend_file)

    required = KEY + [
        "ARG_Trend_95",
        "ARG_First_value",
        "ARG_Last_value"
    ]

    check(
        set(required).issubset(trends.columns),
        "Missing saved median trend columns"
    )

    check(len(trends) == 396, "Expected 396 median trends")

    first_last = annual.loc[
        annual.Year.isin([2026, 2050])
    ].pivot(
        index=KEY,
        columns="Year",
        values="Median_prevalence"
    ).reset_index()

    first_last = first_last.rename(columns={
        2026: "Median_2026",
        2050: "Median_2050"
    })


    # RECOVERY FIX:
    # Avoid duplicate median endpoint columns.

    endpoints = endpoints.copy()

    for column in ["Median_2026", "Median_2050"]:

        if column in endpoints.columns:

            stored = endpoints[
                KEY + [column]
            ].merge(
                first_last[
                    KEY + [column]
                ].rename(columns={
                    column: "_Verified_annual_median"
                }),
                on=KEY,
                validate="one_to_one"
            )

            check(
                len(stored) == 396,
                f"Incomplete median verification: {column}"
            )

            check(
                np.allclose(
                    stored[column],
                    stored["_Verified_annual_median"],
                    atol=1e-5,
                    rtol=1e-5
                ),
                f"Stored median differs from annual values: {column}"
            )

            print(
                "Verified duplicate endpoint column:",
                column
            )

            endpoints = endpoints.drop(
                columns=[column]
            )

    e = endpoints.merge(
        trends[required],
        on=KEY,
        validate="one_to_one"
    ).merge(
        first_last,
        on=KEY,
        validate="one_to_one"
    )

    check(len(e) == 396, "Trend integration incomplete")

    check(
        np.allclose(
            e.ARG_First_value,
            e.Median_2026
        ),
        "Median 2026 mismatch"
    )

    check(
        np.allclose(
            e.ARG_Last_value,
            e.Median_2050
        ),
        "Median 2050 mismatch"
    )

    e["Future_median_change_pp"] = (
        e.Median_2050 - e.Median_2026
    )

    check(
        e.loc[
            e.ARG_Trend_95.eq("Increasing"),
            "Future_median_change_pp"
        ].gt(0).all(),
        "Increasing classification mismatch"
    )

    check(
        e.loc[
            e.ARG_Trend_95.eq("Decreasing"),
            "Future_median_change_pp"
        ].lt(0).all(),
        "Decreasing classification mismatch"
    )

    main = read(
        SOURCE4 / "12_Heatmap_indicator_order_and_endpoints.tsv"
    )

    main = main[KEY + ["Panel"]]

    check(len(main) == 78, "Expected 78 main relationships")
    check(not main.duplicated(KEY).any(), "Duplicate main rows")

    e = e.merge(
        main,
        on=KEY,
        how="left",
        validate="one_to_one"
    )

    e["Main_figure"] = e.Panel.notna()

    check(
        e.Main_figure.sum() == 78,
        "Main figure coverage mismatch"
    )

    check(
        e.loc[e.Main_figure, "ARG_Trend_95"]
        .eq("Increasing").all(),
        "Unexpected non-increasing main forecast"
    )

    full = summarize_directions(e)

    rep_keys = read(
        SENS / "05_Representative_indicator_forecasts.tsv"
    )[KEY]

    check(len(rep_keys) == 275, "Expected 275 representatives")
    check(not rep_keys.duplicated(KEY).any(), "Duplicate representatives")

    representative = e.merge(
        rep_keys,
        on=KEY,
        validate="one_to_one"
    )

    check(len(representative) == 275, "Representative merge failed")

    reduced = summarize_directions(representative)

    comparison = full.merge(
        reduced,
        on=GKEY,
        suffixes=("_full", "_representative"),
        validate="one_to_one"
    )

    check(len(comparison) == 77, "ARG retention incomplete")

    comparison["Category_agreement"] = (
        comparison.Category_full
        == comparison.Category_representative
    )

    comparison["Increasing_presence_agreement"] = (
        comparison.Any_increasing_full
        == comparison.Any_increasing_representative
    )

    counts = (
        e.groupby(["Pathogen", "ARG_Trend_95"])
        .size().rename("Relationships").reset_index()
    )

    gene_counts = (
        full.groupby(["Pathogen", "Category"])
        .size().rename("ARGs").reset_index()
    )

    transition = pd.crosstab(
        comparison.Category_full,
        comparison.Category_representative
    ).reset_index()

    save(e, "01_All_396_verified_median_forecasts.tsv")
    save(counts, "02_Median_relationship_direction_counts.tsv")
    save(full, "03_All_77_median_ARG_classifications.tsv")
    save(gene_counts, "04_Median_ARG_direction_counts.tsv")
    save(comparison, "05_Median_representative_sensitivity.tsv")
    save(transition, "06_Representative_direction_transition.tsv")

    print("\nRELATIONSHIP DIRECTIONS")
    print(counts.to_string(index=False))

    print("\nARG DIRECTIONS")
    print(gene_counts.to_string(index=False))

    print(
        "\nRepresentative category agreement:",
        comparison.Category_agreement.sum(),
        "/ 77"
    )

    print(
        "Retention of increasing-relationship presence:",
        comparison.Increasing_presence_agreement.sum(),
        "/ 77"
    )

    return e


# =========================================================
# 3. VERIFY THE SAVED MONTE CARLO MATRICES
#
# Never assume an array key or matrix orientation.
# Identify the correct matrix by matching its saved
# means, medians and percentiles.
# =========================================================

def resolve_simulation_file(value):

    path = Path(str(value))

    if path.is_file():
        return path

    filename = PureWindowsPath(str(value)).name

    candidate = (
        FORECAST / "ARG_SIMULATIONS" / filename
    )

    check(
        candidate.is_file(),
        f"Simulation file unavailable: {value}"
    )

    return candidate


def load_simulation_matrix(path, expected):

    obj = np.load(path, allow_pickle=False)

    if isinstance(obj, np.ndarray):
        arrays = [("array", obj)]

    else:

        try:
            arrays = [
                (name, obj[name])
                for name in obj.files
            ]
        finally:
            obj.close()

    matches = []

    for name, value in arrays:

        if value.ndim != 2:
            continue

        if value.shape == (25, 10000):
            value = value.T

        if value.shape != (10000, 25):
            continue

        if not np.issubdtype(value.dtype, np.number):
            continue

        if not np.isfinite(value).all():
            continue

        if value.min() < -1e-6 or value.max() > 100 + 1e-6:
            continue

        median = np.median(value, axis=0)
        mean = np.mean(value, axis=0)

        p05, p95 = np.percentile(
            value, [5, 95], axis=0
        )

        comparisons = [
            (median, expected.Median_prevalence),
            (mean, expected.Mean_prevalence),
            (p05, expected.P05),
            (p95, expected.P95)
        ]

        if all(
            np.allclose(a, b, atol=0.002, rtol=1e-5)
            for a, b in comparisons
        ):
            matches.append((name, value))

    check(
        len(matches) >= 1,
        f"No verified primary matrix in {path.name}"
    )

    first = matches[0][1]

    check(
        all(
            np.array_equal(first, value)
            for name, value in matches[1:]
        ),
        f"Ambiguous matching matrices in {path.name}"
    )

    return matches[0]


def simulation_audit(annual, e):

    if e is None:
        raise ValueError("Median audit must be completed first")

    groups = {
        k: g.sort_values("Year")
        for k, g in annual.groupby(KEY)
    }

    records = []
    errors = []

    for i, row in enumerate(e.to_dict("records"), 1):

        key = tuple(row[k] for k in KEY)

        try:

            expected = groups[key]

            filename = row.get("ARG_simulation_file")

            if pd.isna(filename) or filename is None:

                filename = expected[
                    "ARG_simulation_file"
                ].iloc[0]

            path = resolve_simulation_file(filename)

            array_name, matrix = load_simulation_matrix(
                path, expected
            )

            # The same simulation replicate must
            # be compared across both forecast years.

            delta = matrix[:, -1] - matrix[:, 0]

            historical_delta = (
                matrix[:, -1]
                - row["Last_observed_prevalence"]
            )

            delta_p05, delta_p95 = np.percentile(
                delta, [5, 95]
            )

            records.append({
                **dict(zip(KEY, key)),
                "Simulation_file": str(path),
                "Verified_array": array_name,
                "Simulations": len(delta),
                "Probability_increase_2026_2050":
                    np.mean(delta > 0),
                "Probability_decrease_2026_2050":
                    np.mean(delta < 0),
                "Probability_unchanged_2026_2050":
                    np.mean(delta == 0),
                "Median_paired_change_pp":
                    np.median(delta),
                "Paired_change_P05":
                    delta_p05,
                "Paired_change_P95":
                    delta_p95,
                "Paired_P05_above_zero":
                    delta_p05 > 0,
                "Probability_increase_vs_historical":
                    np.mean(historical_delta > 0),
                "Fraction_at_zero_2050":
                    np.mean(matrix[:, -1] == 0),
                "Fraction_at_100_2050":
                    np.mean(matrix[:, -1] == 100)
            })

        except Exception as exc:

            errors.append({
                **dict(zip(KEY, key)),
                "Error": repr(exc)
            })

        if i % 50 == 0:
            print("Simulation matrices checked:", i, "/ 396")

    save(
        pd.DataFrame(
            errors, columns=KEY + ["Error"]
        ),
        "07_Simulation_matrix_errors.tsv"
    )

    check(
        len(records) > 0,
        "No simulation matrices could be verified"
    )

    verified = pd.DataFrame(records)

    d = e.merge(
        verified,
        on=KEY,
        how="left",
        validate="one_to_one"
    )

    d["Matrix_verified"] = d.Simulations.eq(10000)

    d["High_ARG_clipping"] = (
        d.ARG_clipped_fraction_2050.ge(0.50)
    )

    d["High_indicator_clipping"] = (
        d.Indicator_clipped_fraction_2050.ge(0.50)
    )

    d["Interval_width_2050_pp"] = (
        d.P95_2050 - d.P05_2050
    )

    main = d.loc[d.Main_figure].copy()

    save(d, "08_All_396_forecast_uncertainty.tsv")
    save(main, "09_Main_78_forecast_uncertainty.tsv")

    summary = main.groupby(
        ["Panel", "Pathogen", "ARG"]
    ).agg(
        Relationships=("Predictor", "size"),
        Matrices_verified=("Matrix_verified", "sum"),
        High_ARG_clipping=("High_ARG_clipping", "sum"),
        High_indicator_clipping=("High_indicator_clipping", "sum"),
        Median_probability_increase=(
            "Probability_increase_2026_2050", "median"
        ),
        Median_interval_width_pp=(
            "Interval_width_2050_pp", "median"
        )
    ).reset_index()

    save(summary, "10_Main_ARG_uncertainty_summary.tsv")

    print(summary.round(4).to_string(index=False))

    # Supplementary boundary-effect figure.

    fig, axes = plt.subplots(
        1, 2,
        figsize=(183 * MM, 80 * MM)
    )

    for ax, species in zip(axes, SPECIES):

        s = d.loc[d.Pathogen.eq(species)]

        other = s.loc[~s.Main_figure]
        selected = s.loc[s.Main_figure]

        ax.scatter(
            100 * other.ARG_clipped_fraction_2050,
            other.Future_median_change_pp,
            s=13,
            color="#BDBDBD",
            alpha=0.65,
            linewidths=0,
            label="Other forecasts"
        )

        ax.scatter(
            100 * selected.ARG_clipped_fraction_2050,
            selected.Future_median_change_pp,
            s=19,
            color=COLORS[species],
            alpha=0.85,
            linewidths=0,
            label="Figure 4 forecasts"
        )

        ax.axvline(
            50, color="#555555",
            linestyle="--", linewidth=0.7
        )

        ax.axhline(
            0, color="#777777",
            linewidth=0.6
        )

        ax.set_xlim(-2, 102)
        ax.set_title(NAMES[species], fontstyle="italic")
        ax.set_xlabel("ARG simulation clipping (%)")
        ax.set_ylabel("Median change, 2026–2050 (pp)")
        ax.legend(loc="best")

    fig.tight_layout(pad=1.5)

    savefig(
        fig,
        "Supplementary_Forecast_Boundary_Effects"
    )

    check(
        len(records) == 396,
        f"Only {len(records)}/396 matrices verified. "
        "Partial results retained; see matrix error table."
    )

    return d


# =========================================================
# 4. FIND AND VERIFY HISTORICAL INDICATOR DATA
#
# Require agreement with historical Pearson correlations
# already reported by the primary pipeline.
# =========================================================

def find_predictor_inventory():

    eligibility = read(
        STATS / "02_Indicator_eligibility.tsv"
    )

    predictors = sorted(
        eligibility.Predictor.dropna().unique()
    )

    if len(predictors) == 67:
        return predictors

    paths = list(
        FINAL.rglob("01_Indicator_source_registry.tsv")
    )

    for path in paths:

        registry = read(path)

        if "Predictor" in registry:

            predictors = sorted(
                registry.Predictor.dropna().unique()
            )

            if len(predictors) == 67:
                return predictors

    raise ValueError(
        "Could not identify complete 67-indicator inventory"
    )


def historical_source(prevalence, endpoints):

    predictors = find_predictor_inventory()

    needed = {"Year", *predictors}

    candidates = []

    if HISTORICAL_OVERRIDE is not None:

        candidates = [Path(HISTORICAL_OVERRIDE)]

    else:

        for path in ROOT.rglob("*"):

            if path.suffix.lower() not in {
                ".tsv", ".csv", ".xlsx"
            }:
                continue

            upper = path.name.upper()

            if not any(
                word in upper
                for word in [
                    "HISTORICAL", "PREDICTOR",
                    "INDICATOR", "COVARIATE"
                ]
            ):
                continue

            if any(
                word in str(path).upper()
                for word in [
                    "SUPERSEDED", "ARCHIVE",
                    "FINAL_VALIDATION",
                    "SIMULATIONS"
                ]
            ):
                continue

            candidates.append(path)

    candidates.sort(
        key=lambda p: (
            p.suffix.lower() == ".xlsx",
            len(str(p))
        )
    )

    eligible = prevalence.loc[
        prevalence.Genomes.ge(6)
    ]

    groups = {
        key: g[["Year", "Prevalence"]]
        for key, g in eligible.groupby(GKEY)
    }

    accepted = []
    audit = []

    for path in candidates:

        try:

            header = read(path, nrows=0)

            if not needed.issubset(header.columns):
                continue

            h = read(
                path,
                usecols=["Year"] + predictors
            )

            h["Year"] = pd.to_numeric(
                h.Year, errors="coerce"
            )

            h = h.loc[
                h.Year.notna() & h.Year.le(2025)
            ].copy()

            h["Year"] = h.Year.astype(int)

            for p in predictors:

                h[p] = pd.to_numeric(
                    h[p], errors="coerce"
                )

            h = h.drop_duplicates()

            check(
                not h.Year.duplicated().any(),
                "Multiple different values per year"
            )

            h = h.sort_values("Year").reset_index(drop=True)

            errors = []

            for row in endpoints.itertuples(index=False):

                g = groups[(row.Pathogen, row.ARG)]

                d = g.merge(
                    h[["Year", row.Predictor]],
                    on="Year"
                ).dropna()

                r = valid_r(
                    d[row.Predictor],
                    d.Prevalence
                )

                if not np.isfinite(r):
                    errors.append(np.inf)

                else:
                    errors.append(
                        abs(r - row.Raw_Pearson_R)
                    )

            max_error = max(errors)

            accepted_flag = max_error <= 0.0002

            audit.append({
                "File": str(path),
                "Relationships_checked": 396,
                "Maximum_Pearson_difference": max_error,
                "Accepted": accepted_flag
            })

            if accepted_flag:
                accepted.append((path, h))

        except Exception as exc:

            audit.append({
                "File": str(path),
                "Accepted": False,
                "Error": repr(exc)
            })

    save(
        pd.DataFrame(audit),
        "11_Historical_indicator_source_audit.tsv"
    )

    check(
        len(accepted) > 0,
        "No historical table reproduced all 396 "
        "original raw Pearson correlations"
    )

    path, h = accepted[0]

    for other_path, other in accepted[1:]:

        common = h.merge(
            other,
            on="Year",
            suffixes=("_a", "_b")
        )

        for p in predictors:

            a = common[p + "_a"].to_numpy(float)
            b = common[p + "_b"].to_numpy(float)

            check(
                np.allclose(a, b, equal_nan=True),
                "Multiple non-identical verified historical "
                f"sources: {path} and {other_path}"
            )

    save(h, "12_Verified_historical_67_indicators.tsv")

    print("VERIFIED HISTORICAL SOURCE:", path)
    print("SHA256:", sha256(path))

    return h, predictors


# =========================================================
# 5. TIME-SERIES ASSOCIATION FUNCTION
#
# Used only for the additional sensitivity and
# retrospective analyses.
# =========================================================

def fit_association(d, predictor, permutations=0, seed=SEED):

    d = d[
        ["Year", "Prevalence", predictor]
    ].dropna().sort_values("Year")

    if len(d) < 6:
        return None

    y = d.Prevalence.to_numpy(float)
    x = d[predictor].to_numpy(float)

    if np.std(y) == 0 or np.std(x) == 0:
        return None

    with warnings.catch_warnings():

        warnings.simplefilter("ignore")

        raw_r, raw_p = pearsonr(x, y)

        mu = x.mean()
        sd = x.std(ddof=0)

        z = (x - mu) / sd

        try:

            stationary_x = adfuller(
                z, autolag="AIC"
            )[1] < 0.05

            stationary_y = adfuller(
                y, autolag="AIC"
            )[1] < 0.05

            differenced = False

            if not (
                stationary_x and stationary_y
            ):

                cointegration_p = coint(
                    y, z
                )[1]

                if not np.isfinite(cointegration_p):
                    return None

                differenced = cointegration_p >= 0.05

        except Exception:
            return None

    if differenced:

        model_x = np.diff(z)
        model_y = np.diff(y)

    else:

        model_x = z
        model_y = y

    if (
        len(model_x) < 5
        or np.std(model_x) == 0
        or np.std(model_y) == 0
    ):
        return None

    beta, intercept = np.polyfit(
        model_x, model_y, 1
    )

    model_r = valid_r(model_x, model_y)

    empirical_p = np.nan

    if permutations > 0:

        rng = np.random.default_rng(seed)

        xx = model_x - model_x.mean()
        yy = model_y - model_y.mean()

        xx = xx / np.linalg.norm(xx)
        yy = yy / np.linalg.norm(yy)

        indices = rng.random(
            (permutations, len(yy))
        ).argsort(axis=1)

        null_r2 = (yy[indices] @ xx) ** 2

        observed_r2 = model_r ** 2

        # Add-one correction for supplementary hindcasting.
        empirical_p = (
            1 + np.sum(null_r2 >= observed_r2 - 1e-12)
        ) / (permutations + 1)

    return {
        "Observations": len(d),
        "Model_observations": len(model_x),
        "Raw_r": float(raw_r),
        "Raw_p": float(raw_p),
        "Model_r": model_r,
        "Slope": float(beta),
        "Intercept": float(intercept),
        "Differenced": bool(differenced),
        "Permutation_p": empirical_p,
        "X_mean": float(mu),
        "X_sd": float(sd),
        "Last_x": float(x[-1]),
        "Last_y": float(y[-1]),
        "Last_year": int(d.Year.iloc[-1]),
        "Calendar_gap": bool(
            np.any(np.diff(d.Year) != 1)
        )
    }


# =========================================================
# 6. ANNUAL GENOME SAMPLE-SIZE SENSITIVITY
#
# The primary six-genome threshold is unchanged.
# =========================================================

def sampling_sensitivity(
    prevalence, significant, historical
):

    check(
        historical is not None,
        "Verified historical indicators unavailable"
    )

    h, predictors = historical

    groups = {
        k: g
        for k, g in prevalence.groupby(GKEY)
    }

    rows = []

    for row in significant.itertuples(index=False):

        g = groups[(row.Pathogen, row.ARG)]

        for threshold in [6, 10, 20]:

            d = g.loc[
                g.Genomes.ge(threshold)
            ].merge(
                h[["Year", row.Predictor]],
                on="Year"
            ).dropna(
                subset=[row.Predictor]
            )

            raw_r = valid_r(
                d[row.Predictor],
                d.Prevalence
            )

            result = fit_association(
                d, row.Predictor
            )

            item = {
                "Pathogen": row.Pathogen,
                "ARG": row.ARG,
                "Predictor": row.Predictor,
                "Minimum_genomes": threshold,
                "Years": len(d),
                "Total_genomes": d.Genomes.sum(),
                "Raw_r": raw_r,
                "Adjusted_slope": np.nan,
                "Differenced": np.nan,
                "Weighted_level_slope": np.nan
            }

            if result is not None:

                item["Adjusted_slope"] = result["Slope"]

                item["Differenced"] = result["Differenced"]

            # Descriptive weighted level-model sensitivity.
            # Not a replacement for the time-series model.

            if (
                len(d) >= 6
                and d[row.Predictor].std() > 0
            ):

                x = d[row.Predictor].to_numpy(float)

                z = (x - x.mean()) / x.std()

                y = d.Prevalence.to_numpy(float)

                item["Weighted_level_slope"] = np.polyfit(
                    z, y, 1,
                    w=np.sqrt(d.Genomes.to_numpy(float))
                )[0]

            rows.append(item)

    sensitivity = pd.DataFrame(rows)

    baseline = sensitivity.loc[
        sensitivity.Minimum_genomes.eq(6),
        KEY + ["Raw_r", "Adjusted_slope"]
    ].rename(columns={
        "Raw_r": "Baseline_raw_r",
        "Adjusted_slope": "Baseline_adjusted_slope"
    })

    sensitivity = sensitivity.merge(
        baseline,
        on=KEY,
        validate="many_to_one"
    )

    sensitivity["Raw_sign_agreement"] = np.where(
        sensitivity.Raw_r.notna()
        & sensitivity.Baseline_raw_r.notna(),
        np.sign(sensitivity.Raw_r)
        == np.sign(sensitivity.Baseline_raw_r),
        np.nan
    )

    sensitivity["Adjusted_sign_agreement"] = np.where(
        sensitivity.Adjusted_slope.notna()
        & sensitivity.Baseline_adjusted_slope.notna(),
        np.sign(sensitivity.Adjusted_slope)
        == np.sign(sensitivity.Baseline_adjusted_slope),
        np.nan
    )

    save(
        sensitivity,
        "13_Annual_sample_size_sensitivity.tsv"
    )

    summary = sensitivity.groupby(
        ["Pathogen", "Minimum_genomes"]
    ).agg(
        Relationships=("ARG", "size"),
        Evaluable_raw=("Raw_r", "count"),
        Evaluable_adjusted=("Adjusted_slope", "count"),
        Raw_sign_agreement=("Raw_sign_agreement", "mean"),
        Adjusted_sign_agreement=(
            "Adjusted_sign_agreement", "mean"
        )
    ).reset_index()

    save(
        summary,
        "14_Annual_sample_size_sensitivity_summary.tsv"
    )

    print(summary.round(4).to_string(index=False))


# =========================================================
# 7. TRAINING-ONLY INDICATOR MODELS
#
# Supplementary retrospective implementation.
# Parameters are fitted without withheld observations.
# =========================================================

def linear(t, a, b):
    return a + b * t


def hill(t, a, b, c, power):

    ratio = (t / c) ** power

    return a + b * ratio / (1 + ratio)


def exponential(t, a, b, c):

    return a + b * np.exp(
        np.clip(c * t, -60, 60)
    )


def gompertz(t, a, b, c, rate):

    return a + b * np.exp(
        -c * np.exp(
            np.clip(-rate * t, -60, 60)
        )
    )


def fit_indicator(training, predictor, test_years):

    d = training[
        ["Year", predictor]
    ].dropna().sort_values("Year")

    if len(d) < 6:
        return None

    year = d.Year.to_numpy(float)
    observed = d[predictor].to_numpy(float)

    scale = np.ptp(observed)

    if scale <= 0:
        return None

    origin = year.min()
    duration = max(year.max() - origin, 1)

    t = (year - origin + 1) / (duration + 1)

    future = (
        np.asarray(test_years, dtype=float)
        - origin + 1
    ) / (duration + 1)

    minimum = observed.min()
    y = (observed - minimum) / scale

    models = [
        (
            "Linear", linear,
            [0, 1],
            ([-10, -20], [10, 20])
        ),
        (
            "Hill_logistic", hill,
            [0, 1, 0.5, 2],
            (
                [-10, -20, 0.001, 0.1],
                [10, 20, 100, 10]
            )
        ),
        (
            "Exponential", exponential,
            [0, 0.2, 1],
            (
                [-10, -20, -10],
                [10, 20, 10]
            )
        ),
        (
            "Gompertz", gompertz,
            [0, 1, 1, 1],
            (
                [-10, -20, 0.001, -10],
                [10, 20, 100, 10]
            )
        )
    ]

    fits = []

    for name, fn, initial, bounds in models:

        try:

            with warnings.catch_warnings():

                warnings.simplefilter("ignore")

                parameters, covariance = curve_fit(
                    fn,
                    t,
                    y,
                    p0=initial,
                    bounds=bounds,
                    maxfev=6000
                )

            fitted = fn(t, *parameters)
            projected = fn(future, *parameters)

            r2 = 1 - (
                np.sum((y - fitted) ** 2)
                / np.sum((y - y.mean()) ** 2)
            )

            if not np.isfinite(projected).all():
                continue

            points = np.quantile(t, [0.1, 0.5, 0.9])

            slope = (
                fn(points + 1e-5, *parameters)
                - fn(points - 1e-5, *parameters)
            ) / 2e-5

            fits.append({
                "Model": name,
                "R2": float(r2),
                "Fitted": fitted,
                "Projected": projected,
                "Slope_sign": np.sign(slope)
            })

        except Exception:
            continue

    if not fits:
        return None

    fits.sort(
        key=lambda item: item["R2"],
        reverse=True
    )

    best = fits[0]

    if best["R2"] <= 0.80:
        return None

    plausible = [
        f for f in fits
        if f["R2"] >= 0.80
    ]

    agreement = np.mean(
        np.array([
            f["Slope_sign"]
            for f in plausible
        ]) == best["Slope_sign"],
        axis=0
    )

    disagreement = np.std(
        np.array([
            f["Fitted"]
            for f in plausible
        ]),
        axis=0
    ).mean()

    if agreement.min() < 0.80:
        return None

    if disagreement > 0.10:
        return None

    return {
        "Model": best["Model"],
        "R2": best["R2"],
        "Plausible_models": len(plausible),
        "Minimum_slope_agreement": agreement.min(),
        "Intermodel_disagreement": disagreement,
        "Forecasts": (
            minimum + scale * best["Projected"]
        )
    }


# =========================================================
# 8. TRAINING-ONLY ARG SCREENING
# =========================================================

def training_gene_task(
    species, gene, g, predictors, cutoff
):

    rows = []

    if (
        len(g) < 6
        or not g.Prevalence.gt(0).any()
    ):
        return rows

    for predictor in predictors:

        d = g[
            ["Year", "Prevalence", predictor]
        ].dropna()

        if len(d) < 6:
            continue

        if (
            d.Prevalence.std() == 0
            or d[predictor].std() == 0
        ):
            continue

        r, p = pearsonr(
            d[predictor],
            d.Prevalence
        )

        if not (
            abs(r) > 0.5 and p < 0.05
        ):
            continue

        seed = SEED + zlib.crc32(
            f"{species}|{gene}|{predictor}|{cutoff}".encode()
        )

        result = fit_association(
            d,
            predictor,
            permutations=N_PERM,
            seed=seed
        )

        if result is None:
            continue

        # Persistence and linear temporal trend
        # baselines use the same matched training years.

        time_beta, time_intercept = np.polyfit(
            d.Year,
            d.Prevalence,
            1
        )

        rows.append({
            "Pathogen": species,
            "ARG": gene,
            "Predictor": predictor,
            "Origin": cutoff,
            **result,
            "Time_slope": time_beta,
            "Time_intercept": time_intercept
        })

    return rows


# =========================================================
# 9. RETROSPECTIVE FORECAST VALIDATION
#
# All training-detected ARGs and the complete indicator
# inventory are screened separately for each origin.
#
# The full-data set of 396 forecasts is NOT used
# to select the hindcast relationships.
# =========================================================

def hindcast(prevalence, classes, historical):

    check(
        historical is not None,
        "Verified historical indicator data unavailable"
    )

    h, predictors = historical

    records = []
    fitted_all = []
    indicator_records = []
    fold_records = []

    for cutoff in ORIGINS:

        test_years = list(
            range(cutoff + 1, min(cutoff + 2, 2025) + 1)
        )

        for species in SPECIES:

            print(
                "\nHINDCAST:",
                species,
                "training through", cutoff,
                "testing", test_years,
                flush=True
            )

            eligible = prevalence.loc[
                prevalence.Pathogen.eq(species)
                & prevalence.Genomes.ge(6)
            ]

            training = eligible.loc[
                eligible.Year.le(cutoff)
            ].copy()

            test = eligible.loc[
                eligible.Year.isin(test_years)
            ].copy()

            training_years = sorted(
                training.Year.unique()
            )

            if len(training_years) < 6:

                fold_records.append({
                    "Pathogen": species,
                    "Origin": cutoff,
                    "Status": "Insufficient training years"
                })

                continue

            check(
                training.Year.max() <= cutoff,
                "Training contains withheld years"
            )

            training_indicators = h.loc[
                h.Year.isin(training_years)
            ].copy()

            # Indicator curve fitting uses earlier years only.

            models = {}

            for predictor in predictors:

                fitted = fit_indicator(
                    training_indicators,
                    predictor,
                    test_years
                )

                if fitted is None:
                    continue

                models[predictor] = fitted

                for year, value in zip(
                    test_years, fitted["Forecasts"]
                ):

                    observed = h.loc[
                        h.Year.eq(year), predictor
                    ]

                    actual = (
                        observed.iloc[0]
                        if len(observed)
                        else np.nan
                    )

                    indicator_records.append({
                        "Pathogen": species,
                        "Origin": cutoff,
                        "Year": year,
                        "Predictor": predictor,
                        "Model": fitted["Model"],
                        "Training_R2": fitted["R2"],
                        "Prediction": value,
                        "Observed": actual,
                        "Absolute_error": abs(value - actual)
                    })

            joined = training.merge(
                training_indicators,
                on="Year",
                validate="many_to_one"
            )

            tasks = list(
                joined.groupby("ARG")
            )

            with parallel_config(
                backend="loky",
                inner_max_num_threads=1
            ):

                result = Parallel(
                    n_jobs=N_JOBS,
                    verbose=5
                )(
                    delayed(training_gene_task)(
                        species,
                        gene,
                        g,
                        predictors,
                        cutoff
                    )
                    for gene, g in tasks
                )

            fitted = pd.DataFrame([
                row
                for group in result
                for row in group
            ])

            if fitted.empty:

                fold_records.append({
                    "Pathogen": species,
                    "Origin": cutoff,
                    "Status": "No fitted associations"
                })

                continue

            # FDR correction includes all successfully
            # fitted training associations, not just
            # those having forecastable indicators.

            class_map = classes[
                ["Pathogen", "ARG", "Antibiotic_class"]
            ].drop_duplicates()

            expanded = fitted.merge(
                class_map,
                on=GKEY,
                validate="many_to_many"
            )

            check(
                expanded[KEY].drop_duplicates().shape[0]
                == len(fitted),
                "Incomplete class mapping"
            )

            expanded["FDR"] = np.nan

            for antibiotic_class, d in expanded.groupby(
                "Antibiotic_class"
            ):

                expanded.loc[d.index, "FDR"] = multipletests(
                    d.Permutation_p,
                    method="fdr_bh"
                )[1]

            q = expanded.groupby(KEY).FDR.min().reset_index()

            fitted = fitted.merge(
                q,
                on=KEY,
                validate="one_to_one"
            )

            fitted["Training_significant"] = (
                fitted.FDR.le(0.10)
            )

            fitted["Indicator_forecastable"] = (
                fitted.Predictor.isin(models)
            )

            fitted_all.append(fitted)

            retained = fitted.loc[
                fitted.Training_significant
                & fitted.Indicator_forecastable
            ]

            before = len(records)

            for row in retained.to_dict("records"):

                predictor = row["Predictor"]

                model = models[predictor]

                for year, x_future in zip(
                    test_years,
                    model["Forecasts"]
                ):

                    actual = test.loc[
                        test.ARG.eq(row["ARG"])
                        & test.Year.eq(year)
                    ]

                    if actual.empty:
                        continue

                    check(
                        len(actual) == 1,
                        "Multiple held-out ARG prevalence values"
                    )

                    if row["Differenced"]:

                        predicted = (
                            row["Last_y"]
                            + row["Intercept"]
                            + row["Slope"] * (
                                x_future - row["Last_x"]
                            ) / row["X_sd"]
                        )

                    else:

                        predicted = (
                            row["Intercept"]
                            + row["Slope"] * (
                                x_future - row["X_mean"]
                            ) / row["X_sd"]
                        )

                    predicted = np.clip(
                        predicted, 0, 100
                    )

                    persistence = row["Last_y"]

                    temporal = np.clip(
                        row["Time_intercept"]
                        + row["Time_slope"] * year,
                        0, 100
                    )

                    observed = float(
                        actual.Prevalence.iloc[0]
                    )

                    records.append({
                        **{
                            k: row[k]
                            for k in KEY
                        },
                        "Origin": cutoff,
                        "Year": year,
                        "Horizon": year - cutoff,
                        "Observed": observed,
                        "Heldout_genomes":
                            int(actual.Genomes.iloc[0]),
                        "Indicator_model": model["Model"],
                        "Training_FDR": row["FDR"],
                        "Training_R2_indicator":
                            model["R2"],
                        "Indicator_prediction": x_future,
                        "ARG_prediction": predicted,
                        "Persistence_prediction":
                            persistence,
                        "Time_trend_prediction":
                            temporal,
                        "Differenced":
                            row["Differenced"]
                    })

            fold_records.append({
                "Pathogen": species,
                "Origin": cutoff,
                "Training_years": len(training_years),
                "Fitted_relationships": len(fitted),
                "Training_significant": int(
                    fitted.Training_significant.sum()
                ),
                "Forecastable_indicators": len(models),
                "Retained_relationships": len(retained),
                "Heldout_predictions": len(records) - before,
                "Status": "Completed"
            })

    save(
        pd.DataFrame(fold_records),
        "15_Hindcast_fold_audit.tsv"
    )

    if fitted_all:

        save(
            pd.concat(fitted_all, ignore_index=True),
            "16_Hindcast_training_associations.tsv"
        )

    save(
        pd.DataFrame(indicator_records),
        "17_Hindcast_indicator_predictions.tsv"
    )

    check(
        len(records) > 0,
        "No eligible held-out predictions were generated"
    )

    d = pd.DataFrame(records)

    save(
        d,
        "18_Hindcast_ARG_predictions.tsv"
    )

    metrics = []

    methods = {
        "Indicator model": "ARG_prediction",
        "Persistence": "Persistence_prediction",
        "Linear time trend": "Time_trend_prediction"
    }

    for species, g in d.groupby("Pathogen"):

        for method, column in methods.items():

            error = g[column] - g.Observed

            metrics.append({
                "Pathogen": species,
                "Model": method,
                "Predictions": len(g),
                "Unique_ARGs": g.ARG.nunique(),
                "Unique_relationships":
                    g[KEY].drop_duplicates().shape[0],
                "MAE_pp": np.mean(abs(error)),
                "RMSE_pp": np.sqrt(
                    np.mean(error ** 2)
                ),
                "Mean_signed_error_pp": error.mean()
            })

    summary = pd.DataFrame(metrics)

    save(summary, "19_Hindcast_prediction_performance.tsv")

    print("\nHELD-OUT FORECAST PERFORMANCE")
    print(summary.round(4).to_string(index=False))

    detailed = []

    for keys, g in d.groupby(
        ["Pathogen", "Origin", "Horizon"]
    ):

        for method, column in methods.items():

            error = g[column] - g.Observed

            detailed.append({
                "Pathogen": keys[0],
                "Origin": keys[1],
                "Horizon": keys[2],
                "Model": method,
                "Predictions": len(g),
                "MAE_pp": abs(error).mean(),
                "RMSE_pp": np.sqrt(
                    np.mean(error ** 2)
                )
            })

    save(
        pd.DataFrame(detailed),
        "20_Hindcast_performance_by_fold.tsv"
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(183 * MM, 78 * MM)
    )

    labels = [
        "Indicator\nmodel",
        "Persistence",
        "Linear\ntrend"
    ]

    for ax, species in zip(axes, SPECIES):

        s = summary.loc[
            summary.Pathogen.eq(species)
        ].set_index("Model").reindex(methods.keys())

        x = np.arange(3)

        ax.bar(
            x - 0.17,
            s.MAE_pp,
            0.32,
            color="#83BD87",
            label="MAE"
        )

        ax.bar(
            x + 0.17,
            s.RMSE_pp,
            0.32,
            color="#12645B",
            label="RMSE"
        )

        ax.set_xticks(x)
        ax.set_xticklabels(labels)

        ax.set_ylabel("Prediction error (pp)")
        ax.set_title(NAMES[species], fontstyle="italic")
        ax.legend()

    fig.tight_layout(pad=1.5)

    savefig(
        fig,
        "Supplementary_Retrospective_Forecast_Validation"
    )


# =========================================================
# 10. ANNOTATION AND BIOPROJECT RECONCILIATION
# =========================================================

def genome_reconciliation(prevalence):

    master_path = (
        FINAL / "00_MASTER_DATABASE"
        / "01_INDIA_ECOLI_KPN_FINAL_MASTER_2025.tsv"
    )

    hits_path = (
        ROOT / "07_AMR_MASTER_India"
        / "INDIA_AMR_FINAL_DETAILED_HITS.tsv"
    )

    master = read(master_path)

    hits = read(hits_path)

    check(
        len(master) == 4982,
        "Master genome inventory differs from 4982"
    )

    if "Year" not in master:

        master["Year"] = pd.to_numeric(
            master.Collection_Year,
            errors="raise"
        ).astype(int)

    required = {
        "Assembly_Accession",
        "Pathogen",
        "Year",
        "BioProject"
    }

    check(
        required.issubset(master.columns),
        "Genome metadata fields unavailable"
    )

    check(
        not master.duplicated(
            ["Assembly_Accession", "Pathogen"]
        ).any(),
        "Duplicate genomes in final master"
    )

    keep = [
        "Assembly_Accession", "Pathogen",
        "Element symbol", "Included_Core_AMR"
    ]

    check(
        set(keep).issubset(hits.columns),
        "Detailed AMR hit schema mismatch"
    )

    flag = hits.Included_Core_AMR.astype(
        str
    ).str.strip().str.lower()

    true_values = {"true", "1", "1.0", "yes", "y"}

    false_values = {
        "false", "0", "0.0", "no", "n"
    }

    check(
        flag.isin(true_values | false_values).all(),
        "Unrecognised core AMR inclusion flags"
    )

    core = hits.loc[
        flag.isin(true_values)
    ].merge(
        master[
            ["Assembly_Accession", "Pathogen"]
        ],
        on=["Assembly_Accession", "Pathogen"],
        validate="many_to_one"
    )

    core = core.rename(
        columns={"Element symbol": "ARG"}
    )

    catalogue = prevalence[GKEY].drop_duplicates()

    audit = core.merge(
        catalogue.assign(In_catalogue=True),
        on=GKEY,
        how="left",
        validate="many_to_one"
    )

    audit["Catalogue_status"] = np.where(
        audit.In_catalogue.eq(True),
        "Included in final ARG catalogue",
        "Outside final ARG catalogue"
    )

    annotation_summary = audit.groupby(
        ["Pathogen", "Catalogue_status"]
    ).size().rename("Hit_records").reset_index()

    save(
        annotation_summary,
        "21_AMRFinderPlus_catalogue_reconciliation.tsv"
    )

    save(
        audit.loc[
            ~audit.In_catalogue.eq(True)
        ],
        "22_AMRFinderPlus_outside_catalogue_records.tsv"
    )

    print(annotation_summary.to_string(index=False))

    # Reconstruct binary gene carriage from detailed hits.

    presence = audit.loc[
        audit.In_catalogue.eq(True),
        ["Assembly_Accession", "Pathogen", "ARG"]
    ].drop_duplicates()

    known = presence.merge(
        master[
            [
                "Assembly_Accession", "Pathogen",
                "Year", "BioProject"
            ]
        ],
        on=["Assembly_Accession", "Pathogen"],
        validate="many_to_one"
    )

    positives = known.groupby(
        ["Pathogen", "ARG", "Year"]
    ).size().rename(
        "Reconstructed_positive"
    ).reset_index()

    verification = prevalence.merge(
        positives,
        on=["Pathogen", "ARG", "Year"],
        how="left",
        validate="one_to_one"
    )

    verification["Reconstructed_positive"] = (
        verification.Reconstructed_positive.fillna(0)
    )

    mismatch = verification.loc[
        verification.Positive_genomes
        != verification.Reconstructed_positive
    ]

    save(
        mismatch,
        "23_Genome_prevalence_reconciliation_errors.tsv"
    )

    check(
        mismatch.empty,
        "Reconstructed gene carriage differs from "
        "the original annual prevalence database"
    )

    return master, presence


# =========================================================
# 11. BIOPROJECT-BALANCED SENSITIVITY
# =========================================================

def bioproject_sensitivity(
    genomic, significant, historical
):

    check(
        genomic is not None,
        "Genome-level reconciliation incomplete"
    )

    check(
        historical is not None,
        "Historical indicators unavailable"
    )

    master, presence = genomic
    h, predictors = historical

    all_balanced = []
    concentrations = []

    for species in SPECIES:

        m = master.loc[
            master.Pathogen.eq(species)
        ].copy()

        valid = (
            m.BioProject.notna()
            & ~m.BioProject.astype(
                str
            ).str.strip().str.lower().isin([
                "", "na", "nan", "none",
                "unknown", "not available", "-"
            ])
        )

        m = m.loc[valid].copy()

        p = presence.loc[
            presence.Pathogen.eq(species)
        ]

        matrix = pd.crosstab(
            p.Assembly_Accession,
            p.ARG
        ).clip(upper=1)

        matrix = matrix.reindex(
            m.Assembly_Accession,
            fill_value=0
        )

        matrix.index = m.Assembly_Accession

        matrix["Year"] = m.Year.to_numpy()
        matrix["BioProject"] = m.BioProject.to_numpy()

        genes = [
            c for c in matrix.columns
            if c not in ["Year", "BioProject"]
        ]

        projects = matrix.groupby(
            ["Year", "BioProject"]
        )[genes].mean()

        balanced = (
            100 * projects.groupby("Year").mean()
        )

        pooled = (
            100 * matrix.groupby("Year")[genes].mean()
        )

        project_n = matrix.groupby(
            ["Year", "BioProject"]
        ).size().rename("Genomes").reset_index()

        coverage = project_n.groupby("Year").agg(
            Known_project_genomes=("Genomes", "sum"),
            BioProjects=("BioProject", "size"),
            Largest_project=("Genomes", "max")
        ).reset_index()

        coverage["Largest_project_share_percent"] = (
            100 * coverage.Largest_project
            / coverage.Known_project_genomes
        )

        coverage["Pathogen"] = species

        concentrations.append(coverage)

        b = balanced.rename_axis(
            "Year"
        ).reset_index().melt(
            id_vars="Year",
            var_name="ARG",
            value_name="Balanced_prevalence"
        )

        p = pooled.rename_axis(
            "Year"
        ).reset_index().melt(
            id_vars="Year",
            var_name="ARG",
            value_name="Known_project_pooled_prevalence"
        )

        merged = b.merge(
            p,
            on=["Year", "ARG"],
            validate="one_to_one"
        ).merge(
            coverage,
            on="Year",
            validate="many_to_one"
        )

        all_balanced.append(merged)

    balanced = pd.concat(
        all_balanced, ignore_index=True
    )

    concentration = pd.concat(
        concentrations, ignore_index=True
    )

    save(
        concentration,
        "24_Annual_BioProject_sampling_concentration.tsv"
    )

    save(
        balanced,
        "25_BioProject_balanced_ARG_prevalence.tsv"
    )

    # Compare equal-project and genome-weighted
    # prevalence on exactly the same known-project years.

    groups = {
        key: g
        for key, g in balanced.groupby(GKEY)
    }

    rows = []

    for row in significant.itertuples(index=False):

        g = groups.get((row.Pathogen, row.ARG))

        if g is None:
            continue

        d = g.loc[
            g.Known_project_genomes.ge(6)
            & g.BioProjects.ge(2)
        ].merge(
            h[["Year", row.Predictor]],
            on="Year"
        ).dropna(
            subset=[row.Predictor]
        )

        a = fit_association(
            d.rename(columns={
                "Balanced_prevalence": "Prevalence"
            }),
            row.Predictor
        )

        b = fit_association(
            d.rename(columns={
                "Known_project_pooled_prevalence": "Prevalence"
            }),
            row.Predictor
        )

        raw_a = valid_r(
            d[row.Predictor],
            d.Balanced_prevalence
        )

        raw_b = valid_r(
            d[row.Predictor],
            d.Known_project_pooled_prevalence
        )

        slope_a = a["Slope"] if a else np.nan
        slope_b = b["Slope"] if b else np.nan

        rows.append({
            "Pathogen": row.Pathogen,
            "ARG": row.ARG,
            "Predictor": row.Predictor,
            "Matched_years": len(d),
            "Balanced_raw_r": raw_a,
            "Pooled_raw_r": raw_b,
            "Balanced_adjusted_slope": slope_a,
            "Pooled_adjusted_slope": slope_b,
            "Adjusted_sign_agreement":
                np.sign(slope_a) == np.sign(slope_b)
                if np.isfinite(slope_a)
                and np.isfinite(slope_b)
                else np.nan
        })

    comparison = pd.DataFrame(rows)

    save(
        comparison,
        "26_BioProject_association_sensitivity.tsv"
    )

    check(
        not comparison.empty,
        "No BioProject sensitivity results"
    )

    summary = comparison.groupby(
        "Pathogen"
    ).agg(
        Relationships=("ARG", "size"),
        Evaluable=("Balanced_adjusted_slope", "count"),
        Comparable_models=(
            "Adjusted_sign_agreement", "count"
        ),
        Sign_agreement=(
            "Adjusted_sign_agreement", "mean"
        )
    ).reset_index()

    save(
        summary,
        "27_BioProject_sensitivity_summary.tsv"
    )

    print(summary.round(4).to_string(index=False))


# =========================================================
# 12. REVISED PCA USING COMPLETE ANNUAL OBSERVATIONS
#
# No pairwise-matrix correction.
# All retained variables use the same first-difference
# transformation and common calendar interval.
# =========================================================

def revised_pca(historical):

    check(
        historical is not None,
        "Verified historical indicators unavailable"
    )

    h, predictors = historical

    x = h.set_index(
        "Year"
    ).reindex(PCA_YEARS)[predictors]

    retained = []
    audit = []

    for predictor in predictors:

        s = x[predictor]

        if s.isna().any():

            status = "Missing common-period observations"

        elif s.diff().dropna().std() == 0:

            status = "Constant first differences"

        else:

            retained.append(predictor)
            status = "Retained"

        audit.append({
            "Predictor": predictor,
            "Status": status,
            "Common_years": len(PCA_YEARS)
        })

    save(
        pd.DataFrame(audit),
        "28_Revised_PCA_indicator_audit.tsv"
    )

    check(
        len(retained) >= 3,
        "Insufficient complete indicators for PCA"
    )

    delta = x[retained].diff().dropna()

    z = (
        (delta - delta.mean())
        / delta.std(ddof=1)
    )

    check(
        np.isfinite(z.to_numpy()).all(),
        "Nonfinite PCA input"
    )

    u, singular, vt = np.linalg.svd(
        z.to_numpy(),
        full_matrices=False
    )

    eigenvalues = (
        singular ** 2
        / (len(z) - 1)
    )

    fraction = (
        eigenvalues / eigenvalues.sum()
    )

    components = [
        f"PC{i + 1}"
        for i in range(len(fraction))
    ]

    explained = pd.DataFrame({
        "Component": components,
        "Eigenvalue": eigenvalues,
        "Explained_variance_percent": 100 * fraction,
        "Cumulative_variance_percent":
            100 * np.cumsum(fraction)
    })

    loadings = pd.DataFrame(
        vt.T * np.sqrt(eigenvalues),
        index=retained,
        columns=components
    ).rename_axis("Predictor").reset_index()

    save(
        z.rename_axis("Year").reset_index(),
        "29_Revised_PCA_standardised_input.tsv"
    )

    save(
        explained,
        "30_Revised_PCA_explained_variance.tsv"
    )

    save(
        loadings,
        "31_Revised_PCA_loadings.tsv"
    )

    print("\nPCA indicators:", len(retained))
    print("Differenced annual observations:", len(z))
    print("Matrix rank:", np.linalg.matrix_rank(z))
    print(explained.round(4).to_string(index=False))

    fig, ax = plt.subplots(
        figsize=(95 * MM, 80 * MM)
    )

    ax.bar(
        np.arange(len(explained)) + 1,
        explained.Explained_variance_percent,
        color="#12645B"
    )

    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance (%)")

    fig.tight_layout()

    savefig(
        fig,
        "Supplementary_Complete_Observation_PCA"
    )


# =========================================================
# 13. SUPPLEMENTARY EXCEL WORKBOOKS
#
# Numerical data only.
# Missing files are explicitly recorded.
# =========================================================

def excel_consolidation():

    packages = {

        "Supplementary_Data_1_Genomic_AMR": [
            (
                "Genome_master",
                FINAL / "00_MASTER_DATABASE"
                / "01_INDIA_ECOLI_KPN_FINAL_MASTER_2025.tsv"
            ),
            (
                "ARG_class_mapping",
                STATS / "01_ARG_antibiotic_class_mapping.tsv"
            ),
            (
                "Annotation_audit",
                OUT / "21_AMRFinderPlus_catalogue_reconciliation.tsv"
            )
        ],

        "Supplementary_Data_2_Indicators": [
            (
                "Historical_indicators",
                OUT / "12_Verified_historical_67_indicators.tsv"
            ),
            (
                "Indicator_eligibility",
                STATS / "02_Indicator_eligibility.tsv"
            ),
            (
                "Source_verification",
                OUT / "11_Historical_indicator_source_audit.tsv"
            )
        ],

        "Supplementary_Data_3_ARG_Prevalence": [
            (
                "Annual_ARG_prevalence",
                FINAL / "05_FIGURE_SOURCE_DATA"
                / "01_Annual_individual_ARG_prevalence.tsv"
            ),
            (
                "Project_balanced",
                OUT / "25_BioProject_balanced_ARG_prevalence.tsv"
            )
        ],

        "Supplementary_Data_4_Associations": [
            (
                "All_tested_relationships",
                STATS / "03_All_unique_ARG_indicator_tests.tsv"
            ),
            (
                "Classwise_FDR",
                STATS / "04_Classwise_FDR_all_fitted_models.tsv"
            ),
            (
                "Significant_classwise",
                STATS / "05_Reference_significant_associations.tsv"
            ),
            (
                "Unique_significant",
                STATS / "06_Unique_significant_ARG_indicator_pairs.tsv"
            )
        ],

        "Supplementary_Data_5_Indicator_Models": [
            (
                "All_four_models",
                FORECAST / "01_All_four_indicator_model_fits.tsv"
            ),
            (
                "Model_selection",
                FORECAST / "02_Indicator_model_selection.tsv"
            ),
            (
                "Annual_forecasts",
                FORECAST / "03_Indicator_forecasts_2050.tsv"
            ),
            (
                "Historical_training",
                FORECAST / "04_Indicator_historical_training_values.tsv"
            ),
            (
                "Forecast_decisions",
                FORECAST / "05_All_452_indicator_forecast_decisions.tsv"
            )
        ],

        "Supplementary_Data_6_ARG_Forecasts": [
            (
                "Annual_forecasts",
                FORECAST / "14_All_ARG_forecasts_2026_2050.tsv"
            ),
            (
                "Endpoints",
                FORECAST / "15_ARG_forecast_endpoints.tsv"
            ),
            (
                "Median_direction",
                OUT / "01_All_396_verified_median_forecasts.tsv"
            ),
            (
                "All_77_ARG_summary",
                OUT / "03_All_77_median_ARG_classifications.tsv"
            ),
            (
                "Simulation_uncertainty",
                OUT / "08_All_396_forecast_uncertainty.tsv"
            ),
            (
                "Main_figure_source",
                SOURCE4 / "13_Heatmap_annual_forecast_source_data.tsv"
            ),
            (
                "Main_figure_uncertainty",
                OUT / "09_Main_78_forecast_uncertainty.tsv"
            )
        ]
    }

    sensitivity = []

    for path in sorted(OUT.glob("*.tsv")):

        if path.name.startswith((
            "05_", "06_", "07_", "10_",
            "13_", "14_", "15_", "16_",
            "17_", "18_", "19_", "20_",
            "23_", "24_", "26_", "27_",
            "28_", "29_", "30_", "31_"
        )):

            sensitivity.append((
                path.stem[:31], path
            ))

    external = FORECAST / "EXTERNAL_INDICATOR_VALIDATION"

    for path in sorted(external.glob("*.tsv")):

        sensitivity.append((
            ("External_" + path.stem)[:31],
            path
        ))

    packages[
        "Supplementary_Data_7_Validation_and_Sensitivity"
    ] = sensitivity

    manifest = []

    for filename, sheets in packages.items():

        path = EXCEL / (filename + ".xlsx")

        available = [
            (name, source)
            for name, source in sheets
            if source.is_file()
        ]

        for name, source in sheets:

            manifest.append({
                "Workbook": filename,
                "Sheet": name,
                "Source": str(source),
                "Status":
                    "Available"
                    if source.is_file()
                    else "Missing"
            })

        if not available:
            continue

        # For the Windows/local environment.
        # Requires pandas and openpyxl.

        with pd.ExcelWriter(
            path,
            engine="openpyxl"
        ) as writer:

            sheet_names = set()

            for name, source in available:

                d = read(source)

                name = name[:31]

                base = name

                counter = 1

                while name in sheet_names:

                    name = (
                        base[:27]
                        + "_" + str(counter)
                    )

                    counter += 1

                sheet_names.add(name)

                check(
                    len(d) < 1048576,
                    f"Excel row limit: {source}"
                )

                d.to_excel(
                    writer,
                    sheet_name=name,
                    index=False
                )

                ws = writer.sheets[name]

                ws.freeze_panes = "A2"
                ws.auto_filter.ref = ws.dimensions

                from openpyxl.styles import (
                    Font, PatternFill, Alignment
                )

                from openpyxl.utils import get_column_letter

                for cell in ws[1]:

                    cell.font = Font(
                        name="Arial",
                        size=10,
                        bold=True,
                        color="FFFFFF"
                    )

                    cell.fill = PatternFill(
                        "solid",
                        fgColor="12645B"
                    )

                    cell.alignment = Alignment(
                        vertical="center",
                        wrap_text=True
                    )

                ws.row_dimensions[1].height = 30

                for i, column in enumerate(d.columns, 1):

                    values = d[column].head(
                        200
                    ).astype(str)

                    width = min(
                        48,
                        max(
                            12,
                            len(str(column)) + 2,
                            max((len(str(x)) for x in values if pd.notna(x)), default=0) + 2
                            if len(values)
                            else 12
                        )
                    )

                    ws.column_dimensions[
                        get_column_letter(i)
                    ].width = width

        print("SAVED EXCEL:", path.name, flush=True)

    manifest = pd.DataFrame(manifest)

    save(
        manifest,
        "32_Supplementary_workbook_manifest.tsv"
    )

    missing = manifest.Status.eq("Missing").sum()

    check(
        missing == 0,
        f"{missing} supplementary source files missing; "
        "available worksheets were exported"
    )


# =========================================================
# 14. REPRODUCIBILITY INVENTORY
#
# Local inventory only.
# No GitHub upload or public release is performed.
# =========================================================

def reproducibility_inventory():

    rows = []

    candidates = set(
        ROOT.glob("FINAL_*.py")
    )

    candidates.update(
        SCRIPTS.rglob("*.py")
    )

    local_scripts = REPRO / "scripts"

    local_scripts.mkdir(
        parents=True, exist_ok=True
    )

    for path in sorted(candidates):

        digest = sha256(path)

        destination = (
            local_scripts
            / f"{path.stem}_{digest[:8]}.py"
        )

        shutil.copy2(path, destination)

        rows.append({
            "Original_path": str(path),
            "Review_copy": str(destination),
            "SHA256": digest,
            "Bytes": path.stat().st_size
        })

    save(
        pd.DataFrame(rows),
        "33_Reproducibility_script_inventory.tsv"
    )

    shutil.copy2(
        OUT / "33_Reproducibility_script_inventory.tsv",
        REPRO / "script_inventory.tsv"
    )

    import subprocess
    import sys

    environment = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        capture_output=True,
        text=True
    )

    (
        REPRO / "requirements_snapshot.txt"
    ).write_text(
        environment.stdout,
        encoding="utf-8"
    )

    (
        REPRO / "README_REVIEW_REQUIRED.txt"
    ).write_text(
        """
INDIA AMR 2050 REPRODUCIBILITY INVENTORY

This directory contains candidate analysis scripts.

Before uploading to GitHub:

1. Identify final scripts versus superseded versions.
2. Replace absolute machine-specific paths.
3. Review files for credentials and private information.
4. Confirm input-file schemas and source licences.
5. Document execution order.
6. Retain attribution to Baker et al. and SalmonellaChina.
7. Review applicable AGPL-3.0 obligations.
8. Test the workflow in a clean environment.

This inventory is not yet a fully tested public repository.
No data or code have been uploaded to GitHub.
""".strip(),
        encoding="utf-8"
    )


# =========================================================
# 15. FINAL METHODOLOGICAL AND COMPLETION REPORT
# =========================================================

def final_report():

    report = pd.DataFrame(STATUS)

    save(
        report,
        "00_FINAL_VALIDATION_COMPLETION_REPORT.tsv"
    )

    notes = """
FINAL VALIDATION: INTERPRETATION AND LIMITATIONS

1. The original 396 ARG forecasts are unchanged.

2. Increasing classifications describe median
   trajectory direction, not statistical significance.

3. Paired Monte Carlo probabilities describe
   uncertainty under the fitted simulation model.

4. Simulation percentile ranges are not automatically
   calibrated frequentist prediction intervals.

5. The supplementary retrospective analysis uses
   training-only association screening, classwise FDR
   correction and mathematical indicator fitting.

6. Hindcast selection uses an add-one empirical
   permutation p-value correction and an independent
   implementation of the four model families.

7. The retrospective analysis evaluates point
   predictions over one- and two-year horizons.
   It does not establish 25-year forecast accuracy
   or Monte Carlo interval calibration.

8. Indicator predictions in the additional hindcast
   implementation are not physically clipped.
   ARG predictions are bounded to 0-100%.

9. Historical datasets may have been retrospectively
   revised. This is not a real-time vintage validation.

10. Sample-size and BioProject analyses evaluate
    selected historical associations descriptively.
    They are not independent significance discoveries.

11. The revised PCA uses common annual observations
    and first differences without pairwise-matrix
    eigenvalue correction. It remains exploratory.

12. Records outside the plotted ARG catalogue are
    identified, but their biological exclusion reasons
    require review of the original annotation policy.

13. Supplementary Excel workbooks contain available
    source tables. Missing inputs are explicitly listed.

14. Genomic sampling remains potentially unrepresentative
    of the national clinical population.

15. None of these analyses establishes causality or
    substitutes for matched phenotypic resistance data.

16. The four main figures have not been modified.
"""

    (
        QC / "FINAL_MANUSCRIPT_VALIDATION_METHODS.txt"
    ).write_text(
        notes.strip() + "\n\n" + report.to_string(index=False),
        encoding="utf-8"
    )

    print("\n" + "=" * 80)
    print("FINAL VALIDATION COMPLETION REPORT")
    print("=" * 80)

    print(report.to_string(index=False))

    incomplete = report.loc[
        report.Status.ne("Completed")
    ]

    print("\nCompleted stages:", len(report) - len(incomplete))
    print("Incomplete stages:", len(incomplete))

    if len(incomplete):

        print(
            "\nATTENTION: Some analyses require further "
            "input verification. Partial results were retained."
        )

    else:

        print(
            "\nAll programmed validation stages completed."
        )

    print("\nSTATISTICAL RESULTS:", OUT)
    print("SUPPLEMENTARY FIGURES:", FIG)
    print("EXCEL WORKBOOKS:", EXCEL)
    print("REPRODUCIBILITY INVENTORY:", REPRO)


# =========================================================
# MAIN EXECUTION
# =========================================================

def main():

    print("=" * 80)
    print("INDIA AMR 2050 FINAL MANUSCRIPT VALIDATION")
    print("CPU workers:", N_JOBS)
    print("=" * 80)

    primary = run_stage(
        "Primary database verification",
        load_primary
    )

    if primary is None:

        final_report()
        return

    (
        annual,
        endpoints,
        prevalence,
        significant,
        classes
    ) = primary

    median = run_stage(
        "Median-based forecast robustness",
        median_audit,
        annual,
        endpoints
    )

    run_stage(
        "Monte Carlo uncertainty and clipping",
        simulation_audit,
        annual,
        median
    )

    historical = run_stage(
        "Historical indicator source verification",
        historical_source,
        prevalence,
        endpoints
    )

    run_stage(
        "Annual sample-size sensitivity",
        sampling_sensitivity,
        prevalence,
        significant,
        historical
    )

    run_stage(
        "Retrospective forecasting",
        hindcast,
        prevalence,
        classes,
        historical
    )

    genomic = run_stage(
        "Genome and annotation reconciliation",
        genome_reconciliation,
        prevalence
    )

    run_stage(
        "BioProject-balanced sensitivity",
        bioproject_sensitivity,
        genomic,
        significant,
        historical
    )

    run_stage(
        "Revised complete-observation PCA",
        revised_pca,
        historical
    )

    run_stage(
        "Supplementary Excel consolidation",
        excel_consolidation
    )

    destination = (
        SCRIPTS / Path(__file__).name
    )

    if destination.resolve() != Path(__file__).resolve():

        shutil.copy2(
            Path(__file__),
            destination
        )

    run_stage(
        "Reproducibility inventory",
        reproducibility_inventory
    )

    final_report()


if __name__ == "__main__":
    main()