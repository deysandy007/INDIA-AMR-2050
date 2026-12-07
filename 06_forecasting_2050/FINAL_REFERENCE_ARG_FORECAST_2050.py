import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from pathlib import Path
import re
import shutil
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

from statsmodels.tsa.stattools import adfuller, kpss
from joblib import Parallel, delayed

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(r"D:\India AMR")

FINAL = ROOT / "INDIA_AMR_FINAL_MANUSCRIPT"

STATS = FINAL / "06_STATISTICAL_RESULTS"
SOURCE = FINAL / "05_FIGURE_SOURCE_DATA"

OUT = STATS / "FORECAST_2050"

IND_SIM = OUT / "INDICATOR_SIMULATIONS"
ARG_SIM = OUT / "ARG_SIMULATIONS"

QC = FINAL / "10_QC_AND_LIMITATIONS"
SCRIPTS = FINAL / "07_PYTHON_SCRIPTS"

for folder in [OUT, ARG_SIM, QC, SCRIPTS]:
    folder.mkdir(parents=True, exist_ok=True)

THREADS = 16
SEED = 2026
N_SIM = 10000

YEARS = np.arange(2026, 2051)

EXPECTED = {
    "ECO": 238,
    "KPN": 158
}

# =========================================================
# COMMON FUNCTIONS
# =========================================================

def read(path):

    assert path.is_file(), f"Missing file: {path}"

    return pd.read_csv(
        path,
        sep="\t",
        low_memory=False
    )


def save(frame, filename):

    frame.to_csv(
        OUT / filename,
        sep="\t",
        index=False,
        na_rep="NA"
    )

    print("SAVED:", filename)


def boolean(value):

    value = str(value).strip().lower()

    if value in ["true", "1", "1.0", "yes"]:
        return True

    if value in ["false", "0", "0.0", "no"]:
        return False

    raise ValueError(f"Invalid Boolean: {value}")


def direction(change):

    if change > 1e-8:
        return "Increasing"

    if change < -1e-8:
        return "Decreasing"

    return "Unchanged"


# =========================================================
# 1. VERIFY ORIGINAL REGRESSION SCALE
#
# Numerical verification only.
# Saved statistical models are not replaced.
#
# Determine whether the original prevalence
# was stored as percentage or proportion.
#
# Verify original standardisation, intercept,
# slope, R2 and HAC standard errors.
# =========================================================

def verify_regression(row, historical, annual):

    species = row["Pathogen"]
    gene = row["ARG"]
    predictor = row["Predictor"]

    h = historical[["Year", predictor]].copy()

    h.columns = ["Year", "Indicator"]

    a = annual.loc[
        annual.Pathogen.eq(species)
        & annual.ARG.eq(gene)
        & annual.Genomes.ge(6),
        ["Year", "Genomes", "Positive_genomes"]
    ].copy()

    data = a.merge(
        h,
        on="Year",
        how="inner",
        validate="one_to_one"
    ).dropna().sort_values("Year")

    expected_years = [
        int(v)
        for v in re.findall(
            r"\b\d{4}\b",
            str(row["Years"])
        )
    ]

    assert data.Year.tolist() == expected_years, (
        species, gene, predictor,
        "Historical year mismatch"
    )

    x = data.Indicator.to_numpy(dtype=float)

    prevalence = (
        100
        * data.Positive_genomes.to_numpy(dtype=float)
        / data.Genomes.to_numpy(dtype=float)
    )

    mu = float(row["Indicator_mean"])
    sd = float(row["Indicator_SD"])

    assert np.isfinite(mu)
    assert np.isfinite(sd) and sd > 0

    differenced = boolean(row["Is_differenced"])

    saved_parameters = np.array([
        float(row["Intercept"]),
        float(row["Slope_per_SD"])
    ])

    saved_se = np.array([
        float(row["Intercept_HAC_SE"]),
        float(row["Slope_HAC_SE"])
    ])

    assert np.isfinite(saved_parameters).all()
    assert np.isfinite(saved_se).all()
    assert (saved_se >= 0).all()

    if differenced:

        candidates = [
            ("Differenced_standardised_levels",
             np.diff(x)/sd, 0.0),

            ("Standardised_differences",
             (np.diff(x)-mu)/sd, mu)
        ]

    else:

        candidates = [
            ("Standardised_levels",
             (x-mu)/sd, mu)
        ]

    matches = []

    for scale in [1.0, 100.0]:

        # Scale = 1 means regression in percent.
        # Scale = 100 means regression in proportions.

        y = prevalence/scale

        if differenced:
            y = np.diff(y)

        for transformation, xx, center in candidates:

            if len(xx) != int(row["Model_observations"]):
                continue

            design = sm.add_constant(
                xx,
                has_constant="add"
            )

            model = sm.OLS(y, design).fit(
                cov_type="HAC",
                cov_kwds={"maxlags": 1}
            )

            parameters_match = np.allclose(
                model.params,
                saved_parameters,
                rtol=1e-5,
                atol=1e-7
            )

            se_match = np.allclose(
                model.bse,
                saved_se,
                rtol=1e-5,
                atol=1e-7
            )

            r2_match = np.isclose(
                model.rsquared,
                float(row["R_squared"]),
                rtol=1e-5,
                atol=1e-7
            )

            if parameters_match and se_match and r2_match:

                matches.append({
                    "Transformation": transformation,
                    "Prevalence_multiplier": scale,
                    "Center": center,
                    "SD": sd,
                    "Differenced": differenced,
                    "Last_year": int(data.Year.iloc[-1]),
                    "Last_prevalence_percent":
                        float(prevalence[-1]),
                    "Last_indicator":
                        float(x[-1]),
                    "Historical_years": len(data),
                    "Model_observations": len(xx),
                    "Verification": "PASS"
                })

    assert matches, (
        f"Regression verification failed: "
        f"{species} | {gene} | {predictor}. "
        "Check original transformation before forecasting."
    )

    result = matches[0]

    result["Pathogen"] = species
    result["ARG"] = gene
    result["Predictor"] = predictor

    assert result["Last_year"] == int(
        row["Last_observed_year"]
    )

    return result


# =========================================================
# 2. STATIONARITY DIAGNOSTICS
#
# Reference trend analysis uses the median
# simulated trajectory.
#
# Diagnostics are not additional eligibility gates.
# =========================================================

def stationarity(series):

    series = np.asarray(series, dtype=float)

    result = {
        "ADF_P": np.nan,
        "KPSS_P": np.nan,
        "ADF_stationary": None,
        "KPSS_stationary": None,
        "Stationarity_result": "",
        "Forecast_direction": "",
        "Diagnostic_error": ""
    }

    result["Forecast_direction"] = direction(
        series[-1]-series[0]
    )

    if np.ptp(series) <= 1e-10:

        result["Stationarity_result"] = "Constant"

        return result

    try:

        with warnings.catch_warnings():

            warnings.simplefilter("ignore")

            pa = float(
                adfuller(
                    series,
                    autolag="AIC"
                )[1]
            )

            pk = float(
                kpss(
                    series,
                    regression="c",
                    nlags="auto"
                )[1]
            )

        a = pa < 0.05
        k = pk >= 0.05

        if a and k:

            status = "Both support stationarity"

        elif not a and not k:

            status = "Both support nonstationarity"

        else:

            status = "Discordant stationarity tests"

        result.update({
            "ADF_P": pa,
            "KPSS_P": pk,
            "ADF_stationary": a,
            "KPSS_stationary": k,
            "Stationarity_result": status
        })

    except Exception as exc:

        result["Stationarity_result"] = "Test unavailable"

        result["Diagnostic_error"] = str(exc)

    return result


# =========================================================
# 3. ARG MONTE CARLO SIMULATION
# =========================================================

def project_arg(row, verification, pair_id):

    species = row["Pathogen"]
    gene = row["ARG"]
    predictor = row["Predictor"]

    simulation_path = IND_SIM / row["Simulation_file"]

    assert simulation_path.is_file(), simulation_path

    with np.load(
        simulation_path,
        allow_pickle=False
    ) as f:

        forecast_years = f["years"]

        matrix = f["simulations"]

        raw_indicator = f["raw_simulations"]

        simulation_ids = f["simulation_ids"]

    positions = [
        int(np.where(forecast_years == y)[0][0])
        for y in YEARS
    ]

    X = matrix[:, positions]

    X_raw = raw_indicator[:, positions]

    n_sim = len(X)

    assert 0 < n_sim <= N_SIM
    assert X.shape[1] == 25
    assert np.isfinite(X).all()

    # Recover verified original model scale.

    prevalence_scale = verification[
        "Prevalence_multiplier"
    ]

    sd = verification["SD"]

    center = verification["Center"]

    last_x = verification["Last_indicator"]

    last_y = verification[
        "Last_prevalence_percent"
    ]

    last_year = verification["Last_year"]

    differenced = verification["Differenced"]

    n_model = verification[
        "Model_observations"
    ]

    intercept = (
        float(row["Intercept"])*prevalence_scale
    )

    slope = (
        float(row["Slope_per_SD"])*prevalence_scale
    )

    intercept_se = (
        float(row["Intercept_HAC_SE"])
        * prevalence_scale
    )

    slope_se = (
        float(row["Slope_HAC_SE"])
        * prevalence_scale
    )

    # Reproducible independent normal draws.
    # Use identical random deviates for sensitivity
    # comparisons.

    rng = np.random.default_rng(
        SEED+pair_id
    )

    z0 = rng.standard_normal(n_sim)
    z1 = rng.standard_normal(n_sim)

    # -----------------------------------------------------
    # PRIMARY REFERENCE-STYLE REGRESSION UNCERTAINTY
    # -----------------------------------------------------

    reference_factor = np.sqrt(n_model)

    b0 = (
        intercept
        + z0*intercept_se*reference_factor
    )[:, None]

    b1 = (
        slope
        + z1*slope_se*reference_factor
    )[:, None]

    # -----------------------------------------------------
    # CONVENTIONAL STANDARD-ERROR SENSITIVITY
    # -----------------------------------------------------

    c0 = (
        intercept+z0*intercept_se
    )[:, None]

    c1 = (
        slope+z1*slope_se
    )[:, None]

    elapsed = (
        YEARS-last_year
    )[None, :]

    if differenced:

        # Use the last actual indicator level.
        # Do not use the final first-differenced value
        # as if it were an observed indicator level.

        change = X-last_x

        transformed = (
            change-center
        )/sd

        primary_raw = (
            last_y
            + b0
            + b1*transformed
        )

        conventional_raw = (
            last_y
            + c0
            + c1*transformed
        )

        # Sensitivity: accumulate annual intercepts.
        # Annual differenced indicator changes telescope
        # to the difference from the historical baseline.

        cumulative_raw = (
            last_y
            + b0*elapsed
            + b1*(change-center*elapsed)/sd
        )

        raw_indicator_sensitivity = (
            last_y
            + b0
            + b1*(X_raw-last_x-center)/sd
        )

    else:

        transformed = (
            X-center
        )/sd

        primary_raw = (
            b0+b1*transformed
        )

        conventional_raw = (
            c0+c1*transformed
        )

        cumulative_raw = primary_raw.copy()

        raw_indicator_sensitivity = (
            b0+b1*(X_raw-center)/sd
        )

    for name, arr in [

        ("Primary", primary_raw),

        ("Conventional", conventional_raw),

        ("Cumulative", cumulative_raw),

        ("Raw indicator sensitivity",
         raw_indicator_sensitivity)

    ]:

        assert np.isfinite(arr).all(), (
            species, gene, predictor,
            name, "Nonfinite ARG projection"
        )

    # -----------------------------------------------------
    # PHYSICAL PREVALENCE BOUNDS
    # -----------------------------------------------------

    below = primary_raw < 0

    above = primary_raw > 100

    primary = np.clip(
        primary_raw,
        0,
        100
    )

    conventional = np.clip(
        conventional_raw,
        0,
        100
    )

    cumulative = np.clip(
        cumulative_raw,
        0,
        100
    )

    raw_sensitivity = np.clip(
        raw_indicator_sensitivity,
        0,
        100
    )

    assert np.isfinite(primary).all()
    assert primary.min() >= 0
    assert primary.max() <= 100

    # -----------------------------------------------------
    # SAVE PRIMARY MONTE CARLO MATRICES
    # -----------------------------------------------------

    filename = (
        f"{species}_ARG_pair_{pair_id:04d}.npz"
    )

    np.savez_compressed(
        ARG_SIM / filename,
        years=YEARS,
        prevalence_percent=primary,
        simulation_ids=simulation_ids
    )

    # -----------------------------------------------------
    # ANNUAL FORECAST STATISTICS
    # -----------------------------------------------------

    quantiles = np.percentile(
        primary,
        [5, 50, 95],
        axis=0
    )

    conventional_q = np.percentile(
        conventional,
        [5, 50, 95],
        axis=0
    )

    means = primary.mean(axis=0)

    conventional_means = conventional.mean(axis=0)

    cumulative_means = cumulative.mean(axis=0)

    raw_sensitivity_means = raw_sensitivity.mean(axis=0)

    clipped = (below | above).mean(axis=0)

    indicator_clipped = np.not_equal(
        X,
        X_raw
    ).mean(axis=0)

    records = []

    common = {
        "Pathogen": species,
        "ARG": gene,
        "Predictor": predictor,
        "Domain": row["Domain"],
        "Significant_classes":
            row["Significant_classes"],
        "Indicator_model": row["Best_model"],
        "Indicator_R2": row["Best_R2"],
        "Class_FDR": row["Class_FDR"],
        "Raw_Pearson_R": row["Raw_Pearson_R"],
        "Model_Pearson_R": row["Model_Pearson_R"],
        "Is_differenced": differenced,
        "Calendar_gap_flag": boolean(
            row["Differencing_across_calendar_gap"]
        ),
        "Last_observed_year": last_year,
        "Last_observed_prevalence": last_y,
        "Finite_simulations": n_sim,
        "ARG_simulation_file": filename
    }

    for j, year in enumerate(YEARS):

        records.append({
            **common,
            "Year": int(year),
            "Mean_prevalence": means[j],
            "Median_prevalence": quantiles[1, j],
            "P05": quantiles[0, j],
            "P95": quantiles[2, j],

            "Conventional_SE_mean":
                conventional_means[j],

            "Conventional_SE_P05":
                conventional_q[0, j],

            "Conventional_SE_P95":
                conventional_q[2, j],

            "Cumulative_sensitivity_mean":
                cumulative_means[j],

            "Unbounded_indicator_sensitivity_mean":
                raw_sensitivity_means[j],

            "ARG_clipped_fraction": clipped[j],

            "ARG_clipped_to_zero_fraction":
                below[:, j].mean(),

            "ARG_clipped_to_100_fraction":
                above[:, j].mean(),

            "Indicator_clipped_fraction":
                indicator_clipped[j]
        })

    # -----------------------------------------------------
    # 2050 ENDPOINT COMPARISONS
    # -----------------------------------------------------

    change_2050 = means[-1]-last_y

    endpoint = {
        **common,

        "Forecast_2026": means[0],

        "Forecast_2030":
            means[np.where(YEARS == 2030)[0][0]],

        "Forecast_2040":
            means[np.where(YEARS == 2040)[0][0]],

        "Forecast_2050": means[-1],

        "Median_2050": quantiles[1, -1],

        "P05_2050": quantiles[0, -1],

        "P95_2050": quantiles[2, -1],

        "Change_to_2050_pp": change_2050,

        "Direction": direction(change_2050),

        "Forecast_period_mean_direction":
            direction(means[-1]-means[0]),

        "Forecast_period_median_direction":
            direction(
                quantiles[1, -1]-quantiles[1, 0]
            ),

        "Conventional_SE_2050":
            conventional_means[-1],

        "Conventional_SE_direction":
            direction(conventional_means[-1]-last_y),

        "Cumulative_sensitivity_2050":
            cumulative_means[-1],

        "Cumulative_sensitivity_direction":
            direction(cumulative_means[-1]-last_y),

        "Unbounded_indicator_sensitivity_2050":
            raw_sensitivity_means[-1],

        "Unbounded_indicator_sensitivity_direction":
            direction(raw_sensitivity_means[-1]-last_y),

        "ARG_clipped_fraction_2050":
            clipped[-1],

        "Indicator_clipped_fraction_2050":
            indicator_clipped[-1],

        "ARG_boundary_fraction_2050":
            np.mean(
                (primary[:, -1] == 0)
                | (primary[:, -1] == 100)
            ),

        "Simulated_probability_increase":
            np.mean(primary[:, -1] > last_y+1e-8),

        "Simulated_probability_decrease":
            np.mean(primary[:, -1] < last_y-1e-8),

        "Simulated_probability_unchanged":
            np.mean(
                np.abs(primary[:, -1]-last_y) <= 1e-8
            )
    }

    endpoint["High_ARG_clipping"] = bool(
        clipped[-1] >= 0.5
    )

    endpoint["High_indicator_clipping"] = bool(
        indicator_clipped[-1] >= 0.5
    )

    endpoint["Conventional_direction_agrees"] = (
        endpoint["Direction"]
        == endpoint["Conventional_SE_direction"]
    )

    endpoint["Cumulative_direction_agrees"] = (
        endpoint["Direction"]
        == endpoint["Cumulative_sensitivity_direction"]
    )

    endpoint["Unbounded_indicator_direction_agrees"] = (
        endpoint["Direction"]
        == endpoint[
            "Unbounded_indicator_sensitivity_direction"
        ]
    )

    # -----------------------------------------------------
    # TREND DIAGNOSTICS
    # -----------------------------------------------------

    arg_diag = stationarity(
        quantiles[1]
    )

    indicator_diag = stationarity(
        np.median(X, axis=0)
    )

    diagnostic = {
        **common,
        **{
            "ARG_"+k: v
            for k, v in arg_diag.items()
        },
        **{
            "Indicator_"+k: v
            for k, v in indicator_diag.items()
        }
    }

    return records, endpoint, diagnostic


# =========================================================
# MAIN PIPELINE
# =========================================================

def main():

    print("="*85)
    print("REFERENCE ARG FORECASTING THROUGH 2050")
    print("="*85)

    all_pairs = read(
        OUT / "05_All_452_indicator_forecast_decisions.tsv"
    )

    pairs = read(
        OUT / "06_ARG_indicator_pairs_ready_for_projection.tsv"
    )

    historical = read(
        SOURCE / "02_Expanded_historical_master.tsv"
    )

    annual = read(
        SOURCE / "01_Annual_individual_ARG_prevalence.tsv"
    )

    assert len(all_pairs) == 452
    assert len(pairs) == 396

    assert pairs.groupby(
        "Pathogen"
    ).size().to_dict() == EXPECTED

    assert pairs.groupby(
        "Pathogen"
    ).ARG.nunique().to_dict() == {
        "ECO": 50,
        "KPN": 27
    }

    assert not pairs.duplicated([
        "Pathogen", "ARG", "Predictor"
    ]).any()

    pairs = pairs.sort_values([
        "Pathogen", "ARG", "Predictor"
    ]).reset_index(drop=True)

    rows = pairs.to_dict("records")

    print("Original retained associations:", len(all_pairs))
    print("Forecastable associations:", len(pairs))
    print("Species-specific ARGs:", 77)
    print("Distinct indicators:", pairs.Predictor.nunique())
    print("CPU workers:", THREADS)

    # =====================================================
    # 4. VERIFY REGRESSION PARAMETER SCALES
    # =====================================================

    print("\nVERIFYING ALL SAVED REGRESSION PARAMETERS")

    verified = []

    for i, row in enumerate(rows, start=1):

        record = verify_regression(
            row,
            historical,
            annual
        )

        record["Pair_ID"] = i

        verified.append(record)

        if i % 50 == 0 or i == len(rows):

            print(
                f"Regression verification: "
                f"{i}/{len(rows)}"
            )

    verification_table = pd.DataFrame(verified)

    save(
        verification_table,
        "13_ARG_regression_scale_verification.tsv"
    )

    print(
        verification_table.groupby([
            "Transformation",
            "Prevalence_multiplier"
        ]).size().to_string()
    )

    print("\nALL REGRESSION SCALE CHECKS PASSED")

    # =====================================================
    # 5. RUN PARALLEL MONTE CARLO PROJECTIONS
    # =====================================================

    print("\nSTARTING ARG MONTE CARLO SIMULATIONS")

    outputs = Parallel(
        n_jobs=THREADS,
        backend="loky",
        verbose=10
    )(
        delayed(project_arg)(
            row,
            verification,
            i
        )
        for i, (row, verification) in enumerate(
            zip(rows, verified),
            start=1
        )
    )

    annual_records = []
    endpoint_records = []
    diagnostic_records = []

    for records, endpoint, diagnostic in outputs:

        annual_records.extend(records)

        endpoint_records.append(endpoint)

        diagnostic_records.append(diagnostic)

    forecasts = pd.DataFrame(annual_records)

    endpoints = pd.DataFrame(endpoint_records)

    diagnostics = pd.DataFrame(diagnostic_records)

    assert len(forecasts) == 396*25
    assert len(endpoints) == 396
    assert len(diagnostics) == 396

    assert forecasts.Mean_prevalence.between(
        0, 100
    ).all()

    assert forecasts.P05.between(0, 100).all()
    assert forecasts.P95.between(0, 100).all()

    assert forecasts.P05.le(
        forecasts.Median_prevalence
    ).all()

    assert forecasts.Median_prevalence.le(
        forecasts.P95
    ).all()

    save(
        forecasts,
        "14_All_ARG_forecasts_2026_2050.tsv"
    )

    save(
        endpoints,
        "15_ARG_forecast_endpoints.tsv"
    )

    save(
        diagnostics,
        "16_ARG_forecast_trend_diagnostics.tsv"
    )

    # =====================================================
    # 6. SUMMARISE FORECASTS AT THE ARG LEVEL
    # =====================================================

    arg_records = []

    for (species, gene), group in endpoints.groupby([
        "Pathogen", "ARG"
    ]):

        inc = int(
            group.Direction.eq("Increasing").sum()
        )

        dec = int(
            group.Direction.eq("Decreasing").sum()
        )

        unchanged = int(
            group.Direction.eq("Unchanged").sum()
        )

        if inc == len(group):

            status = "Consistently increasing"

        elif dec == len(group):

            status = "Consistently decreasing"

        elif unchanged == len(group):

            status = "Consistently unchanged"

        else:

            status = "Mixed direction"

        arg_records.append({
            "Pathogen": species,
            "ARG": gene,
            "Forecastable_indicators":
                group.Predictor.nunique(),

            "Indicator_domains":
                group.Domain.nunique(),

            "Increasing_pairs": inc,
            "Decreasing_pairs": dec,
            "Unchanged_pairs": unchanged,

            "Direction_agreement": status,

            "Minimum_2050":
                group.Forecast_2050.min(),

            "Maximum_2050":
                group.Forecast_2050.max(),

            "High_ARG_clipping_pairs":
                group.High_ARG_clipping.sum(),

            "High_indicator_clipping_pairs":
                group.High_indicator_clipping.sum(),

            "Conventional_direction_agreement":
                group.Conventional_direction_agrees.mean(),

            "Cumulative_direction_agreement":
                group.Cumulative_direction_agrees.mean(),

            "Unbounded_indicator_direction_agreement":
                group.Unbounded_indicator_direction_agrees.mean()
        })

    arg_summary = pd.DataFrame(arg_records)

    assert len(arg_summary) == 77

    save(
        arg_summary,
        "17_ARG_level_forecast_summary.tsv"
    )

    # =====================================================
    # 7. SPECIES SUMMARY
    # =====================================================

    species_summary = endpoints.groupby(
        "Pathogen"
    ).agg(

        Forecasted_pairs=("ARG", "size"),

        Forecasted_ARGs=("ARG", "nunique"),

        Increasing_pairs=(
            "Direction",
            lambda x: x.eq("Increasing").sum()
        ),

        Decreasing_pairs=(
            "Direction",
            lambda x: x.eq("Decreasing").sum()
        ),

        Unchanged_pairs=(
            "Direction",
            lambda x: x.eq("Unchanged").sum()
        ),

        High_ARG_clipping_pairs=(
            "High_ARG_clipping", "sum"
        ),

        High_indicator_clipping_pairs=(
            "High_indicator_clipping", "sum"
        )

    ).reset_index()

    save(
        species_summary,
        "18_ARG_forecasting_species_summary.tsv"
    )

    direction_summary = pd.crosstab(
        arg_summary.Pathogen,
        arg_summary.Direction_agreement
    ).reset_index()

    save(
        direction_summary,
        "19_ARG_direction_agreement_summary.tsv"
    )

    # =====================================================
    # 8. SENSITIVITY AND NUMERICAL WARNINGS
    #
    # Flags do not remove primary forecasts.
    # =====================================================

    flagged = endpoints.loc[

        endpoints.High_ARG_clipping

        | endpoints.High_indicator_clipping

        | ~endpoints.Conventional_direction_agrees

        | ~endpoints.Cumulative_direction_agrees

        | ~endpoints.Unbounded_indicator_direction_agrees

    ].copy()

    save(
        flagged,
        "20_ARG_forecast_sensitivity_and_warnings.tsv"
    )

    sensitivity = pd.DataFrame([

        {
            "Comparison": "Conventional standard errors",
            "Pairs": len(endpoints),
            "Direction_agrees":
                endpoints.Conventional_direction_agrees.sum()
        },

        {
            "Comparison": "Cumulative differenced projection",
            "Pairs": int(endpoints.Is_differenced.sum()),
            "Direction_agrees":
                endpoints.loc[
                    endpoints.Is_differenced,
                    "Cumulative_direction_agrees"
                ].sum()
        },

        {
            "Comparison": "Unbounded indicator simulation",
            "Pairs": len(endpoints),
            "Direction_agrees":
                endpoints.Unbounded_indicator_direction_agrees.sum()
        }

    ])

    sensitivity["Agreement_percent"] = (
        100*sensitivity.Direction_agrees
        / sensitivity.Pairs.replace(0, np.nan)
    )

    save(
        sensitivity,
        "21_ARG_forecast_sensitivity_summary.tsv"
    )

    # =====================================================
    # 9. RECORD FORECAST DECISIONS FOR ALL 452 PAIRS
    # =====================================================

    decisions = all_pairs.merge(

        endpoints[[
            "Pathogen",
            "ARG",
            "Predictor",
            "Forecast_2050",
            "P05_2050",
            "P95_2050",
            "Direction",
            "High_ARG_clipping",
            "High_indicator_clipping"
        ]],

        on=["Pathogen", "ARG", "Predictor"],

        how="left",

        validate="one_to_one"

    )

    decisions["ARG_projection_generated"] = (
        decisions.Forecast_2050.notna()
    )

    assert len(decisions) == 452

    assert decisions.ARG_projection_generated.sum() == 396

    save(
        decisions,
        "22_All_452_final_ARG_forecast_decisions.tsv"
    )

    # =====================================================
    # 10. METHODOLOGICAL DOCUMENTATION
    # =====================================================

    report = f"""
REFERENCE-STYLE ARG FORECASTING THROUGH 2050

Reference:
Baker et al. Nature Communications (2026)
DOI: 10.1038/s41467-026-78346-7

Original associations: 452
Forecasted relationships: {len(endpoints)}
Species-specific forecasted ARGs: {len(arg_summary)}
Forecast years: 2026-2050
Monte Carlo iterations requested per relationship: 10000

All saved regression transformations, coefficients,
HAC standard errors and R-squared values were verified
numerically against the original historical observations.

No regression coefficients or statistical significance
decisions were replaced.

Primary simulations use independent normal draws of
regression intercepts and slopes with standard deviations
equal to the saved HAC standard errors multiplied by
the square root of the transformed model sample size.

This follows the published feature Monte Carlo convention.

Parameter covariance and residual prediction uncertainty
are not propagated.

For first-differenced regressions, the primary forecast
uses the last observed ARG prevalence plus one regression
intercept and the modelled change associated with the
indicator difference from the last observed indicator level.

The published regression code stores the final transformed
indicator value. For differenced models this is a difference,
not an indicator level. Our implementation instead anchors
the projection to the actual last observed indicator level.

This is an explicit adaptation, not byte-for-byte replication.

All prevalence simulations are bounded between 0 and 100%.

Simulated indicator trajectories use previously applied
indicator physical bounds.

Sensitivity analyses:
1. Conventional regression standard errors.
2. Cumulative annual intercept contribution in differenced
   models.
3. Indicator trajectories before physical clipping.

These are diagnostic sensitivity calculations, not
additional model eligibility criteria.

Endpoint direction is defined relative to the last
matched historical ARG observation.

Forecast-period mean and median direction from
2026 to 2050 are also recorded separately.

ADF and KPSS tests applied to median projected series
at the 5% significance level.

Discordant stationarity tests are reported without assigning
an unsupported definitive time-series classification.

These tests characterise simulated trajectories; they do
not validate the forecasts against independent observations.

High clipping is flagged when at least 50% of simulations
require physical truncation at the 2050 endpoint.

High ARG clipping pairs:
{endpoints.High_ARG_clipping.sum()}

High indicator clipping pairs:
{endpoints.High_indicator_clipping.sum()}

Sensitivity summary:

{sensitivity.to_string(index=False)}

All 396 model-eligible associations are retained.

No averaging across indicators to create a single national
ARG forecast has been performed.

Model-specific projections are conditional extrapolations.

The 5th-95th percentile ranges are simulation uncertainty
ranges rather than validated prediction intervals.

The probability of increase is the fraction of simulated
trajectories exceeding the historical baseline, conditional
on the model assumptions.

No causal relationship inferred.

No phenotypic resistance prevalence or disease burden
forecast generated.

No climate-based forecasts supported by the selected
indicator fitting criteria.

Representative-indicator sensitivity analysis and PCA
component-specificity permutation analysis remain pending.
"""

    (
        QC / "ARG_forecast_2050_methods_and_limitations.txt"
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
    # 11. FINAL CONSOLE SUMMARY
    # =====================================================

    print("\n"+"="*85)
    print("FINAL ARG FORECASTING COMPLETED")
    print("="*85)

    print("\nSPECIES SUMMARY")
    print(species_summary.to_string(index=False))

    print("\nARG DIRECTION AGREEMENT")
    print(direction_summary.to_string(index=False))

    print("\nSENSITIVITY SUMMARY")
    print(sensitivity.round(4).to_string(index=False))

    print("\nFORECAST STATIONARITY DIAGNOSTICS")

    print(
        diagnostics.ARG_Stationarity_result
        .value_counts().to_string()
    )

    print("\nTOP 15 PROJECTED INCREASES")

    columns = [
        "Pathogen",
        "ARG",
        "Predictor",
        "Last_observed_year",
        "Last_observed_prevalence",
        "Forecast_2050",
        "Change_to_2050_pp",
        "P05_2050",
        "P95_2050",
        "ARG_clipped_fraction_2050"
    ]

    print(
        endpoints.sort_values(
            "Change_to_2050_pp",
            ascending=False
        )[columns].head(15)
        .round(4).to_string(index=False)
    )

    print("\nTOP 15 PROJECTED DECREASES")

    print(
        endpoints.sort_values(
            "Change_to_2050_pp"
        )[columns].head(15)
        .round(4).to_string(index=False)
    )

    print("\nTOTAL RESULTS")

    print("Original associations:", len(all_pairs))

    print("Forecasted associations:", len(endpoints))

    print("Forecasted species-specific ARGs:", len(arg_summary))

    print(
        "Distinct forecasted ARG symbols:",
        endpoints.ARG.nunique()
    )

    print(
        "Distinct indicators:",
        endpoints.Predictor.nunique()
    )

    print(
        "First-differenced relationships:",
        endpoints.Is_differenced.sum()
    )

    print(
        "Increasing relationships:",
        endpoints.Direction.eq("Increasing").sum()
    )

    print(
        "Decreasing relationships:",
        endpoints.Direction.eq("Decreasing").sum()
    )

    print(
        "Unchanged relationships:",
        endpoints.Direction.eq("Unchanged").sum()
    )

    print(
        "High ARG clipping relationships:",
        endpoints.High_ARG_clipping.sum()
    )

    print(
        "High indicator clipping relationships:",
        endpoints.High_indicator_clipping.sum()
    )

    print(
        "Relationships with sensitivity warnings:",
        len(flagged)
    )

    print("Annual forecast rows:", len(forecasts))

    print(
        "Minimum finite simulation count:",
        endpoints.Finite_simulations.min()
    )

    print(
        "Maximum finite simulation count:",
        endpoints.Finite_simulations.max()
    )

    print("Regression verification: PASSED")

    print("Original association results modified: NO")

    print("Additional forecast eligibility filters: NONE")

    print("Representative-indicator sensitivity: PENDING")

    print("PCA specificity permutations: PENDING")

    print("Forecast endpoint: 2050")

    print("CPU workers:", THREADS)

    print("\nOUTPUT DIRECTORY:", OUT)

    print("\nARG SIMULATION MATRICES:", ARG_SIM)


if __name__ == "__main__":

    main()