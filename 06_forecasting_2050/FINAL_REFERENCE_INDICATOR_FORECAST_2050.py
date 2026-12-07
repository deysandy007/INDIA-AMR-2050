import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from pathlib import Path
import json
import shutil
import warnings

import numpy as np
import pandas as pd

from scipy.optimize import curve_fit
from scipy.special import expit
from joblib import Parallel, delayed

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(r"D:\India AMR")

FINAL = ROOT / "INDIA_AMR_FINAL_MANUSCRIPT"

SOURCE = FINAL / "05_FIGURE_SOURCE_DATA"
STATS = FINAL / "06_STATISTICAL_RESULTS"

OUT = STATS / "FORECAST_2050"

SIMULATIONS = OUT / "INDICATOR_SIMULATIONS"

QC = FINAL / "10_QC_AND_LIMITATIONS"
SCRIPTS = FINAL / "07_PYTHON_SCRIPTS"

for folder in [OUT, SIMULATIONS, QC, SCRIPTS]:
    folder.mkdir(parents=True, exist_ok=True)

HISTORICAL = (
    SOURCE / "02_Expanded_historical_master.tsv"
)

REGISTRY = (
    SOURCE / "01_Indicator_source_registry.tsv"
)

ANNUAL = (
    SOURCE / "01_Annual_individual_ARG_prevalence.tsv"
)

ASSOCIATIONS = (
    STATS / "06_Unique_significant_ARG_indicator_pairs.tsv"
)

THREADS = 16
SEED = 2026

N_SIM = 10000

HISTORICAL_END = 2025
FORECAST_END = 2050

MIN_OBSERVATIONS = 5
MIN_GENOMES = 6

R2_THRESHOLD = 0.80

SLOPE_AGREEMENT = 0.80

MAX_DISAGREEMENT = 0.10

FORECAST_YEARS = np.arange(
    2026, FORECAST_END+1
)

MODELS = [
    "Hill_logistic",
    "Linear",
    "Exponential",
    "Gompertz"
]

# =========================================================
# 1. MATHEMATICAL FUNCTIONS
# =========================================================

def linear(x, m, c):

    return m*x+c


def hill(x, a, b, c, d):

    # Numerically stable Hill growth function.

    x = np.asarray(x, dtype=float)

    tiny = np.finfo(float).tiny

    log_ratio = (

        np.log(np.maximum(x, tiny))

        - np.log(np.maximum(d, tiny))

    )

    fraction = expit(c*log_ratio)

    fraction = np.where(
        (x == 0) & (c > 0),
        0.0,
        fraction
    )

    return a+b*fraction


def exponential(x, a, b, c):

    return a*np.exp(b*x)+c


def gompertz(x, a, b, c):

    return a*np.exp(
        -b*np.exp(-c*x)
    )


FUNCTIONS = {

    "Linear": linear,

    "Hill_logistic": hill,

    "Exponential": exponential,

    "Gompertz": gompertz

}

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


def serialize(values):

    return json.dumps(
        np.asarray(values).tolist()
    )


def calculate_r2(y, predicted):

    if not np.isfinite(predicted).all():

        return np.nan

    total = np.sum(
        (y-y.mean())**2
    )

    residual = np.sum(
        (y-predicted)**2
    )

    if total <= 0:

        return np.nan

    return float(
        1-residual/total
    )

# =========================================================
# 2. INDICATOR FORECAST BOUNDS
#
# These bounds are specific to the Indian indicators.
# They are explicitly saved for reproducibility.
#
# No arbitrary extrapolation ceiling is imposed
# on GDP, population or production indices.
# =========================================================

PERCENT_BOUNDED = {

    "Agricultural_Land_Percent",

    "Agricultural_Employment",

    "Urban_Population_Percent",

    "Population_Aged_0_14",

    "Population_Aged_65_Plus",

    "Unemployment_Percent",

    "Poverty_National_Line",

    "Gini_Index",

    "Adult_Literacy",

    "Out_of_Pocket_Health_Expenditure_Percent",

    "Private_Health_Expenditure_Percent",

    "External_Health_Expenditure_Percent",

    "DPT_Immunisation_Percent",

    "Measles_Immunisation",

    "Hepatitis_B_Immunisation",

    "HIV_Prevalence",

    "Undernourishment_Percent",

    "Electricity_Access",

    "Internet_Use",

    "Basic_Drinking_Water_Percent",

    "Safely_Managed_Water_Percent",

    "Basic_Sanitation_Percent",

    "Safely_Managed_Sanitation_Percent",

    "Open_Defecation_Percent",

    "Basic_Handwashing_Facilities_Percent"

}

SIGNED_INDICATORS = {

    "Temperature_C",

    "Marine__ERSST_Mean_SST_C",

    "Population_Growth",

    "Urban_Population_Growth",

    "Rural_Population_Growth",

    "GDP_Growth_Percent",

    "GDP_Per_Capita_Growth",

    "Inflation_Percent"

}


def get_bounds(predictor):

    if predictor in PERCENT_BOUNDED:

        return 0.0, 100.0, "Bounded percentage"

    if predictor in SIGNED_INDICATORS:

        return -np.inf, np.inf, (
            "No imposed bounds"
        )

    return 0.0, np.inf, (
        "Nonnegative indicator; no upper ceiling"
    )

# =========================================================
# 3. FIT FOUR HISTORICAL MODELS
# =========================================================

def fit_indicator(task):

    pathogen = task["Pathogen"]

    predictor = task["Predictor"]

    years = np.asarray(
        task["Years"],
        dtype=int
    )

    observed = np.asarray(
        task["Values"],
        dtype=float
    )

    n = len(years)

    first_year = int(years.min()) if n else None

    last_year = int(years.max()) if n else None

    decision = {

        "Pathogen": pathogen,

        "Predictor": predictor,

        "Domain": task["Domain"],

        "Historical_years": n,

        "Years": ";".join(map(str, years)),

        "First_year": first_year,

        "Last_year": last_year,

        "Forecastable": False,

        "Status": "",

        "Best_model": "",

        "Best_R2": np.nan,

        "Qualifying_models": 0,

        "Consistent": None,

        "Slope_agreement_10": np.nan,

        "Slope_agreement_50": np.nan,

        "Slope_agreement_90": np.nan,

        "Disagreement": np.nan,

        "Consistency_note": "",

        "Normalization_offset": np.nan,

        "Normalization_range": np.nan

    }

    fits = []

    fitted = []

    if (

        n < MIN_OBSERVATIONS

        or np.unique(observed).size < 2

    ):

        decision["Status"] = (
            "Insufficient historical observations"
        )

        return decision, fits, None

    # Fit using actual elapsed calendar years.
    # This preserves gaps between genomic years.

    x = years-first_year

    # Numerical scaling for indicators with
    # very large units such as population and GDP.

    offset = float(observed.min())

    value_range = float(
        observed.max()-observed.min()
    )

    y = (observed-offset)/value_range

    decision["Normalization_offset"] = offset

    decision["Normalization_range"] = value_range

    for model in MODELS:

        record = {

            "Pathogen": pathogen,

            "Predictor": predictor,

            "Model": model,

            "R2": np.nan,

            "Qualifies": False,

            "Finite_parameter_SE": False,

            "Parameters": "",

            "Parameter_SE": "",

            "Status": "",

            "Error": ""

        }

        try:

            with warnings.catch_warnings():

                warnings.simplefilter("ignore")

                with np.errstate(
                    over="ignore",
                    invalid="ignore",
                    divide="ignore"
                ):

                    if model == "Linear":

                        p, cov = curve_fit(

                            linear,

                            x,

                            y,

                            maxfev=20000

                        )

                    elif model == "Hill_logistic":

                        p, cov = curve_fit(

                            hill,

                            x,

                            y,

                            bounds=(

                                [-1000, -1000, 0, 0],

                                [1000, 1000, 10, 1000]

                            ),

                            maxfev=20000

                        )

                    elif model == "Exponential":

                        p, cov = curve_fit(

                            exponential,

                            x,

                            y,

                            bounds=(

                                [-1e6, -10, -1e6],

                                [1e6, 10, 1e6]

                            ),

                            maxfev=20000

                        )

                    else:

                        span = max(
                            float(x.max()-x.min()),
                            1.0
                        )

                        p, cov = curve_fit(

                            gompertz,

                            x,

                            y,

                            p0=[

                                1.1,

                                1.0,

                                min(0.2, 2/span)

                            ],

                            bounds=(

                                [1.0, 1e-6, 1e-6],

                                [10.0, 100.0, 5.0]

                            ),

                            maxfev=40000

                        )

                    predicted = FUNCTIONS[model](
                        x, *p
                    )

                    r2 = calculate_r2(
                        y, predicted
                    )

                    se = np.sqrt(
                        np.diag(cov)
                    )

            finite_se = (

                np.isfinite(se).all()

                and (se >= 0).all()

            )

            record.update({

                "R2": r2,

                "Qualifies": bool(

                    np.isfinite(r2)

                    and r2 >= R2_THRESHOLD

                ),

                "Finite_parameter_SE": bool(finite_se),

                "Parameters": serialize(p),

                "Parameter_SE": serialize(se),

                "Status": "Fitted"

            })

            if np.isfinite(r2):

                fitted.append({

                    "Model": model,

                    "R2": r2,

                    "Parameters": p,

                    "SE": se,

                    "Predicted": predicted,

                    "Finite_SE": finite_se

                })

        except Exception as exc:

            record["Status"] = "Fit failed"

            record["Error"] = str(exc)

        fits.append(record)

    if not fitted:

        decision["Status"] = "All models failed"

        return decision, fits, None

    best = max(

        fitted,

        key=lambda item: item["R2"]

    )

    decision["Best_model"] = best["Model"]

    decision["Best_R2"] = best["R2"]

    plausible = [

        item

        for item in fitted

        if item["R2"] >= R2_THRESHOLD

    ]

    decision["Qualifying_models"] = len(
        plausible
    )

    if best["R2"] <= R2_THRESHOLD:

        decision["Status"] = (
            "Best model R2 not above 0.80"
        )

        return decision, fits, None

    # =====================================================
    # 4. FUNCTIONAL-FORM CONSISTENCY
    # =====================================================

    if len(plausible) == 1:

        decision["Consistent"] = True

        decision["Consistency_note"] = (
            "Single qualifying model; "
            "intermodel comparison not applicable"
        )

        decision["Disagreement"] = 0.0

    else:

        positions = [

            int(round(q*(n-1)))

            for q in [0.1, 0.5, 0.9]

        ]

        signs = []

        for item in plausible:

            gradient = np.gradient(

                item["Predicted"],

                x

            )

            selected = gradient[positions]

            sign = np.where(

                np.abs(selected) < 1e-12,

                0,

                np.sign(selected)

            )

            signs.append(sign)

        signs = np.asarray(signs)

        agreements = []

        for j in range(3):

            _, counts = np.unique(

                signs[:, j],

                return_counts=True

            )

            agreements.append(

                counts.max()/counts.sum()

            )

        curves = np.vstack([

            item["Predicted"]

            for item in plausible

        ])

        disagreement = float(

            np.mean(

                np.std(

                    curves,

                    axis=0,

                    ddof=0

                )

            )

            / (y.max()-y.min())

        )

        consistent = (

            min(agreements) >= SLOPE_AGREEMENT

            and disagreement <= MAX_DISAGREEMENT

        )

        decision.update({

            "Consistent": bool(consistent),

            "Slope_agreement_10": agreements[0],

            "Slope_agreement_50": agreements[1],

            "Slope_agreement_90": agreements[2],

            "Disagreement": disagreement,

            "Consistency_note":
                "Compared all qualifying models"

        })

        if not consistent:

            decision["Status"] = (
                "Functional-form inconsistency"
            )

            return decision, fits, None

    if not best["Finite_SE"]:

        decision["Status"] = (

            "Best model parameter uncertainty "

            "not numerically estimable"

        )

        return decision, fits, None

    decision["Forecastable"] = True

    decision["Status"] = (
        "Eligible for Monte Carlo"
    )

    return decision, fits, best

# =========================================================
# 5. MONTE CARLO INDICATOR FORECAST
# =========================================================

def simulate_indicator(decision, best, task_id):

    rng = np.random.default_rng(

        SEED+task_id

    )

    predictor = decision["Predictor"]

    pathogen = decision["Pathogen"]

    model = best["Model"]

    first_year = decision["First_year"]

    # Use a full annual forecast trajectory from the
    # last observed indicator year through 2050.

    future_years = np.arange(

        decision["Last_year"]+1,

        FORECAST_END+1

    )

    x = future_years-first_year

    parameters = np.asarray(
        best["Parameters"]
    )

    uncertainty = np.asarray(
        best["SE"]
    )

    # Reference method uses independent normal
    # parameter draws with fitted standard errors.

    draws = rng.normal(

        loc=parameters,

        scale=uncertainty,

        size=(N_SIM, len(parameters))

    )

    p = draws.copy()

    if model == "Hill_logistic":

        # Retain the nonnegative Hill parameters.

        p[:, 2] = np.maximum(
            p[:, 2], 0
        )

        p[:, 3] = np.maximum(
            p[:, 3], 0
        )

    with np.errstate(

        over="ignore",

        invalid="ignore",

        divide="ignore"

    ):

        if model == "Linear":

            normalized = (

                p[:, 0, None]*x[None, :]

                + p[:, 1, None]

            )

        elif model == "Hill_logistic":

            a = p[:, 0, None]
            b = p[:, 1, None]
            c = p[:, 2, None]
            d = p[:, 3, None]

            tiny = np.finfo(float).tiny

            ratio = (

                np.log(

                    np.maximum(x[None, :], tiny)

                )

                - np.log(np.maximum(d, tiny))

            )

            normalized = a+b*expit(c*ratio)

        elif model == "Exponential":

            normalized = (

                p[:, 0, None]

                * np.exp(

                    p[:, 1, None]*x[None, :]

                )

                + p[:, 2, None]

            )

        else:

            normalized = (

                p[:, 0, None]

                * np.exp(

                    -p[:, 1, None]

                    * np.exp(

                        -p[:, 2, None]*x[None, :]

                    )

                )

            )

        # Return to original indicator units.

        raw = (

            decision["Normalization_offset"]

            + decision["Normalization_range"]

            * normalized

        )

    low, high, bound_note = get_bounds(

        predictor

    )

    finite = np.isfinite(raw)

    below = finite & (raw < low)

    above = finite & (raw > high)

    bounded = np.clip(

        raw,

        low,

        high

    )

    # Nonfinite simulations remain missing.
    # Do not silently replace numerical failures
    # with a zero or a physical boundary.

    bounded[~finite] = np.nan

    valid_trajectories = np.isfinite(

        bounded

    ).all(axis=1)

    finite_n = int(
        valid_trajectories.sum()
    )

    filename = (

        f"{pathogen}_indicator_{task_id:03d}.npz"

    )

    decision.update({

        "Simulation_file": filename,

        "Physical_minimum": low,

        "Physical_maximum": high,

        "Bounds_description": bound_note,

        "Requested_simulations": N_SIM,

        "Finite_simulations": finite_n,

        "Finite_simulation_fraction":
            finite_n/N_SIM,

        "Nonfinite_value_fraction":
            float((~finite).mean()),

        "Fraction_indicator_values_clipped":
            float((below | above).mean()),

        "Clipped_fraction_2050":
            float((below[:, -1] | above[:, -1]).mean())

    })

    if finite_n == 0:

        decision["Forecastable"] = False

        decision["Status"] = (
            "No finite simulation trajectories"
        )

        return decision, []

    # Preserve complete trajectories only, keeping
    # their original simulation row identifiers.

    np.savez_compressed(

        SIMULATIONS / filename,

        years=future_years,

        simulations=bounded[valid_trajectories],

        raw_simulations=raw[valid_trajectories],

        simulation_ids=np.where(

            valid_trajectories

        )[0],

        parameter_draws=draws[valid_trajectories]

    )

    result = []

    valid_matrix = bounded[valid_trajectories]

    for j, year in enumerate(future_years):

        arr = valid_matrix[:, j]

        quantiles = np.percentile(

            arr,

            [5, 50, 95]

        )

        result.append({

            "Pathogen": pathogen,

            "Predictor": predictor,

            "Domain": decision["Domain"],

            "Year": int(year),

            "Mean": float(arr.mean()),

            "Median": float(quantiles[1]),

            "P05": float(quantiles[0]),

            "P95": float(quantiles[2]),

            "Model": model,

            "R2": decision["Best_R2"],

            "Finite_simulations": finite_n,

            "Clipped_fraction": float(

                (below[:, j] | above[:, j]).mean()

            ),

            "Nonfinite_fraction": float(

                (~finite[:, j]).mean()

            ),

            "Post_historical_cutoff":

                bool(year > HISTORICAL_END)

        })

    decision["Status"] = "Forecast generated"

    return decision, result

# =========================================================
# MAIN PIPELINE
# =========================================================

def main():

    print("="*85)

    print("REFERENCE INDICATOR FORECASTING TO 2050")

    print("="*85)

    historical = read(HISTORICAL)

    registry = read(REGISTRY)

    annual = read(ANNUAL)

    pairs = read(ASSOCIATIONS)

    assert len(pairs) == 452

    assert pairs.Predictor.nunique() == 63

    assert len(registry) == 67

    assert historical.Year.is_unique

    assert historical.Year.max() == 2025

    assert not pairs.duplicated([

        "Pathogen",

        "ARG",

        "Predictor"

    ]).any()

    assert pairs.groupby("Pathogen").size().to_dict() == {

        "ECO": 265,

        "KPN": 187

    }

    assert pairs.groupby("Pathogen").ARG.nunique().to_dict() == {

        "ECO": 63,

        "KPN": 38

    }

    historical = historical.sort_values("Year")

    # =====================================================
    # 6. SPECIES-SPECIFIC TRAINING YEARS
    # =====================================================

    year_counts = (

        annual.groupby(["Pathogen", "Year"])

        .Genomes.agg(["first", "nunique"])

        .reset_index()

    )

    assert year_counts["nunique"].eq(1).all()

    year_counts = year_counts.rename(

        columns={"first": "Genomes"}

    )

    eligible_years = year_counts.loc[

        year_counts.Genomes.ge(MIN_GENOMES)

        & year_counts.Year.le(HISTORICAL_END)

    ].copy()

    assert eligible_years.groupby(

        "Pathogen"

    ).size().to_dict() == {

        "ECO": 21,

        "KPN": 14

    }

    save(

        eligible_years,

        "00_Indicator_training_genomic_years.tsv"

    )

    print("\nTRAINING YEARS")

    print(

        eligible_years.groupby("Pathogen").agg(

            Years=("Year", "size"),

            First_year=("Year", "min"),

            Last_year=("Year", "max"),

            Genomes=("Genomes", "sum")

        ).to_string()

    )

    domain_map = registry.set_index(

        "Predictor"

    ).Domain.to_dict()

    keys = pairs[

        ["Pathogen", "Predictor"]

    ].drop_duplicates().sort_values(

        ["Pathogen", "Predictor"]

    )

    tasks = []

    bounds_records = []

    for row in keys.itertuples(index=False):

        pathogen = row.Pathogen

        predictor = row.Predictor

        years = eligible_years.loc[

            eligible_years.Pathogen.eq(pathogen),

            "Year"

        ]

        h = historical.loc[

            historical.Year.isin(years),

            ["Year", predictor]

        ].copy()

        h[predictor] = pd.to_numeric(

            h[predictor],

            errors="raise"

        )

        h = h.loc[

            np.isfinite(h[predictor])

        ].sort_values("Year")

        low, high, note = get_bounds(

            predictor

        )

        observed_outside = (

            (h[predictor] < low)

            | (h[predictor] > high)

        ).sum()

        # Do not silently enforce bounds that
        # contradict the historical observations.

        bounds_records.append({

            "Pathogen": pathogen,

            "Predictor": predictor,

            "Minimum": low,

            "Maximum": high,

            "Description": note,

            "Historical_values_outside_bounds":

                int(observed_outside)

        })

        tasks.append({

            "Pathogen": pathogen,

            "Predictor": predictor,

            "Domain": domain_map[predictor],

            "Years": h.Year.to_numpy(),

            "Values": h[predictor].to_numpy()

        })

    bounds_table = pd.DataFrame(

        bounds_records

    )

    save(

        bounds_table,

        "00_Indicator_forecast_bounds.tsv"

    )

    conflicts = bounds_table.loc[

        bounds_table.Historical_values_outside_bounds.gt(0)

    ]

    if not conflicts.empty:

        print("\nBOUND CONFLICTS")

        print(conflicts.to_string(index=False))

        raise ValueError(

            "Historical indicator observations "

            "conflict with assumed physical bounds."

        )

    print("\nHistorical indicators: 67")

    print("Associated indicators: 63")

    print("Species-indicator models:", len(tasks))

    print("Candidate curve fits:", len(tasks)*4)

    print("CPU workers:", THREADS)

    # =====================================================
    # 7. PARALLEL CURVE FITTING
    # =====================================================

    fitted_results = Parallel(

        n_jobs=THREADS,

        backend="loky",

        verbose=10

    )(

        delayed(fit_indicator)(task)

        for task in tasks

    )

    decisions = []

    all_fits = []

    all_forecasts = []

    historical_values = []

    # =====================================================
    # 8. MONTE CARLO SIMULATION
    # =====================================================

    for i, (decision, fits, best) in enumerate(

        fitted_results,

        start=1

    ):

        task = tasks[i-1]

        for year, value in zip(

            task["Years"],

            task["Values"]

        ):

            historical_values.append({

                "Pathogen": task["Pathogen"],

                "Predictor": task["Predictor"],

                "Year": int(year),

                "Observed_value": float(value)

            })

        all_fits.extend(fits)

        if decision["Forecastable"]:

            decision, forecast = simulate_indicator(

                decision,

                best,

                i

            )

            all_forecasts.extend(forecast)

        decisions.append(decision)

        print(

            f"[{i}/{len(tasks)}]",

            decision["Pathogen"],

            decision["Predictor"],

            "|", decision["Best_model"],

            "| R2:", round(

                decision["Best_R2"], 4

            ),

            "|", decision["Status"]

        )

    fit_table = pd.DataFrame(all_fits)

    selection = pd.DataFrame(decisions)

    forecasts = pd.DataFrame(all_forecasts)

    save(

        fit_table,

        "01_All_four_indicator_model_fits.tsv"

    )

    save(

        selection,

        "02_Indicator_model_selection.tsv"

    )

    save(

        forecasts,

        "03_Indicator_forecasts_2050.tsv"

    )

    save(

        pd.DataFrame(historical_values),

        "04_Indicator_historical_training_values.tsv"

    )

    # =====================================================
    # 9. TRANSFER FORECAST ELIGIBILITY TO ALL
    #    452 ORIGINAL ASSOCIATIONS
    #
    # No ARG regression is recalculated here.
    # =====================================================

    eligibility = pairs.merge(

        selection[

            [

                "Pathogen",

                "Predictor",

                "Forecastable",

                "Status",

                "Best_model",

                "Best_R2",

                "Consistent",

                "Simulation_file",

                "Finite_simulations",

                "Clipped_fraction_2050"

            ]

        ].rename(

            columns={

                "Status": "Indicator_forecast_status"

            }

        ),

        on=["Pathogen", "Predictor"],

        how="left",

        validate="many_to_one"

    )

    assert len(eligibility) == 452

    assert eligibility.Forecastable.notna().all()

    save(

        eligibility,

        "05_All_452_indicator_forecast_decisions.tsv"

    )

    retained = eligibility.loc[

        eligibility.Forecastable

    ].copy()

    save(

        retained,

        "06_ARG_indicator_pairs_ready_for_projection.tsv"

    )

    # =====================================================
    # 10. INDICATOR FORECAST ENDPOINTS
    # =====================================================

    if not forecasts.empty:

        endpoint = forecasts.loc[

            forecasts.Year.eq(2050)

        ].copy()

        endpoint = endpoint.merge(

            selection[[

                "Pathogen",

                "Predictor",

                "First_year",

                "Last_year",

                "Historical_years",

                "Normalization_offset",

                "Normalization_range"

            ]],

            on=["Pathogen", "Predictor"],

            validate="one_to_one"

        )

        endpoint["Historical_minimum"] = (

            endpoint.Normalization_offset

        )

        endpoint["Historical_maximum"] = (

            endpoint.Normalization_offset

            + endpoint.Normalization_range

        )

        endpoint["Outside_historical_range"] = (

            endpoint.Mean.lt(

                endpoint.Historical_minimum

            )

            | endpoint.Mean.gt(

                endpoint.Historical_maximum

            )

        )

        save(

            endpoint,

            "07_Indicator_2050_endpoints.tsv"

        )

    else:

        endpoint = pd.DataFrame()

    # =====================================================
    # 11. SUMMARY TABLES
    # =====================================================

    species_summary = (

        eligibility.groupby("Pathogen")

        .agg(

            Original_pairs=("ARG", "size"),

            Forecastable_pairs=(

                "Forecastable", "sum"

            )

        )

        .reset_index()

    )

    species_summary["Nonforecastable_pairs"] = (

        species_summary.Original_pairs

        - species_summary.Forecastable_pairs

    )

    species_summary["ARGs_ready_for_projection"] = (

        species_summary.Pathogen.map(

            retained.groupby("Pathogen")

            .ARG.nunique()

        ).fillna(0).astype(int)

    )

    species_summary["Forecastable_indicators"] = (

        species_summary.Pathogen.map(

            selection.loc[selection.Forecastable]

            .groupby("Pathogen").Predictor.nunique()

        ).fillna(0).astype(int)

    )

    save(

        species_summary,

        "08_Indicator_forecasting_species_summary.tsv"

    )

    model_summary = (

        selection.loc[selection.Forecastable]

        .groupby(["Pathogen", "Best_model"])

        .size()

        .rename("Indicators")

        .reset_index()

    )

    save(

        model_summary,

        "09_Forecasting_model_summary.tsv"

    )

    domain_summary = (

        selection.groupby(["Pathogen", "Domain"])

        .agg(

            Tested_indicators=("Predictor", "size"),

            Forecastable_indicators=(

                "Forecastable", "sum"

            )

        )

        .reset_index()

    )

    save(

        domain_summary,

        "10_Forecasting_domain_summary.tsv"

    )

    # =====================================================
    # 12. NUMERICAL FORECAST DIAGNOSTICS
    # =====================================================

    successful = selection.loc[

        selection.Forecastable

    ].copy()

    diagnostic_cols = [

        "Pathogen",

        "Predictor",

        "Best_model",

        "Best_R2",

        "Finite_simulations",

        "Finite_simulation_fraction",

        "Fraction_indicator_values_clipped",

        "Clipped_fraction_2050"

    ]

    diagnostics = successful.reindex(

        columns=diagnostic_cols

    )

    save(

        diagnostics,

        "11_Indicator_forecast_diagnostics.tsv"

    )

    # Diagnostic flags only.
    # No additional forecast eligibility threshold.

    flagged = diagnostics.loc[

        diagnostics.Clipped_fraction_2050.ge(0.50)

        | diagnostics.Finite_simulation_fraction.lt(1)

    ]

    save(

        flagged,

        "12_Indicator_forecast_numerical_warnings.tsv"

    )

    # =====================================================
    # 13. DOCUMENT METHODS AND LIMITATIONS
    # =====================================================

    report = f"""
REFERENCE INDICATOR FORECASTING TO 2050

Reference:
Baker et al. Nature Communications (2026)
doi:10.1038/s41467-026-78346-7

Code reference:
https://github.com/tan0101/SalmonellaChina

Original associations: 452

Associated indicators: 63

Species-indicator combinations: {len(tasks)}

Successful indicator forecasts:
{len(successful)}

ARG-indicator pairs ready for projection:
{len(retained)}

Historical genomic cutoff:
31 December 2025

Training:
Species-specific historical genomic sampling years
represented by at least six genomes.

All available nonmissing indicator observations
within these species-specific years.

Minimum five observations for mathematical fitting.

Mathematical functions:
Linear, Hill logistic, exponential and Gompertz.

Indicator values rescaled using the observed
training minimum and range for numerical stability.
All predictions transformed back to original units.

Actual elapsed calendar years used for both
model fitting and extrapolation.

The published implementation uses elapsed years
during curve fitting but sequential indices in
parts of its forecasting code. Using calendar
years consistently avoids compressing missing years.

Best model selected by highest historical R2 > 0.80.

Alternative qualifying models: R2 >= 0.80.

Slope direction agreement assessed at the 10th,
50th and 90th percentiles of historical observations.

Required agreement: >= 80%.

Maximum normalized intermodel disagreement: 0.10.

Consistency enforced according to the published
methodological description.

Single qualifying models cannot undergo a
comparative functional-form assessment.

Monte Carlo:
10000 independent normal parameter draws using
fitted parameter standard errors.

Parameter covariance and observation residual
uncertainty are not propagated in this primary
reference-style implementation.

Hill exponent and half-saturation parameters
constrained to nonnegative values during simulation.

India-specific indicator bounds documented
in 00_Indicator_forecast_bounds.tsv.

Historical bound conflicts stop the analysis.

No artificial upper ceiling imposed on
population, GDP or other unbounded quantities.

Numerically nonfinite simulation trajectories
are recorded and excluded from summary statistics.

Reported intervals are Monte Carlo 5th–95th
percentile ranges, not validated predictive intervals.

Warnings for high clipping and incomplete finite
simulation counts do not act as additional gates.

Full simulation matrices saved in compressed NPZ
format, including raw and bounded trajectories.

No SSP scenario inputs used in this stage.
No causal effect of indicators assumed.

These are extrapolations of historical indicator
trajectories, conditional on the chosen mathematical
functions and uncertainty assumptions.

No new ARG-indicator regressions performed.
No FDR results modified.
No historical indicator values imputed.
No primary association eligibility thresholds added.

The species-level model fit replaces the antibiotic-
class-specific historical sample denominator used
in the original Salmonella reference study.

Final ARG prevalence projections not yet calculated.

The 15910 core hit records outside the retained
ARG catalogue require separate exclusion documentation
before final manuscript submission.
"""

    (

        QC / "Indicator_forecast_2050_methods.txt"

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
    # 14. FINAL CONSOLE RESULTS
    # =====================================================

    print("\n"+"="*85)

    print("FINAL INDICATOR FORECASTING COMPLETED")

    print("="*85)

    print("\nMODEL DECISION SUMMARY")

    print(

        selection.Status.value_counts()

        .to_string()

    )

    print("\nSPECIES SUMMARY")

    print(

        species_summary.to_string(index=False)

    )

    print("\nBEST MODEL DISTRIBUTION")

    print(

        model_summary.to_string(index=False)

    )

    print("\nDOMAIN SUMMARY")

    print(

        domain_summary.to_string(index=False)

    )

    print("\nNUMERICAL WARNINGS")

    if flagged.empty:

        print("None")

    else:

        print(

            flagged.round(4)

            .to_string(index=False)

        )

    print("\nOriginal associations:", len(pairs))

    print(

        "Species-indicator combinations:",

        len(selection)

    )

    print(

        "Forecastable species-indicator combinations:",

        len(successful)

    )

    print(

        "Distinct forecastable indicators:",

        successful.Predictor.nunique()

    )

    print(

        "ARG-indicator pairs ready for projection:",

        len(retained)

    )

    print(

        "Species-specific ARGs ready for projection:",

        len(retained[

            ["Pathogen", "ARG"]

        ].drop_duplicates())

    )

    print("Monte Carlo simulations requested:", N_SIM)

    print("Forecast endpoint:", FORECAST_END)

    print("CPU workers:", THREADS)

    print("Original association results modified: NO")

    print("Historical data imputed: NO")

    print("ARG projections generated: NO")

    print("\nOUTPUT DIRECTORY:", OUT)

    print("\nSIMULATION MATRICES:", SIMULATIONS)


if __name__ == "__main__":

    main()