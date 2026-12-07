from pathlib import Path
import shutil
import hashlib
import datetime
import requests

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(r"D:\India AMR")

FINAL = ROOT / "INDIA_AMR_FINAL_MANUSCRIPT"

FORECAST = (
    FINAL / "06_STATISTICAL_RESULTS"
    / "FORECAST_2050"
)

OUT = (
    FORECAST / "EXTERNAL_INDICATOR_VALIDATION"
)

RAW = OUT / "RAW_EXTERNAL_DATA"

FIG = (
    FINAL / "03_SUPPLEMENTARY_FIGURES"
    / "FIGURE_04"
    / "EXTERNAL_VALIDATION"
)

SOURCE = (
    FINAL / "05_FIGURE_SOURCE_DATA"
    / "FIGURE_04"
    / "EXTERNAL_VALIDATION"
)

QC = FINAL / "10_QC_AND_LIMITATIONS"

LEGENDS = FINAL / "08_FIGURE_LEGENDS"

SCRIPTS = FINAL / "07_PYTHON_SCRIPTS"

for folder in [
    OUT, RAW, FIG, SOURCE,
    QC, LEGENDS, SCRIPTS
]:

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

DPI = 600

MM = 1 / 25.4

SPECIES = ["ECO", "KPN"]

NAMES = {
    "ECO": "E. coli",
    "KPN": "K. pneumoniae"
}

COLORS = {
    "ECO": "#83BD87",
    "KPN": "#12645B"
}

EXTERNAL_COLOR = "#B78D45"

UN_URL = (
    "https://population.un.org/wpp/assets/"
    "Excel%20Files/1_Indicator%20(Standard)/"
    "CSV_FILES/"
    "WPP2024_PopulationByAge5GroupSex_Medium.csv.gz"
)

UN_FILE = (
    RAW /
    "WPP2024_PopulationByAge5GroupSex_Medium.csv.gz"
)

BRICS_DOI = (
    "10.1186/s12992-023-00947-4"
)

BRICS_URL = (
    "https://doi.org/" + BRICS_DOI
)

# =========================================================
# NATURE-STYLE FIGURE SETTINGS
# =========================================================

plt.rcParams.update({

    "font.family": "Arial",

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

    "axes.facecolor": "white",

    "savefig.facecolor": "white",

    "pdf.fonttype": 42,

    "svg.fonttype": "none"

})

LOG = []

METRICS = []

# =========================================================
# FUNCTIONS
# =========================================================

def log(message):

    print(message, flush=True)

    LOG.append(str(message))


def check(condition, message):

    if not condition:

        raise ValueError(message)


def read(path):

    check(
        path.is_file(),
        f"Missing file: {path}"
    )

    return pd.read_csv(
        path,
        sep="\t",
        low_memory=False
    )


def save_table(frame, name):

    path = SOURCE / name

    frame.to_csv(

        path,

        sep="\t",

        index=False,

        na_rep="NA"

    )

    shutil.copy2(

        path,

        OUT / name

    )


def save_figure(fig, name):

    for ext in ["jpg", "pdf", "svg"]:

        path = FIG / f"{name}.{ext}"

        kwargs = {}

        if ext == "jpg":

            kwargs = {

                "dpi": DPI,

                "pil_kwargs": {

                    "quality": 96,

                    "subsampling": 0

                }

            }

        fig.savefig(

            path,

            **kwargs

        )

    plt.close(fig)

    log("SAVED FIGURE: " + name)


def download(url, destination):

    if destination.exists():

        with destination.open("rb") as handle:

            valid = handle.read(2) == b"\x1f\x8b"

        if valid:

            log(
                "Using existing UN dataset: "
                + str(destination)
            )

            return

    temporary = destination.with_suffix(
        destination.suffix + ".part"
    )

    log("Downloading: " + url)

    with requests.get(

        url,

        stream=True,

        timeout=(30, 180),

        headers={

            "User-Agent": "India AMR research"

        }

    ) as response:

        response.raise_for_status()

        with temporary.open("wb") as handle:

            for block in response.iter_content(

                chunk_size=1024 * 1024

            ):

                if block:

                    handle.write(block)

    with temporary.open("rb") as handle:

        check(

            handle.read(2) == b"\x1f\x8b",

            "Downloaded file is not a valid gzip archive"

        )

    temporary.replace(destination)

    log(
        "Download completed: "
        + str(destination.stat().st_size)
        + " bytes"
    )


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(

            lambda: handle.read(1024 * 1024),

            b""

        ):

            h.update(chunk)

    return h.hexdigest()


def endpoint_direction(change):

    if change > 0:

        return "Increasing"

    if change < 0:

        return "Decreasing"

    return "Unchanged"


# =========================================================
# 1. LOAD OUR ORIGINAL INDICATOR FORECASTS
# =========================================================

log("=" * 85)

log("EXTERNAL VALIDATION OF INDIA INDICATOR FORECASTS")

log("=" * 85)

forecasts = read(

    FORECAST /

    "03_Indicator_forecasts_2050.tsv"

)

required = [

    "Pathogen",

    "Predictor",

    "Year",

    "Mean",

    "Median",

    "P05",

    "P95",

    "Model",

    "R2",

    "Clipped_fraction"

]

check(

    set(required).issubset(forecasts.columns),

    "Missing required indicator forecast columns"

)

forecasts["Year"] = pd.to_numeric(

    forecasts.Year,

    errors="raise"

).astype(int)

forecasts = forecasts.loc[

    forecasts.Year.between(2026, 2050)

].copy()

check(

    not forecasts.duplicated([

        "Pathogen",

        "Predictor",

        "Year"

    ]).any(),

    "Duplicated annual indicator forecasts"

)

log(

    f"Annual indicator records loaded: {len(forecasts)}"

)

log(

    "Species-indicator models: "

    + str(

        forecasts[[

            "Pathogen",

            "Predictor"

        ]].drop_duplicates().shape[0]

    )

)

# =========================================================
# 2. VERIFY ORIGINAL INDICATOR DEFINITIONS
# =========================================================

registry_paths = sorted([

    p for p in FINAL.rglob(

        "01_Indicator_source_registry.tsv"

    )

    if not any(

        "SUPERSEDED" in part.upper()

        or "ARCHIVE" in part.upper()

        for part in p.parts

    )

])

check(

    len(registry_paths) > 0,

    "Indicator source registry not found"

)

registries = [

    read(path)

    for path in registry_paths

]

registry = registries[0]

for other in registries[1:]:

    check(

        registry.equals(other),

        "Multiple non-identical indicator registries found"

    )

check(

    {

        "Predictor",

        "Indicator_code"

    }.issubset(registry.columns),

    "Indicator registry lacks required columns"

)

registry["Indicator_code"] = (

    registry.Indicator_code

    .astype(str)

    .str.strip()

    .str.upper()

)

log(

    "Indicator source registry: "

    + str(registry_paths[0])

)


def find_predictor(codes, preferred):

    d = registry.loc[

        registry.Indicator_code.isin(codes)

    ].copy()

    if len(d) > 1:

        preferred_rows = d.loc[

            d.Predictor.eq(preferred)

        ]

        if len(preferred_rows) == 1:

            d = preferred_rows

    check(

        len(d) == 1,

        f"Cannot uniquely verify indicator {preferred}. "

        f"Expected codes: {codes}"

    )

    return d.iloc[0]


# =========================================================
# 3. IDENTIFY THE TWO BENCHMARK INDICATORS
# =========================================================

AGE_ROW = find_predictor(

    ["SP.POP.65UP.TO.ZS"],

    "Population_Aged_65_Plus"

)

HEALTH_ROW = find_predictor(

    [

        "SH.XPD.CHEX.PC.CD",

        "SH.XPD.CHEX.PP.CD"

    ],

    "Health_Expenditure_Per_Capita"

)

AGE_PREDICTOR = AGE_ROW.Predictor

HEALTH_PREDICTOR = HEALTH_ROW.Predictor

HEALTH_CODE = HEALTH_ROW.Indicator_code

HEALTH_UNIT = {

    "SH.XPD.CHEX.PC.CD":

        "Current US dollars per capita",

    "SH.XPD.CHEX.PP.CD":

        "Current PPP international dollars per capita"

}[HEALTH_CODE]

log("\nVERIFIED INDICATOR DEFINITIONS")

log(

    "Population ageing: "

    + AGE_PREDICTOR

    + " | SP.POP.65UP.TO.ZS"

)

log(

    "Healthcare expenditure: "

    + HEALTH_PREDICTOR

    + " | "

    + HEALTH_CODE

)

log("Healthcare unit: " + HEALTH_UNIT)

selected_registry = pd.DataFrame([

    AGE_ROW,

    HEALTH_ROW

])

save_table(

    selected_registry,

    "01_Validated_indicator_definitions.tsv"

)

# =========================================================
# 4. DOWNLOAD OFFICIAL UN WPP 2024
# =========================================================

download(

    UN_URL,

    UN_FILE

)

log("\nExtracting Indian population by age group")

india_parts = []

required_un_columns = [

    "ISO3_code",

    "Time",

    "AgeGrpStart",

    "PopTotal"

]

for chunk in pd.read_csv(

    UN_FILE,

    compression="gzip",

    usecols=required_un_columns,

    chunksize=200000,

    low_memory=False

):

    d = chunk.loc[

        chunk.ISO3_code.eq("IND")

        & chunk.Time.between(2000, 2050)

    ].copy()

    if not d.empty:

        india_parts.append(d)

check(

    len(india_parts) > 0,

    "India not found in UN WPP dataset"

)

india = pd.concat(

    india_parts,

    ignore_index=True

)

india["Time"] = pd.to_numeric(

    india.Time,

    errors="raise"

).astype(int)

india["AgeGrpStart"] = pd.to_numeric(

    india.AgeGrpStart,

    errors="raise"

)

india["PopTotal"] = pd.to_numeric(

    india.PopTotal,

    errors="raise"

)

check(

    india.PopTotal.ge(0).all(),

    "Invalid population counts"

)

check(

    not india.duplicated([

        "Time",

        "AgeGrpStart"

    ]).any(),

    "Duplicated UN population age groups"

)

# Confirm complete five-year age-group coverage,
# including the open-ended 100+ group.

expected_ages = set(range(0, 101, 5))

for year, d in india.groupby("Time"):

    check(

        set(d.AgeGrpStart) == expected_ages,

        f"Incomplete UN age groups in {year}"

    )

india = india.sort_values([

    "Time",

    "AgeGrpStart"

])

save_table(

    india,

    "02_UN_WPP_India_age_group_population.tsv"

)

# =========================================================
# 5. CALCULATE INDIA'S POPULATION AGED 65+
# =========================================================

total = india.groupby(

    "Time"

).PopTotal.sum()

older = india.loc[

    india.AgeGrpStart.ge(65)

].groupby(

    "Time"

).PopTotal.sum()

un = pd.DataFrame({

    "Year": total.index,

    "Total_population_thousands":

        total.to_numpy(),

    "Population_65plus_thousands":

        older.reindex(total.index).to_numpy()

})

un["UN_65plus_percent"] = (

    100

    * un.Population_65plus_thousands

    / un.Total_population_thousands

)

un["Data_type"] = np.where(

    un.Year.le(2023),

    "Historical estimate",

    "Medium-variant projection"

)

check(

    un.UN_65plus_percent.between(0, 100).all(),

    "Invalid UN ageing percentages"

)

check(

    set(range(2026, 2051)).issubset(

        set(un.Year)

    ),

    "Incomplete UN forecast years"

)

save_table(

    un,

    "03_UN_WPP_India_65plus_annual.tsv"

)

log("\nUN POPULATION AGED 65 YEARS AND ABOVE")

log(

    un.loc[

        un.Year.isin([

            2025,

            2030,

            2035,

            2040,

            2045,

            2050

        ]),

        [

            "Year",

            "UN_65plus_percent"

        ]

    ].round(4).to_string(index=False)

)

# =========================================================
# 6. BENCHMARK POPULATION AGEING PROJECTIONS
# =========================================================

age = forecasts.loc[

    forecasts.Predictor.eq(AGE_PREDICTOR)

].copy()

check(

    not age.empty,

    "No saved population ageing forecasts found"

)

age = age.merge(

    un[[

        "Year",

        "UN_65plus_percent"

    ]],

    on="Year",

    validate="many_to_one"

)

age["Difference_pp"] = (

    age.Median

    - age.UN_65plus_percent

)

age["Absolute_difference_pp"] = (

    age.Difference_pp.abs()

)

age["UN_inside_simulation_range"] = (

    age.UN_65plus_percent.ge(age.P05)

    &

    age.UN_65plus_percent.le(age.P95)

)

for species, d in age.groupby("Pathogen"):

    d = d.sort_values("Year")

    check(

        d.Year.tolist() == list(range(2026, 2051)),

        f"Incomplete ageing projection: {species}"

    )

    last = d.iloc[-1]

    model_change = (

        d.Median.iloc[-1]

        - d.Median.iloc[0]

    )

    external_change = (

        d.UN_65plus_percent.iloc[-1]

        - d.UN_65plus_percent.iloc[0]

    )

    METRICS.append({

        "Benchmark": "UN WPP population aged 65+",

        "Pathogen": species,

        "Comparison_years": len(d),

        "Start_year": 2026,

        "End_year": 2050,

        "Our_2050_median": last.Median,

        "External_2050_projection":

            last.UN_65plus_percent,

        "Difference_2050_pp":

            last.Difference_pp,

        "Mean_absolute_disagreement_pp":

            d.Absolute_difference_pp.mean(),

        "Root_mean_squared_disagreement_pp":

            np.sqrt(

                np.mean(d.Difference_pp ** 2)

            ),

        "External_inside_our_range_percent":

            100 * d.UN_inside_simulation_range.mean(),

        "Our_direction":

            endpoint_direction(model_change),

        "External_direction":

            endpoint_direction(external_change),

        "Direction_agreement":

            endpoint_direction(model_change)

            == endpoint_direction(external_change)

    })

save_table(

    age,

    "04_UN_population_ageing_benchmark.tsv"

)

# =========================================================
# 7. PUBLISHED BRICS HEALTHCARE PROJECTIONS
#
# Source: Sahoo et al. (2023), Table 2.
#
# Values transcribed from the published table.
# These are inflation-adjusted PPP dollars.
#
# They are not inserted into the original AMR
# model-training dataset.
# =========================================================

brics = pd.DataFrame({

    "Country": ["India"] * 4,

    "Year": [

        2020,

        2025,

        2030,

        2035

    ],

    "Published_projection": [

        172.00,

        155.54,

        139.08,

        122.61

    ],

    "Published_PI95_lower": [

        149.72,

        102.40,

        67.29,

        36.10

    ],

    "Published_PI95_upper": [

        194.28,

        208.67,

        210.86,

        209.13

    ],

    "Unit": [

        "Inflation-adjusted PPP dollars per capita"

    ] * 4,

    "Source_DOI": [BRICS_DOI] * 4

})

save_table(

    brics,

    "05_Published_BRICS_healthcare_projections.tsv"

)

# =========================================================
# 8. HEALTHCARE EXPENDITURE TREND BENCHMARK
#
# Compare growth over common years only.
#
# 2030 = 100 within each source/model.
#
# IMPORTANT:
# Indexing does not harmonise inflation or PPP.
# It permits descriptive trend comparison only.
# No absolute forecast errors are calculated.
# =========================================================

health = forecasts.loc[

    forecasts.Predictor.eq(HEALTH_PREDICTOR)

].copy()

check(

    not health.empty,

    "No saved healthcare expenditure forecasts found"

)

save_table(

    health,

    "06_Our_healthcare_expenditure_forecasts.tsv"

)

health_common = health.loc[

    health.Year.between(2030, 2035)

].copy()

published_common = brics.loc[

    brics.Year.isin([2030, 2035])

].copy()

external_base = float(

    published_common.loc[

        published_common.Year.eq(2030),

        "Published_projection"

    ].iloc[0]

)

published_common["Index_2030_100"] = (

    100

    * published_common.Published_projection

    / external_base

)

external_growth = float(

    published_common.loc[

        published_common.Year.eq(2035),

        "Index_2030_100"

    ].iloc[0]

    - 100

)

health_index_parts = []

health_metrics = []

for species, d in health_common.groupby(

    "Pathogen"

):

    d = d.sort_values("Year").copy()

    check(

        d.Year.tolist() == list(range(2030, 2036)),

        f"Incomplete healthcare projection: {species}"

    )

    base = float(

        d.loc[

            d.Year.eq(2030),

            "Median"

        ].iloc[0]

    )

    check(

        base > 0,

        f"Cannot index zero expenditure: {species}"

    )

    d["Index_2030_100"] = (

        100 * d.Median / base

    )

    d["Original_unit"] = HEALTH_UNIT

    health_index_parts.append(d)

    our_growth = float(

        d.Index_2030_100.iloc[-1] - 100

    )

    health_metrics.append({

        "Pathogen": species,

        "Our_original_unit": HEALTH_UNIT,

        "External_unit":

            "Inflation-adjusted PPP dollars",

        "Our_median_2030":

            d.Median.iloc[0],

        "Our_median_2035":

            d.Median.iloc[-1],

        "Our_growth_2030_2035_percent":

            our_growth,

        "Published_growth_2030_2035_percent":

            external_growth,

        "Growth_difference_pp":

            our_growth - external_growth,

        "Our_direction":

            endpoint_direction(our_growth),

        "Published_direction":

            endpoint_direction(external_growth),

        "Direction_agreement":

            endpoint_direction(our_growth)

            == endpoint_direction(external_growth),

        "Absolute_unit_comparability": False,

        "Interpretation":

            "Descriptive indexed trend comparison only"

    })

health_index = pd.concat(

    health_index_parts,

    ignore_index=True

)

health_metrics = pd.DataFrame(

    health_metrics

)

save_table(

    health_index,

    "07_Healthcare_indexed_forecast_comparison.tsv"

)

save_table(

    published_common,

    "08_BRICS_indexed_reference.tsv"

)

save_table(

    health_metrics,

    "09_Healthcare_trend_benchmark_summary.tsv"

)

age_metrics = pd.DataFrame(METRICS)

save_table(

    age_metrics,

    "10_UN_benchmark_summary.tsv"

)

# =========================================================
# 9. PANEL A
# =========================================================

def draw_age(ax):

    for species in SPECIES:

        d = age.loc[

            age.Pathogen.eq(species)

        ].sort_values("Year")

        if d.empty:

            continue

        ax.fill_between(

            d.Year.to_numpy(),

            d.P05.to_numpy(),

            d.P95.to_numpy(),

            color=COLORS[species],

            alpha=0.15,

            linewidth=0

        )

        ax.plot(

            d.Year,

            d.Median,

            color=COLORS[species],

            linewidth=1.3,

            label=NAMES[species]

        )

    reference = un.loc[

        un.Year.between(2026, 2050)

    ]

    ax.plot(

        reference.Year,

        reference.UN_65plus_percent,

        color=EXTERNAL_COLOR,

        linestyle="--",

        linewidth=1.4,

        label="UN WPP 2024"

    )

    ax.set_xlim(2026, 2050)

    ax.set_xticks([

        2026,

        2030,

        2035,

        2040,

        2045,

        2050

    ])

    ax.set_ylim(bottom=0)

    ax.yaxis.set_major_locator(

        MaxNLocator(nbins=5)

    )

    ax.set_xlabel("Year")

    ax.set_ylabel("Population aged 65+ (%)")

    ax.set_title(

        "Population ageing",

        pad=8

    )

    ax.legend(

        loc="best",

        prop={"size": 6}

    )

# =========================================================
# 10. PANEL B
# =========================================================

def draw_health(ax):

    for species in SPECIES:

        d = health_index.loc[

            health_index.Pathogen.eq(species)

        ].sort_values("Year")

        if d.empty:

            continue

        ax.plot(

            d.Year,

            d.Index_2030_100,

            color=COLORS[species],

            linewidth=1.3,

            marker="o",

            markersize=2.8,

            label=NAMES[species]

        )

    # Only published time points are plotted.
    # No external annual values are interpolated.

    ax.scatter(

        published_common.Year,

        published_common.Index_2030_100,

        color=EXTERNAL_COLOR,

        marker="D",

        s=24,

        label="Sahoo et al. (2023)",

        zorder=5

    )

    ax.axhline(

        100,

        color="#BDBDBD",

        linestyle=":",

        linewidth=0.7

    )

    ax.set_xlim(2029.7, 2035.3)

    ax.set_xticks(

        range(2030, 2036)

    )

    ax.yaxis.set_major_locator(

        MaxNLocator(nbins=5)

    )

    ax.set_xlabel("Year")

    ax.set_ylabel("Expenditure index (2030 = 100)")

    ax.set_title(

        "Healthcare expenditure trends",

        pad=8

    )

    ax.legend(

        loc="best",

        prop={"size": 6}

    )

# =========================================================
# 11. COMBINED SUPPLEMENTARY VALIDATION FIGURE
# =========================================================

fig, axes = plt.subplots(

    1,

    2,

    figsize=(183 * MM, 90 * MM)

)

fig.subplots_adjust(

    left=0.105,

    right=0.97,

    bottom=0.20,

    top=0.85,

    wspace=0.42

)

draw_age(axes[0])

draw_health(axes[1])

fig.text(

    0.025,

    0.94,

    "a",

    fontsize=9,

    fontweight="bold"

)

fig.text(

    0.52,

    0.94,

    "b",

    fontsize=9,

    fontweight="bold"

)

fig.text(

    0.5,

    0.035,

    "Healthcare comparison is descriptive; "

    "the original expenditure units differ.",

    ha="center",

    fontsize=6.3

)

save_figure(

    fig,

    "Supplementary_External_Indicator_Validation"

)

# =========================================================
# 12. INDIVIDUAL PANELS
# =========================================================

fig, ax = plt.subplots(

    figsize=(100 * MM, 85 * MM)

)

fig.subplots_adjust(

    left=0.20,

    right=0.95,

    bottom=0.17,

    top=0.87

)

draw_age(ax)

save_figure(

    fig,

    "Supplementary_Validation_A_Population_65plus"

)

fig, ax = plt.subplots(

    figsize=(100 * MM, 85 * MM)

)

fig.subplots_adjust(

    left=0.23,

    right=0.95,

    bottom=0.20,

    top=0.87

)

draw_health(ax)

fig.text(

    0.5,

    0.025,

    "Descriptive comparison of different expenditure units",

    ha="center",

    fontsize=6

)

save_figure(

    fig,

    "Supplementary_Validation_B_Healthcare_Expenditure"

)

# =========================================================
# 13. SOURCE PROVENANCE
# =========================================================

provenance = pd.DataFrame([

    {

        "Indicator": "Population aged 65+",

        "Source":

            "United Nations World Population Prospects 2024",

        "Variant": "Medium",

        "URL": UN_URL,

        "Local_file": str(UN_FILE),

        "SHA256": sha256(UN_FILE),

        "Comparison":

            "Direct age-share comparison",

        "Limitation":

            "World Bank age estimates also derive from UN data"

    },

    {

        "Indicator": "Healthcare expenditure per capita",

        "Source":

            "Sahoo, Rout and Jakovljevic (2023), Table 2",

        "Variant": "Published ETS forecast",

        "URL": BRICS_URL,

        "Local_file":

            "05_Published_BRICS_healthcare_projections.tsv",

        "SHA256":

            sha256(

                SOURCE /

                "05_Published_BRICS_healthcare_projections.tsv"

            ),

        "Comparison":

            "2030-normalised descriptive growth comparison",

        "Limitation":

            "Different inflation and PPP conventions"

    }

])

provenance["Analysis_date"] = (

    datetime.date.today().isoformat()

)

save_table(

    provenance,

    "11_External_benchmark_source_provenance.tsv"

)

# =========================================================
# 14. SUPPLEMENTARY FIGURE LEGEND
# =========================================================

legend = """
Supplementary Figure. External benchmarking of
indicator projections for India.

(a) Comparison of population ageing trajectories
from species-specific mathematical indicator models
with the United Nations World Population Prospects
2024 medium-variant projections.

Solid green lines indicate median simulated
indicator values. Shaded regions indicate the
5th-95th simulation percentiles. The dashed ochre
line indicates the UN demographic projection.

(b) Descriptive comparison of healthcare expenditure
trends with the India-specific estimates reported
by Sahoo et al. (2023).

Each source and species-specific model was indexed
to its own 2030 central estimate (2030 = 100).
Published benchmark estimates are shown at 2030
and 2035 without annual interpolation.

The healthcare expenditure series use different
currency, purchasing-power and inflation conventions.
Consequently, panel b is a descriptive trend
comparison and not an absolute-value validation.

The UN and World Bank demographic series share
underlying demographic information. The comparison
evaluates mathematical extrapolation against an
external demographic projection rather than fully
independent population data.

Neither benchmark independently validates future
ARG prevalence or phenotypic antibiotic resistance.
"""

(

    LEGENDS /

    "Supplementary_External_Validation_legend.txt"

).write_text(

    legend.strip(),

    encoding="utf-8"

)

# =========================================================
# 15. QUALITY CONTROL
# =========================================================

report = f"""
EXTERNAL INDICATOR BENCHMARKING

Reference framework:
Baker et al., Nature Communications (2026).
DOI: 10.1038/s41467-026-78346-7.

Population ageing:
UN World Population Prospects 2024.
Medium variant.
India.
Both sexes combined.
Population aged 65 years and above.
Annual comparisons from 2026 to 2050.

Population indicator:
{AGE_PREDICTOR}

Healthcare indicator:
{HEALTH_PREDICTOR}

Healthcare code:
{HEALTH_CODE}

Our healthcare expenditure units:
{HEALTH_UNIT}

Published healthcare expenditure units:
Inflation-adjusted PPP dollars per capita.

Healthcare benchmark:
Sahoo et al. (2023), Table 2.
DOI: {BRICS_DOI}

Healthcare comparison years:
2030 and 2035.

Healthcare comparison uses a source-specific
index with 2030 = 100.

The different currency and price conventions
prevent absolute-value validation.

No healthcare forecast values were extrapolated
beyond the published benchmark horizon.

UN benchmark metrics describe disagreement between
two projection models, not errors against observed
future population data.

The percentage of UN benchmark values within our
simulation range is not empirical predictive
interval coverage.

No original indicator forecasts modified.
No ARG forecasts modified.
No Monte Carlo simulations recalculated.
No primary statistical eligibility criteria changed.
No main figures modified.

POPULATION AGEING BENCHMARK

{age_metrics.round(4).to_string(index=False)}

HEALTHCARE EXPENDITURE BENCHMARK

{health_metrics.round(4).to_string(index=False)}

LIMITATIONS

The population benchmarking sources share demographic
input information.

The healthcare comparison is descriptive and cannot
establish agreement in expenditure levels.

These analyses do not independently validate the
accuracy of projected ARG prevalence through 2050.
"""

(

    QC /

    "External_indicator_validation_QC.txt"

).write_text(

    report.strip(),

    encoding="utf-8"

)

# =========================================================
# 16. PRESERVE SCRIPT
# =========================================================

destination = SCRIPTS / Path(__file__).name

if destination.resolve() != Path(__file__).resolve():

    shutil.copy2(

        Path(__file__),

        destination

    )

# =========================================================
# FINAL CONSOLE SUMMARY
# =========================================================

log("\n" + "=" * 85)

log("EXTERNAL INDICATOR BENCHMARKING COMPLETED")

log("=" * 85)

log("\nPOPULATION AGEING RESULTS")

log(

    age_metrics.round(4).to_string(index=False)

)

log("\nHEALTHCARE EXPENDITURE RESULTS")

log(

    health_metrics.round(4).to_string(index=False)

)

log("\nUN REFERENCE PROJECTIONS")

log(

    un.loc[

        un.Year.isin([

            2026,

            2030,

            2035,

            2040,

            2045,

            2050

        ]),

        [

            "Year",

            "UN_65plus_percent"

        ]

    ].round(4).to_string(index=False)

)

log("\nAbsolute healthcare unit comparison: NO")

log("Healthcare trend comparison: YES")

log("Original forecasts modified: NO")

log("Main figures modified: NO")

log("Monte Carlo recalculation: NO")

log("JPEG resolution: 600 DPI")

log("\nOUTPUT FIGURES: " + str(FIG))

log("\nSOURCE DATA: " + str(SOURCE))

log("\nRAW EXTERNAL DATA: " + str(RAW))

(

    OUT /

    "External_indicator_validation_execution_log.txt"

).write_text(

    "\n".join(LOG),

    encoding="utf-8"

)