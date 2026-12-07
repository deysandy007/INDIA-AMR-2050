from pathlib import Path
import shutil
import datetime
import itertools
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.font_manager import FontProperties

from statsmodels.tsa.stattools import adfuller, kpss

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(r"D:\India AMR")
FINAL = ROOT / "INDIA_AMR_FINAL_MANUSCRIPT"

STATS = FINAL / "06_STATISTICAL_RESULTS"
FORECAST = STATS / "FORECAST_2050"

MAIN = FINAL / "01_MAIN_FIGURES"
SUBMISSION = MAIN / "SUBMISSION_ORDER"

PANELS = FINAL / "02_INDIVIDUAL_PANELS" / "FIGURE_04"

SUP = FINAL / "03_SUPPLEMENTARY_FIGURES" / "FIGURE_04"

HEATMAPS = SUP / "FORECAST_HEATMAPS"

DATA = FINAL / "05_FIGURE_SOURCE_DATA" / "FIGURE_04"

LEGENDS = FINAL / "08_FIGURE_LEGENDS"

QC = FINAL / "10_QC_AND_LIMITATIONS"

SCRIPTS = FINAL / "07_PYTHON_SCRIPTS"

STAMP = datetime.datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

ARCHIVE = SUP / "SUPERSEDED_HEATMAPS" / STAMP

STAGE = FINAL / "_FIGURE_4_RENDER_STAGING" / STAMP

for folder in [
    MAIN, SUBMISSION, PANELS,
    HEATMAPS, DATA, LEGENDS,
    QC, SCRIPTS, STAGE
]:

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

# =========================================================
# USER-SELECTED ARGs
# =========================================================

REQUESTED = {

    "ECO": [

        "blaCTX-M-15",

        "blaNDM-5",

        "mph(A)",

        "mrx(A)",

        "qnrS1"

    ],

    "KPN": [

        "blaNDM-5",

        "mph(A)",

        "qnrS1",

        "mrx(A)"

    ]

}

# True:
# Display only relationships classified as increasing
# in the main figure.
#
# False:
# Display every forecastable indicator associated
# with the nine requested species-ARG combinations.
#
# Supplementary figures always contain ALL forecasts.

MAIN_INCREASING_ONLY = True

SPECIES = ["ECO", "KPN"]

NAMES = {

    "ECO": "Escherichia coli",

    "KPN": "Klebsiella pneumoniae"

}

KEYS = [

    "Pathogen",

    "ARG",

    "Predictor"

]

GKEY = [

    "Pathogen",

    "ARG"

]

YEARS = list(range(2026, 2051))

STATISTIC = "Median_prevalence"

# =========================================================
# FIGURE SETTINGS
# =========================================================

DPI = 600

MM = 1 / 25.4

FONT = "Arial"

FS = 6.5

TITLE_FS = 7.2

PANEL_FS = 8.5

MIN_ROW_HEIGHT = 3.4

COL_WIDTH = 96

GUTTER = 5

FIG_WIDTH = 2 * COL_WIDTH + GUTTER

LABEL_WIDTH = 41

HEAT_X = 44

HEAT_WIDTH = 49.5

MAX_COLUMN_HEIGHT = 135

MAX_GENES_PER_COLUMN = 4

# =========================================================
# APPROVED GREEN COLOUR GRADIENT
# =========================================================

CMAP = LinearSegmentedColormap.from_list(

    "AMR_green",

    [

        "#FFFFFF",

        "#EAF3DC",

        "#C9E3B3",

        "#83BD87",

        "#4C9F71",

        "#278367",

        "#12645B",

        "#073B35"

    ],

    N=256

)

NORM = Normalize(

    vmin=0,

    vmax=100

)

plt.rcParams.update({

    "font.family": "sans-serif",

    "font.sans-serif": [

        FONT,

        "Liberation Sans",

        "DejaVu Sans"

    ],

    "font.size": FS,

    "axes.labelsize": 7,

    "axes.titlesize": TITLE_FS,

    "xtick.labelsize": FS,

    "ytick.labelsize": FS,

    "legend.fontsize": FS,

    "axes.linewidth": 0.5,

    "axes.grid": False,

    "figure.facecolor": "white",

    "axes.facecolor": "white",

    "savefig.facecolor": "white",

    "text.color": "#222222",

    "axes.labelcolor": "#222222",

    "xtick.color": "#222222",

    "ytick.color": "#222222",

    "pdf.fonttype": 42,

    "svg.fonttype": "none"

})

LABEL_AUDIT = []

MANIFEST = []

COVERAGE = []

NEW_FILES = []

# =========================================================
# COMMON FUNCTIONS
# =========================================================

def check(condition, message):

    if not condition:

        raise ValueError(message)


def read(path, required=None):

    check(

        path.is_file(),

        f"Missing required file: {path}"

    )

    d = pd.read_csv(

        path,

        sep="\t",

        low_memory=False

    )

    if required:

        missing = set(required) - set(d.columns)

        check(

            not missing,

            f"{path.name}: missing columns {sorted(missing)}"

        )

    return d


def stage_path(destination):

    path = STAGE / destination.relative_to(FINAL)

    path.parent.mkdir(

        parents=True,

        exist_ok=True

    )

    return path


def queue(path, destination):

    check(

        path.is_file() and path.stat().st_size > 0,

        f"Invalid output: {path}"

    )

    NEW_FILES.append(

        (path, destination)

    )


def write_table(d, name, index=False):

    destination = DATA / name

    path = stage_path(destination)

    d.to_csv(

        path,

        sep="\t",

        index=index,

        na_rep="NA"

    )

    queue(path, destination)


def write_text(message, destination):

    path = stage_path(destination)

    path.write_text(

        message.strip(),

        encoding="utf-8"

    )

    queue(path, destination)


print("=" * 90)

print("FINAL FIGURE 4")

print("USER-SELECTED MEDIAN ARG FORECAST HEATMAPS")

print("=" * 90)

# =========================================================
# 1. LOAD ORIGINAL FORECAST DATABASE
# =========================================================

annual = read(

    FORECAST / "14_All_ARG_forecasts_2026_2050.tsv",

    KEYS + [

        "Year",

        "Mean_prevalence",

        "Median_prevalence",

        "P05",

        "P95"

    ]

)

endpoints = read(

    FORECAST / "15_ARG_forecast_endpoints.tsv",

    KEYS + [

        "Domain",

        "Raw_Pearson_R",

        "Forecast_2050",

        "Last_observed_prevalence",

        "P05_2050",

        "P95_2050",

        "ARG_clipped_fraction_2050",

        "Indicator_clipped_fraction_2050",

        "Finite_simulations"

    ]

)

check(

    len(annual) == 9900,

    "Expected 9900 annual records"

)

check(

    len(endpoints) == 396,

    "Expected 396 forecast relationships"

)

check(

    not annual.duplicated(KEYS + ["Year"]).any(),

    "Duplicated annual records"

)

check(

    not endpoints.duplicated(KEYS).any(),

    "Duplicated forecast relationships"

)

check(

    annual.groupby(KEYS).size().eq(25).all(),

    "Incomplete annual trajectories"

)

check(

    set(annual.Year) == set(YEARS),

    "Unexpected forecast years"

)

check(

    endpoints.Finite_simulations.eq(10000).all(),

    "Unexpected Monte Carlo simulation counts"

)

check(

    endpoints.groupby("Pathogen").size().to_dict()

    == {"ECO": 238, "KPN": 158},

    "Unexpected relationship counts"

)

check(

    endpoints.groupby("Pathogen").ARG.nunique().to_dict()

    == {"ECO": 50, "KPN": 27},

    "Unexpected species-specific ARG counts"

)

for column in [

    "Mean_prevalence",

    "Median_prevalence",

    "P05",

    "P95"

]:

    check(

        annual[column].between(0, 100).all(),

        f"Invalid values in {column}"

    )

check(

    annual.P05.le(annual.Median_prevalence).all()

    and annual.Median_prevalence.le(annual.P95).all(),

    "Median outside simulation percentile range"

)

# Confirm annual records match original endpoints.

last = annual.loc[

    annual.Year.eq(2050),

    KEYS + [

        "Mean_prevalence",

        "Median_prevalence",

        "P05",

        "P95"

    ]

].merge(

    endpoints,

    on=KEYS,

    validate="one_to_one"

)

check(

    len(last) == 396,

    "Incomplete endpoint verification"

)

for a, b in [

    ("Mean_prevalence", "Forecast_2050"),

    ("P05", "P05_2050"),

    ("P95", "P95_2050")

]:

    check(

        np.allclose(last[a], last[b]),

        f"Endpoint mismatch: {a}"

    )

print("\nORIGINAL DATABASE VERIFIED")

print("Forecastable ARGs: 77")

print("Forecast relationships: 396")

print("Annual forecast values: 9900")

print("Forecast statistic: MEDIAN")

# =========================================================
# 2. LOAD OR RECONSTRUCT MEDIAN TREND CLASSIFICATION
#
# Prefer previously calculated reference trend results.
#
# If unavailable, reproduce the previously implemented
# ADF/KPSS and first-last median direction procedure
# on the available 2026-2050 trajectories.
#
# This does not recalculate Monte Carlo simulations.
# =========================================================

TREND_PATH = (

    DATA / "27_All_396_reference_median_trends.tsv"

)

median_endpoints = annual.pivot_table(

    index=KEYS,

    columns="Year",

    values=STATISTIC,

    aggfunc="first"

).reset_index()

median_endpoints = median_endpoints[

    KEYS + [2026, 2050]

].rename(columns={

    2026: "Verified_first_median",

    2050: "Verified_last_median"

})

if TREND_PATH.is_file():

    trends = read(

        TREND_PATH,

        KEYS + [

            "ARG_Trend_95",

            "ARG_First_value",

            "ARG_Last_value"

        ]

    )

    trends = trends[

        KEYS + [

            "ARG_Trend_95",

            "ARG_First_value",

            "ARG_Last_value"

        ]

    ].copy()

    check(

        len(trends) == 396,

        "Unexpected saved trend record count"

    )

    trend_check = trends.merge(

        median_endpoints,

        on=KEYS,

        validate="one_to_one"

    )

    check(

        len(trend_check) == 396,

        "Saved trend records do not match forecasts"

    )

    check(

        np.allclose(

            trend_check.ARG_First_value,

            trend_check.Verified_first_median

        ),

        "Saved first median values do not match"

    )

    check(

        np.allclose(

            trend_check.ARG_Last_value,

            trend_check.Verified_last_median

        ),

        "Saved final median values do not match"

    )

    TREND_SOURCE = "Previously calculated median trends"

else:

    trend_records = []

    for key, d in annual.groupby(KEYS):

        d = d.sort_values("Year")

        y = d[STATISTIC].to_numpy(dtype=float)

        check(

            len(y) == 25,

            f"Incomplete median trajectory: {key}"

        )

        adf_p = np.nan

        kpss_p = np.nan

        diagnostic = ""

        if len(np.unique(y)) == 1:

            label = "Constant"

        else:

            try:

                with warnings.catch_warnings():

                    warnings.simplefilter("ignore")

                    a = adfuller(

                        y,

                        autolag="AIC"

                    )

                    k = kpss(

                        y,

                        regression="c",

                        nlags="auto"

                    )

                adf_p = float(a[1])

                kpss_p = float(k[1])

                if y[-1] > y[0]:

                    label = "Increasing"

                elif y[-1] < y[0]:

                    label = "Decreasing"

                else:

                    label = "Manual review"

            except Exception as exc:

                label = "Test failed"

                diagnostic = str(exc)

        trend_records.append({

            "Pathogen": key[0],

            "ARG": key[1],

            "Predictor": key[2],

            "ARG_Trend_95": label,

            "ARG_First_value": y[0],

            "ARG_Last_value": y[-1],

            "ADF_p": adf_p,

            "KPSS_p": kpss_p,

            "Diagnostic_error": diagnostic

        })

    trends = pd.DataFrame(trend_records)

    TREND_SOURCE = (

        "Reconstructed median direction using "

        "ADF/KPSS and first-last comparison"

    )

e = endpoints.merge(

    trends,

    on=KEYS,

    validate="one_to_one"

)

check(

    len(e) == 396,

    "Incomplete trend integration"

)

e["Increasing"] = (

    e.ARG_Trend_95.eq("Increasing")

)

e["Median_change_2026_2050_pp"] = (

    e.ARG_Last_value - e.ARG_First_value

)

write_table(

    e,

    "31_Final_heatmap_median_trend_inventory.tsv"

)

print("\nTREND SOURCE:", TREND_SOURCE)

print("\nMEDIAN TREND CLASSIFICATION")

print(

    pd.crosstab(

        e.Pathogen,

        e.ARG_Trend_95

    ).to_string()

)

# =========================================================
# 3. CHECK EVERY REQUESTED ARG
#
# No automatic substitution.
# No artificial forecast values.
# =========================================================

selection_records = []

for species in SPECIES:

    available = e.loc[

        e.Pathogen.eq(species),

        "ARG"

    ].unique()

    lookup = {

        str(gene).casefold(): gene

        for gene in available

    }

    for requested in REQUESTED[species]:

        actual = lookup.get(

            requested.casefold()

        )

        if actual is None:

            selection_records.append({

                "Pathogen": species,

                "Requested_ARG": requested,

                "Actual_ARG": "",

                "Total_indicators": 0,

                "Increasing_indicators": 0,

                "Displayed_indicators": 0,

                "Status": "No forecast available"

            })

            continue

        d = e.loc[

            e.Pathogen.eq(species)

            & e.ARG.eq(actual)

        ]

        n_total = len(d)

        n_increasing = int(

            d.Increasing.sum()

        )

        n_displayed = (

            n_increasing

            if MAIN_INCREASING_ONLY

            else n_total

        )

        selection_records.append({

            "Pathogen": species,

            "Requested_ARG": requested,

            "Actual_ARG": actual,

            "Total_indicators": n_total,

            "Increasing_indicators": n_increasing,

            "Displayed_indicators": n_displayed,

            "Status": (

                "Displayed"

                if n_displayed > 0

                else "No increasing relationships"

            )

        })

selection = pd.DataFrame(

    selection_records

)

selection["Panel"] = ""

selected_indices = selection.index[

    selection.Status.eq("Displayed")

].tolist()

for i, idx in enumerate(selected_indices):

    selection.loc[idx, "Panel"] = chr(65 + i)

selected = selection.loc[

    selected_indices

].copy()

write_table(

    selection,

    "32_Requested_ARG_selection_audit.tsv"

)

write_table(

    selected,

    "22_Selected_clinical_main_figure_ARGs.tsv"

)

print("\nREQUESTED ARG AUDIT")

print(

    selection.to_string(index=False)

)

check(

    len(selected) > 0,

    "No requested ARGs have eligible forecasts"

)

print(

    "\nRequested species-specific ARGs:",

    len(selection)

)

print(

    "Main heatmaps available:",

    len(selected)

)

# =========================================================
# 4. AUTOMATIC LABEL WRAPPING
#
# Label widths are measured physically.
# Font size is never reduced to force labels to fit.
# =========================================================

renderer = RendererAgg(

    1000,

    1000,

    100

)

font_properties = FontProperties(

    family="sans-serif",

    size=FS

)


def measure_width(value):

    w, h, descent = (

        renderer.get_text_width_height_descent(

            value,

            font_properties,

            ismath=False

        )

    )

    return w * 25.4 / 100


def wrap_label(value):

    value = str(value).replace(

        "_", " "

    )

    limit = LABEL_WIDTH - 3

    lines = []

    current = ""

    for word in value.split():

        # Break unusually long words if necessary.

        fragments = []

        fragment = ""

        for char in word:

            if (

                fragment

                and measure_width(fragment + char) > limit

            ):

                fragments.append(fragment)

                fragment = char

            else:

                fragment += char

        if fragment:

            fragments.append(fragment)

        for fragment in fragments:

            trial = (

                current + " " + fragment

            ).strip()

            if (

                current

                and measure_width(trial) > limit

            ):

                lines.append(current)

                current = fragment

            else:

                current = trial

    if current:

        lines.append(current)

    return "\n".join(lines)

# =========================================================
# 5. PREPARE INDIVIDUAL HEATMAP DATA
# =========================================================

def prepare_gene(

    species,

    gene,

    increasing_only=False

):

    d = e.loc[

        e.Pathogen.eq(species)

        & e.ARG.eq(gene)

    ].copy()

    if increasing_only:

        d = d.loc[

            d.Increasing

        ].copy()

    check(

        not d.empty,

        f"Empty heatmap: {species}, {gene}"

    )

    d["Absolute_R"] = (

        d.Raw_Pearson_R.abs()

    )

    d = d.sort_values(

        [

            "Domain",

            "Absolute_R",

            "Predictor"

        ],

        ascending=[

            True,

            False,

            True

        ]

    ).reset_index(drop=True)

    d["Heatmap_row"] = (

        np.arange(len(d)) + 1

    )

    d["Display_label"] = (

        d.Predictor.map(wrap_label)

    )

    f = annual.merge(

        d[KEYS],

        on=KEYS,

        validate="many_to_one"

    )

    check(

        len(f) == len(d) * 25,

        f"Incomplete annual data: {species}, {gene}"

    )

    matrix = f.pivot(

        index="Predictor",

        columns="Year",

        values=STATISTIC

    ).reindex(

        index=d.Predictor.tolist(),

        columns=YEARS

    )

    check(

        matrix.notna().all().all(),

        f"Missing heatmap cells: {species}, {gene}"

    )

    check(

        matrix.shape == (len(d), 25),

        "Incorrect heatmap dimensions"

    )

    # Increase physical row height automatically
    # where a label requires multiple lines.

    font_mm = FS * 25.4 / 72

    row_heights = [

        max(

            MIN_ROW_HEIGHT,

            (label.count("\n") + 1)

            * font_mm * 1.35 + 0.8

        )

        for label in d.Display_label

    ]

    edges = np.r_[

        0,

        np.cumsum(row_heights)

    ]

    return {

        "Species": species,

        "ARG": gene,

        "Rows": d,

        "Annual": f,

        "Matrix": matrix,

        "Edges": edges,

        "Height": float(edges[-1]) + 21

    }


ALL_GENES = {}

for (species, gene), d in e.groupby(GKEY):

    ALL_GENES[(species, gene)] = prepare_gene(

        species,

        gene,

        increasing_only=False

    )

check(

    len(ALL_GENES) == 77,

    "Supplementary ARG inventory incomplete"

)

check(

    sum(

        len(z["Rows"])

        for z in ALL_GENES.values()

    ) == 396,

    "Supplementary relationships incomplete"

)

# =========================================================
# 6. COMMON FIGURE FUNCTIONS
# =========================================================

def figure(width, height):

    return plt.figure(

        figsize=(

            width * MM,

            height * MM

        ),

        dpi=100

    )


def axes_mm(fig, x, y, w, h):

    fw, fh = (

        fig.get_size_inches() * 25.4

    )

    check(

        x >= 0 and y >= 0,

        "Invalid axes position"

    )

    check(

        x + w <= fw + 0.01

        and y + h <= fh + 0.01,

        "Axes exceed figure dimensions"

    )

    return fig.add_axes([

        x / fw,

        1 - (y + h) / fh,

        w / fw,

        h / fh

    ])


def text_mm(fig, x, y, value, **kwargs):

    fw, fh = (

        fig.get_size_inches() * 25.4

    )

    return fig.text(

        x / fw,

        1 - y / fh,

        value,

        **kwargs

    )

# =========================================================
# 7. SIMPLE NATURE-STYLE HEATMAP
#
# No bar plots.
# No extra annotation strips.
# No values printed inside cells.
# =========================================================

def draw_heatmap(

    fig,

    z,

    left,

    top,

    letter

):

    rows = z["Rows"]

    edges = z["Edges"]

    height = float(edges[-1])

    # Panel letter.

    text_mm(

        fig,

        left + 3,

        top + 2,

        letter,

        fontsize=PANEL_FS,

        fontweight="bold",

        va="center"

    )

    # Simple species and ARG heading.

    text_mm(

        fig,

        left + COL_WIDTH / 2 + 3,

        top + 2,

        NAMES[z["Species"]] + " — " + z["ARG"],

        fontsize=TITLE_FS,

        fontstyle="italic",

        ha="center",

        va="center"

    )

    ax = axes_mm(

        fig,

        left + HEAT_X,

        top + 7,

        HEAT_WIDTH,

        height

    )

    ax.pcolormesh(

        np.arange(26),

        edges,

        z["Matrix"].to_numpy(dtype=float),

        cmap=CMAP,

        norm=NORM,

        shading="flat",

        edgecolors="white",

        linewidth=0.15

    )

    ax.set_xlim(0, 25)

    ax.set_ylim(height, 0)

    ax.set_yticks(

        (edges[:-1] + edges[1:]) / 2

    )

    ax.set_yticklabels(

        rows.Display_label,

        fontsize=FS,

        ha="right",

        va="center",

        linespacing=1.05

    )

    # All 25 annual cells are present.
    # Alternate year labels prevent crowding.

    tick_years = list(

        range(2026, 2051, 2)

    )

    ax.set_xticks([

        year - 2026 + 0.5

        for year in tick_years

    ])

    ax.set_xticklabels(

        tick_years,

        rotation=90,

        fontsize=FS,

        ha="center",

        va="top"

    )

    ax.tick_params(

        axis="both",

        length=0,

        pad=2

    )

    for spine in ax.spines.values():

        spine.set_visible(True)

        spine.set_linewidth(0.5)

        spine.set_color("#333333")

# =========================================================
# 8. ONE COMMON COLOUR SCALE
# =========================================================

def draw_colorbar(

    fig,

    top,

    width

):

    bar_width = 78

    ax = axes_mm(

        fig,

        (width - bar_width) / 2,

        top,

        bar_width,

        3.5

    )

    cb = fig.colorbar(

        ScalarMappable(

            cmap=CMAP,

            norm=NORM

        ),

        cax=ax,

        orientation="horizontal",

        ticks=[0, 25, 50, 75, 100]

    )

    cb.set_label(

        "Projected ARG prevalence (%)",

        fontsize=7,

        labelpad=3

    )

    cb.ax.tick_params(

        labelsize=FS,

        length=2,

        pad=2

    )

    cb.outline.set_linewidth(0.5)

# =========================================================
# 9. AUTOMATIC LABEL OVERLAP DETECTION
# =========================================================

def verify_layout(fig, name):

    fig.canvas.draw()

    ren = fig.canvas.get_renderer()

    width = fig.bbox.width

    height = fig.bbox.height

    texts = list(fig.texts)

    for ax in fig.axes:

        texts.extend(

            ax.get_xticklabels()

            + ax.get_yticklabels()

            + list(ax.texts)

            + [

                ax.xaxis.label,

                ax.yaxis.label

            ]

        )

    boxes = []

    for text in texts:

        if (

            not text.get_visible()

            or not text.get_text().strip()

        ):

            continue

        b = text.get_window_extent(ren)

        check(

            b.x0 >= -0.5

            and b.y0 >= -0.5

            and b.x1 <= width + 0.5

            and b.y1 <= height + 0.5,

            f"{name}: clipped label {text.get_text()}"

        )

        boxes.append(

            (b, text.get_text())

        )

    # Check all visible labels against one another.

    for (a, s), (b, t) in itertools.combinations(

        boxes,

        2

    ):

        overlap_x = (

            min(a.x1, b.x1)

            - max(a.x0, b.x0)

        )

        overlap_y = (

            min(a.y1, b.y1)

            - max(a.y0, b.y0)

        )

        check(

            not (

                overlap_x > 0.5

                and overlap_y > 0.5

            ),

            f"{name}: label overlap: {s!r} and {t!r}"

        )

    LABEL_AUDIT.append(

        name + ": PASS"

    )


def save(

    fig,

    folder,

    name

):

    verify_layout(

        fig,

        name

    )

    for extension in [

        "jpg",

        "pdf",

        "svg"

    ]:

        destination = (

            folder / f"{name}.{extension}"

        )

        path = stage_path(destination)

        options = {}

        if extension == "jpg":

            options = {

                "dpi": DPI,

                "pil_kwargs": {

                    "quality": 96,

                    "subsampling": 0

                }

            }

        fig.savefig(

            path,

            **options

        )

        queue(

            path,

            destination

        )

    plt.close(fig)

    print(

        "RENDERED:",

        name,

        flush=True

    )

# =========================================================
# 10. COMMON PAGE GENERATOR
#
# Identical function used for main and supplementary.
# =========================================================

def render_page(

    columns,

    folder,

    filename,

    kind

):

    width = (

        FIG_WIDTH

        if len(columns) == 2

        else COL_WIDTH

    )

    bottom = max([

        5 + sum(

            z["Height"]

            for z, letter in column

        )

        for column in columns

    ])

    colorbar_top = bottom + 4

    height = colorbar_top + 18

    fig = figure(

        width,

        height

    )

    for j, column in enumerate(columns):

        top = 5

        left = j * (

            COL_WIDTH + GUTTER

        )

        for z, letter in column:

            draw_heatmap(

                fig,

                z,

                left,

                top,

                letter

            )

            MANIFEST.append({

                "Figure_type": kind,

                "Filename": filename,

                "Panel": letter,

                "Pathogen": z["Species"],

                "ARG": z["ARG"],

                "Relationships": len(z["Rows"]),

                "Annual_forecast_cells":

                    len(z["Rows"]) * 25,

                "Statistic": STATISTIC,

                "Width_mm": width,

                "Height_mm": height

            })

            top += z["Height"]

    draw_colorbar(

        fig,

        colorbar_top,

        width

    )

    save(

        fig,

        folder,

        filename

    )

# =========================================================
# 11. FINAL MAIN FIGURE
#
# E. coli on the left.
# K. pneumoniae on the right.
#
# No bar plot at the end.
# =========================================================

main_columns = []

main_source_rows = []

main_annual_rows = []

for species in SPECIES:

    column = []

    d = selected.loc[

        selected.Pathogen.eq(species)

    ]

    for row in d.itertuples(index=False):

        z = prepare_gene(

            row.Pathogen,

            row.Actual_ARG,

            increasing_only=MAIN_INCREASING_ONLY

        )

        column.append(

            (z, row.Panel)

        )

        main_source_rows.append(

            z["Rows"].assign(

                Panel=row.Panel

            )

        )

        main_annual_rows.append(

            z["Annual"].assign(

                Panel=row.Panel

            )

        )

        write_table(

            z["Matrix"].rename_axis("Predictor"),

            f"Figure_4{row.Panel}_Median_prevalence_matrix.tsv",

            index=True

        )

    main_columns.append(column)

render_page(

    main_columns,

    MAIN,

    "Figure_4_FINAL_LANCET",

    "Main Figure 4"

)

# =========================================================
# 12. SAVE EACH MAIN HEATMAP SEPARATELY
# =========================================================

for column in main_columns:

    for z, letter in column:

        render_page(

            [[(z, letter)]],

            PANELS,

            f"Figure_4{letter}_ARG_forecast_heatmap",

            "Individual main panel"

        )

# =========================================================
# 13. SUPPLEMENTARY HEATMAPS
#
# All 77 ARGs.
# All 396 relationships.
# All 9900 median values.
#
# No increasing-only filtering.
# =========================================================

for species in SPECIES:

    genes = [

        ALL_GENES[key]

        for key in sorted(ALL_GENES)

        if key[0] == species

    ]

    columns = []

    current = []

    height = 0

    for z in genes:

        if current and (

            height + z["Height"]

            > MAX_COLUMN_HEIGHT

            or len(current)

            >= MAX_GENES_PER_COLUMN

        ):

            columns.append(current)

            current = []

            height = 0

        current.append(z)

        height += z["Height"]

    if current:

        columns.append(current)

    # Two columns per supplementary page.

    for n in range(

        0,

        len(columns),

        2

    ):

        page = columns[n:n + 2]

        if len(page) == 1:

            page.append([])

        page_number = n // 2 + 1

        filename = (

            f"Supplementary_{species}_"

            f"ARG_forecasts_{page_number:02d}"

        )

        labelled = []

        letter_index = 0

        for column in page:

            group = []

            for z in column:

                letter = chr(

                    65 + letter_index

                )

                letter_index += 1

                group.append(

                    (z, letter)

                )

                COVERAGE.append({

                    "Pathogen": species,

                    "ARG": z["ARG"],

                    "Page": page_number,

                    "Panel": letter,

                    "Filename": filename,

                    "Relationships":

                        len(z["Rows"]),

                    "Annual_forecast_cells":

                        len(z["Rows"]) * 25

                })

            labelled.append(group)

        render_page(

            labelled,

            HEATMAPS,

            filename,

            "Supplementary forecast heatmaps"

        )

# =========================================================
# 14. VERIFY COMPLETE SUPPLEMENTARY COVERAGE
# =========================================================

coverage = pd.DataFrame(COVERAGE)

check(

    len(coverage) == 77,

    "Not all ARGs represented"

)

check(

    not coverage.duplicated(GKEY).any(),

    "Duplicated supplementary ARG"

)

check(

    coverage.Relationships.sum() == 396,

    "Incomplete supplementary relationships"

)

check(

    coverage.Annual_forecast_cells.sum() == 9900,

    "Incomplete supplementary annual values"

)

check(

    coverage.groupby("Pathogen")

    .Relationships.sum().to_dict()

    == {"ECO": 238, "KPN": 158},

    "Incorrect supplementary species coverage"

)

check(

    coverage.groupby("Pathogen")

    .ARG.nunique().to_dict()

    == {"ECO": 50, "KPN": 27},

    "Incorrect supplementary ARG coverage"

)

print("\nSUPPLEMENTARY COVERAGE VERIFIED")

# =========================================================
# 15. SAVE COMPLETE NUMERICAL SOURCE DATA
# =========================================================

displayed = pd.concat(

    main_source_rows,

    ignore_index=True

)

displayed_annual = pd.concat(

    main_annual_rows,

    ignore_index=True

)

check(

    len(displayed_annual) == len(displayed) * 25,

    "Incorrect main figure forecast count"

)

if MAIN_INCREASING_ONLY:

    check(

        displayed.Increasing.all(),

        "Non-increasing relationship in main figure"

    )

write_table(

    displayed,

    "12_Heatmap_indicator_order_and_endpoints.tsv"

)

write_table(

    displayed_annual,

    "13_Heatmap_annual_forecast_source_data.tsv"

)

write_table(

    annual,

    "08_All_396_annual_forecast_relationships.tsv"

)

write_table(

    endpoints,

    "09_All_396_forecast_endpoints.tsv"

)

write_table(

    coverage,

    "15_All_77_supplementary_heatmap_index.tsv"

)

all_rows = pd.concat([

    z["Rows"]

    for z in ALL_GENES.values()

], ignore_index=True)

all_rows = all_rows.merge(

    coverage[GKEY + [

        "Page",

        "Panel",

        "Filename"

    ]],

    on=GKEY,

    validate="many_to_one"

)

check(

    len(all_rows) == 396,

    "Incomplete supplementary source data"

)

write_table(

    all_rows,

    "19_All_77_ARG_heatmap_row_order.tsv"

)

write_table(

    pd.DataFrame(MANIFEST),

    "20_Figure_4_complete_artwork_manifest.tsv"

)

# Main figure numerical summary.

summary = displayed.groupby([

    "Panel",

    "Pathogen",

    "ARG"

]).agg(

    Indicators=("Predictor", "nunique"),

    Minimum_median_2050=("ARG_Last_value", "min"),

    Maximum_median_2050=("ARG_Last_value", "max"),

    Median_future_change_pp=(

        "Median_change_2026_2050_pp",

        "median"

    )

).reset_index()

write_table(

    summary,

    "14_Heatmap_panel_summary.tsv"

)

# =========================================================
# 16. UPDATE MAIN FIGURE LEGEND
# =========================================================

descriptions = []

for row in selected.itertuples(index=False):

    descriptions.append(

        f"({row.Panel}) {row.Actual_ARG} "

        f"in {NAMES[row.Pathogen]}."

    )

if MAIN_INCREASING_ONLY:

    selection_description = (

        "Main heatmaps display increasing "

        "ARG-indicator median forecast trajectories. "

        "All other forecastable relationships are "

        "provided in the supplementary heatmaps."

    )

else:

    selection_description = (

        "Main heatmaps display all forecastable "

        "indicators associated with the selected ARGs."

    )

legend = f"""
Figure 4. Indicator-dependent projections of genomic
antimicrobial resistance in Escherichia coli and
Klebsiella pneumoniae in India through 2050.

{' '.join(descriptions)}

Heatmaps represent annual median ARG prevalence
obtained from 10000 Monte Carlo simulations per
ARG-indicator relationship, extending from
2026 to 2050.

Rows represent individual socioeconomic, demographic,
environmental and health-related indicators.

Columns represent annual forecast values.

Indicators are grouped by domain and ordered by
decreasing absolute historical Pearson correlation
within each domain.

Colour intensity indicates median projected ARG
prevalence on a common scale of 0-100%.

Resistance determinants were selected for their
clinical and epidemiological relevance to AMR
surveillance in India.

{selection_description}

The main figure contains {len(selected)} species-specific
ARG heatmaps and {len(displayed)} forecast relationships.

Complete forecasts for all 77 species-specific ARGs
and 396 ARG-indicator relationships are provided in
the supplementary figures and numerical source data.

Increasing direction denotes a descriptive projected
median trajectory, not statistical significance
of future change.

ARG, antimicrobial resistance gene.
"""

write_text(

    legend,

    LEGENDS / "Figure_4_legend.txt"

)

# =========================================================
# 17. UPDATE SUPPLEMENTARY FIGURE LEGEND
# =========================================================

supp_legend = """
Supplementary forecasting heatmaps.

Complete indicator-dependent projections of genomic
antimicrobial resistance in Escherichia coli and
Klebsiella pneumoniae in India through 2050.

The heatmaps represent 50 Escherichia coli ARGs
and 27 Klebsiella pneumoniae ARGs, encompassing
396 ARG-indicator relationships and 9900 annual
forecast values.

ARGs are arranged alphabetically within each species.

Rows represent individual forecastable indicators.

Columns represent forecast years from 2026 to 2050.

Colour intensity represents median projected ARG
prevalence from 10000 Monte Carlo simulations.

All supplementary heatmaps use the same colour
scale, typography and graphical settings as
main Figure 4.

All forecastable relationships are included,
irrespective of direction, clinical priority,
clipping or uncertainty.

The complete means, medians, 5th and 95th
simulation percentiles and numerical diagnostics
are available in the associated source data.
"""

supp_path = (

    LEGENDS /

    "Supplementary_Figure_4_forecast_legends.txt"

)

# Retain the previous descriptions of indicator
# models and robustness plots, if available.

extra = ""

if supp_path.exists():

    old = supp_path.read_text(

        encoding="utf-8"

    )

    for marker in [

        "SUPPLEMENTARY INDICATOR MODEL CURVES",

        "SUPPLEMENTARY FORECAST ROBUSTNESS SUMMARY"

    ]:

        if marker in old:

            extra = marker + old.split(

                marker,

                1

            )[1]

            break

write_text(

    supp_legend + "\n\n" + extra,

    supp_path

)

# =========================================================
# 18. FIGURE-SPECIFIC METHODS
# =========================================================

methods = f"""
FORECAST HEATMAP CONSTRUCTION

The annual median of 10000 Monte Carlo simulations
was used to visualize each ARG-indicator forecast,
following the heatmap principle described by
Baker et al., Nature Communications 17, 10744
(2026), DOI: 10.1038/s41467-026-78346-7.

The available projection interval was 2026-2050.

Clinically and epidemiologically relevant ARGs
were specified for the main figure by the
investigators.

Nine species-specific ARG combinations were requested.

No missing ARG was substituted with another ARG.

Main increasing-only display: {MAIN_INCREASING_ONLY}

Trend classification source:

{TREND_SOURCE}

The increasing-only display rule is applied to
individual ARG-indicator relationships rather
than asserting that every forecast for an ARG
is increasing.

All 77 species-specific ARGs and all 396 relationships
are retained in the supplementary heatmaps.

Indicator rows are ordered by domain and decreasing
absolute historical Pearson correlation.

A common sequential colour gradient spanning
0-100% projected median prevalence is used.

Main and supplementary heatmaps are generated
using an identical plotting function.

The present implementation is adapted to genomic
ARG carriage prevalence rather than phenotypic
resistance prevalence.

No original regression models or Monte Carlo
simulation values were modified.

No additional statistical eligibility filters were
applied to the supplementary forecast inventory.

Projection direction does not establish statistical
significance or independent predictive accuracy.
"""

write_text(

    methods,

    QC / "Figure_4_visualisation_methods.txt"

)

# =========================================================
# 19. QUALITY CONTROL
# =========================================================

coverage_summary = coverage.groupby(

    "Pathogen"

).agg(

    ARGs=("ARG", "nunique"),

    Relationships=("Relationships", "sum"),

    Annual_values=(

        "Annual_forecast_cells",

        "sum"

    ),

    Pages=("Page", "nunique")

).reset_index()

report = f"""
FINAL FIGURE 4 QUALITY CONTROL

Forecast statistic: MEDIAN

Forecast period: 2026-2050

Requested species-specific ARGs: {len(selection)}

Main figure heatmaps: {len(selected)}

Main figure relationships: {len(displayed)}

Main figure annual cells: {len(displayed_annual)}

Bar plot included: NO

MAIN FIGURE SELECTION AUDIT

{selection.to_string(index=False)}

MAIN HEATMAP NUMERICAL SUMMARY

{summary.to_string(index=False)}

SUPPLEMENTARY COVERAGE

{coverage_summary.to_string(index=False)}

Original forecast relationships: 396

Original species-specific ARGs: 77

Original annual forecast records: 9900

Supplementary ARG coverage: 100%

Supplementary relationship coverage: 100%

Main and supplementary artwork style: IDENTICAL

Monte Carlo recalculation: NO

Regression refitting: NO

Original forecasts modified: NO

Main figure increasing-only: {MAIN_INCREASING_ONLY}

Trend classification source: {TREND_SOURCE}

Font: {FONT}

Font size: {FS} pt

Resolution: 600 DPI

Physical row heights expanded automatically where
indicator names require multiple lines.

Large composite artwork requires visual inspection
at final journal publication size.

LABEL OVERLAP AUDIT

{chr(10).join(LABEL_AUDIT)}
"""

write_text(

    report,

    QC / "Figure_4_QC_and_limitations.txt"

)

# =========================================================
# 20. BACKUP AND OVERWRITE EXISTING FIGURES
#
# All new figures must pass the plotting checks
# before the previous artwork is replaced.
# =========================================================

destinations = {

    destination

    for tmp, destination in NEW_FILES

}

check(

    len(destinations) == len(NEW_FILES),

    "Duplicate output destinations"

)

old_files = {

    path

    for path in destinations

    if path.exists()

}

patterns = [

    (

        PANELS,

        "Figure_4*_ARG_forecast_heatmap.*"

    ),

    (

        PANELS,

        "Figure_4*_ARG_direction_summary.*"

    ),

    (

        HEATMAPS,

        "Supplementary_*_ARG_forecasts_*.*"

    ),

    (

        DATA,

        "Figure_4*_Mean_prevalence_matrix.tsv"

    ),

    (

        DATA,

        "Figure_4*_Median_prevalence_matrix.tsv"

    ),

    (

        DATA,

        "Figure_4*_P05_matrix.tsv"

    ),

    (

        DATA,

        "Figure_4*_P95_matrix.tsv"

    )

]

for folder, pattern in patterns:

    old_files.update(

        p for p in folder.glob(pattern)

        if p.is_file()

    )

# Back up existing submission artwork.

for extension in ["jpg", "pdf", "svg"]:

    old = (

        SUBMISSION /

        f"Figure_4_FINAL_LANCET.{extension}"

    )

    if old.exists():

        old_files.add(old)

old_legend = (

    SUBMISSION / "Figure_4_legend.txt"

)

if old_legend.exists():

    old_files.add(old_legend)

# Archive earlier selection tables that no longer
# describe the selected main-figure ARGs.

for name in [

    "22_Selected_six_main_figure_ARGs.tsv",

    "21_All_77_ARG_main_figure_selection_ranking.tsv"

]:

    old = DATA / name

    if old.exists():

        old_files.add(old)

for old in sorted(old_files):

    backup = (

        ARCHIVE /

        old.relative_to(FINAL)

    )

    backup.parent.mkdir(

        parents=True,

        exist_ok=True

    )

    shutil.copy2(

        old,

        backup

    )

# Publish newly generated figures and source data.

for tmp, destination in NEW_FILES:

    destination.parent.mkdir(

        parents=True,

        exist_ok=True

    )

    shutil.copy2(

        tmp,

        destination

    )

# Remove obsolete heatmap pages, matrices
# and previous individual direction bar plots.
# Archived copies are retained.

for old in old_files - destinations:

    if old.parent in [

        PANELS,

        HEATMAPS,

        DATA

    ]:

        if old.exists():

            old.unlink()

# =========================================================
# 21. UPDATE SUBMISSION COPIES
# =========================================================

for extension in [

    "jpg",

    "pdf",

    "svg"

]:

    name = (

        f"Figure_4_FINAL_LANCET.{extension}"

    )

    shutil.copy2(

        MAIN / name,

        SUBMISSION / name

    )

shutil.copy2(

    LEGENDS / "Figure_4_legend.txt",

    SUBMISSION / "Figure_4_legend.txt"

)

script_copy = (

    SCRIPTS / Path(__file__).name

)

if script_copy.resolve() != Path(__file__).resolve():

    shutil.copy2(

        Path(__file__),

        script_copy

    )

shutil.rmtree(STAGE)

# =========================================================
# 22. FINAL CONSOLE REPORT
# =========================================================

print("\n" + "=" * 90)

print("FINAL MAIN AND SUPPLEMENTARY FIGURE 4 COMPLETED")

print("=" * 90)

print("\nREQUESTED ARG SELECTION")

print(

    selection.to_string(index=False)

)

print("\nMAIN FIGURE SUMMARY")

print(

    summary.round(3).to_string(index=False)

)

print("\nSUPPLEMENTARY COVERAGE")

print(

    coverage_summary.to_string(index=False)

)

print(

    "\nRequested main heatmaps:",

    len(selection)

)

print(

    "Generated main heatmaps:",

    len(selected)

)

print(

    "Main figure relationships:",

    len(displayed)

)

print("Bar plot: REMOVED")

print("Supplementary ARGs: 77")

print("Supplementary relationships: 396")

print("Supplementary annual values: 9900")

print("Heatmap statistic: MEDIAN")

print("Original forecasts modified: NO")

print("Monte Carlo recalculation: NO")

print("Main and supplementary style: IDENTICAL")

print("Label overlap checks: PASSED")

print("Resolution: 600 DPI")

print("\nFINAL MAIN FIGURE:")

print(

    MAIN / "Figure_4_FINAL_LANCET.jpg"

)

print("\nINDIVIDUAL MAIN HEATMAPS:")

print(PANELS)

print("\nSUPPLEMENTARY HEATMAPS:")

print(HEATMAPS)

print("\nSELECTION AUDIT:")

print(

    DATA / "32_Requested_ARG_selection_audit.tsv"

)

print("\nPREVIOUS ARTWORK BACKUP:")

print(ARCHIVE)