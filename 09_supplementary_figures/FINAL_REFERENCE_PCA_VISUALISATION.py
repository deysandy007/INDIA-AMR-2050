from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from scipy.stats import chi2

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib import font_manager

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(r"D:\India AMR")

FINAL = ROOT / "INDIA_AMR_FINAL_MANUSCRIPT"

SOURCE = (
    FINAL / "06_STATISTICAL_RESULTS"
    / "INDICATOR_CLUSTER_PCA"
)

REGISTRY = (
    FINAL / "05_FIGURE_SOURCE_DATA"
    / "01_Indicator_source_registry.tsv"
)

OUT = (
    FINAL / "03_SUPPLEMENTARY_FIGURES"
    / "FIGURE_02"
)

SCRIPTS = FINAL / "07_PYTHON_SCRIPTS"

OUT.mkdir(parents=True, exist_ok=True)

DPI = 600
MM = 1 / 25.4

FONT = "Segoe UI"

TEXT = "#26362E"

# =========================================================
# ELLIPSE SETTINGS
#
# Nominal 68% covariance concentration ellipse.
# Descriptive, not a confidence interval.
#
# Set to 0.95 for wider concentration ellipses.
# =========================================================

ELLIPSE_LEVEL = 0.68

ELLIPSE_ALPHA = 0.15

ELLIPSE_LINEWIDTH = 1.15

POINT_SIZE = 48

# =========================================================
# LANCET-INSPIRED COLOUR PALETTE
#
# Green, teal, sage, olive and muted golden tones.
# Compatible with our existing manuscript.
# =========================================================

PALETTE = {

    "Agriculture": "#B78D45",

    "Climate": "#73ADAB",

    "Demography": "#83BD87",

    "Economy": "#D1B77E",

    "Education": "#ACBC65",

    "Healthcare": "#12645B",

    "Infrastructure": "#84754F",

    "Public_health": "#365F55",

    "WASH": "#748E45"

}

MARKERS = {

    "Agriculture": "o",

    "Climate": "s",

    "Demography": "^",

    "Economy": "D",

    "Education": "v",

    "Healthcare": "o",

    "Infrastructure": "P",

    "Public_health": "X",

    "WASH": "h"

}

DOMAIN_LABELS = {

    "Agriculture": "Agriculture",

    "Climate": "Climate",

    "Demography": "Demography",

    "Economy": "Economy",

    "Education": "Education",

    "Healthcare": "Healthcare",

    "Infrastructure": "Infrastructure",

    "Public_health": "Public health",

    "WASH": "WASH"

}

# =========================================================
# LOCKED LANCET TYPOGRAPHY
# =========================================================

font_path = font_manager.findfont(

    font_manager.FontProperties(
        family=FONT
    ),

    fallback_to_default=False

)

print("FONT:", font_path)

plt.rcParams.update({

    "font.family": FONT,

    "font.size": 6.5,

    "axes.labelsize": 7,

    "axes.titlesize": 7,

    "xtick.labelsize": 6.5,

    "ytick.labelsize": 6.5,

    "legend.fontsize": 6.5,

    "axes.linewidth": 0.5,

    "lines.linewidth": 0.5,

    "axes.spines.top": False,

    "axes.spines.right": False,

    "axes.grid": False,

    "legend.frameon": False,

    "figure.facecolor": "white",

    "axes.facecolor": "white",

    "savefig.facecolor": "white",

    "text.color": TEXT,

    "axes.labelcolor": TEXT,

    "xtick.color": TEXT,

    "ytick.color": TEXT,

    "xtick.major.width": 0.5,

    "ytick.major.width": 0.5,

    "xtick.major.size": 2.5,

    "ytick.major.size": 2.5,

    "pdf.fonttype": 42,

    "svg.fonttype": "none",

    "savefig.dpi": DPI

})

# =========================================================
# 1. LOAD EXISTING PCA RESULTS
#
# No PCA recalculation.
# =========================================================

print("=" * 85)
print("FINAL LANCET PCA — DOMAIN ELLIPSES")
print("=" * 85)

loadings = pd.read_csv(

    SOURCE / "11_PCA_all_component_loadings.tsv",

    sep="\t"

)

variance = pd.read_csv(

    SOURCE / "10_PCA_explained_variance.tsv",

    sep="\t"

)

registry = pd.read_csv(

    REGISTRY,

    sep="\t"

)

assert loadings.Predictor.is_unique

assert registry.Predictor.is_unique

assert {"Predictor", "PC1", "PC2"}.issubset(
    loadings.columns
)

df = loadings[[
    "Predictor",
    "PC1",
    "PC2"
]].merge(

    registry[[
        "Predictor",
        "Domain"
    ]],

    on="Predictor",

    how="left",

    validate="one_to_one"

)

assert df.Domain.notna().all()

assert np.isfinite(
    df[["PC1", "PC2"]].to_numpy()
).all()

assert set(df.Domain).issubset(PALETTE)

assert len(df) == len(loadings)

pc1 = float(

    variance.loc[
        variance.Component.eq("PC1"),
        "Explained_variance_percent"
    ].iloc[0]

)

pc2 = float(

    variance.loc[
        variance.Component.eq("PC2"),
        "Explained_variance_percent"
    ].iloc[0]

)

assert pc1 >= 0
assert pc2 >= 0
assert pc1+pc2 <= 100.00001

print("\nPCA RESULTS")

print("Indicators plotted:", len(df))

print("Domains represented:", df.Domain.nunique())

print("PC1 explained variance:", round(pc1, 3))

print("PC2 explained variance:", round(pc2, 3))

print("Cumulative variance:", round(pc1+pc2, 3))

# =========================================================
# 2. CALCULATE DOMAIN CONCENTRATION ELLIPSES
# =========================================================

scale = np.sqrt(
    chi2.ppf(ELLIPSE_LEVEL, df=2)
)

ellipse_parameters = []

for domain in PALETTE:

    group = df.loc[
        df.Domain.eq(domain)
    ]

    n = len(group)

    if n == 0:
        continue

    coordinates = group[[
        "PC1",
        "PC2"
    ]].to_numpy(dtype=float)

    center = coordinates.mean(axis=0)

    record = {

        "Domain": domain,

        "Indicators": n,

        "Center_PC1": center[0],

        "Center_PC2": center[1],

        "Ellipse_level": ELLIPSE_LEVEL,

        "Major_axis": np.nan,

        "Minor_axis": np.nan,

        "Rotation_degrees": np.nan,

        "Ellipse_area": np.nan,

        "Observed_points_inside": np.nan,

        "Status": ""

    }

    # At least three non-collinear points are
    # required for a two-dimensional ellipse.

    if n < 3:

        record["Status"] = (
            "Insufficient points for ellipse"
        )

        ellipse_parameters.append(record)

        continue

    covariance = np.cov(
        coordinates,
        rowvar=False,
        ddof=1
    )

    eigenvalues, eigenvectors = np.linalg.eigh(
        covariance
    )

    order = np.argsort(
        eigenvalues
    )[::-1]

    eigenvalues = eigenvalues[order]

    eigenvectors = eigenvectors[:, order]

    if (

        eigenvalues[0] <= 0

        or eigenvalues[1] <= (
            eigenvalues[0]*1e-10
        )

    ):

        record["Status"] = (
            "Degenerate covariance; no ellipse"
        )

        ellipse_parameters.append(record)

        continue

    major = (
        2*scale*np.sqrt(eigenvalues[0])
    )

    minor = (
        2*scale*np.sqrt(eigenvalues[1])
    )

    angle = np.degrees(

        np.arctan2(

            eigenvectors[1, 0],

            eigenvectors[0, 0]

        )

    )

    area = np.pi*(major/2)*(minor/2)

    delta = coordinates-center

    mahalanobis_squared = np.einsum(

        "ij,jk,ik->i",

        delta,

        np.linalg.inv(covariance),

        delta

    )

    inside = np.sum(

        mahalanobis_squared

        <= scale**2+1e-10

    )

    record.update({

        "Major_axis": major,

        "Minor_axis": minor,

        "Rotation_degrees": angle,

        "Ellipse_area": area,

        "Observed_points_inside": int(inside),

        "Status": "Computed"

    })

    ellipse_parameters.append(record)

ellipses = pd.DataFrame(
    ellipse_parameters
)

print("\nDOMAIN ELLIPSE SUMMARY")

print(

    ellipses[[
        "Domain",
        "Indicators",
        "Observed_points_inside",
        "Status"
    ]].to_string(index=False)

)

# =========================================================
# 3. PREPARE ENLARGED CLEAN FIGURE
# =========================================================

fig = plt.figure(

    figsize=(220*MM, 175*MM),

    dpi=100

)

# Dedicated space for domain legend.
# No automatic layout compression.

ax = fig.add_axes([

    0.105,

    0.115,

    0.63,

    0.82

])

# =========================================================
# 4. DRAW FILLED ELLIPSES
#
# Draw large ellipses first and smaller ones last
# to reduce visual obstruction.
# =========================================================

valid_ellipses = ellipses.loc[

    ellipses.Status.eq("Computed")

].sort_values(

    "Ellipse_area",

    ascending=False

)

# Track ellipse boundaries so that nothing is clipped.

all_x = df.PC1.tolist()

all_y = df.PC2.tolist()

for row in valid_ellipses.itertuples(index=False):

    color = PALETTE[row.Domain]

    # Translucent ellipse fill.

    patch = Ellipse(

        xy=(

            row.Center_PC1,

            row.Center_PC2

        ),

        width=row.Major_axis,

        height=row.Minor_axis,

        angle=row.Rotation_degrees,

        facecolor=to_rgba(

            color,

            ELLIPSE_ALPHA

        ),

        edgecolor=color,

        linewidth=ELLIPSE_LINEWIDTH,

        zorder=1

    )

    ax.add_patch(patch)

    # Calculate the ellipse bounding coordinates.

    theta = np.linspace(
        0, 2*np.pi, 361
    )

    rotation = np.radians(
        row.Rotation_degrees
    )

    a = row.Major_axis/2

    b = row.Minor_axis/2

    ellipse_x = (

        row.Center_PC1

        + a*np.cos(theta)*np.cos(rotation)

        - b*np.sin(theta)*np.sin(rotation)

    )

    ellipse_y = (

        row.Center_PC2

        + a*np.cos(theta)*np.sin(rotation)

        + b*np.sin(theta)*np.cos(rotation)

    )

    all_x.extend(ellipse_x.tolist())

    all_y.extend(ellipse_y.tolist())

# =========================================================
# 5. ADD ZERO REFERENCE LINES
# =========================================================

ax.axhline(

    0,

    color="#A8B5AA",

    linestyle=(0, (4, 4)),

    linewidth=0.6,

    zorder=2

)

ax.axvline(

    0,

    color="#A8B5AA",

    linestyle=(0, (4, 4)),

    linewidth=0.6,

    zorder=2

)

# =========================================================
# 6. DRAW ALL INDIVIDUAL INDICATORS
#
# No indicator labels within the main plot.
# No additional exclusions.
# =========================================================

for domain in PALETTE:

    group = df.loc[
        df.Domain.eq(domain)
    ]

    if group.empty:
        continue

    ax.scatter(

        group.PC1,

        group.PC2,

        s=POINT_SIZE,

        color=PALETTE[domain],

        marker=MARKERS[domain],

        edgecolors="white",

        linewidths=0.75,

        alpha=1,

        zorder=4

    )

# =========================================================
# 7. DOMAIN CENTROIDS
#
# Small plus symbols.
# Descriptive group centres.
# =========================================================

for row in ellipses.itertuples(index=False):

    if row.Status != "Computed":

        continue

    ax.scatter(

        row.Center_PC1,

        row.Center_PC2,

        marker="+",

        s=85,

        color=PALETTE[row.Domain],

        linewidths=1.2,

        zorder=5

    )

# =========================================================
# 8. AXIS FORMATTING
#
# Preserve equal PC1 and PC2 unit lengths.
# All ellipses and points remain visible.
# =========================================================

limit = max(

    np.max(np.abs(all_x)),

    np.max(np.abs(all_y)),

    0.1

)*1.08

ax.set_xlim(-limit, limit)

ax.set_ylim(-limit, limit)

ax.set_aspect(
    "equal",
    adjustable="box"
)

ax.xaxis.set_major_locator(

    MaxNLocator(nbins=6)

)

ax.yaxis.set_major_locator(

    MaxNLocator(nbins=6)

)

def format_number(value, position=None):

    if abs(value) < 1e-10:

        return "0"

    return (

        f"{value:.2f}"

        .rstrip("0")

        .rstrip(".")

        .replace(".", "·")

    )

ax.xaxis.set_major_formatter(

    FuncFormatter(format_number)

)

ax.yaxis.set_major_formatter(

    FuncFormatter(format_number)

)

pc1_label = (

    f"{pc1:.1f}".replace(".", "·")

)

pc2_label = (

    f"{pc2:.1f}".replace(".", "·")

)

ax.set_xlabel(

    f"PC1 ({pc1_label}%)",

    fontsize=7,

    labelpad=7

)

ax.set_ylabel(

    f"PC2 ({pc2_label}%)",

    fontsize=7,

    labelpad=7

)

# =========================================================
# 9. SEPARATE DOMAIN LEGEND
# =========================================================

handles = []

for domain in PALETTE:

    group = df.loc[
        df.Domain.eq(domain)
    ]

    n = len(group)

    if n == 0:
        continue

    handles.append(

        Line2D(

            [0],

            [0],

            marker=MARKERS[domain],

            linestyle="none",

            markerfacecolor=PALETTE[domain],

            markeredgecolor="white",

            markeredgewidth=0.6,

            markersize=7,

            label=(

                f"{DOMAIN_LABELS[domain]}"

                f" (n={n})"

            )

        )

    )

legend = fig.legend(

    handles=handles,

    title="Indicator domains",

    loc="center left",

    bbox_to_anchor=(0.765, 0.55),

    ncol=1,

    frameon=False,

    handletextpad=0.7,

    labelspacing=1.35,

    borderaxespad=0

)

legend.get_title().set_fontsize(7)

# =========================================================
# 10. VERIFY FINAL PLOT BOUNDARIES
# =========================================================

fig.canvas.draw()

renderer = fig.canvas.get_renderer()

legend_box = legend.get_window_extent(
    renderer
)

axes_box = ax.get_window_extent(
    renderer
)

assert not legend_box.overlaps(
    axes_box
), "Legend overlaps PCA plot."

assert legend_box.x1 < fig.bbox.x1, (
    "Legend extends beyond figure boundary."
)

assert np.max(np.abs(all_x)) <= limit

assert np.max(np.abs(all_y)) <= limit

print("\nPLOT LAYOUT CHECKS: PASSED")

# =========================================================
# 11. OVERWRITE EXISTING PCA FIGURE
# =========================================================

name = "Supplementary_PCA_Indicator_Scatter"

fig.savefig(

    OUT / f"{name}.jpg",

    dpi=DPI,

    format="jpg",

    pil_kwargs={

        "quality": 96,

        "subsampling": 0

    }

)

export_warnings = []

for extension in ["pdf", "svg"]:

    try:

        fig.savefig(

            OUT / f"{name}.{extension}"

        )

    except PermissionError:

        message = (

            f"Could not overwrite {name}.{extension}. "

            "Close the existing file."

        )

        export_warnings.append(message)

        print("WARNING:", message)

plt.close(fig)

# =========================================================
# 12. SAVE ELLIPSE NUMERICAL SOURCE DATA
# =========================================================

ellipses.to_csv(

    SOURCE / "19_PCA_domain_ellipse_parameters.tsv",

    sep="\t",

    index=False,

    na_rep="NA"

)

# =========================================================
# 13. UPDATE FIGURE LEGEND
#
# Preserve previous correlation-circle and
# hierarchical-cluster legends, if available.
# =========================================================

legend_path = (

    OUT / "Supplementary_PCA_figure_legends.txt"

)

legend_text = f"""
Supplementary PCA indicator scatter plot.

Principal component loading plot of historical
socioeconomic, environmental, demographic and
health-related indicators in India.

Individual points represent indicators included
in the correlation-based PCA. Colours and marker
shapes distinguish the predefined indicator domains.

PC1 and PC2 explain {pc1:.2f}% and {pc2:.2f}%
of the adjusted correlation-matrix variance,
respectively.

Translucent ellipses represent nominal
{ELLIPSE_LEVEL*100:.0f}% covariance concentration
regions calculated from the indicator loading
coordinates within each domain.

Plus symbols indicate domain centroids.

Ellipses are descriptive and do not represent
confidence intervals for group means.

Domains with fewer than three non-collinear
indicator coordinates are shown without ellipses.

All {len(df)} indicators included in the original
PCA are represented without additional filtering.

These are indicator loading coordinates rather
than annual observation scores.

Visual style inspired by published PCA artwork
in eBioMedicine (2020;62:103129),
doi:10.1016/j.ebiom.2020.103129.
"""

if legend_path.exists():

    previous = legend_path.read_text(
        encoding="utf-8"
    )

    marker = "Supplementary PCA correlation circle."

    if marker in previous:

        remaining = previous.split(
            marker, 1
        )[1]

        legend_text += (
            "\n\n"+marker+remaining
        )

legend_path.write_text(

    legend_text.strip(),

    encoding="utf-8"

)

# =========================================================
# 14. PRESERVE UPDATED SCRIPT
# =========================================================

if SCRIPTS.is_dir():

    destination = SCRIPTS / Path(__file__).name

    if destination.resolve() != Path(__file__).resolve():

        shutil.copy2(

            Path(__file__),

            destination

        )

# =========================================================
# 15. FINAL SUMMARY
# =========================================================

print("\n" + "="*85)

print("FINAL LANCET PCA ELLIPSE PLOT COMPLETED")

print("="*85)

print("Indicators plotted:", len(df))

print("Domains represented:", df.Domain.nunique())

print("Ellipses generated:", len(valid_ellipses))

print(

    "Domains without ellipses:",

    ellipses.Status.ne("Computed").sum()

)

print("PC1 variance:", round(pc1, 3))

print("PC2 variance:", round(pc2, 3))

print(

    "Combined variance:",

    round(pc1+pc2, 3)

)

print(

    "Ellipse concentration level:",

    ELLIPSE_LEVEL*100,

    "%"

)

print("PCA recalculated: NO")

print("Additional indicator filtering: NO")

print("Original PCA loadings modified: NO")

print("Figure 1 or 2 modified: NO")

print("Legend overlap: NONE")

print("Figure clipping: NONE")

print("Resolution: 600 DPI")

print("Font: Segoe UI")

print("Export warnings:", len(export_warnings))

print("\nFINAL FIGURE:")

print(OUT / f"{name}.jpg")