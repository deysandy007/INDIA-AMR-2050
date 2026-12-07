from pathlib import Path
import shutil

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.colors import (
    LinearSegmentedColormap,
    Normalize
)
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(r"D:\India AMR")

FINAL = ROOT / "INDIA_AMR_FINAL_MANUSCRIPT"

SOURCE = FINAL / "05_FIGURE_SOURCE_DATA"
STATS = FINAL / "06_STATISTICAL_RESULTS"

MAIN = FINAL / "01_MAIN_FIGURES"

PANELS = (
    FINAL / "02_INDIVIDUAL_PANELS" / "FIGURE_03"
)

DATA = SOURCE / "FIGURE_03"

LEGENDS = FINAL / "08_FIGURE_LEGENDS"

QC = FINAL / "10_QC_AND_LIMITATIONS"

SCRIPTS = FINAL / "07_PYTHON_SCRIPTS"

for folder in [
    MAIN, PANELS, DATA,
    LEGENDS, QC, SCRIPTS
]:
    folder.mkdir(parents=True, exist_ok=True)

ANNUAL = (
    SOURCE / "01_Annual_individual_ARG_prevalence.tsv"
)

MAPPING = (
    STATS / "01_ARG_antibiotic_class_mapping.tsv"
)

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

CUTOFF = 2025

DPI = 600
MM = 1 / 25.4

ROW_HEIGHT = 3.0

TEXT = "#26362E"
MISSING = "#E7E9E7"

FONT = "Segoe UI"

# =========================================================
# APPROVED GREEN PREVALENCE PALETTE
# =========================================================

CMAP = LinearSegmentedColormap.from_list(
    "Lancet_green",
    [
        "#F5F8E9",
        "#DEEDCD",
        "#B9DDA5",
        "#83BD87",
        "#4C9F71",
        "#278367",
        "#12645B",
        "#073B35"
    ],
    N=256
)

CMAP.set_bad(MISSING)

NORM = Normalize(
    vmin=0,
    vmax=100
)

# =========================================================
# ANTIBIOTIC-CLASS ANNOTATION PALETTE
#
# Distinct categorical colours.
# Heatmap prevalence remains green.
# =========================================================

CLASS_PALETTE = {

    "AMINOGLYCOSIDE": "#12645B",

    "BETA-LACTAM": "#E69F00",

    "BLEOMYCIN": "#B7CA91",

    "COLISTIN": "#0072B2",

    "FOSFOMYCIN": "#56B4E9",

    "LINCOSAMIDE": "#8D795D",

    "MACROLIDE": "#83BD87",

    "NITROIMIDAZOLE": "#A0A0A0",

    "PHENICOL": "#CC79A7",

    "QUINOLONE": "#D55E00",

    "RIFAMYCIN": "#557A95",

    "STREPTOGRAMIN": "#D5B984",

    "STREPTOTHRICIN": "#657D43",

    "SULFONAMIDE": "#E5D65C",

    "TETRACYCLINE": "#278367",

    "TRIMETHOPRIM": "#A47C9E"

}

EXTRA_COLORS = [
    "#9C7135",
    "#487D91",
    "#C86F65",
    "#785F82",
    "#A3B55D",
    "#84C6D0"
]

# =========================================================
# TYPOGRAPHY
# =========================================================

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

    "text.color": TEXT,

    "axes.labelcolor": TEXT,

    "xtick.color": TEXT,
    "ytick.color": TEXT,

    "pdf.fonttype": 42,
    "svg.fonttype": "none",

    "savefig.dpi": DPI

})

# =========================================================
# COMMON FUNCTIONS
# =========================================================

EXPORT_WARNINGS = []
LABEL_AUDIT = []


def read_table(path):

    assert path.is_file(), (
        f"Missing required file: {path}"
    )

    return pd.read_csv(
        path,
        sep="\t",
        low_memory=False
    )


def save_table(df, name, index=False):

    df.to_csv(

        DATA / name,

        sep="\t",

        index=index,

        na_rep="NA",

        encoding="utf-8"

    )

    print("SAVED DATA:", name)


def save_figure(fig, directory, name):

    print("\nSAVING FIGURE:", name)

    fig.savefig(

        directory / f"{name}.jpg",

        dpi=DPI,

        format="jpg",

        pil_kwargs={
            "quality": 96,
            "subsampling": 0
        }

    )

    for extension in ["pdf", "svg"]:

        try:

            fig.savefig(
                directory / f"{name}.{extension}"
            )

        except PermissionError:

            message = (
                f"Could not overwrite "
                f"{name}.{extension}; "
                "close the existing file."
            )

            EXPORT_WARNINGS.append(message)

            print("WARNING:", message)

    plt.close(fig)

    print("SAVED:", name)


def class_label(value):

    if value == "BETA-LACTAM":

        return "β-lactam"

    return value.capitalize()


def fmt(value, position=None):

    return (
        f"{value:.1f}"
        .rstrip("0")
        .rstrip(".")
        .replace(".", "·")
    )


def new_figure(width, height):

    fig = plt.figure(

        figsize=(width*MM, height*MM),

        dpi=100

    )

    fig.set_layout_engine(None)

    return fig


def axes_mm(fig, left, top, width, height):

    fw, fh = fig.get_size_inches()*25.4

    assert left >= 0
    assert top >= 0

    assert left+width <= fw+0.01
    assert top+height <= fh+0.01

    return fig.add_axes([

        left/fw,

        1-(top+height)/fh,

        width/fw,

        height/fh

    ])


def text_mm(fig, x, y, text, **kwargs):

    fw, fh = fig.get_size_inches()*25.4

    return fig.text(

        x/fw,

        1-y/fh,

        text,

        **kwargs

    )


def panel_title(fig, left, top, width, species, letter):

    text_mm(

        fig,

        left,

        top,

        letter,

        fontsize=8.5,

        fontweight="bold",

        ha="left",

        va="center"

    )

    text_mm(

        fig,

        left+width/2,

        top,

        NAMES[species],

        fontsize=7,

        fontstyle="italic",

        ha="center",

        va="center"

    )


def check_labels(ax, axis, description):

    fig = ax.figure

    fig.canvas.draw()

    renderer = fig.canvas.get_renderer()

    labels = (

        ax.get_yticklabels()

        if axis == "y"

        else ax.get_xticklabels()

    )

    boxes = [

        label.get_window_extent(renderer)

        for label in labels

        if label.get_visible()

        and label.get_text().strip()

    ]

    if axis == "y":

        boxes.sort(key=lambda b: b.y0)

        gaps = [

            b.y0-a.y1

            for a, b in zip(
                boxes[:-1], boxes[1:]
            )

        ]

    else:

        boxes.sort(key=lambda b: b.x0)

        gaps = [

            b.x0-a.x1

            for a, b in zip(
                boxes[:-1], boxes[1:]
            )

        ]

    if gaps:

        gap_mm = (
            min(gaps)/fig.dpi*25.4
        )

        assert gap_mm > 0, (
            f"Overlapping labels: {description}"
        )

    else:

        gap_mm = np.nan

    for box in boxes:

        assert box.x0 >= 0, description

        assert box.y0 >= 0, description

        assert box.x1 <= fig.bbox.x1, description

        assert box.y1 <= fig.bbox.y1, description

    message = (

        f"{description}: "

        f"{len(boxes)} labels; "

        f"minimum clearance {gap_mm:.3f} mm; "

        "PASS"

    )

    LABEL_AUDIT.append(message)

    print(message)


# =========================================================
# 1. LOAD FINAL HISTORICAL ARG DATABASE
# =========================================================

print("="*90)

print("FINAL LANCET FIGURE 3")

print("HISTORICAL ARG PREVALENCE AND CLASS COMPOSITION")

print("="*90)

annual = read_table(ANNUAL)

mapping = read_table(MAPPING)

required_annual = {

    "Pathogen",

    "ARG",

    "Year",

    "Genomes",

    "Positive_genomes",

    "Negative_genomes"

}

required_mapping = {

    "Pathogen",

    "ARG",

    "Antibiotic_class"

}

assert required_annual.issubset(
    annual.columns
)

assert required_mapping.issubset(
    mapping.columns
)

annual = annual.loc[

    annual.Pathogen.isin(SPECIES)

].copy()

mapping = mapping.loc[

    mapping.Pathogen.isin(SPECIES),

    ["Pathogen", "ARG", "Antibiotic_class"]

].drop_duplicates().copy()

assert mapping.notna().all().all()

annual["Year"] = pd.to_numeric(
    annual.Year,
    errors="raise"
)

assert annual.Year.notna().all()

assert annual.Year.eq(
    np.floor(annual.Year)
).all()

annual["Year"] = annual.Year.astype(int)

annual = annual.loc[
    annual.Year.le(CUTOFF)
].copy()

# No statistical eligibility filtering is applied.

for column in [
    "Genomes",
    "Positive_genomes",
    "Negative_genomes"
]:

    annual[column] = pd.to_numeric(

        annual[column],

        errors="raise"

    )

    assert annual[column].notna().all()

    assert annual[column].ge(0).all()

    assert annual[column].eq(

        np.floor(annual[column])

    ).all()

    annual[column] = annual[column].astype(int)

assert (

    annual.Positive_genomes

    + annual.Negative_genomes

).eq(annual.Genomes).all()

assert not annual.duplicated([

    "Pathogen",

    "ARG",

    "Year"

]).any()

# Remove zero-denominator records from the observed
# prevalence table. These remain missing in heatmaps.

observed = annual.loc[
    annual.Genomes.gt(0)
].copy()

observed["Prevalence_percent"] = (

    100

    * observed.Positive_genomes

    / observed.Genomes

)

assert observed.Prevalence_percent.between(
    0, 100
).all()

# =========================================================
# 2. VERIFY SPECIES, GENOME COUNTS AND ARG COUNTS
# =========================================================

yearly = (

    observed.groupby(["Pathogen", "Year"])

    .agg(

        Genomes=("Genomes", "first"),

        Distinct_denominators=("Genomes", "nunique"),

        ARG_rows=("ARG", "nunique")

    )

    .reset_index()

)

assert yearly.Distinct_denominators.eq(1).all()

species_args = (

    observed.groupby("Pathogen")

    .ARG.nunique()

    .to_dict()

)

assert species_args == EXPECTED_ARGS

species_genomes = (

    yearly.groupby("Pathogen")

    .Genomes.sum()

    .to_dict()

)

assert species_genomes == EXPECTED_GENOMES, (

    f"Genome count mismatch: {species_genomes}"

)

# Confirm that each observed species-year has a
# record for every ARG, including true zero counts.

for species in SPECIES:

    assert yearly.loc[

        yearly.Pathogen.eq(species),

        "ARG_rows"

    ].eq(EXPECTED_ARGS[species]).all()

assert len(mapping) == 422

mapped_args = set(

    mapping[["Pathogen", "ARG"]]

    .itertuples(index=False, name=None)

)

observed_args = set(

    observed[["Pathogen", "ARG"]]

    .drop_duplicates()

    .itertuples(index=False, name=None)

)

assert mapped_args == observed_args, (

    "ARG catalogue and class mapping differ."

)

print("\nGENOMIC DATABASE VERIFIED")

for species in SPECIES:

    print(

        NAMES[species],

        "| Genomes:", species_genomes[species],

        "| ARGs:", species_args[species]

    )

# =========================================================
# 3. COMMON HISTORICAL YEAR AXIS
#
# All observed collection years in either species.
# No unobserved years inserted as zero prevalence.
#
# Columns are discrete sampled years, not a
# continuous calendar-time axis.
# =========================================================

YEARS = sorted(
    observed.Year.unique().tolist()
)

NYEARS = len(YEARS)

YEAR_POSITIONS = np.arange(NYEARS)

print("\nOBSERVED COLLECTION YEARS")

print(YEARS)

print("Number of displayed collection years:", NYEARS)

print("Earliest:", min(YEARS))

print("Latest:", max(YEARS))

# =========================================================
# 4. ANTIBIOTIC CLASS CATALOGUE
# =========================================================

mapping["Antibiotic_class"] = (

    mapping.Antibiotic_class

    .astype(str)

    .str.strip()

    .str.upper()

)

mapping = mapping.drop_duplicates()

CLASSES = sorted(
    mapping.Antibiotic_class.unique()
)

assert len(CLASSES) == 16

missing_colors = [

    c for c in CLASSES

    if c not in CLASS_PALETTE

]

for i, class_name in enumerate(missing_colors):

    CLASS_PALETTE[class_name] = (

        EXTRA_COLORS[i % len(EXTRA_COLORS)]

    )

class_rank = {

    c: i

    for i, c in enumerate(CLASSES)

}

# =========================================================
# 5. POOLED HISTORICAL ARG PREVALENCE
#
# Used only to order ARG rows.
# All detected ARGs retained.
# =========================================================

catalogue = (

    observed.groupby(["Pathogen", "ARG"])

    .agg(

        Total_positive_genomes=(
            "Positive_genomes", "sum"
        ),

        Total_genomes=(
            "Genomes", "sum"
        )

    )

    .reset_index()

)

catalogue["Pooled_prevalence_percent"] = (

    100

    * catalogue.Total_positive_genomes

    / catalogue.Total_genomes

)

class_groups = (

    mapping.groupby(["Pathogen", "ARG"])

    .Antibiotic_class

    .apply(

        lambda x: sorted(

            set(x),

            key=lambda c: class_rank[c]

        )

    )

    .to_dict()

)

catalogue["Mapped_classes"] = [

    ";".join(class_groups[(s, g)])

    for s, g in zip(

        catalogue.Pathogen,

        catalogue.ARG

    )

]

catalogue["Class_memberships"] = [

    len(class_groups[(s, g)])

    for s, g in zip(

        catalogue.Pathogen,

        catalogue.ARG

    )

]

# The alphabetically first mapped class determines
# row placement only, not biological priority.

catalogue["Sorting_class"] = [

    class_groups[(s, g)][0]

    for s, g in zip(

        catalogue.Pathogen,

        catalogue.ARG

    )

]

catalogue = catalogue.sort_values(

    [

        "Pathogen",

        "Sorting_class",

        "Pooled_prevalence_percent",

        "ARG"

    ],

    ascending=[True, True, False, True]

).reset_index(drop=True)

catalogue["Heatmap_row"] = (

    catalogue.groupby("Pathogen")

    .cumcount()+1

)

save_table(

    catalogue,

    "01_All_ARG_catalogue_and_heatmap_order.tsv"

)

save_table(

    mapping,

    "02_ARG_antibiotic_class_mapping.tsv"

)

# =========================================================
# 6. CONSTRUCT COMPLETE HEATMAP MATRICES
# =========================================================

MATRICES = {}

for species in SPECIES:

    gene_order = catalogue.loc[

        catalogue.Pathogen.eq(species),

        "ARG"

    ].tolist()

    matrix = (

        observed.loc[
            observed.Pathogen.eq(species)
        ]

        .pivot(

            index="ARG",

            columns="Year",

            values="Prevalence_percent"

        )

        .reindex(

            index=gene_order,

            columns=YEARS

        )

    )

    assert matrix.shape == (

        EXPECTED_ARGS[species],

        NYEARS

    )

    sampled_years = set(

        yearly.loc[

            yearly.Pathogen.eq(species),

            "Year"

        ]

    )

    for year in YEARS:

        if year in sampled_years:

            assert matrix[year].notna().all()

        else:

            assert matrix[year].isna().all()

    MATRICES[species] = matrix

    save_table(

        matrix.rename_axis("ARG"),

        f"03_{species}_annual_ARG_prevalence_matrix.tsv",

        index=True

    )

    print(

        species,

        "Matrix:", matrix.shape,

        "| True zeros:", int(matrix.eq(0).sum().sum()),

        "| Missing cells:", int(matrix.isna().sum().sum())

    )

# =========================================================
# 7. ANNUAL GENOME SAMPLE SIZES
# =========================================================

genome_counts = (

    yearly.pivot(

        index="Year",

        columns="Pathogen",

        values="Genomes"

    )

    .reindex(

        index=YEARS,

        columns=SPECIES

    )

    .fillna(0)

    .astype(int)

)

assert genome_counts.sum().to_dict() == EXPECTED_GENOMES

save_table(

    genome_counts.rename_axis("Year"),

    "04_Annual_genome_sample_sizes.tsv",

    index=True

)

# =========================================================
# 8. ANNUAL ANTIBIOTIC-CLASS COMPOSITION
#
# Membership count:
#
# Sum of positive genomes over ARG-class mappings.
#
# If an ARG maps to two classes, its positive
# genome count contributes to both memberships.
#
# Class composition is a percentage of all such
# memberships for each species-year.
# =========================================================

memberships = observed.merge(

    mapping,

    on=["Pathogen", "ARG"],

    how="left",

    validate="many_to_many"

)

assert memberships.Antibiotic_class.notna().all()

composition = (

    memberships.groupby([

        "Pathogen",

        "Year",

        "Antibiotic_class"

    ])

    .Positive_genomes.sum()

    .rename("Positive_ARG_class_memberships")

    .reset_index()

)

composition["Total_memberships"] = (

    composition.groupby(["Pathogen", "Year"])

    .Positive_ARG_class_memberships

    .transform("sum")

)

composition["Composition_percent"] = np.where(

    composition.Total_memberships.gt(0),

    100

    * composition.Positive_ARG_class_memberships

    / composition.Total_memberships.replace(0, np.nan),

    np.nan

)

valid_composition = composition.loc[

    composition.Total_memberships.gt(0)

]

composition_totals = (

    valid_composition.groupby(["Pathogen", "Year"])

    .Composition_percent.sum()

)

assert np.allclose(

    composition_totals.to_numpy(),

    100

)

save_table(

    composition,

    "05_Annual_antibiotic_class_composition.tsv"

)

COMPOSITION = {}

for species in SPECIES:

    matrix = (

        composition.loc[
            composition.Pathogen.eq(species)
        ]

        .pivot(

            index="Antibiotic_class",

            columns="Year",

            values="Composition_percent"

        )

        .reindex(

            index=CLASSES,

            columns=YEARS

        )

    )

    COMPOSITION[species] = matrix

    save_table(

        matrix.rename_axis("Antibiotic_class"),

        f"06_{species}_class_composition_matrix.tsv",

        index=True

    )

save_table(

    observed,

    "07_All_annual_ARG_prevalence_source_data.tsv"

)

# =========================================================
# 9. DRAW ANTIBIOTIC-CLASS STRIP
#
# Multi-class ARGs use multiple equal-width
# coloured segments in the same row.
# =========================================================

def draw_class_strip(ax, species):

    matrix = MATRICES[species]

    nrows = len(matrix)

    for i, gene in enumerate(matrix.index):

        classes = class_groups[(species, gene)]

        count = len(classes)

        for j, class_name in enumerate(classes):

            ax.add_patch(

                Rectangle(

                    (j/count, i),

                    1/count,

                    1,

                    facecolor=CLASS_PALETTE[class_name],

                    edgecolor="none"

                )

            )

    ax.set_xlim(0, 1)

    ax.set_ylim(nrows, 0)

    ax.set_xticks([])

    ax.set_yticks([])

    ax.set_axis_off()

# =========================================================
# 10. DRAW HISTORICAL PREVALENCE HEATMAP
# =========================================================

def draw_heatmap(ax, species):

    matrix = MATRICES[species]

    nrows, ncols = matrix.shape

    values = np.ma.masked_invalid(

        matrix.to_numpy(dtype=float)

    )

    ax.pcolormesh(

        np.arange(ncols+1),

        np.arange(nrows+1),

        values,

        cmap=CMAP,

        norm=NORM,

        shading="flat",

        linewidth=0,

        edgecolors="none",

        antialiased=False

    )

    ax.set_xlim(0, ncols)

    ax.set_ylim(nrows, 0)

    ax.set_yticks(

        np.arange(nrows)+0.5

    )

    ax.set_yticklabels(

        matrix.index,

        fontsize=6.5,

        fontstyle="italic"

    )

    ax.set_xticks(

        np.arange(ncols)+0.5

    )

    ax.set_xticklabels(

        [str(y) for y in YEARS],

        rotation=90,

        ha="center",

        va="top",

        fontsize=6.5

    )

    # Place gene labels on the right-hand side.
    # This avoids covering the class annotation strip.

    ax.yaxis.tick_right()

    ax.tick_params(

        axis="both",

        length=0,

        pad=3

    )

    for label in ax.get_yticklabels():

        label.set_verticalalignment("center")

    for spine in ax.spines.values():

        spine.set_visible(False)

    # Delicate cell boundaries.

    ax.vlines(

        np.arange(1, ncols),

        0,

        nrows,

        color="white",

        linewidth=0.12

    )

    ax.hlines(

        np.arange(1, nrows),

        0,

        ncols,

        color="white",

        linewidth=0.12

    )

    # Separate ARG blocks ordered by sorting class.

    sorting_classes = (

        catalogue.loc[

            catalogue.Pathogen.eq(species)

        ]

        .set_index("ARG")

        .loc[matrix.index, "Sorting_class"]

        .tolist()

    )

    for i in range(1, nrows):

        if sorting_classes[i] != sorting_classes[i-1]:

            ax.axhline(

                i,

                color="#73847B",

                linewidth=0.5

            )

    return ax

# =========================================================
# 11. DRAW STACKED CLASS COMPOSITION
# =========================================================

def draw_composition(ax, species):

    matrix = COMPOSITION[species]

    undefined = matrix.isna().all(axis=0)

    bottom = np.zeros(NYEARS)

    # Grey bars indicate unavailable composition.

    for i, missing in enumerate(undefined):

        if missing:

            ax.axvspan(

                i-0.43,

                i+0.43,

                color=MISSING,

                linewidth=0

            )

    for class_name in CLASSES:

        values = (

            matrix.loc[class_name]

            .fillna(0)

            .to_numpy(dtype=float)

        )

        ax.bar(

            YEAR_POSITIONS,

            values,

            bottom=bottom,

            width=0.86,

            color=CLASS_PALETTE[class_name],

            linewidth=0

        )

        bottom += values

    defined = ~undefined.to_numpy()

    assert np.allclose(
        bottom[defined],
        100
    )

    ax.set_xlim(

        -0.5,

        NYEARS-0.5

    )

    ax.set_ylim(0, 100)

    ax.set_xticks(YEAR_POSITIONS)

    ax.set_xticklabels(

        [str(y) for y in YEARS],

        rotation=90,

        ha="center",

        fontsize=6.5

    )

    ax.set_yticks([0, 25, 50, 75, 100])

    ax.yaxis.set_major_formatter(
        FuncFormatter(fmt)
    )

    ax.set_ylabel(

        "ARG-class composition (%)",

        fontsize=7

    )

    ax.set_xlabel(

        "Collection year",

        fontsize=7

    )

    ax.tick_params(

        axis="x",

        length=0,

        pad=3

    )

# =========================================================
# 12. PREVALENCE COLOUR SCALE
# =========================================================

def draw_colorbar(fig, top):

    width = fig.get_size_inches()[0]*25.4

    bar_width = 90

    cax = axes_mm(

        fig,

        (width-bar_width)/2,

        top,

        bar_width,

        4

    )

    cb = fig.colorbar(

        ScalarMappable(

            cmap=CMAP,

            norm=NORM

        ),

        cax=cax,

        orientation="horizontal"

    )

    cb.set_ticks([0, 25, 50, 75, 100])

    cb.set_label(

        "Annual ARG prevalence (%)",

        fontsize=7,

        labelpad=4

    )

    cb.outline.set_linewidth(0.5)

# =========================================================
# 13. SHARED ANTIBIOTIC-CLASS LEGEND
# =========================================================

def draw_class_legend(fig, top, ncol):

    width, height = (
        fig.get_size_inches()*25.4
    )

    handles = [

        Patch(

            facecolor=CLASS_PALETTE[c],

            edgecolor="none",

            label=class_label(c)

        )

        for c in CLASSES

    ]

    handles.append(

        Patch(

            facecolor=MISSING,

            edgecolor="none",

            label="Unavailable"

        )

    )

    legend = fig.legend(

        handles=handles,

        loc="upper center",

        bbox_to_anchor=(

            0.5,

            1-top/height

        ),

        ncol=ncol,

        frameon=False,

        columnspacing=1.5,

        handlelength=1.4,

        handletextpad=0.5,

        fontsize=6.5

    )

    fig.canvas.draw()

    renderer = fig.canvas.get_renderer()

    box = legend.get_window_extent(renderer)

    assert box.x0 >= 0
    assert box.y0 >= 0
    assert box.x1 <= fig.bbox.x1

# =========================================================
# 14. PHYSICAL DIMENSIONS
#
# Each ARG receives 3.0 mm of vertical space.
# Figure is deliberately elongated to retain
# every gene label.
# =========================================================

HEAT_WIDTH = max(

    100,

    NYEARS*3.5

)

STRIP_WIDTH = 4

STRIP_GAP = 1.5

LABEL_MARGIN = 35

LEFT_MARGIN = 20

PANEL_GAP = 18

BLOCK_WIDTH = (

    STRIP_WIDTH

    + STRIP_GAP

    + HEAT_WIDTH

    + LABEL_MARGIN

)

FIG_WIDTH = (

    LEFT_MARGIN

    + 2*BLOCK_WIDTH

    + PANEL_GAP

    + 8

)

TOP = 20

HEIGHTS = {

    species: EXPECTED_ARGS[species]*ROW_HEIGHT

    for species in SPECIES

}

MAX_HEAT_HEIGHT = max(
    HEIGHTS.values()
)

BAR_TOP = (

    TOP

    + MAX_HEAT_HEIGHT

    + 29

)

BAR_HEIGHT = 50

COLORBAR_TOP = (

    BAR_TOP

    + BAR_HEIGHT

    + 30

)

LEGEND_TOP = COLORBAR_TOP+24

FIG_HEIGHT = LEGEND_TOP+32

print("\nCOMBINED FIGURE DIMENSIONS")

print(

    f"{FIG_WIDTH:.1f} × {FIG_HEIGHT:.1f} mm"

)

print("E. coli heatmap height:", HEIGHTS["ECO"])

print("K. pneumoniae heatmap height:", HEIGHTS["KPN"])

# =========================================================
# 15. DRAW COMBINED FIGURE 3
# =========================================================

fig = new_figure(

    FIG_WIDTH,

    FIG_HEIGHT

)

letters_heatmap = {

    "ECO": "A",

    "KPN": "B"

}

letters_bar = {

    "ECO": "C",

    "KPN": "D"

}

for i, species in enumerate(SPECIES):

    left = (

        LEFT_MARGIN

        + i*(BLOCK_WIDTH+PANEL_GAP)

    )

    heat_left = (

        left

        + STRIP_WIDTH

        + STRIP_GAP

    )

    height = HEIGHTS[species]

    panel_title(

        fig,

        left,

        8,

        STRIP_WIDTH+STRIP_GAP+HEAT_WIDTH,

        species,

        letters_heatmap[species]

    )

    strip_ax = axes_mm(

        fig,

        left,

        TOP,

        STRIP_WIDTH,

        height

    )

    draw_class_strip(

        strip_ax,

        species

    )

    ax = axes_mm(

        fig,

        heat_left,

        TOP,

        HEAT_WIDTH,

        height

    )

    draw_heatmap(

        ax,

        species

    )

    check_labels(

        ax,

        "y",

        f"Combined {species} ARG labels"

    )

    check_labels(

        ax,

        "x",

        f"Combined {species} year labels"

    )

    panel_title(

        fig,

        left,

        BAR_TOP-11,

        STRIP_WIDTH+STRIP_GAP+HEAT_WIDTH,

        species,

        letters_bar[species]

    )

    bar_ax = axes_mm(

        fig,

        heat_left,

        BAR_TOP,

        HEAT_WIDTH,

        BAR_HEIGHT

    )

    draw_composition(

        bar_ax,

        species

    )

    check_labels(

        bar_ax,

        "x",

        f"Combined {species} composition years"

    )

draw_colorbar(

    fig,

    COLORBAR_TOP

)

draw_class_legend(

    fig,

    LEGEND_TOP,

    ncol=5

)

save_figure(

    fig,

    MAIN,

    "Figure_3_FINAL_LANCET"

)

# =========================================================
# 16. SAVE INDIVIDUAL HEATMAP PANELS A AND B
# =========================================================

for species, filename in [

    (

        "ECO",

        "Figure_3A_Escherichia_coli_ARG_prevalence"

    ),

    (

        "KPN",

        "Figure_3B_Klebsiella_pneumoniae_ARG_prevalence"

    )

]:

    width = max(

        175,

        LEFT_MARGIN+BLOCK_WIDTH+8

    )

    heat_height = HEIGHTS[species]

    color_top = (

        TOP

        + heat_height

        + 23

    )

    legend_top = color_top+24

    height = legend_top+36

    fig = new_figure(

        width,

        height

    )

    panel_title(

        fig,

        LEFT_MARGIN,

        8,

        STRIP_WIDTH+STRIP_GAP+HEAT_WIDTH,

        species,

        letters_heatmap[species]

    )

    strip_ax = axes_mm(

        fig,

        LEFT_MARGIN,

        TOP,

        STRIP_WIDTH,

        heat_height

    )

    draw_class_strip(

        strip_ax,

        species

    )

    ax = axes_mm(

        fig,

        LEFT_MARGIN+STRIP_WIDTH+STRIP_GAP,

        TOP,

        HEAT_WIDTH,

        heat_height

    )

    draw_heatmap(

        ax,

        species

    )

    check_labels(

        ax,

        "y",

        f"Individual {species} ARG labels"

    )

    check_labels(

        ax,

        "x",

        f"Individual {species} year labels"

    )

    draw_colorbar(

        fig,

        color_top

    )

    draw_class_legend(

        fig,

        legend_top,

        ncol=3

    )

    save_figure(

        fig,

        PANELS,

        filename

    )

# =========================================================
# 17. SAVE INDIVIDUAL CLASS COMPOSITION PANELS
# =========================================================

for species, filename in [

    (

        "ECO",

        "Figure_3C_Escherichia_coli_class_composition"

    ),

    (

        "KPN",

        "Figure_3D_Klebsiella_pneumoniae_class_composition"

    )

]:

    width = max(

        175,

        HEAT_WIDTH+40

    )

    height = 140

    fig = new_figure(

        width,

        height

    )

    panel_title(

        fig,

        25,

        7,

        HEAT_WIDTH,

        species,

        letters_bar[species]

    )

    ax = axes_mm(

        fig,

        25,

        15,

        HEAT_WIDTH,

        62

    )

    draw_composition(

        ax,

        species

    )

    check_labels(

        ax,

        "x",

        f"Individual {species} composition years"

    )

    draw_class_legend(

        fig,

        104,

        ncol=3

    )

    save_figure(

        fig,

        PANELS,

        filename

    )

# =========================================================
# 18. ANNUAL PREVALENCE SUMMARY
# =========================================================

summary = (

    observed.groupby(["Pathogen", "Year"])

    .agg(

        Genomes=("Genomes", "first"),

        Detected_ARGs=(

            "Positive_genomes",

            lambda x: x.gt(0).sum()

        ),

        Total_ARG_occurrences=(

            "Positive_genomes",

            "sum"

        ),

        Median_ARG_prevalence=(

            "Prevalence_percent",

            "median"

        ),

        Maximum_ARG_prevalence=(

            "Prevalence_percent",

            "max"

        )

    )

    .reset_index()

)

summary["Mean_ARGs_per_genome"] = (

    summary.Total_ARG_occurrences

    / summary.Genomes

)

save_table(

    summary,

    "08_Annual_ARG_prevalence_summary.tsv"

)

# =========================================================
# 19. SAVE FIGURE LEGEND
# =========================================================

legend = f"""
Figure 3: Historical temporal distribution of antimicrobial
resistance genes in Escherichia coli and Klebsiella pneumoniae
in India through 2025.

(A, B) Annual genomic prevalence of all 180 Escherichia coli
and 205 Klebsiella pneumoniae ARG symbols, respectively.

Rows represent individual ARGs and columns represent
observed collection years. All recorded collection years
represented in either species are included, with columns
spaced categorically rather than according to elapsed
calendar time.

Prevalence was calculated as the number of genomes carrying
each ARG divided by the total number of genomes of the
corresponding species and collection year.

The green colour scale represents genomic ARG prevalence
from 0% to 100%. Grey cells represent unavailable species-year
observations rather than zero prevalence.

The annotation strip identifies antibiotic resistance classes.
ARGs mapped to more than one class contain multiple coloured
segments. ARGs are grouped by their alphabetically first
mapped antibiotic class and ordered by pooled genomic
prevalence within these groups.

(C, D) Annual composition of ARG-class memberships in
Escherichia coli and Klebsiella pneumoniae, respectively.
Each segment represents the percentage of all positive
genome-ARG-class memberships attributable to a particular
antibiotic resistance class within a species and year.

Multiclass ARGs contribute to each mapped class.
These percentages are compositional annotation measures,
not the percentages of genomes resistant to antibiotic classes.

Grey bars indicate years for which class composition
could not be defined.

All 385 species-specific ARG symbols were retained without
application of statistical association eligibility criteria.
The historical dataset comprised 4982 genomes.

ARG=antimicrobial resistance gene.
"""

(

    LEGENDS / "Figure_3_legend.txt"

).write_text(

    legend.strip(),

    encoding="utf-8"

)

# =========================================================
# 20. QUALITY CONTROL AND LIMITATIONS
# =========================================================

report = f"""
FIGURE 3 QUALITY CONTROL

Historical genomic cutoff: 31 December 2025

Total genomes: 4982

Escherichia coli genomes: 2475
Klebsiella pneumoniae genomes: 2507

Escherichia coli ARG symbols: 180
Klebsiella pneumoniae ARG symbols: 205

Species-specific ARG symbols: 385

ARG-class mappings: {len(mapping)}

Antibiotic classes: {len(CLASSES)}

Observed historical collection years: {NYEARS}

First observed collection year: {min(YEARS)}

Last observed collection year: {max(YEARS)}

Displayed years:

{", ".join(map(str, YEARS))}

All observed species-years included.

No minimum annual sample-size threshold applied.

No ARG prevalence threshold applied.

No ARG association threshold applied.

No statistical recalculation.

No 2050 predictions generated.

All ARG-class mappings retained.

Prevalence recalculated directly from positive genome
counts and annual genome denominators.

True zero prevalence distinguished from missing years.

Years are displayed as categorical columns.
Unequal calendar intervals have equal column widths.

Sparse species-years may have unstable prevalence
estimates. These are retained descriptively and
annual sample sizes are provided separately.

Class composition is based on positive
genome-ARG-class memberships.

Multiclass ARGs contribute to each mapped class.

These stacked bars are not class-level
phenotypic resistance prevalences.

Alphabetical first mapped class used for visual
row grouping only; no biological priority implied.

Combined figure dimensions:

{FIG_WIDTH:.1f} x {FIG_HEIGHT:.1f} mm

ARG row height: {ROW_HEIGHT} mm

ARG label font: 6.5 pt

JPEG resolution: 600 DPI

The enlarged artwork is for detailed review.
Readability at final journal publication dimensions
requires separate verification.

LABEL AUDIT

{chr(10).join(LABEL_AUDIT)}

EXPORT WARNINGS

{chr(10).join(EXPORT_WARNINGS) if EXPORT_WARNINGS else "None"}

Original genomic database modified: NO

Original statistical results modified: NO

Figure 1 modified: NO

Figure 2 modified: NO
"""

(

    QC / "Figure_3_QC_and_limitations.txt"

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

# =========================================================
# 21. FINAL REPORT
# =========================================================

print("\n"+"="*90)

print("FINAL LANCET FIGURE 3 COMPLETED")

print("="*90)

print("Total genomes: 4982")

print("E. coli genomes: 2475")

print("K. pneumoniae genomes: 2507")

print("E. coli ARGs: 180")

print("K. pneumoniae ARGs: 205")

print("Total species-specific ARGs: 385")

print("ARG-class memberships:", len(mapping))

print("Antibiotic classes:", len(CLASSES))

print("Observed collection years:", NYEARS)

print("First collection year:", min(YEARS))

print("Last collection year:", max(YEARS))

print("\nSPECIES SUMMARY")

for species in SPECIES:

    matrix = MATRICES[species]

    species_years = yearly.loc[

        yearly.Pathogen.eq(species)

    ]

    print("\n", NAMES[species])

    print("Observed years:", len(species_years))

    print("Earliest year:", species_years.Year.min())

    print("Latest year:", species_years.Year.max())

    print("Prevalence matrix:", matrix.shape)

    print(

        "True zero cells:",

        matrix.eq(0).sum().sum()

    )

    print(

        "Missing cells:",

        matrix.isna().sum().sum()

    )

    top = catalogue.loc[

        catalogue.Pathogen.eq(species)

    ].sort_values(

        "Pooled_prevalence_percent",

        ascending=False

    ).head(10)

    print("\nTOP TEN POOLED ARG PREVALENCES")

    print(

        top[[

            "ARG",

            "Total_positive_genomes",

            "Total_genomes",

            "Pooled_prevalence_percent"

        ]].round(3).to_string(index=False)

    )

print("\nARG eligibility filtering: NONE")

print("All observed collection years included: YES")

print("Statistical eligibility filtering: NO")

print("Class annotation strip: YES")

print("Multiclass ARG annotation: YES")

print("Top bar plot: NO")

print("Segmented composition bar plots: YES")

print("ARG label checks: PASSED")

print("Figure 1 modified: NO")

print("Figure 2 modified: NO")

print("Resolution: 600 DPI")

print("Export warnings:", len(EXPORT_WARNINGS))

print("\nMAIN FIGURE:", MAIN)

print("INDIVIDUAL PANELS:", PANELS)

print("NUMERICAL SOURCE DATA:", DATA)