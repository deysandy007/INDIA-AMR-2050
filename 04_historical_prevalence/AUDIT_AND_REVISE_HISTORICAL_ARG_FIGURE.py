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

from matplotlib.patches import Patch, Rectangle
from matplotlib.cm import ScalarMappable

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(r"D:\India AMR")

FINAL = ROOT / "INDIA_AMR_FINAL_MANUSCRIPT"

MASTER = (
    FINAL / "00_MASTER_DATABASE"
    / "01_INDIA_ECOLI_KPN_FINAL_MASTER_2025.tsv"
)

HITS = (
    ROOT / "07_AMR_MASTER_India"
    / "INDIA_AMR_FINAL_DETAILED_HITS.tsv"
)

MAPPING = (
    FINAL / "06_STATISTICAL_RESULTS"
    / "01_ARG_antibiotic_class_mapping.tsv"
)

SOURCE = (
    FINAL / "05_FIGURE_SOURCE_DATA"
    / "FIGURE_03"
)

MAIN = FINAL / "01_MAIN_FIGURES"

PANELS = (
    FINAL / "02_INDIVIDUAL_PANELS"
    / "FIGURE_03"
)

QC = FINAL / "10_QC_AND_LIMITATIONS"

LEGENDS = FINAL / "08_FIGURE_LEGENDS"

SCRIPTS = FINAL / "07_PYTHON_SCRIPTS"

# Separate publication-order copies preserve
# all established analytical file paths.

SUBMISSION = MAIN / "SUBMISSION_ORDER"

SPECIES = ["ECO", "KPN"]

NAMES = {
    "ECO": "Escherichia coli",
    "KPN": "Klebsiella pneumoniae"
}

EXPECTED = {
    "ECO": 180,
    "KPN": 205
}

DPI = 600
MM = 1 / 25.4

ROW_HEIGHT = 3.0

TEXT = "#26362E"

ZERO_COLOR = "#FFFFFF"

MISSING_COLOR = "#D9DDDA"

MULTICLASS_COLOR = "#4B5350"

MULTICLASS = "MULTICLASS"

for folder in [
    SOURCE, MAIN, PANELS, QC,
    LEGENDS, SCRIPTS
]:

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

# =========================================================
# PREVALENCE COLOUR SCALE
#
# Zero: white
# Positive: green
# Missing: grey
# =========================================================

CMAP = LinearSegmentedColormap.from_list(
    "Revised_prevalence",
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

CMAP.set_bad(MISSING_COLOR)

NORM = Normalize(
    vmin=0,
    vmax=100
)

PALETTE = {

    "AMINOGLYCOSIDE": "#12645B",

    "BETA-LACTAM": "#E69F00",

    "BLEOMYCIN": "#B7CA91",

    "COLISTIN": "#0072B2",

    "FOSFOMYCIN": "#56B4E9",

    "LINCOSAMIDE": "#8D795D",

    "MACROLIDE": "#83BD87",

    "NITROFURAN": "#9C7135",

    "PHENICOL": "#CC79A7",

    "QUINOLONE": "#D55E00",

    "RIFAMYCIN": "#557A95",

    "STREPTOGRAMIN": "#D5B984",

    "STREPTOTHRICIN": "#657D43",

    "SULFONAMIDE": "#E5D65C",

    "TETRACYCLINE": "#278367",

    "TRIMETHOPRIM": "#A47C9E",

    "MULTICLASS": MULTICLASS_COLOR

}

plt.rcParams.update({

    "font.family": "Segoe UI",

    "font.size": 6.5,

    "axes.labelsize": 7,

    "axes.titlesize": 7,

    "xtick.labelsize": 6.5,

    "ytick.labelsize": 6.5,

    "legend.fontsize": 6.5,

    "axes.linewidth": 0.5,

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

    "svg.fonttype": "none"

})

# =========================================================
# COMMON FUNCTIONS
# =========================================================

WARNINGS = []


def read(path, **kwargs):

    assert path.is_file(), (
        f"Missing file: {path}"
    )

    return pd.read_csv(
        path,
        sep="\t",
        low_memory=False,
        **kwargs
    )


def write(frame, filename):

    frame.to_csv(
        SOURCE / filename,
        sep="\t",
        index=False,
        na_rep="NA"
    )


def label(name):

    if name == "BETA-LACTAM":
        return "β-lactam"

    if name == MULTICLASS:
        return "Multiclass ARG"

    return name.capitalize()


def save(fig, folder, name):

    for extension in ["jpg", "pdf", "svg"]:

        try:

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
                folder / f"{name}.{extension}",
                **options
            )

        except PermissionError:

            message = (
                f"Could not overwrite "
                f"{name}.{extension}; "
                "close the existing file."
            )

            WARNINGS.append(message)

            print("WARNING:", message)

            if extension == "jpg":
                raise

    plt.close(fig)

    print("SAVED:", name)


def figure(width, height):

    return plt.figure(
        figsize=(width*MM, height*MM),
        dpi=100
    )


def axes_mm(fig, x, y, width, height):

    fw, fh = fig.get_size_inches()*25.4

    return fig.add_axes([

        x/fw,

        1-(y+height)/fh,

        width/fw,

        height/fh

    ])


def text_mm(fig, x, y, text, **kwargs):

    fw, fh = fig.get_size_inches()*25.4

    fig.text(
        x/fw,
        1-y/fh,
        text,
        **kwargs
    )


# =========================================================
# 1. LOAD ORIGINAL DATABASES
# =========================================================

print("="*85)
print("AMRFINDERPLUS CLASS ASSIGNMENT AUDIT")
print("="*85)

master = read(MASTER)

mapping = read(MAPPING)

hits = read(

    HITS,

    usecols=[

        "Assembly_Accession",

        "Pathogen",

        "Element symbol",

        "Element name",

        "Class",

        "Subclass",

        "Included_Core_AMR",

        "Closest reference accession"

    ],

    dtype=str

)

assert len(master) == 4982

assert master.Assembly_Accession.is_unique

assert len(mapping) == 422

mapping = mapping[[
    "Pathogen",
    "ARG",
    "Antibiotic_class"
]].drop_duplicates()

mapping["Antibiotic_class"] = (
    mapping.Antibiotic_class
    .str.strip()
    .str.upper()
)

assert not mapping.isna().any().any()

print("Final genomes:", len(master))
print("Original class mappings:", len(mapping))

# =========================================================
# 2. RETAIN ORIGINAL CORE AMR HITS
# =========================================================

master_keys = master[[
    "Assembly_Accession",
    "Pathogen"
]].drop_duplicates()

hits = hits.merge(

    master_keys,

    on=[
        "Assembly_Accession",
        "Pathogen"
    ],

    how="inner",

    validate="many_to_one"

)

hits = hits.loc[

    hits.Included_Core_AMR
    .fillna("")
    .str.strip()
    .str.lower()
    .isin(["true", "yes", "1", "1.0"])

].copy()

hits = hits.rename(columns={

    "Element symbol": "ARG",

    "Class": "Raw_class",

    "Subclass": "Raw_subclass"

})

hits["ARG"] = hits.ARG.str.strip()

# Restrict this audit to the 385 ARG symbols
# used in the established historical analysis.

catalogue_keys = mapping[[
    "Pathogen", "ARG"
]].drop_duplicates()

assert len(catalogue_keys) == 385

before = len(hits)

hits = hits.merge(

    catalogue_keys,

    on=["Pathogen", "ARG"],

    how="inner",

    validate="many_to_one"

)

print("Core hits before ARG restriction:", before)

print("Core hits in plotted ARG catalogue:", len(hits))

print("Other core hits outside catalogue:", before-len(hits))

# =========================================================
# 3. RECONSTRUCT ORIGINAL CLASS MAPPING
# =========================================================

hits["Raw_class"] = (
    hits.Raw_class
    .fillna("")
    .str.strip()
    .str.upper()
)

expanded = hits.assign(

    Antibiotic_class=(
        hits.Raw_class.str.split(r"[/;]")
    )

).explode("Antibiotic_class")

expanded["Antibiotic_class"] = (

    expanded.Antibiotic_class
    .str.strip()

)

expanded = expanded.loc[

    expanded.Antibiotic_class.ne("")

].copy()

reconstructed = expanded[[

    "Pathogen",

    "ARG",

    "Antibiotic_class"

]].drop_duplicates()

comparison = mapping.merge(

    reconstructed,

    on=[
        "Pathogen",
        "ARG",
        "Antibiotic_class"
    ],

    how="outer",

    indicator=True

)

discrepancies = comparison.loc[

    comparison["_merge"].ne("both")

].copy()

write(

    reconstructed,

    "09_Reconstructed_ARG_class_mapping.tsv"

)

write(

    discrepancies,

    "10_Class_mapping_discrepancies.tsv"

)

print("\nCLASS MAPPING RECONCILIATION")

print(
    comparison["_merge"]
    .value_counts()
    .to_string()
)

# =========================================================
# 4. AUDIT RAW COMPOUND CLASS LABELS
# =========================================================

raw_evidence = (

    hits.groupby([

        "Pathogen",

        "ARG",

        "Raw_class",

        "Raw_subclass",

        "Element name",

        "Closest reference accession"

    ], dropna=False)

    .agg(

        Hit_rows=("Assembly_Accession", "size"),

        Distinct_genomes=(
            "Assembly_Accession",
            "nunique"
        )

    )

    .reset_index()

)

write(

    raw_evidence,

    "11_Raw_AMRFinder_class_evidence.tsv"

)

class_sets = (

    mapping.groupby(["Pathogen", "ARG"])

    .Antibiotic_class

    .apply(lambda x: sorted(set(x)))

    .to_dict()

)

audit_rows = []

for (species, gene), group in hits.groupby([

    "Pathogen", "ARG"

]):

    classes = class_sets[(species, gene)]

    raw_labels = sorted(
        set(group.Raw_class)-{""}
    )

    token_sets = [

        set(
            token.strip()
            for token in raw.replace(";", "/").split("/")
            if token.strip()
        )

        for raw in raw_labels

    ]

    compound = any(
        len(tokens) > 1
        for tokens in token_sets
    )

    full_compound = any(
        tokens == set(classes)
        for tokens in token_sets
    )

    if len(classes) == 1:

        status = "Single class"

    elif full_compound:

        status = "Full compound label present"

    elif compound:

        status = "Multiple labels including compounds"

    else:

        status = "Different single-class labels"

    audit_rows.append({

        "Pathogen": species,

        "ARG": gene,

        "Number_of_classes": len(classes),

        "Mapped_classes": ";".join(classes),

        "Original_raw_labels": " | ".join(raw_labels),

        "Distinct_raw_labels": len(raw_labels),

        "Positive_genomes_in_raw_hits":
            group.Assembly_Accession.nunique(),

        "Compound_annotation_present": compound,

        "Audit_status": status,

        "Display_class": (

            classes[0]

            if len(classes) == 1

            else MULTICLASS

        )

    })

audit = pd.DataFrame(audit_rows)

write(
    audit,
    "12_All_ARG_class_assignment_audit.tsv"
)

multi = audit.loc[
    audit.Number_of_classes.gt(1)
].copy()

write(
    multi,
    "13_Multiclass_ARG_audit.tsv"
)

print("\nAUDIT STATUS")

print(
    audit.groupby([
        "Pathogen",
        "Audit_status"
    ]).size().to_string()
)

print("\nMULTICLASS ARG DETAILS")

print(

    multi[[

        "Pathogen",

        "ARG",

        "Mapped_classes",

        "Original_raw_labels",

        "Audit_status"

    ]].to_string(index=False)

)

print("\nMulticlass species-ARG entries:", len(multi))

print("Total mapping discrepancies:", len(discrepancies))

# Stop before overwriting figures if the
# original statistical mapping is not reproduced.

assert discrepancies.empty, (

    "Class mapping discrepancy detected. "

    "Inspect 10_Class_mapping_discrepancies.tsv "

    "before revising figures."

)

assert len(audit) == 385

assert audit.groupby("Pathogen").ARG.nunique().to_dict() == EXPECTED

print("\nORIGINAL CLASS MAPPING: VERIFIED")

# =========================================================
# 5. LOAD EXISTING HISTORICAL FIGURE SOURCE DATA
#
# No statistical recalculation.
# =========================================================

catalogue = read(

    SOURCE / "01_All_ARG_catalogue_and_heatmap_order.tsv"

)

catalogue = catalogue.merge(

    audit[[
        "Pathogen",
        "ARG",
        "Display_class"
    ]],

    on=["Pathogen", "ARG"],

    how="left",

    validate="one_to_one"

)

assert catalogue.Display_class.notna().all()

# Single-class ARGs grouped by antibiotic class.
# Multiclass ARGs form their own block at the end.

catalogue["Multiclass_sort"] = (

    catalogue.Display_class.eq(MULTICLASS)

    .astype(int)

)

catalogue = catalogue.sort_values(

    [

        "Pathogen",

        "Multiclass_sort",

        "Display_class",

        "Pooled_prevalence_percent",

        "ARG"

    ],

    ascending=[True, True, True, False, True]

)

catalogue["Revised_heatmap_row"] = (

    catalogue.groupby("Pathogen")

    .cumcount()+1

)

write(

    catalogue,

    "14_Revised_ARG_heatmap_order.tsv"

)

MATRICES = {}
COMPOSITION = {}

for species in SPECIES:

    genes = catalogue.loc[

        catalogue.Pathogen.eq(species),

        "ARG"

    ].tolist()

    old = read(

        SOURCE /
        f"03_{species}_annual_ARG_prevalence_matrix.tsv"

    ).set_index("ARG")

    matrix = old.loc[genes].copy()

    matrix.columns = matrix.columns.astype(int)

    assert len(matrix) == EXPECTED[species]

    assert np.allclose(

        matrix.loc[old.index].to_numpy(dtype=float),

        old.to_numpy(dtype=float),

        equal_nan=True

    )

    MATRICES[species] = matrix

    c = read(

        SOURCE /
        f"06_{species}_class_composition_matrix.tsv"

    ).set_index("Antibiotic_class")

    c.columns = c.columns.astype(int)

    COMPOSITION[species] = c

YEARS = sorted(MATRICES["ECO"].columns)

assert set(MATRICES["KPN"].columns) == set(YEARS)

CLASSES = sorted(

    mapping.Antibiotic_class.unique()

)

assert len(CLASSES) == 16

assert set(CLASSES).issubset(PALETTE)

print("\nHistorical prevalence values: UNCHANGED")

# =========================================================
# 6. DRAW ONE-COLOUR CLASS STRIPS
# =========================================================

def draw_strip(ax, species):

    matrix = MATRICES[species]

    classes = (

        catalogue.loc[
            catalogue.Pathogen.eq(species)
        ]

        .set_index("ARG")

        .loc[matrix.index, "Display_class"]

        .tolist()

    )

    for row, drug_class in enumerate(classes):

        ax.add_patch(

            Rectangle(

                (0, row),

                1,

                1,

                facecolor=PALETTE[drug_class],

                edgecolor="none"

            )

        )

    ax.set_xlim(0, 1)

    ax.set_ylim(len(matrix), 0)

    ax.set_axis_off()


# =========================================================
# 7. DRAW REVISED PREVALENCE HEATMAP
# =========================================================

def draw_heatmap(ax, species):

    matrix = MATRICES[species][YEARS]

    values = matrix.to_numpy(dtype=float)

    # Generate explicit RGBA colours so that
    # true zero is exactly white, not pale green.

    rgba = CMAP(NORM(np.nan_to_num(values, nan=0)))

    rgba[values == 0] = matplotlib.colors.to_rgba(
        ZERO_COLOR
    )

    rgba[np.isnan(values)] = matplotlib.colors.to_rgba(
        MISSING_COLOR
    )

    nrows, ncols = matrix.shape

    ax.imshow(

        rgba,

        aspect="auto",

        interpolation="none",

        extent=(0, ncols, nrows, 0)

    )

    ax.set_xlim(0, ncols)

    ax.set_ylim(nrows, 0)

    ax.set_yticks(
        np.arange(nrows)+0.5
    )

    ax.set_yticklabels(

        matrix.index,

        fontstyle="italic",

        fontsize=6.5

    )

    ax.yaxis.tick_right()

    ax.set_xticks(
        np.arange(ncols)+0.5
    )

    ax.set_xticklabels(

        YEARS,

        rotation=90,

        fontsize=6.5,

        ha="center"

    )

    ax.tick_params(
        axis="both",
        length=0,
        pad=3
    )

    # Light grid separates true white zero cells.

    ax.vlines(

        np.arange(ncols+1),

        0,

        nrows,

        color="#E6EAE6",

        linewidth=0.14

    )

    ax.hlines(

        np.arange(nrows+1),

        0,

        ncols,

        color="#E6EAE6",

        linewidth=0.14

    )

    classes = (

        catalogue.loc[
            catalogue.Pathogen.eq(species)
        ]

        .set_index("ARG")

        .loc[matrix.index, "Display_class"]

        .tolist()

    )

    for i in range(1, nrows):

        if classes[i] != classes[i-1]:

            ax.axhline(

                i,

                color="#73847B",

                linewidth=0.55

            )

    for spine in ax.spines.values():

        spine.set_visible(False)


# =========================================================
# 8. ORIGINAL STACKED CLASS COMPOSITION
#
# The multiclass strip category is display-only.
# The composition continues to use all original
# antibiotic-class memberships.
# =========================================================

def draw_composition(ax, species):

    matrix = COMPOSITION[species].reindex(

        index=CLASSES,

        columns=YEARS

    )

    x = np.arange(len(YEARS))

    undefined = matrix.isna().all(axis=0)

    for i, missing in enumerate(undefined):

        if missing:

            ax.axvspan(

                i-0.43,

                i+0.43,

                color=MISSING_COLOR,

                linewidth=0

            )

    bottom = np.zeros(len(YEARS))

    for drug_class in CLASSES:

        y = matrix.loc[drug_class].fillna(0).to_numpy()

        ax.bar(

            x,

            y,

            bottom=bottom,

            width=0.86,

            color=PALETTE[drug_class],

            linewidth=0

        )

        bottom += y

    assert np.allclose(

        bottom[~undefined.to_numpy()],

        100

    )

    ax.set_xlim(-0.5, len(YEARS)-0.5)

    ax.set_ylim(0, 100)

    ax.set_xticks(x)

    ax.set_xticklabels(YEARS, rotation=90)

    ax.set_yticks([0, 25, 50, 75, 100])

    ax.set_ylabel("ARG-class composition (%)")

    ax.set_xlabel("Collection year")

    ax.tick_params(axis="x", length=0)


# =========================================================
# 9. TITLES, COLOUR BAR AND LEGENDS
# =========================================================

def title(fig, x, y, width, species, letter):

    text_mm(

        fig, x, y, letter,

        fontsize=8.5,

        fontweight="bold",

        va="center"

    )

    text_mm(

        fig,

        x+width/2,

        y,

        NAMES[species],

        fontsize=7,

        fontstyle="italic",

        ha="center",

        va="center"

    )


def legends(fig, top, columns=4, show_prevalence=True):

    width, height = fig.get_size_inches()*25.4

    if show_prevalence:

        cax = axes_mm(

            fig,

            (width-90)/2,

            top,

            90,

            4

        )

        cb = fig.colorbar(

            ScalarMappable(cmap=CMAP, norm=NORM),

            cax=cax,

            orientation="horizontal"

        )

        cb.set_ticks([0, 25, 50, 75, 100])

        cb.set_label("Annual ARG prevalence (%)")

        cb.outline.set_linewidth(0.5)

        top += 23

    handles = [

        Patch(

            facecolor=PALETTE[c],

            edgecolor="none",

            label=label(c)

        )

        for c in CLASSES

    ]

    if show_prevalence:

        handles.append(

            Patch(

                facecolor=MULTICLASS_COLOR,

                label="Multiclass ARG (strip only)"

            )

        )

        handles.append(

            Patch(

                facecolor=ZERO_COLOR,

                edgecolor="#B8C2B9",

                label="0% prevalence"

            )

        )

    handles.append(

        Patch(

            facecolor=MISSING_COLOR,

            label="Unavailable"

        )

    )

    legend = fig.legend(

        handles=handles,

        loc="upper center",

        bbox_to_anchor=(0.5, 1-top/height),

        ncol=columns,

        columnspacing=1.5,

        fontsize=6.5

    )

    fig.canvas.draw()

    box = legend.get_window_extent(
        fig.canvas.get_renderer()
    )

    assert box.x0 >= 0
    assert box.y0 >= 0
    assert box.x1 <= fig.bbox.x1


# =========================================================
# 10. PHYSICAL LAYOUT
# =========================================================

HEAT_WIDTH = max(100, len(YEARS)*3.5)

STRIP_WIDTH = 5

STRIP_GAP = 1.5

LABEL_MARGIN = 35

LEFT = 20

GAP = 18

TOP = 20

BLOCK_WIDTH = (

    STRIP_WIDTH

    + STRIP_GAP

    + HEAT_WIDTH

    + LABEL_MARGIN

)

HEIGHTS = {

    s: EXPECTED[s]*ROW_HEIGHT

    for s in SPECIES

}

WIDTH = LEFT+2*BLOCK_WIDTH+GAP+8

BAR_TOP = TOP+max(HEIGHTS.values())+29

BAR_HEIGHT = 50

LEGEND_TOP = BAR_TOP+BAR_HEIGHT+30

HEIGHT = LEGEND_TOP+65

# =========================================================
# 11. RENDERED LABEL VERIFICATION
# =========================================================

def verify(ax, axis):

    fig = ax.figure

    fig.canvas.draw()

    renderer = fig.canvas.get_renderer()

    labels = (

        ax.get_yticklabels()

        if axis == "y"

        else ax.get_xticklabels()

    )

    boxes = [

        t.get_window_extent(renderer)

        for t in labels

        if t.get_visible() and t.get_text().strip()

    ]

    coordinate = (

        (lambda b: b.y0)

        if axis == "y"

        else (lambda b: b.x0)

    )

    boxes.sort(key=coordinate)

    for a, b in zip(boxes[:-1], boxes[1:]):

        if axis == "y":

            assert a.y1 < b.y0, "ARG label overlap"

        else:

            assert a.x1 < b.x0, "Year label overlap"

    for box in boxes:

        assert box.x0 >= 0
        assert box.y0 >= 0
        assert box.x1 <= fig.bbox.x1
        assert box.y1 <= fig.bbox.y1


# =========================================================
# 12. COMBINED HISTORICAL FIGURE
# =========================================================

fig = figure(WIDTH, HEIGHT)

for i, species in enumerate(SPECIES):

    left = LEFT+i*(BLOCK_WIDTH+GAP)

    hx = left+STRIP_WIDTH+STRIP_GAP

    h = HEIGHTS[species]

    title(

        fig, left, 8, HEAT_WIDTH,

        species, ["A", "B"][i]

    )

    strip = axes_mm(

        fig, left, TOP, STRIP_WIDTH, h

    )

    draw_strip(strip, species)

    ax = axes_mm(

        fig, hx, TOP, HEAT_WIDTH, h

    )

    draw_heatmap(ax, species)

    verify(ax, "y")
    verify(ax, "x")

    title(

        fig, left, BAR_TOP-11,

        HEAT_WIDTH, species, ["C", "D"][i]

    )

    bar = axes_mm(

        fig, hx, BAR_TOP, HEAT_WIDTH, BAR_HEIGHT

    )

    draw_composition(bar, species)

    verify(bar, "x")

legends(
    fig,
    LEGEND_TOP,
    columns=5
)

save(
    fig,
    MAIN,
    "Figure_3_FINAL_LANCET"
)

# =========================================================
# 13. INDIVIDUAL HEATMAPS AND COMPOSITION PANELS
# =========================================================

for i, species in enumerate(SPECIES):

    scientific_name = NAMES[species].replace(" ", "_")

    h = HEIGHTS[species]

    w = max(175, LEFT+BLOCK_WIDTH+8)

    legend_top = TOP+h+23

    fig = figure(w, legend_top+68)

    letter = ["A", "B"][i]

    title(

        fig, LEFT, 8, HEAT_WIDTH,

        species, letter

    )

    strip = axes_mm(

        fig, LEFT, TOP, STRIP_WIDTH, h

    )

    draw_strip(strip, species)

    ax = axes_mm(

        fig,

        LEFT+STRIP_WIDTH+STRIP_GAP,

        TOP,

        HEAT_WIDTH,

        h

    )

    draw_heatmap(ax, species)

    verify(ax, "y")
    verify(ax, "x")

    legends(
        fig,
        legend_top,
        columns=3
    )

    save(

        fig,

        PANELS,

        f"Figure_3{letter}_{scientific_name}_ARG_prevalence"

    )

    # Individual class composition panel.

    letter = ["C", "D"][i]

    fig = figure(

        max(175, HEAT_WIDTH+40),

        145

    )

    title(

        fig, 25, 7, HEAT_WIDTH,

        species, letter

    )

    ax = axes_mm(

        fig, 25, 15, HEAT_WIDTH, 62

    )

    draw_composition(ax, species)

    verify(ax, "x")

    legends(

        fig,

        108,

        columns=3,

        show_prevalence=False

    )

    save(

        fig,

        PANELS,

        f"Figure_3{letter}_{scientific_name}_class_composition"

    )

# =========================================================
# 14. UPDATED HISTORICAL FIGURE LEGEND
# =========================================================

legend_text = """
Historical temporal distribution of antimicrobial resistance
genes in Escherichia coli and Klebsiella pneumoniae in India
through 2025.

(A, B) Annual genomic prevalence of all 180 E. coli and
205 K. pneumoniae ARG symbols, respectively. Rows represent
ARGs and columns represent observed collection years,
displayed as categorical time points.

Prevalence was calculated as the number of genomes carrying
each ARG divided by the total number of genomes of the
corresponding species and collection year.

White cells represent zero prevalence, grey cells represent
unavailable genomic observations, and increasing green
intensity indicates increasing ARG prevalence.

The coloured annotation strip represents antibiotic classes.
ARGs with multiple class assignments are represented by a
single dark-grey multiclass category. The complete original
class assignments are retained in the supplementary data.

(C, D) Annual composition of positive genome-ARG-class
memberships in E. coli and K. pneumoniae, respectively.
Multiclass ARGs contribute to each original assigned
antibiotic class.

All 385 species-specific ARG symbols and recorded
collection years were retained without statistical
eligibility filtering.

ARG=antimicrobial resistance gene.
"""

(

    LEGENDS / "Figure_3_legend.txt"

).write_text(

    "Figure 3: " + legend_text.strip(),

    encoding="utf-8"

)

# =========================================================
# 15. PUBLICATION FIGURE NUMBERING
#
# Original computational filenames remain unchanged.
# Create manuscript-order JPEG copies.
# =========================================================

SUBMISSION.mkdir(
    parents=True,
    exist_ok=True
)

publication_order = [

    (
        "Figure_1_FINAL_LANCET.jpg",
        "Figure_1_FINAL_LANCET.jpg"
    ),

    (
        "Figure_3_FINAL_LANCET.jpg",
        "Figure_2_FINAL_LANCET.jpg"
    ),

    (
        "Figure_2_FINAL_LANCET.jpg",
        "Figure_3_FINAL_LANCET.jpg"
    )

]

for original, revised in publication_order:

    source = MAIN / original

    assert source.is_file(), source

    shutil.copy2(

        source,

        SUBMISSION / revised

    )

# Manuscript-order figure legends.

for old_number, new_number in [

    (1, 1),

    (3, 2),

    (2, 3)

]:

    path = LEGENDS / f"Figure_{old_number}_legend.txt"

    if not path.exists():
        continue

    content = path.read_text(encoding="utf-8")

    content = content.replace(

        f"Figure {old_number}:",

        f"Figure {new_number}:",

        1

    )

    (

        SUBMISSION / f"Figure_{new_number}_legend.txt"

    ).write_text(

        content,

        encoding="utf-8"

    )

# =========================================================
# 16. AUDIT REPORT
# =========================================================

report = f"""
CLASS ASSIGNMENT AUDIT AND HISTORICAL FIGURE REVISION

Total ARG symbols: 385

Original class memberships: {len(mapping)}

Reconstructed class memberships: {len(reconstructed)}

Mapping discrepancies: {len(discrepancies)}

Multiclass species-specific ARGs: {len(multi)}

Single-class species-specific ARGs: {len(audit)-len(multi)}

AUDIT STATUS

{audit.Audit_status.value_counts().to_string()}

The original AMRFinderPlus class labels were retained.

A successful reconciliation establishes agreement with
the saved annotations, not independent experimental
validation of resistance functions.

Multiclass status is a visual annotation category only.

No original class memberships were removed.

No ARG-indicator regression or FDR result was modified.

Original historical prevalence values were preserved.

White: zero prevalence.
Light grey: unavailable genomic observations.
Green: increasing prevalence.
Dark grey strip: multiple assigned antibiotic classes.

PUBLICATION FIGURE ORDER

Figure 1: Genomic surveillance.
Figure 2: Historical ARG prevalence.
Figure 3: Socioeconomic and environmental associations.
Figure 4: Future projections, pending.

Original analytical figure filenames retained.

Publication-order JPEG copies:
{SUBMISSION}

EXPORT WARNINGS

{chr(10).join(WARNINGS) if WARNINGS else "None"}
"""

(

    QC / "Figure_3_class_mapping_revision.txt"

).write_text(

    report.strip(),

    encoding="utf-8"

)

destination = SCRIPTS / Path(__file__).name

if Path(__file__).resolve() != destination.resolve():

    shutil.copy2(
        Path(__file__),
        destination
    )

# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n"+"="*85)

print("CLASS AUDIT AND FIGURE REVISION COMPLETED")

print("="*85)

print("Total species-specific ARGs:", len(audit))

print("Original class mappings:", len(mapping))

print("Reconstructed class mappings:", len(reconstructed))

print("Mapping discrepancies:", len(discrepancies))

print("Single-class ARGs:", len(audit)-len(multi))

print("Multiclass ARGs:", len(multi))

print("\nMULTICLASS COUNTS BY SPECIES")

print(

    multi.groupby("Pathogen")

    .size()

    .reindex(SPECIES, fill_value=0)

    .to_string()

)

print("\nOne colour per annotation row: YES")

print("All ARGs retained: YES")

print("Historical prevalence modified: NO")

print("Statistical associations modified: NO")

print("Original class memberships removed: NO")

print("Label overlap checks: PASSED")

print("Publication figure numbering: UPDATED")

print("Resolution: 600 DPI")

print("Export warnings:", len(WARNINGS))

print("\nREVISED HISTORICAL FIGURE:")

print(MAIN / "Figure_3_FINAL_LANCET.jpg")

print("\nPUBLICATION-ORDER FIGURES:")

print(SUBMISSION)