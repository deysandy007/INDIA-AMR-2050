from pathlib import Path
import shutil

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib import font_manager
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(r"D:\India AMR")
FINAL = ROOT / "INDIA_AMR_FINAL_MANUSCRIPT"

STATS = FINAL / "06_STATISTICAL_RESULTS"

MAIN = FINAL / "01_MAIN_FIGURES"

PANELS = (
    FINAL / "02_INDIVIDUAL_PANELS" / "FIGURE_02"
)

DATA = (
    FINAL / "05_FIGURE_SOURCE_DATA" / "FIGURE_02"
)

QC = FINAL / "10_QC_AND_LIMITATIONS"

SCRIPTS = FINAL / "07_PYTHON_SCRIPTS"

for folder in [MAIN, PANELS, DATA, QC, SCRIPTS]:
    assert folder.is_dir(), f"Missing folder: {folder}"

SPECIES = ["ECO", "KPN"]

NAMES = {
    "ECO": "Escherichia coli",
    "KPN": "Klebsiella pneumoniae"
}

COLORS = {
    "ECO": "#83BD87",
    "KPN": "#12645B"
}

EXPECTED_ARGS = {
    "ECO": 63,
    "KPN": 38
}

EXPECTED_PAIRS = {
    "ECO": 265,
    "KPN": 187
}

TEXT = "#26362E"
NOT_RETAINED = "#E7E9E7"

DPI = 600
MM = 1 / 25.4

# =========================================================
# ENLARGED PHYSICAL DIMENSIONS
# =========================================================

FIG_WIDTH = 320

# Each individual ARG receives 3.6 mm vertically.
# Approximately 10.2 points per row.
# Label font remains 6.5 points.

ROW_HEIGHT = 3.6

HEATMAP_LEFT = 32
HEATMAP_RIGHT = 10

HEATMAP_WIDTH = (
    FIG_WIDTH
    - HEATMAP_LEFT
    - HEATMAP_RIGHT
)

HEATMAP_GAP = 25

FONT = "Segoe UI"
LABEL_SIZE = 6.5

# =========================================================
# APPROVED GREEN AND OCHRE CORRELATION PALETTE
# =========================================================

CMAP = LinearSegmentedColormap.from_list(

    "Lancet_ochre_green",

    [
        "#9C7135",
        "#CEA467",
        "#EAD9B4",
        "#FAFAF2",
        "#BFDBC2",
        "#65A58A",
        "#12645B"
    ],

    N=256

)

CMAP.set_bad(NOT_RETAINED)

NORM = Normalize(
    vmin=-1,
    vmax=1
)

DOMAIN_NAMES = {
    "Agriculture": "Agriculture",
    "Climate": "Climate",
    "Demography": "Demography",
    "Economy": "Economy",
    "Education": "Education",
    "Healthcare": "Healthcare",
    "Infrastructure": "Infra.",
    "Public_health": "Public health",
    "WASH": "WASH"
}

# =========================================================
# LOCKED LANCET TYPOGRAPHY
# =========================================================

for weight, style in [

    ("normal", "normal"),
    ("bold", "normal"),
    ("normal", "italic")

]:

    font_path = font_manager.findfont(

        font_manager.FontProperties(
            family=FONT,
            weight=weight,
            style=style
        ),

        fallback_to_default=False

    )

    print("FONT:", weight, style, font_path)

plt.rcParams.update({

    "font.family": FONT,
    "font.size": LABEL_SIZE,

    "axes.labelsize": 7,
    "axes.titlesize": 7,

    "xtick.labelsize": LABEL_SIZE,
    "ytick.labelsize": LABEL_SIZE,
    "legend.fontsize": LABEL_SIZE,

    "axes.linewidth": 0.5,
    "lines.linewidth": 0.5,

    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,

    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,

    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,

    "axes.spines.top": False,
    "axes.spines.right": False,

    "axes.grid": False,

    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",

    "legend.frameon": False,

    "savefig.dpi": DPI,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",

    "hatch.linewidth": 0.35

})

# =========================================================
# COMMON FUNCTIONS
# =========================================================

def read_table(path):

    assert path.is_file(), f"Missing file: {path}"

    return pd.read_csv(
        path,
        sep="\t",
        low_memory=False
    )


def lancet_number(value, pos=None):

    if abs(value-round(value)) < 1e-9:
        return str(int(round(value)))

    return (
        f"{value:.2f}"
        .rstrip("0")
        .rstrip(".")
        .replace(".", "·")
    )


def class_label(value):

    if value == "BETA-LACTAM":
        return "β-lactam"

    return value.capitalize()


def predictor_label(value):

    return (
        value.replace("Marine__", "Marine: ")
        .replace("_", " ")
    )


def make_figure(width, height):

    fig = plt.figure(

        figsize=(
            width*MM,
            height*MM
        ),

        dpi=100,

        facecolor="white"

    )

    # No constrained_layout or tight_layout.
    # All subplot positions are explicitly defined.

    fig.set_layout_engine(None)

    return fig


def add_axes_mm(
    fig,
    left,
    top,
    width,
    height
):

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


def figure_text_mm(
    fig,
    x,
    y,
    text,
    **kwargs
):

    fw, fh = fig.get_size_inches()*25.4

    return fig.text(

        x/fw,

        1-y/fh,

        text,

        **kwargs

    )


def panel_letter(
    fig,
    x,
    y,
    letter
):

    figure_text_mm(

        fig,

        x,

        y,

        letter,

        fontsize=8.5,

        fontweight="bold",

        ha="left",

        va="center"

    )


def save(fig, directory, name):

    print("\nSAVING:", name)

    fig.savefig(

        directory / f"{name}.jpg",

        dpi=DPI,

        format="jpg",

        pil_kwargs={
            "quality": 96,
            "subsampling": 0
        }

    )

    fig.savefig(
        directory / f"{name}.pdf"
    )

    fig.savefig(
        directory / f"{name}.svg"
    )

    plt.close(fig)

    print("OVERWRITTEN:", directory / name)


# =========================================================
# 1. LOAD EXISTING VERIFIED FIGURE SOURCE DATA
# =========================================================

print("="*90)
print("FINAL LANCET FIGURE 2 — ELONGATED VERSION")
print("="*90)

domain_table = read_table(

    DATA / "Figure_2A_domain_associations.tsv"

)

class_table = read_table(

    DATA / "Figure_2B_class_direction.tsv"

)

predictor_info = read_table(

    DATA / "Figure_2_indicator_order.tsv"

).sort_values("Heatmap_column")

pairs = read_table(

    STATS / "06_Unique_significant_ARG_indicator_pairs.tsv"

)

assert len(pairs) == 452

assert pairs.Class_FDR.le(0.10).all()

assert domain_table.Significant_pairs.sum() == 452

assert class_table.Significant_pairs.sum() == 492

assert domain_table.Domain.nunique() == 9

assert class_table.Antibiotic_class.nunique() == 16

predictor_order = (
    predictor_info.Predictor.tolist()
)

assert len(predictor_order) == 63

assert len(set(predictor_order)) == 63

predictor_info = predictor_info.reset_index(
    drop=True
)

matrices = {}

for species in SPECIES:

    matrix = read_table(

        DATA / f"Figure_2_{species}_correlation_matrix.tsv"

    ).set_index("ARG")

    matrix = matrix.reindex(

        columns=predictor_order

    )

    assert matrix.shape == (

        EXPECTED_ARGS[species],

        63

    )

    assert matrix.notna().sum().sum() == (

        EXPECTED_PAIRS[species]

    )

    # Confirm every numerical heatmap value against
    # the original regression source data.

    expected = (

        pairs.loc[
            pairs.Pathogen.eq(species)
        ]

        .pivot(
            index="ARG",
            columns="Predictor",
            values="Model_Pearson_R"
        )

        .reindex(

            index=matrix.index,

            columns=matrix.columns

        )

    )

    assert np.allclose(

        matrix.to_numpy(dtype=float),

        expected.to_numpy(dtype=float),

        equal_nan=True

    )

    matrices[species] = matrix

    print(

        NAMES[species],

        "Matrix:", matrix.shape,

        "Associations:", matrix.notna().sum().sum()

    )

assert sum(

    m.notna().sum().sum()

    for m in matrices.values()

) == 452

# =========================================================
# 2. PRESERVE ORIGINAL SORTING
# =========================================================

domain_order = (

    domain_table.groupby("Domain")

    .Significant_pairs.sum()

    .sort_values(ascending=True)

    .index.tolist()

)

class_order = (

    class_table.groupby("Antibiotic_class")

    .Significant_pairs.sum()

    .sort_values(ascending=True)

    .index.tolist()

)

domain_groups = []

for domain, d in predictor_info.groupby(

    "Domain",
    sort=False

):

    domain_groups.append((

        domain,

        int(d.index.min()),

        int(d.index.max())+1

    ))

indicator_labels = [

    predictor_label(p)

    for p in predictor_order

]

# =========================================================
# 3. MEASURE THE LONGEST INDICATOR LABEL
#
# Rotation is 90 degrees.
# Horizontal text width becomes vertical height.
# Reserve the actual measured space.
# =========================================================

renderer = RendererAgg(
    1000,
    1000,
    100
)

font_properties = font_manager.FontProperties(

    family=FONT,

    size=LABEL_SIZE

)

label_widths_mm = []

for label in indicator_labels:

    w, h, descent = (
        renderer.get_text_width_height_descent(

            label,

            font_properties,

            ismath=False

        )
    )

    label_widths_mm.append(

        w/100*25.4

    )

MAX_LABEL_LENGTH = max(
    label_widths_mm
)

# Additional clearance for tick padding,
# descenders and x-axis title.

INDICATOR_LABEL_SPACE = max(

    65,

    MAX_LABEL_LENGTH+15

)

print("\nLAYOUT MEASUREMENTS")

print(

    "Longest indicator label:",

    round(MAX_LABEL_LENGTH, 2),

    "mm"

)

print(

    "Reserved indicator label space:",

    round(INDICATOR_LABEL_SPACE, 2),

    "mm"

)

print("Heatmap row height:", ROW_HEIGHT, "mm")

# =========================================================
# 4. PANEL A
# =========================================================

def draw_A(ax):

    y = np.arange(
        len(domain_order)
    )

    for species, offset in [

        ("ECO", -0.18),

        ("KPN", 0.18)

    ]:

        d = (

            domain_table.loc[

                domain_table.Pathogen.eq(species)

            ]

            .set_index("Domain")

            .reindex(domain_order)

        )

        values = d.Significant_pairs.to_numpy()

        ax.barh(

            y+offset,

            values,

            height=0.32,

            color=COLORS[species],

            linewidth=0,

            label=NAMES[species]

        )

        for yi, value in zip(

            y+offset,

            values

        ):

            ax.text(

                value+1,

                yi,

                str(int(value)),

                va="center",

                fontsize=LABEL_SIZE

            )

    ax.set_yticks(y)

    ax.set_yticklabels([

        d.replace("_", " ").capitalize()

        if d != "WASH"

        else d

        for d in domain_order

    ])

    maximum = domain_table.Significant_pairs.max()

    ax.set_xlim(
        0,
        maximum*1.24
    )

    ax.set_xlabel(

        "Significant ARG–indicator associations",

        labelpad=5

    )

    ax.xaxis.set_major_locator(

        MaxNLocator(integer=True)

    )

    legend = ax.legend(

        loc="lower right",

        frameon=False

    )

    for item in legend.get_texts():

        item.set_fontstyle("italic")

# =========================================================
# 5. PANEL B
# =========================================================

def draw_B(ax, species, show_classes):

    y = np.arange(
        len(class_order)
    )

    d = (

        class_table.loc[

            class_table.Pathogen.eq(species)

        ]

        .set_index("Antibiotic_class")

        .reindex(class_order)

    )

    maximum = max(

        class_table.Positive_pairs.max(),

        class_table.Negative_pairs.max()

    )

    limit = int(
        np.ceil(maximum/10)*10
    )

    ax.barh(

        y,

        -d.Negative_pairs.to_numpy(),

        color=COLORS[species],

        height=0.64,

        edgecolor=TEXT,

        linewidth=0.25,

        hatch="///"

    )

    ax.barh(

        y,

        d.Positive_pairs.to_numpy(),

        color=COLORS[species],

        height=0.64,

        linewidth=0

    )

    ax.axvline(

        0,

        color=TEXT,

        linewidth=0.5

    )

    ax.set_xlim(

        -limit-2,

        limit+2

    )

    ax.set_ylim(

        -0.6,

        len(class_order)-0.4

    )

    ax.set_xticks([

        -limit,

        -limit/2,

        0,

        limit/2,

        limit

    ])

    ax.xaxis.set_major_formatter(

        FuncFormatter(

            lambda value, pos:

                str(int(abs(value)))

        )

    )

    ax.set_title(

        NAMES[species],

        fontstyle="italic",

        fontsize=7,

        pad=8

    )

    ax.set_xlabel(

        "Negative                  Positive",

        fontsize=6.5,

        labelpad=5

    )

    ax.set_yticks(y)

    if show_classes:

        ax.set_yticklabels([

            class_label(c)

            for c in class_order

        ])

    else:

        ax.tick_params(

            axis="y",

            left=False,

            labelleft=False

        )

    ax.spines["left"].set_visible(False)

# =========================================================
# 6. FULL-SIZE HEATMAP
#
# Dedicated space for every ARG label.
# Dedicated domain headings.
# No automatic layout compression.
# =========================================================

def draw_heatmap(
    ax,
    species,
    show_indicators
):

    matrix = matrices[species]

    values = np.ma.masked_invalid(

        matrix.to_numpy(dtype=float)

    )

    nrows, ncols = matrix.shape

    ax.pcolormesh(

        np.arange(ncols+1),

        np.arange(nrows+1),

        values,

        cmap=CMAP,

        norm=NORM,

        shading="flat",

        edgecolors="none",

        linewidth=0,

        antialiased=False

    )

    ax.set_xlim(

        0,

        ncols

    )

    ax.set_ylim(

        nrows,

        0

    )

    ax.set_yticks(

        np.arange(nrows)+0.5

    )

    ax.set_yticklabels(

        matrix.index,

        fontstyle="italic",

        fontsize=LABEL_SIZE

    )

    # Vertically centre every ARG name
    # relative to its corresponding heatmap cell.

    for label in ax.get_yticklabels():

        label.set_verticalalignment("center")

    ax.set_xticks(

        np.arange(ncols)+0.5

    )

    ax.set_xticklabels(

        indicator_labels,

        rotation=90,

        ha="center",

        va="top",

        fontsize=LABEL_SIZE

    )

    ax.tick_params(

        axis="both",

        length=0,

        pad=3

    )

    if not show_indicators:

        ax.tick_params(

            axis="x",

            labelbottom=False

        )

    else:

        ax.set_xlabel(

            "Socioeconomic and environmental indicators",

            labelpad=8,

            fontsize=7

        )

    for spine in ax.spines.values():

        spine.set_visible(False)

    # -----------------------------------------------------
    # White boundaries between heatmap cells.
    # -----------------------------------------------------

    ax.vlines(

        np.arange(1, ncols),

        ymin=0,

        ymax=nrows,

        color="white",

        linewidth=0.18

    )

    ax.hlines(

        np.arange(1, nrows),

        xmin=0,

        xmax=ncols,

        color="white",

        linewidth=0.18

    )

    # -----------------------------------------------------
    # Domain separators and labels.
    # -----------------------------------------------------

    for domain, start, stop in domain_groups:

        if start > 0:

            ax.axvline(

                start,

                color="#73847B",

                linewidth=0.55

            )

        ax.text(

            (start+stop)/(2*ncols),

            1.015,

            DOMAIN_NAMES.get(domain, domain),

            transform=ax.transAxes,

            ha="center",

            va="bottom",

            fontsize=LABEL_SIZE,

            clip_on=False

        )

    return ax

# =========================================================
# 7. INDEPENDENT HEATMAP TITLE
#
# Separate from indicator headings.
# =========================================================

def heatmap_title(
    fig,
    species,
    left,
    top,
    width
):

    letter = (

        "C" if species == "ECO" else "D"

    )

    panel_letter(

        fig,

        left,

        top-13,

        letter

    )

    figure_text_mm(

        fig,

        left+width/2,

        top-13,

        NAMES[species],

        fontstyle="italic",

        fontsize=7,

        ha="center",

        va="center"

    )

# =========================================================
# 8. SEPARATE COLOUR BAR
# =========================================================

def draw_colorbar(
    fig,
    top,
    fig_width
):

    bar_width = 115

    left = (
        fig_width-bar_width
    )/2

    cax = add_axes_mm(

        fig,

        left,

        top,

        bar_width,

        4

    )

    sm = ScalarMappable(

        cmap=CMAP,

        norm=NORM

    )

    sm.set_array([])

    cb = fig.colorbar(

        sm,

        cax=cax,

        orientation="horizontal"

    )

    cb.set_ticks([

        -1,

        -0.5,

        0,

        0.5,

        1

    ])

    cb.ax.xaxis.set_major_formatter(

        FuncFormatter(lancet_number)

    )

    cb.set_label(

        "Pearson correlation (model scale)",

        fontsize=7,

        labelpad=5

    )

    cb.ax.tick_params(

        labelsize=LABEL_SIZE,

        length=2.5

    )

    cb.outline.set_linewidth(0.5)

    # Missing-cell legend on the right.
    # Entirely separate from the heatmap labels.

    fig.legend(

        handles=[

            Patch(

                facecolor=NOT_RETAINED,

                edgecolor="none",

                label="Not retained"

            )

        ],

        loc="center left",

        bbox_to_anchor=(

            (left+bar_width+9)/fig_width,

            1-(top+2)/(fig.get_size_inches()[1]*25.4)

        ),

        bbox_transform=fig.transFigure,

        frameon=False,

        borderaxespad=0

    )

    return cax

# =========================================================
# 9. PROGRAMMATIC LABEL OVERLAP CHECK
#
# Verify actual rendered bounding boxes.
# No overlapping adjacent ARG labels permitted.
# No overlapping adjacent indicator labels.
# Colour bar must remain below the x-axis text.
# =========================================================

layout_audit = []


def check_label_spacing(
    ax,
    axis,
    description
):

    fig = ax.figure

    fig.canvas.draw()

    renderer = fig.canvas.get_renderer()

    if axis == "y":

        labels = ax.get_yticklabels()

    else:

        labels = ax.get_xticklabels()

    boxes = [

        label.get_window_extent(renderer)

        for label in labels

        if label.get_visible()
        and label.get_text().strip()

    ]

    if axis == "y":

        boxes.sort(
            key=lambda box: box.y0
        )

        gaps = [

            second.y0-first.y1

            for first, second in zip(

                boxes[:-1],

                boxes[1:]

            )

        ]

    else:

        boxes.sort(
            key=lambda box: box.x0
        )

        gaps = [

            second.x0-first.x1

            for first, second in zip(

                boxes[:-1],

                boxes[1:]

            )

        ]

    minimum_gap = min(gaps) if gaps else 0

    if gaps:

        assert minimum_gap > 0, (

            f"Label overlap detected: {description}"

        )

    gap_mm = (
        minimum_gap/fig.dpi*25.4
    )

    message = (

        f"{description}: "

        f"{len(boxes)} labels; "

        f"minimum gap = {gap_mm:.3f} mm; "

        "PASS"

    )

    print(message)

    layout_audit.append(message)


def check_colorbar_clearance(
    heatmap_ax,
    colorbar_ax,
    description
):

    fig = heatmap_ax.figure

    fig.canvas.draw()

    renderer = fig.canvas.get_renderer()

    labels = [

        x for x in heatmap_ax.get_xticklabels()

        if x.get_visible()
        and x.get_text().strip()

    ]

    labels.append(

        heatmap_ax.xaxis.label

    )

    lowest_label_y = min(

        label.get_window_extent(renderer).y0

        for label in labels

    )

    bar_top = (
        colorbar_ax.get_window_extent(renderer).y1
    )

    gap = lowest_label_y-bar_top

    gap_mm = gap/fig.dpi*25.4

    assert gap_mm > 2, (

        "Colour bar is too close to indicator labels."

    )

    message = (

        f"{description}: "

        f"colour-bar clearance = {gap_mm:.3f} mm; "

        "PASS"

    )

    print(message)

    layout_audit.append(message)

# =========================================================
# 10. CALCULATE FINAL COMBINED FIGURE DIMENSIONS
# =========================================================

C_TOP = 140

C_HEIGHT = (
    EXPECTED_ARGS["ECO"]*ROW_HEIGHT
)

D_TOP = (

    C_TOP+C_HEIGHT+HEATMAP_GAP

)

D_HEIGHT = (
    EXPECTED_ARGS["KPN"]*ROW_HEIGHT
)

COLORBAR_TOP = (

    D_TOP

    + D_HEIGHT

    + INDICATOR_LABEL_SPACE

    + 8

)

FIG_HEIGHT = (

    COLORBAR_TOP+24

)

print("\nFINAL COMBINED DIMENSIONS")

print(

    f"{FIG_WIDTH:.1f} × {FIG_HEIGHT:.1f} mm"

)

print(

    "Panel C heatmap height:",

    round(C_HEIGHT, 1),

    "mm"

)

print(

    "Panel D heatmap height:",

    round(D_HEIGHT, 1),

    "mm"

)

# =========================================================
# 11. DRAW COMBINED FIGURE
# =========================================================

fig = make_figure(

    FIG_WIDTH,

    FIG_HEIGHT

)

# ---------------------------------------------------------
# PANEL A — TOP LEFT
# ---------------------------------------------------------

axA = add_axes_mm(

    fig,

    left=32,

    top=22,

    width=100,

    height=85

)

panel_letter(

    fig,

    32,

    10,

    "A"

)

draw_A(axA)

# ---------------------------------------------------------
# PANEL B — TOP RIGHT
#
# Additional horizontal clearance for class names.
# ---------------------------------------------------------

axB1 = add_axes_mm(

    fig,

    left=179,

    top=22,

    width=62,

    height=85

)

axB2 = add_axes_mm(

    fig,

    left=249,

    top=22,

    width=62,

    height=85

)

panel_letter(

    fig,

    179,

    10,

    "B"

)

draw_B(

    axB1,

    "ECO",

    show_classes=True

)

draw_B(

    axB2,

    "KPN",

    show_classes=False

)

# ---------------------------------------------------------
# PANEL C — ELONGATED ESCHERICHIA COLI HEATMAP
# ---------------------------------------------------------

axC = add_axes_mm(

    fig,

    left=HEATMAP_LEFT,

    top=C_TOP,

    width=HEATMAP_WIDTH,

    height=C_HEIGHT

)

heatmap_title(

    fig,

    "ECO",

    HEATMAP_LEFT,

    C_TOP,

    HEATMAP_WIDTH

)

draw_heatmap(

    axC,

    "ECO",

    show_indicators=False

)

# ---------------------------------------------------------
# PANEL D — ELONGATED KLEBSIELLA PNEUMONIAE HEATMAP
# ---------------------------------------------------------

axD = add_axes_mm(

    fig,

    left=HEATMAP_LEFT,

    top=D_TOP,

    width=HEATMAP_WIDTH,

    height=D_HEIGHT

)

heatmap_title(

    fig,

    "KPN",

    HEATMAP_LEFT,

    D_TOP,

    HEATMAP_WIDTH

)

draw_heatmap(

    axD,

    "KPN",

    show_indicators=True

)

# ---------------------------------------------------------
# COLOUR BAR — COMPLETELY SEPARATE LOWER AREA
# ---------------------------------------------------------

cax = draw_colorbar(

    fig,

    COLORBAR_TOP,

    FIG_WIDTH

)

# ---------------------------------------------------------
# VERIFY COMBINED FIGURE BEFORE OVERWRITING
# ---------------------------------------------------------

print("\nCOMBINED FIGURE LABEL AUDIT")

check_label_spacing(

    axA,

    "y",

    "Panel A domain labels"

)

check_label_spacing(

    axB1,

    "y",

    "Panel B antibiotic-class labels"

)

check_label_spacing(

    axC,

    "y",

    "Panel C ARG labels"

)

check_label_spacing(

    axD,

    "y",

    "Panel D ARG labels"

)

check_label_spacing(

    axD,

    "x",

    "Panel D indicator labels"

)

check_colorbar_clearance(

    axD,

    cax,

    "Combined Figure 2"

)

save(

    fig,

    MAIN,

    "Figure_2_FINAL_LANCET"

)

# =========================================================
# 12. OVERWRITE INDIVIDUAL PANEL A
# =========================================================

fig = make_figure(

    155,

    110

)

ax = add_axes_mm(

    fig,

    left=32,

    top=12,

    width=114,

    height=82

)

panel_letter(

    fig,

    32,

    5,

    "A"

)

draw_A(ax)

check_label_spacing(

    ax,

    "y",

    "Individual Panel A"

)

save(

    fig,

    PANELS,

    "Figure_2A_Indicator_domain_associations"

)

# =========================================================
# 13. OVERWRITE INDIVIDUAL PANEL B
# =========================================================

fig = make_figure(

    195,

    115

)

ax1 = add_axes_mm(

    fig,

    left=40,

    top=15,

    width=69,

    height=84

)

ax2 = add_axes_mm(

    fig,

    left=117,

    top=15,

    width=69,

    height=84

)

panel_letter(

    fig,

    40,

    5,

    "B"

)

draw_B(

    ax1,

    "ECO",

    show_classes=True

)

draw_B(

    ax2,

    "KPN",

    show_classes=False

)

check_label_spacing(

    ax1,

    "y",

    "Individual Panel B"

)

save(

    fig,

    PANELS,

    "Figure_2B_Antibiotic_class_association_direction"

)

# =========================================================
# 14. OVERWRITE INDIVIDUAL HEATMAPS C AND D
#
# Same row height and identical colour scale.
# All indicator labels shown in each individual image.
# =========================================================

for species, filename in [

    (

        "ECO",

        "Figure_2C_Escherichia_coli"

    ),

    (

        "KPN",

        "Figure_2D_Klebsiella_pneumoniae"

    )

]:

    heat_top = 25

    heat_height = (

        EXPECTED_ARGS[species]*ROW_HEIGHT

    )

    bar_top = (

        heat_top

        + heat_height

        + INDICATOR_LABEL_SPACE

        + 8

    )

    individual_height = bar_top+24

    fig = make_figure(

        FIG_WIDTH,

        individual_height

    )

    ax = add_axes_mm(

        fig,

        left=HEATMAP_LEFT,

        top=heat_top,

        width=HEATMAP_WIDTH,

        height=heat_height

    )

    heatmap_title(

        fig,

        species,

        HEATMAP_LEFT,

        heat_top,

        HEATMAP_WIDTH

    )

    draw_heatmap(

        ax,

        species,

        show_indicators=True

    )

    cax = draw_colorbar(

        fig,

        bar_top,

        FIG_WIDTH

    )

    check_label_spacing(

        ax,

        "y",

        f"Individual {species} ARG labels"

    )

    check_label_spacing(

        ax,

        "x",

        f"Individual {species} indicator labels"

    )

    check_colorbar_clearance(

        ax,

        cax,

        f"Individual {species}"

    )

    save(

        fig,

        PANELS,

        filename

    )

# =========================================================
# 15. UPDATE EXISTING QC REPORT
#
# Retain previous methodological documentation.
# Replace only the layout-revision section.
# =========================================================

report_path = QC / "Figure_2_plotting_QC.txt"

previous_report = (

    report_path.read_text(encoding="utf-8")

    if report_path.exists()

    else ""

)

marker = "\n===== ELONGATED LAYOUT REVISION ====="

previous_report = previous_report.split(
    marker
)[0].rstrip()

revision = f"""

===== ELONGATED LAYOUT REVISION =====

Combined figure dimensions:
{FIG_WIDTH:.1f} x {FIG_HEIGHT:.1f} mm

Heatmap row height:
{ROW_HEIGHT} mm

Panel C:
63 ARG rows
63 indicator columns
265 displayed associations
{C_HEIGHT:.1f} mm heatmap height

Panel D:
38 ARG rows
63 indicator columns
187 displayed associations
{D_HEIGHT:.1f} mm heatmap height

Reserved indicator-label space:
{INDICATOR_LABEL_SPACE:.2f} mm

All ARG labels retain the 6.5 pt font size.

The colour bar is located below all
indicator labels and the indicator-axis title.

All subplot positions explicitly specified
in physical millimetres.

No automatic subplot compression.

Rendered text bounding boxes checked
before saving each figure.

LABEL SPACING AUDIT

{chr(10).join(layout_audit)}

All original numerical source tables retained.

All 452 original associations retained.

All 492 antibiotic-class memberships retained.

No statistical recalculation.
No additional filtering.
No colour palette modification.
No new figure filenames.
No Figure 1 modification.

JPEG: 600 DPI.
PDF and SVG also retained.

The enlarged figure is intended for
review and detailed visual inspection.
Final journal-size readability requires
separate verification.
"""

report_path.write_text(

    previous_report+revision,

    encoding="utf-8"

)

# Preserve the updated script in the existing folder.

destination = SCRIPTS / Path(__file__).name

if Path(__file__).resolve() != destination.resolve():

    shutil.copy2(

        Path(__file__),

        destination

    )

# =========================================================
# 16. FINAL CONSOLE SUMMARY
# =========================================================

print("\n" + "="*90)

print("FINAL ELONGATED FIGURE 2 COMPLETED")

print("="*90)

print(

    "Combined dimensions:",

    f"{FIG_WIDTH:.1f} x {FIG_HEIGHT:.1f} mm"

)

print("ARG label font:", LABEL_SIZE, "pt")

print("Heatmap row height:", ROW_HEIGHT, "mm")

print(

    "Panel C ARG labels:",

    matrices["ECO"].shape[0]

)

print(

    "Panel D ARG labels:",

    matrices["KPN"].shape[0]

)

print("Indicator labels:", len(predictor_order))

print("Unique associations: 452")

print("Class memberships: 492")

print("Adjacent heatmap label checks: PASSED")

print("Colour-bar clearance checks: PASSED")

print("Statistical recalculation: NO")

print("Additional filtering: NO")

print("Numerical source data modified: NO")

print("Colour palette modified: NO")

print("Font modified: NO")

print("Original figure filenames retained: YES")

print("Figure 1 modified: NO")

print("Resolution: 600 DPI")

print("\nMAIN FIGURE:", MAIN)

print("INDIVIDUAL PANELS:", PANELS)