from pathlib import Path
import shutil
import hashlib
import re
import textwrap

import numpy as np
import pandas as pd
import geopandas as gpd

from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
from shapely.validation import explain_validity

try:
    from shapely import make_valid
except ImportError:
    from shapely.validation import make_valid

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.patches import Wedge, Patch
from matplotlib.offsetbox import DrawingArea, AnnotationBbox

# =========================================================
# CONFIGURATION: EXISTING PATHS ONLY
# =========================================================

ROOT = Path(r"D:\India AMR")
FINAL = ROOT / "INDIA_AMR_FINAL_MANUSCRIPT"

MASTER = (
    FINAL / "00_MASTER_DATABASE"
    / "01_INDIA_ECOLI_KPN_FINAL_MASTER_2025.tsv"
)

GEO = (
    ROOT / "19_FINAL_INDIA_GEOGRAPHICAL_DATABASE"
    / "INDIA_FINAL_GEOGRAPHICAL_MASTER_8369.tsv"
)

BOUNDARY = ROOT / "state_NWIC.GeoJSON"

MAIN = FINAL / "01_MAIN_FIGURES"
PANELS = FINAL / "02_INDIVIDUAL_PANELS" / "FIGURE_01"
SUPP = FINAL / "03_SUPPLEMENTARY_FIGURES" / "FIGURE_01"
DATA = FINAL / "05_FIGURE_SOURCE_DATA" / "FIGURE_01"
SCRIPTS = FINAL / "07_PYTHON_SCRIPTS"
LEGENDS = FINAL / "08_FIGURE_LEGENDS"
QC = FINAL / "10_QC_AND_LIMITATIONS"

for folder in [
    MAIN, PANELS, SUPP, DATA,
    SCRIPTS, LEGENDS, QC
]:
    assert folder.is_dir(), f"Missing existing folder: {folder}"

SPECIES = ["ECO", "KPN"]

NAMES = {
    "ECO": "Escherichia coli",
    "KPN": "Klebsiella pneumoniae"
}

EXPECTED = {
    "ECO": 2475,
    "KPN": 2507
}

DPI = 600
MM = 1 / 25.4

# =========================================================
# APPROVED GREEN MANUSCRIPT PALETTE
# =========================================================

COLORS = {
    "ECO": "#83BD87",
    "KPN": "#12645B"
}

GREEN_GRADIENT = [
    "#F5F8E9",
    "#DEEDCD",
    "#B9DDA5",
    "#83BD87",
    "#4C9F71",
    "#278367",
    "#12645B",
    "#073B35"
]

GREEN_CMAP = LinearSegmentedColormap.from_list(
    "Manuscript_green",
    GREEN_GRADIENT
)

NO_GENOMES = "#E7E9E7"

GREEN_CMAP.set_bad(NO_GENOMES)

LAND = "#F0F3EE"
BORDER = "#9BA79F"
TEXT = "#26362E"

# =========================================================
# LOCKED LANCET TYPOGRAPHY
# =========================================================

FONT = "Segoe UI"

for weight, style in [
    ("normal", "normal"),
    ("bold", "normal"),
    ("normal", "italic")
]:

    path = font_manager.findfont(
        font_manager.FontProperties(
            family=FONT,
            weight=weight,
            style=style
        ),
        fallback_to_default=False
    )

    print("FONT:", weight, style, path)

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
    "svg.fonttype": "none"
})

# =========================================================
# COMMON FUNCTIONS
# =========================================================

def lancet_number(value, position=None):

    if abs(value-round(value)) < 1e-8:
        return str(int(round(value)))

    return (
        f"{value:.2f}"
        .rstrip("0")
        .rstrip(".")
        .replace(".", "·")
    )


def panel_letter(ax, label):

    ax.set_title(
        label,
        loc="left",
        fontsize=8.5,
        fontweight="bold",
        pad=6
    )


def format_axis(ax, integer=False):

    ax.yaxis.set_major_formatter(
        FuncFormatter(lancet_number)
    )

    if integer:
        ax.yaxis.set_major_locator(
            MaxNLocator(integer=True)
        )


def species_legend(ax, **kwargs):

    legend = ax.legend(**kwargs)

    for item in legend.get_texts():

        if item.get_text() in NAMES.values():
            item.set_fontstyle("italic")

    return legend


def save(fig, directory, name):

    fig.savefig(
        directory / f"{name}.jpg",
        dpi=DPI,
        format="jpg",
        pil_kwargs={
            "quality": 96,
            "subsampling": 0
        }
    )

    fig.savefig(directory / f"{name}.pdf")
    fig.savefig(directory / f"{name}.svg")

    plt.close(fig)

    print("OVERWRITTEN:", directory / name)


def save_data(frame, name):

    frame.to_csv(
        DATA / name,
        sep="\t",
        index=False,
        encoding="utf-8"
    )


EMPTY = {
    "", "nan", "none", "na", "n/a",
    "null", "not provided"
}


def parse_tokens(value, pattern=r";"):

    if pd.isna(value):
        return set()

    return {
        x.strip()
        for x in re.split(pattern, str(value))
        if x.strip().lower() not in EMPTY
    }


# =========================================================
# 1. LOAD FINAL TWO-SPECIES MASTER
# =========================================================

print("=" * 85)
print("FINAL LANCET FIGURE 1")
print("ENLARGED MAP AND COLLECTION-YEAR HEATMAP")
print("=" * 85)

df = pd.read_csv(
    MASTER,
    sep="\t",
    low_memory=False
)

required = {
    "Assembly_Accession",
    "Pathogen",
    "Collection_Year",
    "AMR_Genes",
    "AMR_Classes",
    "Unique_AMR_Gene_Symbol_Count"
}

assert required.issubset(df.columns)

assert df.Assembly_Accession.notna().all()

df["Assembly_Accession"] = (
    df.Assembly_Accession.astype(str).str.strip()
)

assert df.Assembly_Accession.ne("").all()
assert df.Assembly_Accession.is_unique

counts = df.Pathogen.value_counts().to_dict()

assert counts == EXPECTED
assert len(df) == 4982

df["Year"] = pd.to_numeric(
    df.Collection_Year,
    errors="raise"
)

assert df.Year.notna().all()
assert (df.Year % 1 == 0).all()

df["Year"] = df.Year.astype(int)

assert df.Year.max() <= 2025

FIRST_YEAR = int(df.Year.min())
LAST_YEAR = 2025

YEARS = np.arange(
    FIRST_YEAR,
    LAST_YEAR+1
)

print("\nVERIFIED GENOMES")
print(df.Pathogen.value_counts().to_string())
print("Total:", len(df))
print("Earliest year:", FIRST_YEAR)
print("Latest year:", df.Year.max())
print("Pre-2005 genomes:", df.Year.lt(2005).sum())

# =========================================================
# 2. VERIFY ARG BURDEN
# =========================================================

df["ARG_count"] = pd.to_numeric(
    df.Unique_AMR_Gene_Symbol_Count,
    errors="raise"
)

assert df.ARG_count.notna().all()
assert df.ARG_count.ge(0).all()
assert (df.ARG_count % 1 == 0).all()

df["ARG_count"] = df.ARG_count.astype(int)

parsed = df.AMR_Genes.apply(
    lambda x: len(parse_tokens(x))
)

mismatch = df.loc[
    parsed.ne(df.ARG_count),
    [
        "Assembly_Accession",
        "Pathogen",
        "AMR_Genes",
        "ARG_count"
    ]
].copy()

mismatch["Parsed_ARG_count"] = parsed.loc[
    mismatch.index
]

assert mismatch.empty, "ARG count mismatch"

print("ARG count verification: PASSED")

# =========================================================
# 3. LOAD EXISTING GEOGRAPHICAL METADATA
# =========================================================

geo = pd.read_csv(
    GEO,
    sep="\t",
    low_memory=False
)

assert {
    "Assembly_Accession",
    "Final_Geographical_State"
}.issubset(geo.columns)

geo["Assembly_Accession"] = (
    geo.Assembly_Accession.astype(str).str.strip()
)

geo = geo.loc[
    geo.Assembly_Accession.isin(
        df.Assembly_Accession
    ),
    [
        "Assembly_Accession",
        "Final_Geographical_State"
    ]
].drop_duplicates()

assert geo.Assembly_Accession.is_unique

df = df.drop(
    columns=["Final_Geographical_State"],
    errors="ignore"
)

df = df.merge(
    geo,
    on="Assembly_Accession",
    how="left",
    validate="one_to_one"
)

assert len(df) == 4982

# =========================================================
# 4. HARMONISE STATE NAMES
# =========================================================

ALIASES = {
    "orissa": "odisha",
    "uttaranchal": "uttarakhand",
    "pondicherry": "puducherry",
    "delhi": "nct of delhi",
    "new delhi": "nct of delhi",
    "nct delhi": "nct of delhi",
    "national capital territory of delhi": "nct of delhi",
    "jammu & kashmir": "jammu and kashmir",
    "andaman & nicobar islands": "andaman and nicobar islands",
    "andaman and nicobar": "andaman and nicobar islands",
    "dadra & nagar haveli": "dadra and nagar haveli",
    "daman & diu": "daman and diu",
    "chattisgarh": "chhattisgarh"
}

UNKNOWN = {
    "", "nan", "none", "na", "n/a",
    "unknown", "unassigned", "unclassified",
    "unresolved", "india", "india only",
    "state unknown", "not provided",
    "not collected", "missing", "unmapped",
    "not applicable"
}


def state_key(value):

    if pd.isna(value):
        return "unassigned"

    s = re.sub(
        r"\s+", " ",
        str(value).strip().lower()
    )

    if s in UNKNOWN:
        return "unassigned"

    return ALIASES.get(s, s)


def state_display(value):

    special = {
        "nct of delhi": "Delhi",
        "andaman and nicobar islands":
            "Andaman and Nicobar Islands",
        "jammu and kashmir":
            "Jammu and Kashmir",
        "dadra and nagar haveli":
            "Dadra and Nagar Haveli",
        "daman and diu":
            "Daman and Diu",
        "dadra and nagar haveli and daman and diu":
            "Dadra and Nagar Haveli and Daman and Diu"
    }

    return special.get(value, value.title())


df["State_key"] = (
    df.Final_Geographical_State.apply(state_key)
)

df["State"] = df.Final_Geographical_State.where(
    df.State_key.ne("unassigned"),
    "Unassigned"
)

# =========================================================
# 5. REPAIR AND VERIFY INDIA MAP GEOMETRIES
# =========================================================

geometry_log = []


def extract_polygons(geometry):

    if geometry is None or geometry.is_empty:
        return []

    if isinstance(geometry, Polygon):
        return [geometry]

    if isinstance(geometry, MultiPolygon):
        return list(geometry.geoms)

    if hasattr(geometry, "geoms"):

        result = []

        for part in geometry.geoms:
            result.extend(extract_polygons(part))

        return result

    return []


def repair_geometry(geometry, name, stage):

    if geometry is None or geometry.is_empty:
        raise ValueError(f"Empty geometry: {name}")

    valid_before = geometry.is_valid

    reason = (
        "Valid"
        if valid_before
        else explain_validity(geometry)
    )

    if not geometry.is_valid:
        geometry = make_valid(geometry)

    parts = extract_polygons(geometry)

    if not parts:
        raise ValueError(f"No polygon: {name}")

    geometry = unary_union(parts)

    if not geometry.is_valid:

        geometry = make_valid(geometry)

        parts = extract_polygons(geometry)

        if not parts:
            raise ValueError(f"Repair failed: {name}")

        geometry = unary_union(parts)

    if not geometry.is_valid:
        geometry = geometry.buffer(0)

    assert not geometry.is_empty
    assert geometry.is_valid
    assert isinstance(geometry, (Polygon, MultiPolygon))

    if not valid_before:

        message = f"{stage}: {name}: {reason}: REPAIRED"

        geometry_log.append(message)
        print(message)

    return geometry


def repair_layer(layer, stage):

    layer = layer.copy()

    repaired = [
        repair_geometry(g, n, stage)
        for g, n in zip(
            layer.geometry,
            layer.State_key
        )
    ]

    layer = layer.set_geometry(
        gpd.GeoSeries(
            repaired,
            index=layer.index,
            crs=layer.crs
        )
    )

    assert layer.geometry.is_valid.all()

    print(stage, ": VALID")

    return layer


india = gpd.read_file(BOUNDARY)

assert not india.empty
assert india.crs is not None

observed = set(df.State_key) - {"unassigned"}

best_column = None
best_score = 0

for col in india.columns:

    if col == india.geometry.name:
        continue

    keys = india[col].apply(state_key)

    score = len(
        observed.intersection(set(keys))
    )

    if score > best_score:

        best_score = score
        best_column = col

assert best_column is not None
assert best_score > 0

india["State_key"] = (
    india[best_column].apply(state_key)
)

assert india.State_key.ne("unassigned").all()

india = india[
    ["State_key", india.geometry.name]
].copy()

india = repair_layer(
    india,
    "Original boundaries"
)

india = india.dissolve(
    by="State_key",
    as_index=False
)

india = repair_layer(
    india,
    "After state dissolve"
)

india = india.to_crs(
    "+proj=laea +lat_0=22 +lon_0=80 "
    "+datum=WGS84 +units=m +no_defs"
)

india = repair_layer(
    india,
    "After equal-area projection"
)

assert india.State_key.is_unique

map_keys = set(india.State_key)

df["Mapped_on_figure"] = (
    df.State_key.isin(map_keys)
    & df.State_key.ne("unassigned")
)

unmatched = sorted(observed-map_keys)

print("\nUNMATCHED STATE NAMES:")
print(unmatched)

# =========================================================
# 6. STATE-WISE GENOME COUNTS
#
# ALL STATE POLYGONS RECEIVE LABELS.
# ZERO MATCHED GENOMES DO NOT MEAN ZERO AMR.
# =========================================================

mapped = df.loc[
    df.Mapped_on_figure
].copy()

assert not mapped.empty

state_matrix = (
    mapped.groupby(
        ["State_key", "Pathogen"]
    ).size()
    .unstack(fill_value=0)
    .reindex(
        index=sorted(map_keys),
        columns=SPECIES,
        fill_value=0
    )
    .fillna(0)
    .astype(int)
    .reset_index()
)

state_matrix["Total"] = (
    state_matrix.ECO + state_matrix.KPN
)

assert state_matrix.Total.sum() == len(mapped)

state_matrix["ECO_percent"] = np.divide(
    100*state_matrix.ECO,
    state_matrix.Total,
    out=np.full(len(state_matrix), np.nan),
    where=state_matrix.Total.gt(0)
)

state_matrix["KPN_percent"] = np.divide(
    100*state_matrix.KPN,
    state_matrix.Total,
    out=np.full(len(state_matrix), np.nan),
    where=state_matrix.Total.gt(0)
)

anchors = india[
    ["State_key", "geometry"]
].copy()

# Place the anchor in the largest polygonal component.
# Avoid placing mainland state labels on small islands.

def main_polygon_point(g):

    if isinstance(g, MultiPolygon):

        g = max(
            g.geoms,
            key=lambda p: p.area
        )

    return g.representative_point()


points = anchors.geometry.apply(
    main_polygon_point
)

anchors["Map_X"] = points.apply(lambda p: p.x)
anchors["Map_Y"] = points.apply(lambda p: p.y)

states = state_matrix.merge(
    anchors[["State_key", "Map_X", "Map_Y"]],
    on="State_key",
    validate="one_to_one"
)

states["State_name"] = (
    states.State_key.apply(state_display)
)

pies = states.loc[
    states.Total.gt(0)
].copy()

MAX_TOTAL = pies.Total.max()

# Include both mapped and unmapped records in source data.

all_keys = sorted(
    set(df.State_key).union(map_keys)
)

state_counts = (
    df.groupby(
        ["Pathogen", "State_key"]
    ).size()
    .reindex(
        pd.MultiIndex.from_product(
            [SPECIES, all_keys],
            names=["Pathogen", "State_key"]
        ),
        fill_value=0
    )
    .rename("Genomes")
    .reset_index()
)

state_counts = state_counts.merge(
    states[[
        "State_key",
        "State_name",
        "Total",
        "ECO_percent",
        "KPN_percent",
        "Map_X",
        "Map_Y"
    ]],
    on="State_key",
    how="left",
    validate="many_to_one"
)

assert state_counts.Genomes.sum() == len(df)

coverage = []

for species in SPECIES:

    d = df.loc[df.Pathogen.eq(species)]

    assigned = d.State_key.ne("unassigned").sum()
    map_n = d.Mapped_on_figure.sum()

    coverage.append({
        "Pathogen": species,
        "Total_genomes": len(d),
        "State_assigned": assigned,
        "State_unassigned": len(d)-assigned,
        "Assigned_percent": 100*assigned/len(d),
        "Mapped_genomes": map_n,
        "Unmapped_genomes": len(d)-map_n,
        "Mapped_percent": 100*map_n/len(d)
    })

coverage = pd.DataFrame(coverage)

print("\nSTATE-WISE COUNTS")

print(
    states[[
        "State_name", "ECO", "KPN", "Total"
    ]].sort_values(
        "Total", ascending=False
    ).to_string(index=False)
)

# =========================================================
# 7. SPECIES-SPECIFIC ARG BURDEN
# =========================================================

burden = (
    df.groupby("Pathogen")
    .ARG_count.agg(
        Genomes="size",
        Mean="mean",
        SD="std",
        Median="median",
        Minimum="min",
        Maximum="max",
        Q25=lambda x: x.quantile(0.25),
        Q75=lambda x: x.quantile(0.75)
    )
    .reindex(SPECIES)
    .reset_index()
)

annual = (
    df.groupby(
        ["Pathogen", "Year"]
    ).ARG_count.agg(
        Genomes="size",
        Mean="mean",
        SD="std",
        Median="median",
        Q25=lambda x: x.quantile(0.25),
        Q75=lambda x: x.quantile(0.75)
    )
    .reset_index()
)

assert annual.Genomes.sum() == len(df)

# =========================================================
# 8. COMPLETE ANNUAL COLLECTION MATRIX
#
# 1905-2025.
# EVERY CALENDAR YEAR RETAINED.
# =========================================================

collection = (
    df.groupby(
        ["Pathogen", "Year"]
    ).size()
    .unstack(fill_value=0)
    .reindex(
        index=SPECIES,
        columns=YEARS,
        fill_value=0
    )
    .fillna(0)
    .astype(int)
)

assert collection.to_numpy().sum() == 4982

annual_counts = (
    collection
    .rename_axis(index="Pathogen", columns="Year")
    .stack()
    .rename("Genomes")
    .reset_index()
)

assert len(annual_counts) == 2*len(YEARS)

assert annual_counts.Genomes.sum() == 4982

MAX_COLLECTION = int(
    collection.to_numpy().max()
)

assert MAX_COLLECTION > 0

# Three contiguous blocks for 121 calendar years.
# No years excluded or reordered.

YEAR_BLOCKS = np.array_split(
    YEARS,
    int(np.ceil(len(YEARS)/41))
)

COLLECTION_NORM = PowerNorm(
    gamma=0.45,
    vmin=0,
    vmax=MAX_COLLECTION
)

print("\nCOLLECTION-YEAR MATRIX")
print("First year:", FIRST_YEAR)
print("Final year:", LAST_YEAR)
print("Calendar years:", len(YEARS))
print("Maximum annual species count:", MAX_COLLECTION)

# =========================================================
# 9. ANTIBIOTIC CLASS PREVALENCE
# =========================================================

classes = df[[
    "Assembly_Accession",
    "Pathogen",
    "Year",
    "AMR_Classes"
]].copy()

classes["Class"] = classes.AMR_Classes.apply(
    lambda x: sorted(
        parse_tokens(x, r"[;/]")
    )
)

classes = classes.explode("Class")

classes = classes.dropna(subset=["Class"])

classes["Class"] = (
    classes.Class.astype(str)
    .str.strip()
    .str.upper()
)

classes = classes.loc[
    classes.Class.ne("")
].drop_duplicates([
    "Assembly_Accession",
    "Class"
])

class_order = sorted(
    classes.Class.unique()
)

assert class_order

class_counts = (
    classes.groupby(
        ["Pathogen", "Class"]
    ).Assembly_Accession.nunique()
    .reindex(
        pd.MultiIndex.from_product(
            [SPECIES, class_order],
            names=["Pathogen", "Class"]
        ),
        fill_value=0
    )
    .rename("Positive_genomes")
    .reset_index()
)

class_counts["Genomes"] = (
    class_counts.Pathogen.map(counts)
)

class_counts["Prevalence_percent"] = (
    100*class_counts.Positive_genomes
    / class_counts.Genomes
)

assert class_counts.Prevalence_percent.between(
    0, 100
).all()


def class_label(value):

    if value == "BETA-LACTAM":
        return "β-lactam"

    return value.capitalize()


# =========================================================
# 10. PROPORTIONAL STATE PIE CHARTS
# =========================================================

def make_pie(eco, kpn, radius):

    drawing = DrawingArea(
        2*radius,
        2*radius,
        0, 0
    )

    total = eco+kpn

    start = 90

    for species, value in zip(
        SPECIES,
        [eco, kpn]
    ):

        if value <= 0:
            continue

        angle = 360*value/total

        drawing.add_artist(
            Wedge(
                (radius, radius),
                radius,
                start,
                start+angle,
                facecolor=COLORS[species],
                edgecolor="white",
                linewidth=0.35
            )
        )

        start += angle

    return drawing


def place_pies(ax):

    fig = ax.figure

    fig.canvas.draw()

    px = fig.dpi/72

    ordered = pies.sort_values(
        "Total",
        ascending=False
    )

    extent = ax.get_window_extent()

    # Pie sizes share the same area scale within
    # each rendered map.

    for maximum_radius in [
        12, 11, 10, 9, 8, 7, 6
    ]:

        placed = {}
        occupied = []
        failed = False

        for row in ordered.itertuples(index=False):

            radius = maximum_radius*np.sqrt(
                row.Total/MAX_TOTAL
            )

            sx, sy = ax.transData.transform(
                (row.Map_X, row.Map_Y)
            )

            candidates = [(0, 0)]

            for distance in [
                4, 8, 12, 16, 20,
                26, 32, 40, 48
            ]:

                for angle in np.linspace(
                    0, 2*np.pi,
                    24,
                    endpoint=False
                ):

                    candidates.append((
                        distance*np.cos(angle),
                        distance*np.sin(angle)
                    ))

            selected = None

            for ox, oy in candidates:

                cx = sx+ox*px
                cy = sy+oy*px
                rpx = radius*px

                inside = (
                    cx-rpx >= extent.x0+0.25*extent.width
                    and cx+rpx <= extent.x0+0.75*extent.width
                    and cy-rpx >= extent.y0
                    and cy+rpx <= extent.y1
                )

                if not inside:
                    continue

                collision = any(
                    np.hypot(cx-x, cy-y)
                    < rpx+r+1.5*px
                    for x, y, r in occupied
                )

                if not collision:

                    selected = (ox, oy, cx, cy)

                    break

            if selected is None:

                failed = True
                break

            ox, oy, cx, cy = selected

            occupied.append(
                (cx, cy, radius*px)
            )

            placed[row.State_key] = {
                "radius": radius,
                "ox": ox,
                "oy": oy,
                "x": cx,
                "y": cy
            }

        if not failed:

            assert len(placed) == len(pies)

            return placed, maximum_radius

    raise RuntimeError(
        "Could not position all state pies "
        "without overlap."
    )


# =========================================================
# 11. PANEL A: ENLARGED INDIA MAP
#
# Full state and union territory names.
# Exact state genome counts.
# No overall mapped-genome annotation.
# =========================================================

map_layout_log = []


def draw_A(ax):

    panel_letter(ax, "A")

    india.plot(
        ax=ax,
        color=LAND,
        edgecolor=BORDER,
        linewidth=0.4
    )

    ax.set_axis_off()
    ax.set_aspect("equal")

    minx, miny, maxx, maxy = india.total_bounds

    dx = maxx-minx
    dy = maxy-miny
    midx = (minx+maxx)/2

    # Central map with dedicated side margins
    # for full state names.

    ax.set_xlim(
        midx-dx*1.13,
        midx+dx*1.13
    )

    ax.set_ylim(
        miny-dy*0.05,
        maxy+dy*0.05
    )

    ax.figure.canvas.draw()

    placed, maximum_radius = place_pies(ax)

    map_layout_log.append(
        f"Maximum pie radius: {maximum_radius} pt"
    )

    # -----------------------------------------------------
    # DISTRIBUTE FULL STATE NAMES INTO TWO LABEL COLUMNS
    # -----------------------------------------------------

    ordered = states.sort_values(
        "Map_X"
    ).reset_index(drop=True)

    split = int(np.ceil(len(ordered)/2))

    left_states = ordered.iloc[:split].copy()
    right_states = ordered.iloc[split:].copy()

    for group, side in [
        (left_states, "left"),
        (right_states, "right")
    ]:

        group = group.sort_values(
            "Map_Y",
            ascending=False
        )

        # Allocate label positions according to the
        # number of lines needed for each state name.

        labels = []

        for row in group.itertuples(index=False):

            label = (
                f"{row.State_name} ({row.Total:,})"
            )

            label = textwrap.fill(
                label,
                width=26,
                break_long_words=False
            )

            labels.append(label)

        heights = np.array([
            label.count("\n")+1
            for label in labels
        ], dtype=float)

        weights = heights+0.6

        positions = (
            0.97
            - 0.94
            * (np.cumsum(weights)-weights/2)
            / weights.sum()
        )

        for row, label, ypos in zip(
            group.itertuples(index=False),
            labels,
            positions
        ):

            if row.State_key in placed:

                pos = placed[row.State_key]

                target = ax.transData.inverted().transform(
                    (pos["x"], pos["y"])
                )

            else:

                target = (
                    row.Map_X,
                    row.Map_Y
                )

            if side == "left":

                xtext = 0.245
                align = "right"

            else:

                xtext = 0.755
                align = "left"

            ax.annotate(
                label,
                xy=target,
                xycoords="data",
                xytext=(xtext, ypos),
                textcoords="axes fraction",
                ha=align,
                va="center",
                fontsize=6.5,
                linespacing=1.0,
                color=TEXT,
                annotation_clip=False,
                arrowprops={
                    "arrowstyle": "-",
                    "linewidth": 0.35,
                    "color": "#87988B",
                    "shrinkA": 2,
                    "shrinkB": 1,
                    "connectionstyle": "arc3,rad=0"
                },
                zorder=3
            )

    # -----------------------------------------------------
    # STATE ANCHORS AND PROPORTIONAL PIE CHARTS
    # -----------------------------------------------------

    for row in states.itertuples(index=False):

        if row.Total == 0:

            ax.scatter(
                row.Map_X,
                row.Map_Y,
                s=2,
                color=BORDER,
                linewidths=0,
                zorder=4
            )

            continue

        p = placed[row.State_key]

        if abs(p["ox"])+abs(p["oy"]) > 0.1:

            ax.annotate(
                "",
                xy=(row.Map_X, row.Map_Y),
                xytext=(p["ox"], p["oy"]),
                textcoords="offset points",
                arrowprops={
                    "arrowstyle": "-",
                    "linewidth": 0.4,
                    "color": "#68776E"
                },
                zorder=4
            )

        drawing = make_pie(
            row.ECO,
            row.KPN,
            p["radius"]
        )

        artist = AnnotationBbox(
            drawing,
            (row.Map_X, row.Map_Y),
            xybox=(p["ox"], p["oy"]),
            xycoords="data",
            boxcoords="offset points",
            box_alignment=(0.5, 0.5),
            frameon=False,
            pad=0,
            annotation_clip=False,
            zorder=5
        )

        ax.add_artist(artist)

    handles = [
        Patch(
            facecolor=COLORS[s],
            edgecolor="none",
            label=NAMES[s]
        )
        for s in SPECIES
    ]

    species_legend(
        ax,
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.015),
        ncol=2,
        borderaxespad=0
    )

    # No "Mapped genomes" text.
    # No overall genome inventory printed on map.
    # No unnecessary map title.

    print(
        "State names labelled:",
        len(states)
    )


# =========================================================
# 12. PANEL B: MEAN ARG BURDEN
# =========================================================

def draw_B(ax):

    panel_letter(ax, "B")

    for j, species in enumerate(SPECIES):

        row = burden.loc[
            burden.Pathogen.eq(species)
        ].iloc[0]

        ax.bar(
            j,
            row.Mean,
            width=0.50,
            color=COLORS[species],
            linewidth=0
        )

        ax.errorbar(
            j,
            row.Mean,
            yerr=[
                [min(row.SD, row.Mean)],
                [row.SD]
            ],
            fmt="none",
            ecolor=TEXT,
            elinewidth=0.5,
            capsize=2,
            capthick=0.5
        )

        ax.text(
            j,
            row.Mean+row.SD+0.55,
            lancet_number(row.Mean),
            ha="center",
            fontsize=6.5
        )

    ax.set_xticks([0, 1])

    ax.set_xticklabels([
        "Escherichia\ncoli",
        "Klebsiella\npneumoniae"
    ], fontstyle="italic")

    ax.set_ylabel(
        "Distinct ARGs per genome"
    )

    ax.set_ylim(
        0,
        (burden.Mean+burden.SD).max()*1.25+0.5
    )

    format_axis(ax)


# =========================================================
# 13. PANEL C: FULL-WIDTH COLLECTION-YEAR HEATMAP
#
# Both species.
# All calendar years.
# Exact positive genome counts.
# Grey cells = no genomes available.
# =========================================================

def draw_C(fig, gs):

    nblocks = len(YEAR_BLOCKS)

    axes = []

    for i, block in enumerate(YEAR_BLOCKS):

        ax = fig.add_subplot(gs[i, 0])
        axes.append(ax)

        values = collection.loc[
            SPECIES,
            block
        ].to_numpy()

        masked = np.ma.masked_equal(
            values,
            0
        )

        im = ax.imshow(
            masked,
            cmap=GREEN_CMAP,
            norm=COLLECTION_NORM,
            aspect="auto",
            interpolation="none"
        )

        ax.set_yticks([0, 1])

        ax.set_yticklabels(
            [NAMES[s] for s in SPECIES],
            fontstyle="italic"
        )

        ax.set_xticks(
            np.arange(len(block))
        )

        ax.set_xticklabels(
            [str(y) for y in block],
            rotation=90,
            fontsize=6.5
        )

        ax.tick_params(
            axis="both",
            length=0,
            pad=2
        )

        # Fine white boundaries between individual years.

        ax.set_xticks(
            np.arange(
                -0.5,
                len(block),
                1
            ),
            minor=True
        )

        ax.set_yticks(
            [-0.5, 0.5, 1.5],
            minor=True
        )

        ax.grid(
            which="minor",
            color="white",
            linewidth=0.35
        )

        ax.tick_params(
            which="minor",
            bottom=False,
            left=False
        )

        for spine in ax.spines.values():
            spine.set_visible(False)

        # Label every cell containing genomes.
        # No zero-year text to avoid visual clutter.

        for r in range(2):

            for c in range(len(block)):

                number = int(values[r, c])

                if number == 0:
                    continue

                rgba = GREEN_CMAP(
                    COLLECTION_NORM(number)
                )

                luminance = (
                    0.2126*rgba[0]
                    + 0.7152*rgba[1]
                    + 0.0722*rgba[2]
                )

                label_color = (
                    "white"
                    if luminance < 0.45
                    else TEXT
                )

                ax.text(
                    c,
                    r,
                    str(number),
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color=label_color
                )

        if i == 0:

            panel_letter(ax, "C")

            ax.set_title(
                "Temporal distribution of genome collections",
                loc="center",
                fontsize=7,
                pad=6
            )

        if i == nblocks-1:

            ax.set_xlabel(
                "Collection year",
                labelpad=4
            )

    # Shared colour bar across the chronological blocks.

    cax = fig.add_subplot(
        gs[:, 1]
    )

    cb = fig.colorbar(
        im,
        cax=cax
    )

    cb.set_label(
        "Number of genomes",
        fontsize=7
    )

    cb.outline.set_linewidth(0.5)

    tick_values = [
        v for v in [
            0, 10, 25, 50,
            100, 200, 400,
            MAX_COLLECTION
        ]
        if v <= MAX_COLLECTION
    ]

    cb.set_ticks(
        sorted(set(tick_values))
    )

    cb.ax.tick_params(
        labelsize=6.5,
        width=0.5
    )

    axes[0].legend(
        handles=[
            Patch(
                facecolor=NO_GENOMES,
                edgecolor="none",
                label="No genomes available"
            )
        ],
        loc="lower right",
        bbox_to_anchor=(1.0, 1.14),
        fontsize=6.5
    )


# =========================================================
# 14. PANEL D: ANTIBIOTIC CLASS PREVALENCE
# =========================================================

def draw_D(ax):

    panel_letter(ax, "D")

    ordering = (
        class_counts.groupby("Class")
        .Positive_genomes.sum()
        .sort_values(ascending=True)
        .index.tolist()
    )

    y = np.arange(len(ordering))

    for species, offset in [
        ("ECO", -0.18),
        ("KPN", 0.18)
    ]:

        d = class_counts.loc[
            class_counts.Pathogen.eq(species)
        ].set_index("Class").reindex(ordering)

        ax.barh(
            y+offset,
            d.Prevalence_percent,
            height=0.32,
            color=COLORS[species],
            label=NAMES[species],
            linewidth=0
        )

    ax.set_yticks(y)

    ax.set_yticklabels([
        class_label(c)
        for c in ordering
    ])

    ax.set_xlim(0, 100)

    ax.set_xticks([
        0, 20, 40, 60, 80, 100
    ])

    ax.set_xlabel(
        "Genomes carrying resistance determinants (%)"
    )

    species_legend(
        ax,
        loc="lower right"
    )


# =========================================================
# 15. FINAL COMBINED FIGURE
#
# ENLARGED REVIEW ARTWORK
#
# A AND B SIDE BY SIDE
# C FULL WIDTH
# D FULL WIDTH
# =========================================================

fig_main = plt.figure(
    figsize=(260*MM, 300*MM)
)

# ---------------------------------------------------------
# TOP ROW: LARGE MAP + SPECIES ARG BURDEN
# ---------------------------------------------------------

top = fig_main.add_gridspec(
    1, 2,

    left=0.025,
    right=0.97,

    bottom=0.575,
    top=0.965,

    width_ratios=[3.4, 1],

    wspace=0.25
)

axA = fig_main.add_subplot(top[0, 0])
axB = fig_main.add_subplot(top[0, 1])

draw_B(axB)
draw_A(axA)

# ---------------------------------------------------------
# MIDDLE ROW: ALL COLLECTION YEARS
# ---------------------------------------------------------

middle = fig_main.add_gridspec(
    len(YEAR_BLOCKS),
    2,

    left=0.145,
    right=0.91,

    bottom=0.315,
    top=0.515,

    width_ratios=[1, 0.025],

    hspace=1.45,
    wspace=0.045
)

draw_C(
    fig_main,
    middle
)

# ---------------------------------------------------------
# BOTTOM ROW: ANTIBIOTIC CLASS PREVALENCE
# ---------------------------------------------------------

axD = fig_main.add_axes([
    0.15,
    0.045,
    0.79,
    0.215
])

draw_D(axD)

# =========================================================
# 16. PREPARE ENLARGED INDIVIDUAL INDIA MAP
# =========================================================

fig_map, ax = plt.subplots(
    figsize=(230*MM, 170*MM)
)

fig_map.subplots_adjust(
    left=0.025,
    right=0.975,
    bottom=0.07,
    top=0.96
)

draw_A(ax)

# Both map layouts verified before saving.

save(
    fig_main,
    MAIN,
    "Figure_1_FINAL_LANCET"
)

save(
    fig_map,
    PANELS,
    "Figure_1A_Geographical_distribution"
)

# =========================================================
# 17. OVERWRITE INDIVIDUAL PANEL B
# =========================================================

fig, ax = plt.subplots(
    figsize=(90*MM, 85*MM),
    layout="constrained"
)

draw_B(ax)

save(
    fig,
    PANELS,
    "Figure_1B_ARG_burden"
)

# =========================================================
# 18. OVERWRITE INDIVIDUAL PANEL C
#
# KEEP EXISTING FILENAME.
# CONTENT CHANGED TO COLLECTION HEATMAP.
# =========================================================

fig = plt.figure(
    figsize=(260*MM, 115*MM)
)

gs = fig.add_gridspec(
    len(YEAR_BLOCKS),
    2,

    left=0.145,
    right=0.91,

    bottom=0.16,
    top=0.87,

    width_ratios=[1, 0.025],

    hspace=1.4,
    wspace=0.045
)

draw_C(fig, gs)

save(
    fig,
    PANELS,
    "Figure_1C_Annual_ARG_burden"
)

# =========================================================
# 19. OVERWRITE INDIVIDUAL PANEL D
# =========================================================

fig, ax = plt.subplots(
    figsize=(
        180*MM,
        max(95, len(class_order)*4+25)*MM
    ),
    layout="constrained"
)

draw_D(ax)

save(
    fig,
    PANELS,
    "Figure_1D_Antibiotic_class_prevalence"
)

# =========================================================
# 20. EXISTING SUPPLEMENTARY ANNUAL COUNTS
# =========================================================

fig, ax = plt.subplots(
    figsize=(220*MM, 85*MM),
    layout="constrained"
)

for species, offset in [
    ("ECO", -0.18),
    ("KPN", 0.18)
]:

    d = annual_counts.loc[
        annual_counts.Pathogen.eq(species)
    ]

    ax.bar(
        d.Year+offset,
        d.Genomes,
        width=0.34,
        color=COLORS[species],
        label=NAMES[species],
        linewidth=0
    )

ax.set_xlabel("Collection year")
ax.set_ylabel("Number of genomes")

ax.xaxis.set_major_locator(
    MaxNLocator(integer=True, nbins=12)
)

format_axis(ax, integer=True)

species_legend(
    ax,
    loc="upper left"
)

save(
    fig,
    SUPP,
    "Supplementary_Annual_genome_counts"
)

# =========================================================
# 21. EXISTING SUPPLEMENTARY ARG BURDEN DISTRIBUTION
# =========================================================

fig, ax = plt.subplots(
    figsize=(115*MM, 80*MM),
    layout="constrained"
)

values = [
    df.loc[
        df.Pathogen.eq(s),
        "ARG_count"
    ].to_numpy()
    for s in SPECIES
]

boxes = ax.boxplot(
    values,

    positions=[1, 2],
    widths=0.42,
    patch_artist=True,
    showfliers=True,

    medianprops={
        "color": TEXT,
        "linewidth": 0.65
    },

    whiskerprops={
        "linewidth": 0.5
    },

    capprops={
        "linewidth": 0.5
    },

    flierprops={
        "markersize": 1.5,
        "markeredgewidth": 0.3,
        "markeredgecolor": TEXT,
        "alpha": 0.4
    }
)

for patch, species in zip(
    boxes["boxes"], SPECIES
):

    patch.set_facecolor(
        COLORS[species]
    )

    patch.set_edgecolor(TEXT)
    patch.set_linewidth(0.5)
    patch.set_alpha(0.85)

ax.set_xticks([1, 2])

ax.set_xticklabels(
    [NAMES[s] for s in SPECIES],
    fontstyle="italic"
)

ax.set_ylabel(
    "Distinct ARGs per genome"
)

ax.set_ylim(bottom=0)

format_axis(
    ax,
    integer=True
)

save(
    fig,
    SUPP,
    "Supplementary_ARG_burden_distribution"
)

# =========================================================
# 22. EXISTING SUPPLEMENTARY GEOGRAPHICAL COVERAGE
# =========================================================

fig, ax = plt.subplots(
    figsize=(150*MM, 55*MM),
    layout="constrained"
)

for i, species in enumerate(SPECIES):

    row = coverage.loc[
        coverage.Pathogen.eq(species)
    ].iloc[0]

    ax.barh(
        i,
        row.Mapped_genomes,
        color=COLORS[species],
        height=0.48
    )

    ax.barh(
        i,
        row.Unmapped_genomes,
        left=row.Mapped_genomes,
        color=NO_GENOMES,
        height=0.48
    )

ax.set_yticks([0, 1])

ax.set_yticklabels(
    [NAMES[s] for s in SPECIES],
    fontstyle="italic"
)

ax.invert_yaxis()

ax.set_xlabel("Number of genomes")

ax.legend(
    handles=[
        Patch(
            facecolor=COLORS["ECO"],
            label="Escherichia coli"
        ),
        Patch(
            facecolor=COLORS["KPN"],
            label="Klebsiella pneumoniae"
        ),
        Patch(
            facecolor=NO_GENOMES,
            label="Not mapped"
        )
    ],
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=3
)

save(
    fig,
    SUPP,
    "Supplementary_Geographical_coverage"
)

# =========================================================
# 23. FINAL SPECIES SUMMARY
# =========================================================

summary = []

for species in SPECIES:

    d = df.loc[
        df.Pathogen.eq(species)
    ]

    genes = set()

    for value in d.AMR_Genes:
        genes.update(parse_tokens(value))

    summary.append({
        "Pathogen": species,
        "Organism": NAMES[species],
        "Genomes": len(d),
        "Earliest_year": d.Year.min(),
        "Latest_year": d.Year.max(),
        "Pre_2005_genomes": d.Year.lt(2005).sum(),
        "Unique_ARG_symbols": len(genes),
        "Genomes_with_ARGs": d.ARG_count.gt(0).sum(),
        "Genomes_without_ARGs": d.ARG_count.eq(0).sum(),
        "Mean_ARGs_per_genome": d.ARG_count.mean(),
        "Median_ARGs_per_genome": d.ARG_count.median(),
        "State_assigned": d.State_key.ne("unassigned").sum(),
        "Mapped_on_figure": d.Mapped_on_figure.sum()
    })

summary = pd.DataFrame(summary)

# =========================================================
# 24. OVERWRITE EXISTING SOURCE DATA
# =========================================================

save_data(
    mismatch,
    "01_ARG_count_verification.tsv"
)

save_data(
    coverage,
    "02_Geographical_metadata_coverage.tsv"
)

save_data(
    state_counts,
    "03_State_genome_counts.tsv"
)

save_data(
    df[[
        "Assembly_Accession",
        "Pathogen",
        "Year",
        "State",
        "State_key",
        "Mapped_on_figure"
    ]],
    "04_Genome_geographical_mapping_audit.tsv"
)

save_data(
    burden,
    "05_Species_ARG_burden.tsv"
)

save_data(
    df[[
        "Assembly_Accession",
        "Pathogen",
        "Year",
        "ARG_count"
    ]],
    "06_Per_genome_ARG_burden.tsv"
)

save_data(
    annual,
    "07_Annual_ARG_burden.tsv"
)

save_data(
    classes.drop(columns="AMR_Classes"),
    "08_Per_genome_antibiotic_class_presence.tsv"
)

save_data(
    class_counts,
    "09_Antibiotic_class_prevalence.tsv"
)

save_data(
    annual_counts,
    "10_Annual_genome_counts.tsv"
)

save_data(
    summary,
    "11_Figure_1_final_species_summary.tsv"
)

# =========================================================
# 25. OVERWRITE EXISTING FIGURE LEGEND
# =========================================================

legend = f"""
Figure 1: Geographical and temporal distribution
of Escherichia coli and Klebsiella pneumoniae
genomes and their antimicrobial resistance
repertoires in India.

(A) Geographical distribution of genomes by state
and union territory. Pie areas are proportional
to genome counts. Sage green indicates Escherichia
coli and deep emerald teal indicates Klebsiella
pneumoniae. Numbers in parentheses represent the
total number of genomes matched to each region.
Regions with zero matched genomes are labelled
but are not represented by pies. Leader lines
connect labels and displaced pies to their
corresponding geographical locations.

(B) Mean number of distinct ARG symbols per genome.
Error bars represent one SD, with lower limits
truncated at zero where necessary.

(C) Annual genome collection counts from
{FIRST_YEAR} to {LAST_YEAR}, displayed in contiguous
chronological heatmap sections. Numbers indicate
genome counts. Increasing green colour intensity
indicates increasing counts, using a power-scaled
colour transformation. Grey cells indicate years
with no available genomes for the corresponding
species.

(D) Percentage of genomes carrying resistance
determinants belonging to individual antibiotic
classes. Genomes can contribute to multiple classes.

All {len(df):,} genomes were retained through
31 December 2025, without a lower-year cutoff.

Panel A represents the {len(mapped):,} genomes
matched to state boundaries. All genomes contribute
to panels B-D.

The distribution reflects the available NCBI
genome collection rather than population-level
surveillance coverage.

ARG=antimicrobial resistance gene.
SD=standard deviation.
"""

(LEGENDS / "Figure_1_legend.txt").write_text(
    legend.strip(),
    encoding="utf-8"
)

# =========================================================
# 26. OVERWRITE EXISTING QC DOCUMENTATION
# =========================================================

master_sha = hashlib.sha256(
    MASTER.read_bytes()
).hexdigest()

boundary_sha = hashlib.sha256(
    BOUNDARY.read_bytes()
).hexdigest()

report = f"""
FINAL LANCET FIGURE 1

Master database:
{MASTER}

Master SHA256:
{master_sha}

Total genomes: {len(df)}
Escherichia coli: {counts["ECO"]}
Klebsiella pneumoniae: {counts["KPN"]}

Earliest recorded year: {FIRST_YEAR}
Historical cutoff: 31 December 2025
Lower-year cutoff: NONE

Geographical metadata source:
{GEO}

Boundary source:
{BOUNDARY}

Boundary SHA256:
{boundary_sha}

Boundary name column:
{best_column}

Boundary regions labelled:
{len(states)}

Regions with positive genome counts:
{len(pies)}

Regions without matched genomes:
{len(states)-len(pies)}

Mapped genomes:
{len(mapped)}

Unmapped genomes:
{len(df)-len(mapped)}

Unmatched metadata state labels:
{unmatched}

Boundary geometries repaired in memory.
Original GeoJSON unchanged.

Geometry repair events:
{len(geometry_log)}

{chr(10).join(geometry_log)}

Map marker layout:
{chr(10).join(map_layout_log)}

All regions available in the boundary file
have been labelled. Historical or missing
administrative subdivisions require review.

State names and exact genome counts are shown.
Overall mapped-genome text removed from map.

Pie areas proportional to genome counts.

PANEL C

Collection-year heatmap replaces the annual
mean ARG burden curve.

All {len(YEARS)} calendar years retained.
Annual count matrix total: {collection.to_numpy().sum()}

Years with no genomes shown in grey.
No missing years imputed.
Shared power-scaled colour gradient, gamma=0.45.
Exact positive counts displayed.

The previous Panel C filename has been retained
to avoid creating additional files.

Annual ARG burden numerical data remain preserved.

FONT AND COLOURS

Font: Segoe UI
Body and legend: 6.5 pt
Axis labels: 7 pt
Panel letters: 8.5 pt bold
Line width: 0.5 pt

Escherichia coli: #83BD87
Klebsiella pneumoniae: #12645B

Full scientific names used.

Combined review artwork:
260 x 300 mm

Individual India map:
230 x 170 mm

JPEG resolution: 600 DPI.

Editable PDF and SVG also saved.

The enlarged review artwork requires a final
journal-size typography and layout check before
submission.

Historical collection dates remain as recorded
and may require metadata verification.

ARG burden represents distinct annotated gene
symbols per genome, not measured copies per cell.

NCBI genomic sampling is not nationally
representative.

No new alternative folders.
No new alternative filenames.
Original genomic master unchanged.
No additional statistical tests.
"""

(QC / "Figure_1_QC_and_limitations.txt").write_text(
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
# 27. FINAL OUTPUT SUMMARY
# =========================================================

print("\n" + "=" * 85)
print("FINAL LANCET FIGURE 1 COMPLETED")
print("=" * 85)

print("\nSPECIES SUMMARY")
print(summary.to_string(index=False))

print("\nGEOGRAPHICAL COVERAGE")
print(coverage.round(3).to_string(index=False))

print("\nTOTAL GENOMES:", len(df))
print("STATE / UT LABELS:", len(states))
print("STATES WITH PIE CHARTS:", len(pies))
print("MAPPED GENOMES:", len(mapped))
print("UNMAPPED GENOMES:", len(df)-len(mapped))

print("UNMATCHED STATE NAMES:", unmatched)
print("GEOMETRY REPAIR EVENTS:", len(geometry_log))

print("\nCOLLECTION-YEAR HEATMAP")
print("First year:", FIRST_YEAR)
print("Final year:", LAST_YEAR)
print("All calendar years:", len(YEARS))
print("Total heatmap genomes:", collection.to_numpy().sum())

print("\nFIGURE ARRANGEMENT")
print("A and B: SIDE BY SIDE")
print("C: FULL-WIDTH COLLECTION HEATMAP")
print("D: FULL-WIDTH CLASS PREVALENCE")

print("\nFont: Segoe UI")
print("Palette: APPROVED GREEN")
print("Resolution: 600 DPI")
print("Combined dimensions: 260 x 300 mm")
print("Map dimensions: 230 x 170 mm")

print("\nOriginal filenames retained: YES")
print("Original master modified: NO")
print("Alternative directories: NONE")

print("\nOUTPUT:", MAIN)