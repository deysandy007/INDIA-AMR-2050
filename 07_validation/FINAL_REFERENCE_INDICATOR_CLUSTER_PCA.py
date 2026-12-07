import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from pathlib import Path
from itertools import combinations
import shutil
import warnings

import numpy as np
import pandas as pd

from scipy.stats import pearsonr
from scipy.cluster.hierarchy import (
    linkage, dendrogram, fcluster, leaves_list
)
from scipy.spatial.distance import squareform

from statsmodels.tsa.stattools import adfuller, coint
from joblib import Parallel, delayed

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.colors import (
    LinearSegmentedColormap, Normalize
)
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import FuncFormatter

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(r"D:\India AMR")
FINAL = ROOT / "INDIA_AMR_FINAL_MANUSCRIPT"

SOURCE = FINAL / "05_FIGURE_SOURCE_DATA"
STATS = FINAL / "06_STATISTICAL_RESULTS"

OUT = STATS / "INDICATOR_CLUSTER_PCA"

FIGURES = (
    FINAL / "03_SUPPLEMENTARY_FIGURES" / "FIGURE_02"
)

QC = FINAL / "10_QC_AND_LIMITATIONS"
SCRIPTS = FINAL / "07_PYTHON_SCRIPTS"

HISTORICAL = SOURCE / "02_Expanded_historical_master.tsv"
REGISTRY = SOURCE / "01_Indicator_source_registry.tsv"

ASSOCIATIONS = (
    STATS / "06_Unique_significant_ARG_indicator_pairs.tsv"
)

for folder in [OUT, FIGURES, QC, SCRIPTS]:
    folder.mkdir(parents=True, exist_ok=True)

THREADS = 16
MIN_OVERLAP = 6
ALPHA = 0.05
CLUSTER_R = 0.5
CUTOFF = 2025

MM = 1 / 25.4
DPI = 600

TEXT = "#26362E"
GREEN = "#12645B"
LIGHT_GREEN = "#83BD87"
MISSING = "#E7E9E7"

CMAP = LinearSegmentedColormap.from_list(
    "Approved_correlation_palette",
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

CMAP.set_bad(MISSING)

NORM = Normalize(vmin=-1, vmax=1)

plt.rcParams.update({
    "font.family": "Segoe UI",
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
    "svg.fonttype": "none"
})

# =========================================================
# COMMON FUNCTIONS
# =========================================================

save_warnings = []


def save_table(frame, name, index=False):

    frame.to_csv(
        OUT / name,
        sep="\t",
        index=index,
        na_rep="NA",
        encoding="utf-8"
    )

    print("SAVED:", name)


def save_figure(fig, name):

    fig.savefig(
        FIGURES / f"{name}.jpg",
        dpi=DPI,
        pil_kwargs={
            "quality": 96,
            "subsampling": 0
        }
    )

    # Avoid interruption if a previous PDF or SVG
    # remains open in another Windows application.

    for extension in ["pdf", "svg"]:

        try:

            fig.savefig(
                FIGURES / f"{name}.{extension}"
            )

        except PermissionError:

            message = (
                f"Could not overwrite {name}.{extension}; "
                "file may be open."
            )

            save_warnings.append(message)
            print("WARNING:", message)

    plt.close(fig)

    print("SAVED FIGURE:", name)


def display_name(name):

    return (
        name.replace("Marine__", "Marine: ")
        .replace("_", " ")
    )


def number_format(value, position=None):

    return (
        f"{value:.2f}"
        .rstrip("0")
        .rstrip(".")
        .replace(".", "·")
    )


def add_axes_mm(fig, left, top, width, height):

    fw, fh = fig.get_size_inches()*25.4

    return fig.add_axes([
        left/fw,
        1-(top+height)/fh,
        width/fw,
        height/fh
    ])


def fig_text_mm(fig, x, y, text, **kwargs):

    fw, fh = fig.get_size_inches()*25.4

    fig.text(
        x/fw,
        1-y/fh,
        text,
        **kwargs
    )


def check_labels(ax, axis, name):

    ax.figure.canvas.draw()

    renderer = ax.figure.canvas.get_renderer()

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
            for a, b in zip(boxes[:-1], boxes[1:])
        ]

    else:

        boxes.sort(key=lambda b: b.x0)

        gaps = [
            b.x0-a.x1
            for a, b in zip(boxes[:-1], boxes[1:])
        ]

    if gaps:

        assert min(gaps) > 0, (
            f"Label overlap: {name}"
        )

    print("LABEL CHECK PASSED:", name)


# =========================================================
# 1. INDICATOR-INDICATOR CORRELATION
# =========================================================

def calculate_pair(name_a, name_b, years, a, b):

    keep = np.isfinite(a) & np.isfinite(b)

    yr = years[keep]
    x = a[keep].astype(float)
    y = b[keep].astype(float)

    result = {
        "Indicator_A": name_a,
        "Indicator_B": name_b,
        "Overlap_years": len(yr),
        "Years": ";".join(map(str, yr)),
        "First_year": int(yr[0]) if len(yr) else np.nan,
        "Last_year": int(yr[-1]) if len(yr) else np.nan,
        "Raw_Pearson_R": np.nan,
        "Raw_Pearson_P": np.nan,
        "ADF_A_P": np.nan,
        "ADF_B_P": np.nan,
        "Cointegration_P": np.nan,
        "First_differenced": False,
        "Calendar_gap_present": bool(
            np.any(np.diff(yr) != 1)
        ),
        "Differenced_across_gap": False,
        "Model_observations": 0,
        "Corrected_Pearson_R": np.nan,
        "Corrected_Pearson_P": np.nan,
        "Status": "",
        "Error": ""
    }

    if len(yr) < MIN_OVERLAP:

        result["Status"] = "Insufficient overlap"

        return result

    if np.unique(x).size < 2 or np.unique(y).size < 2:

        result["Status"] = "Constant series"

        return result

    try:

        r, p = pearsonr(x, y)

        result["Raw_Pearson_R"] = float(r)
        result["Raw_Pearson_P"] = float(p)

        # Standardise to reduce numerical scale effects.

        x = (x-x.mean())/x.std(ddof=1)
        y = (y-y.mean())/y.std(ddof=1)

        with warnings.catch_warnings():

            warnings.simplefilter("ignore")

            pa = float(adfuller(x)[1])
            pb = float(adfuller(y)[1])

        if not np.isfinite(pa) or not np.isfinite(pb):

            result["Status"] = "ADF unavailable"
            return result

        result["ADF_A_P"] = pa
        result["ADF_B_P"] = pb

        # Reference indicator-indicator methodology:
        # difference when both series are nonstationary
        # and cointegration is not supported.

        if pa >= ALPHA and pb >= ALPHA:

            with warnings.catch_warnings():

                warnings.simplefilter("ignore")

                pc = float(coint(y, x)[1])

            if not np.isfinite(pc):

                result["Status"] = "Cointegration unavailable"
                return result

            result["Cointegration_P"] = pc

            if pc >= ALPHA:

                x = np.diff(x)
                y = np.diff(y)

                result["First_differenced"] = True

                result["Differenced_across_gap"] = bool(
                    np.any(np.diff(yr) != 1)
                )

        result["Model_observations"] = len(x)

        if len(x) < MIN_OVERLAP:

            result["Status"] = (
                "Insufficient transformed observations"
            )

            return result

        if np.unique(x).size < 2 or np.unique(y).size < 2:

            result["Status"] = "Constant transformed series"

            return result

        rr, pp = pearsonr(x, y)

        if not np.isfinite(rr):

            result["Status"] = "Correlation unavailable"
            return result

        result["Corrected_Pearson_R"] = float(
            np.clip(rr, -1, 1)
        )

        result["Corrected_Pearson_P"] = float(pp)

        result["Status"] = "Computed"

    except Exception as exc:

        result["Status"] = "Test unavailable"
        result["Error"] = str(exc)

    return result


# =========================================================
# 2. CLUSTERED INDICATOR CORRELATION HEATMAP
# =========================================================

def plot_clustered_heatmap(matrix, tree, cluster_ids):

    n = len(matrix)

    # 3.4 mm physical space per indicator.

    cell = 3.4
    size = n*cell

    left = 85
    top = 37
    right = 25
    bottom = 100

    width = left+size+right
    height = top+size+bottom

    fig = plt.figure(
        figsize=(width*MM, height*MM),
        dpi=100
    )

    ax_top = add_axes_mm(
        fig, left, 10, size, 20
    )

    dendrogram(
        tree,
        ax=ax_top,
        no_labels=True,
        color_threshold=0,
        above_threshold_color=TEXT,
        link_color_func=lambda k: TEXT
    )

    ax_top.set_axis_off()

    order = leaves_list(tree)

    names = matrix.index[order].tolist()

    ordered = matrix.loc[names, names]

    ax = add_axes_mm(
        fig, left, top, size, size
    )

    ax.imshow(
        np.ma.masked_invalid(
            ordered.to_numpy(dtype=float)
        ),
        cmap=CMAP,
        norm=NORM,
        interpolation="none",
        aspect="equal"
    )

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))

    labels = [display_name(s) for s in names]

    ax.set_xticklabels(
        labels,
        rotation=90,
        fontsize=6.5,
        ha="center",
        va="top"
    )

    ax.set_yticklabels(
        labels,
        fontsize=6.5
    )

    ax.tick_params(
        axis="both",
        length=0,
        pad=3
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    ordered_clusters = [
        cluster_ids[name] for name in names
    ]

    for i in range(1, n):

        if ordered_clusters[i] != ordered_clusters[i-1]:

            ax.axvline(
                i-0.5,
                color=TEXT,
                linewidth=0.65
            )

            ax.axhline(
                i-0.5,
                color=TEXT,
                linewidth=0.65
            )

    cbax = add_axes_mm(
        fig,
        left+size+7,
        top+size*0.25,
        4,
        size*0.5
    )

    cb = fig.colorbar(
        ScalarMappable(cmap=CMAP, norm=NORM),
        cax=cbax
    )

    cb.set_ticks([-1, -0.5, 0, 0.5, 1])

    cb.ax.yaxis.set_major_formatter(
        FuncFormatter(number_format)
    )

    cb.set_label(
        "Time-series-corrected Pearson correlation"
    )

    cb.outline.set_linewidth(0.5)

    fig_text_mm(
        fig,
        left,
        5,
        "Indicator–indicator correlation",
        fontsize=7,
        ha="left",
        va="center"
    )

    fig_text_mm(
        fig,
        left,
        height-8,
        "Grey cells: correlation unavailable",
        fontsize=6.5,
        ha="left"
    )

    check_labels(ax, "x", "Indicator heatmap X")
    check_labels(ax, "y", "Indicator heatmap Y")

    fig.canvas.draw()

    renderer = fig.canvas.get_renderer()

    for label in ax.get_xticklabels():

        assert label.get_window_extent(renderer).y0 > 0

    for label in ax.get_yticklabels():

        assert label.get_window_extent(renderer).x0 > 0

    save_figure(
        fig,
        "Supplementary_Indicator_clustered_correlation"
    )

    return names


# =========================================================
# 3. PCA FROM THE CORRECTED CORRELATION MATRIX
#
# Missing pairwise correlations are NOT treated as
# observed zero correlations.
#
# Construct a complete correlation submatrix.
# Correct negative eigenvalues if necessary.
# =========================================================

def calculate_pca(matrix):

    selected = matrix.index.tolist()
    excluded = []

    # Deterministic complete-submatrix construction.
    # Remove indicator with the largest number of
    # unavailable pairwise correlations.
    #
    # Ties resolved alphabetically.

    while len(selected) > 2:

        sub = matrix.loc[selected, selected]

        missing_count = sub.isna().sum()

        if missing_count.max() == 0:
            break

        maximum = missing_count.max()

        candidates = sorted(
            missing_count[
                missing_count.eq(maximum)
            ].index
        )

        remove = candidates[0]

        excluded.append({
            "Predictor": remove,
            "Unavailable_correlations_at_removal": int(maximum),
            "Reason": "Incomplete PCA correlation matrix"
        })

        selected.remove(remove)

    sub = matrix.loc[selected, selected].copy()

    if len(selected) < 2 or sub.isna().any().any():

        raise RuntimeError(
            "A complete PCA correlation submatrix "
            "could not be constructed."
        )

    R = sub.to_numpy(dtype=float)

    R = (R+R.T)/2

    np.fill_diagonal(R, 1.0)

    eig_before, vec_before = np.linalg.eigh(R)

    # Pairwise correlation matrices may not be
    # positive semidefinite because different pairs
    # have different years and transformations.
    #
    # Apply eigenvalue clipping and diagonal
    # renormalisation for PCA only.

    clipped = np.maximum(eig_before, 0)

    R_psd = (
        vec_before
        @ np.diag(clipped)
        @ vec_before.T
    )

    sd = np.sqrt(np.diag(R_psd))

    R_psd = R_psd / np.outer(sd, sd)

    R_psd = (R_psd+R_psd.T)/2

    np.fill_diagonal(R_psd, 1.0)

    correction = R_psd-R

    eig, vectors = np.linalg.eigh(R_psd)

    order = np.argsort(eig)[::-1]

    eig = np.maximum(eig[order], 0)
    vectors = vectors[:, order]

    # Deterministic signs for PCA components.

    for j in range(vectors.shape[1]):

        largest = np.argmax(
            np.abs(vectors[:, j])
        )

        if vectors[largest, j] < 0:

            vectors[:, j] *= -1

    explained = 100*eig/eig.sum()

    component_names = [
        f"PC{i}"
        for i in range(1, len(eig)+1)
    ]

    variance = pd.DataFrame({
        "Component": component_names,
        "Eigenvalue": eig,
        "Explained_variance_percent": explained,
        "Cumulative_variance_percent": np.cumsum(explained)
    })

    loadings = pd.DataFrame(
        vectors*np.sqrt(eig),
        index=selected,
        columns=component_names
    )

    weights = pd.DataFrame(
        vectors,
        index=selected,
        columns=component_names
    )

    diagnostics = {
        "PCA_indicators": len(selected),
        "PCA_excluded_indicators": len(excluded),
        "Minimum_original_eigenvalue": float(eig_before.min()),
        "Negative_eigenvalues": int((eig_before < -1e-10).sum()),
        "Maximum_absolute_PSD_adjustment": float(
            np.max(np.abs(correction))
        ),
        "Mean_absolute_PSD_adjustment": float(
            np.mean(np.abs(correction))
        ),
        "Frobenius_adjustment": float(
            np.linalg.norm(correction)
        )
    }

    save_table(
        sub.rename_axis("Predictor"),
        "08_PCA_original_correlation_matrix.tsv",
        index=True
    )

    save_table(
        pd.DataFrame(
            R_psd,
            index=selected,
            columns=selected
        ).rename_axis("Predictor"),
        "09_PCA_adjusted_correlation_matrix.tsv",
        index=True
    )

    save_table(
        variance,
        "10_PCA_explained_variance.tsv"
    )

    save_table(
        loadings.rename_axis("Predictor"),
        "11_PCA_all_component_loadings.tsv",
        index=True
    )

    save_table(
        weights.rename_axis("Predictor"),
        "12_PCA_eigenvectors.tsv",
        index=True
    )

    save_table(
        pd.DataFrame(
            excluded,
            columns=[
                "Predictor",
                "Unavailable_correlations_at_removal",
                "Reason"
            ]
        ),
        "13_PCA_excluded_indicators.tsv"
    )

    save_table(
        pd.DataFrame([diagnostics]),
        "14_PCA_matrix_diagnostics.tsv"
    )

    return variance, loadings, diagnostics


# =========================================================
# 4. PCA SCREE AND CUMULATIVE VARIANCE
# =========================================================

def plot_scree(variance):

    x = np.arange(1, len(variance)+1)

    fig, ax1 = plt.subplots(
        figsize=(155*MM, 90*MM)
    )

    fig.subplots_adjust(
        left=0.14,
        right=0.85,
        bottom=0.16,
        top=0.92
    )

    ax1.bar(
        x,
        variance.Explained_variance_percent,
        color=LIGHT_GREEN,
        linewidth=0
    )

    ax1.set_ylabel(
        "Explained variance (%)"
    )

    ax1.set_xlabel(
        "Principal component"
    )

    ax1.set_ylim(bottom=0)

    ax2 = ax1.twinx()

    ax2.spines["right"].set_visible(True)

    ax2.plot(
        x,
        variance.Cumulative_variance_percent,
        color=GREEN,
        linewidth=1,
        marker="o",
        markersize=1.8
    )

    ax2.set_ylabel(
        "Cumulative explained variance (%)"
    )

    ax2.set_ylim(0, 105)

    ax1.set_xlim(0.3, len(x)+0.7)

    ax1.legend(
        handles=[
            plt.Line2D(
                [0], [0],
                color=LIGHT_GREEN,
                linewidth=5,
                label="Individual component"
            ),
            plt.Line2D(
                [0], [0],
                color=GREEN,
                linewidth=1,
                label="Cumulative variance"
            )
        ],
        loc="center right"
    )

    save_figure(
        fig,
        "Supplementary_Indicator_PCA_scree"
    )


# =========================================================
# 5. PCA LOADING HEATMAP
#
# First two components shown for visualisation.
# ALL component loadings saved numerically.
# =========================================================

def plot_loadings(loadings, registry, variance):

    domain_map = (
        registry.set_index("Predictor").Domain
    )

    order = pd.DataFrame({
        "Predictor": loadings.index,
        "Domain": loadings.index.map(domain_map)
    }).sort_values([
        "Domain",
        "Predictor"
    ])

    plotted = loadings.loc[
        order.Predictor,
        ["PC1", "PC2"]
    ]

    n = len(plotted)

    row_height = 3.6

    height = 25+n*row_height+20
    width = 155

    fig = plt.figure(
        figsize=(width*MM, height*MM),
        dpi=100
    )

    ax = add_axes_mm(
        fig, 80, 17, 42, n*row_height
    )

    im = ax.imshow(
        plotted.to_numpy(),
        cmap=CMAP,
        norm=NORM,
        interpolation="none",
        aspect="auto"
    )

    ax.set_yticks(np.arange(n))

    ax.set_yticklabels([
        display_name(x)
        for x in plotted.index
    ])

    pc1 = variance.iloc[0].Explained_variance_percent
    pc2 = variance.iloc[1].Explained_variance_percent

    ax.set_xticks([0, 1])

    ax.set_xticklabels([
        f"PC1 ({number_format(pc1)}%)",
        f"PC2 ({number_format(pc2)}%)"
    ])

    ax.xaxis.tick_top()

    ax.tick_params(
        axis="both",
        length=0,
        pad=3
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    domains = order.Domain.tolist()

    for i in range(1, n):

        if domains[i] != domains[i-1]:

            ax.axhline(
                i-0.5,
                color=TEXT,
                linewidth=0.6
            )

    cax = add_axes_mm(
        fig, 131, 25, 4,
        min(70, n*row_height-10)
    )

    cb = fig.colorbar(
        im,
        cax=cax
    )

    cb.set_ticks([-1, -0.5, 0, 0.5, 1])

    cb.ax.yaxis.set_major_formatter(
        FuncFormatter(number_format)
    )

    cb.set_label("Component loading")

    check_labels(
        ax, "y", "PCA indicator labels"
    )

    save_figure(
        fig,
        "Supplementary_Indicator_PCA_loadings"
    )


# =========================================================
# MAIN ANALYSIS
# =========================================================

def main():

    print("="*85)
    print("FINAL REFERENCE INDICATOR CLUSTERING AND PCA")
    print("="*85)

    for path in [
        HISTORICAL, REGISTRY, ASSOCIATIONS
    ]:
        assert path.is_file(), path

    historical = pd.read_csv(
        HISTORICAL,
        sep="\t",
        low_memory=False
    )

    registry = pd.read_csv(
        REGISTRY,
        sep="\t",
        low_memory=False
    )

    associations = pd.read_csv(
        ASSOCIATIONS,
        sep="\t",
        low_memory=False
    )

    assert historical.shape == (76, 68)
    assert len(registry) == 67
    assert len(associations) == 452
    assert registry.Predictor.is_unique
    assert historical.Year.is_unique
    assert historical.Year.max() <= CUTOFF

    historical = historical.sort_values("Year")

    names = sorted(registry.Predictor.tolist())

    assert set(names) == (
        set(historical.columns)-{"Year"}
    )

    assert set(associations.Predictor).issubset(
        names
    )

    values = historical[names].apply(
        pd.to_numeric,
        errors="raise"
    )

    values = values.replace(
        [np.inf, -np.inf],
        np.nan
    )

    years = historical.Year.to_numpy(dtype=int)

    print("Indicators:", len(names))
    print("Domains:", registry.Domain.nunique())
    print("Historical years:", years.min(), "-", years.max())
    print("ARG associations preserved:", len(associations))
    print("CPU workers:", THREADS)

    # =====================================================
    # 6. ALL PAIRWISE CORRELATIONS
    # =====================================================

    combinations_list = list(
        combinations(names, 2)
    )

    print(
        "\nINDICATOR PAIRS:",
        len(combinations_list)
    )

    records = Parallel(
        n_jobs=THREADS,
        backend="loky",
        verbose=10
    )(
        delayed(calculate_pair)(
            a,
            b,
            years,
            values[a].to_numpy(dtype=float),
            values[b].to_numpy(dtype=float)
        )
        for a, b in combinations_list
    )

    audit = pd.DataFrame(records)

    assert len(audit) == 2211

    save_table(
        audit,
        "01_All_indicator_pair_tests.tsv"
    )

    print("\nPAIRWISE TEST STATUS")
    print(audit.Status.value_counts().to_string())

    corrected = pd.DataFrame(
        np.nan,
        index=names,
        columns=names
    )

    raw = corrected.copy()

    overlap = corrected.copy()

    for name in names:

        if values[name].nunique() > 1:

            corrected.loc[name, name] = 1.0
            raw.loc[name, name] = 1.0

        overlap.loc[name, name] = (
            values[name].notna().sum()
        )

    for row in audit.itertuples(index=False):

        a = row.Indicator_A
        b = row.Indicator_B

        corrected.loc[a, b] = row.Corrected_Pearson_R
        corrected.loc[b, a] = row.Corrected_Pearson_R

        raw.loc[a, b] = row.Raw_Pearson_R
        raw.loc[b, a] = row.Raw_Pearson_R

        overlap.loc[a, b] = row.Overlap_years
        overlap.loc[b, a] = row.Overlap_years

    save_table(
        raw.rename_axis("Predictor"),
        "02_Raw_indicator_correlation_matrix.tsv",
        index=True
    )

    save_table(
        corrected.rename_axis("Predictor"),
        "03_Corrected_indicator_correlation_matrix.tsv",
        index=True
    )

    save_table(
        overlap.rename_axis("Predictor"),
        "04_Indicator_overlap_year_matrix.tsv",
        index=True
    )

    strong = audit.loc[
        audit.Corrected_Pearson_R.abs().gt(CLUSTER_R)
    ].copy()

    save_table(
        strong,
        "05_Strong_indicator_correlations.tsv"
    )

    # =====================================================
    # 7. HIERARCHICAL CLUSTERING
    #
    # Complete linkage ensures every pair within
    # a multi-indicator cluster satisfies |r| > 0.5.
    #
    # Unavailable correlations assigned maximum
    # dissimilarity for clustering only.
    # =====================================================

    distance = 1-corrected.abs()

    distance = distance.fillna(1.0)

    D = distance.to_numpy(dtype=float)

    D = (D+D.T)/2
    D = np.clip(D, 0, 1)

    np.fill_diagonal(D, 0)

    tree = linkage(
        squareform(D),
        method="complete",
        optimal_ordering=True
    )

    labels = fcluster(
        tree,
        t=np.nextafter(
            1-CLUSTER_R, 0.0
        ),
        criterion="distance"
    )

    order = leaves_list(tree)

    # Relabel clusters in dendrogram order.

    ordered_cluster_ids = list(
        dict.fromkeys(labels[order])
    )

    renumber = {
        old: f"C{i:02d}"
        for i, old in enumerate(
            ordered_cluster_ids,
            start=1
        )
    }

    cluster_ids = {
        name: renumber[labels[i]]
        for i, name in enumerate(names)
    }

    clusters = registry[[
        "Predictor",
        "Domain",
        "Observed_years"
    ]].copy()

    clusters["Cluster"] = (
        clusters.Predictor.map(cluster_ids)
    )

    clusters["Cluster_size"] = (
        clusters.groupby("Cluster")
        .Predictor.transform("size")
    )

    clusters["Dendrogram_order"] = (
        clusters.Predictor.map({
            names[j]: i+1
            for i, j in enumerate(order)
        })
    )

    clusters = clusters.sort_values(
        "Dendrogram_order"
    )

    # Verify every internal cluster correlation.

    for cluster, group in clusters.groupby("Cluster"):

        members = group.Predictor.tolist()

        if len(members) <= 1:
            continue

        sub = corrected.loc[
            members, members
        ].to_numpy()

        upper = sub[
            np.triu_indices(len(members), k=1)
        ]

        assert np.isfinite(upper).all()

        assert (np.abs(upper) > CLUSTER_R).all(), (
            f"Cluster threshold violation: {cluster}"
        )

    save_table(
        clusters,
        "06_Indicator_cluster_memberships.tsv"
    )

    cluster_summary = (
        clusters.groupby("Cluster")
        .agg(
            Indicators=("Predictor", "size"),
            Domains=("Domain", "nunique"),
            Members=(
                "Predictor",
                lambda x: ";".join(x)
            )
        )
        .reset_index()
    )

    save_table(
        cluster_summary,
        "07_Indicator_cluster_summary.tsv"
    )

    print("\nCLUSTER SUMMARY")

    print(
        cluster_summary[[
            "Cluster", "Indicators", "Domains"
        ]].to_string(index=False)
    )

    print("Total clusters:", len(cluster_summary))

    print(
        "Multi-indicator clusters:",
        cluster_summary.Indicators.gt(1).sum()
    )

    print(
        "Singleton clusters:",
        cluster_summary.Indicators.eq(1).sum()
    )

    # =====================================================
    # 8. PCA
    # =====================================================

    variance, loadings, diagnostics = calculate_pca(
        corrected
    )

    print("\nPCA DIAGNOSTICS")

    for key, value in diagnostics.items():

        print(key, ":", value)

    print("\nFIRST TEN PRINCIPAL COMPONENTS")

    print(
        variance.head(10)
        .round(4)
        .to_string(index=False)
    )

    # =====================================================
    # 9. ARG INDICATOR-CLUSTER BREADTH
    #
    # Descriptive preliminary analysis.
    # No ARG or association removed.
    # =====================================================

    tagged = associations.merge(
        clusters[[
            "Predictor",
            "Cluster",
            "Cluster_size"
        ]],
        on="Predictor",
        how="left",
        validate="many_to_one"
    )

    assert len(tagged) == 452
    assert tagged.Cluster.notna().all()

    save_table(
        tagged,
        "15_ARG_associations_with_indicator_clusters.tsv"
    )

    breadth = (
        tagged.groupby(["Pathogen", "ARG"])
        .agg(
            Associated_indicators=("Predictor", "nunique"),
            Associated_domains=("Domain", "nunique"),
            Associated_clusters=("Cluster", "nunique")
        )
        .reset_index()
    )

    assert len(breadth) == 101

    save_table(
        breadth,
        "16_Preforecast_ARG_indicator_breadth.tsv"
    )

    # Preliminary representative indicators.
    #
    # Highest absolute raw Pearson correlation
    # for each ARG within each indicator cluster.
    #
    # No forecasting restriction applied here.
    # Sensitivity analysis will use this table later.

    tagged["Absolute_raw_Pearson_R"] = (
        tagged.Raw_Pearson_R.abs()
    )

    representatives = (
        tagged.sort_values(
            [
                "Absolute_raw_Pearson_R",
                "Predictor"
            ],
            ascending=[False, True]
        )
        .drop_duplicates([
            "Pathogen",
            "ARG",
            "Cluster"
        ])
    )

    save_table(
        representatives,
        "17_Preliminary_representative_indicators.tsv"
    )

    print("\nARG INDICATOR BREADTH")

    print(
        breadth.groupby("Pathogen")
        .agg(
            ARGs=("ARG", "size"),
            Median_domains=("Associated_domains", "median"),
            Median_clusters=("Associated_clusters", "median")
        )
        .to_string()
    )

    print(
        "Preliminary representative relationships:",
        len(representatives)
    )

    # =====================================================
    # 10. SUPPLEMENTARY FIGURES
    # =====================================================

    plot_clustered_heatmap(
        corrected,
        tree,
        cluster_ids
    )

    plot_scree(variance)

    plot_loadings(
        loadings,
        registry,
        variance
    )

    # =====================================================
    # 11. DOCUMENT IMPLEMENTATION AND LIMITATIONS
    # =====================================================

    report = f"""
REFERENCE INDICATOR CLUSTERING AND PCA

Reference:
Baker et al., Nature Communications 17, 10744 (2026)
DOI: 10.1038/s41467-026-78346-7

Historical indicators: 67
Historical period: 1950-2025
Indicator domains: 9
Pairwise comparisons: {len(audit)}

Computed corrected correlations:
{audit.Status.eq("Computed").sum()}

Unavailable corrected correlations:
{audit.Status.ne("Computed").sum()}

First-differenced indicator pairs:
{audit.First_differenced.sum()}

Differenced pairs involving calendar gaps:
{audit.Differenced_across_gap.sum()}

Strong absolute correlations above 0.5:
{len(strong)}

CORRELATION METHOD

Pearson correlation on overlapping observations.
ADF stationarity testing at p=0.05.
Engle-Granger cointegration testing when both
indicator series are nonstationary.
First-order differencing if not cointegrated.

All historical overlapping years used.
Minimum six observations before and after
transformation, consistent with the existing
reference association implementation.

The reference article does not fully specify
the overlap handling for indicator pairs.

Cointegration direction determined by
alphabetical ordering of indicator names.

No additional historical imputation.
No correlation p-value filtering for clustering.

CLUSTERING

Distance: 1 minus absolute corrected Pearson r.

Complete linkage used as a documented
implementation decision.

Unavailable correlations assigned distance 1
for clustering only. Original missing
correlations retained in numerical matrices.

Cluster threshold: absolute r > 0.5.

Total clusters:
{len(cluster_summary)}

Multi-indicator clusters:
{cluster_summary.Indicators.gt(1).sum()}

Singleton clusters:
{cluster_summary.Indicators.eq(1).sum()}

PCA

PCA computed from a complete submatrix of the
time-series-corrected indicator correlation matrix.

Indicators with unavailable pairwise correlations
were removed iteratively from the PCA matrix only.

This does not remove indicators from the original
database, association analysis or forecasting.

PCA matrix may be non-positive-semidefinite because
different correlations use different years and
time-series transformations.

Negative eigenvalues clipped to zero and diagonal
renormalised before eigendecomposition.

PCA matrix diagnostics:

{pd.DataFrame([diagnostics]).to_string(index=False)}

All principal components and loadings saved.
No arbitrary cumulative variance cutoff imposed.

First two components shown in loading artwork
for visualisation only.

This is correlation-based PCA.
Annual observation scores are not generated
because a single shared observation matrix
does not underlie the corrected correlations.

This implementation is an adaptation of the
published PCA description, not an independently
verified reproduction of the authors' PCA code.

ARG CLUSTER BREADTH

All 452 significant associations retained.
All 101 species-specific associated ARGs retained.

Preliminary representative associations:
{len(representatives)}

Representatives selected using highest absolute
raw Pearson correlation per ARG and cluster.

This table is for subsequent sensitivity analysis,
not a primary forecasting eligibility filter.

Forecastable-trait component specificity and
5000-permutation testing not yet performed.
These require completed forecasting results.

No modification of Figure 1.
No modification of Figure 2.
No modification of original association results.
No modification of historical indicator values.
No 2050 forecasts generated.

FIGURE EXPORT WARNINGS

{chr(10).join(save_warnings) if save_warnings else "None"}
"""

    (QC / "Indicator_clustering_PCA_methods.txt").write_text(
        report.strip(),
        encoding="utf-8"
    )

    destination = SCRIPTS / Path(__file__).name

    if Path(__file__).resolve() != destination.resolve():

        shutil.copy2(
            Path(__file__),
            destination
        )

    # =====================================================
    # 12. FINAL SUMMARY
    # =====================================================

    print("\n" + "="*85)

    print("FINAL INDICATOR CLUSTERING AND PCA COMPLETED")

    print("="*85)

    print("Historical indicators:", len(names))

    print("Planned indicator pairs:", len(audit))

    print(
        "Computed correlations:",
        audit.Status.eq("Computed").sum()
    )

    print(
        "Unavailable correlations:",
        audit.Status.ne("Computed").sum()
    )

    print(
        "First-differenced pairs:",
        audit.First_differenced.sum()
    )

    print("Strong indicator pairs:", len(strong))

    print("Total clusters:", len(cluster_summary))

    print(
        "Multi-indicator clusters:",
        cluster_summary.Indicators.gt(1).sum()
    )

    print(
        "Singleton clusters:",
        cluster_summary.Indicators.eq(1).sum()
    )

    print(
        "PCA indicators:",
        diagnostics["PCA_indicators"]
    )

    print(
        "PCA-only exclusions:",
        diagnostics["PCA_excluded_indicators"]
    )

    print(
        "Maximum PCA matrix adjustment:",
        diagnostics["Maximum_absolute_PSD_adjustment"]
    )

    print(
        "PC1 explained variance:",
        round(
            variance.iloc[0].Explained_variance_percent, 3
        )
    )

    print(
        "PC2 explained variance:",
        round(
            variance.iloc[1].Explained_variance_percent, 3
        )
    )

    print(
        "PC1 and PC2 cumulative variance:",
        round(
            variance.iloc[1].Cumulative_variance_percent, 3
        )
    )

    print(
        "Original significant associations:",
        len(associations)
    )

    print(
        "Preliminary representatives:",
        len(representatives)
    )

    print("Primary associations removed: NONE")
    print("Historical values imputed: NO")
    print("Additional ARG eligibility thresholds: NONE")
    print("Figure 1 modified: NO")
    print("Figure 2 modified: NO")
    print("2050 forecasts generated: NO")

    print("\nSTATISTICAL OUTPUT:", OUT)

    print("\nSUPPLEMENTARY FIGURES:", FIGURES)


if __name__ == "__main__":

    main()