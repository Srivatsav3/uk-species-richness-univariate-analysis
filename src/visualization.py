"""Histograms, box plots, KDE, ECDF and normal Q-Q plots, saved as PNG files.

Whole-number counts such as species richness get one bar per value (or per
`bin_width` values), so bars are not split by empty bins. Each figure shows the
sample size, the source of the data, and the mean and median. Figures are drawn
with matplotlib's non-interactive Agg backend and always closed after saving.

Box plots use the same quartiles and IQR fences as src/outlier_detection.py, so a
point beyond a whisker is exactly a site that rule flags for review. It is a prompt
to look, not a verdict (docs/data_definitions.txt, FIGURES).

The density (KDE) plot smooths counts, so it is drawn over the histogram bars and
says so; the ECDF is a step function that needs no smoothing; the Q-Q plot compares
the sorted values with normal quantiles. Constant and very small samples are drawn
with a note, and empty data is an error.

Run with: python -m src.visualization
[--plot histogram|boxplot|kde|ecdf|qq|both|all] [--source LABEL] [--bin-width N]
[--whisker-multiplier K] [--group-by COLUMN] [--bandwidth H]
"""

import argparse
import math
import textwrap
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only: no windows, safe on machines with no display

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import MaxNLocator, PercentFormatter  # noqa: E402
from scipy.stats import gaussian_kde, norm  # noqa: E402

from src.analysis import (
    COMPARABLE_EFFORT_RATIO,
    RICHNESS_FILE,
    UNKNOWN_HABITAT,
    UNKNOWN_REGION,
    habitat_labels,
    rate_eligibility,
    region_labels,
    regional_summary,
)  # noqa: E402
from src.analysis import DEFAULT_OUTPUT as ANALYSIS_DIR  # noqa: E402
from src.config import ROOT, load_config  # noqa: E402
from src.outlier_detection import IQR_MULTIPLIER  # noqa: E402
from src.statistics import (  # noqa: E402
    DEFAULT_COLUMN,
    QUARTILE_METHOD,
    clean_values,
    read_column,
)

DEFAULT_OUTPUT = ROOT / "outputs" / "figures"
MEAN_COLOUR, MEDIAN_COLOUR, BAR_COLOUR = "#b2182b", "#1b5e9b", "#8fbf9f"
MAX_TICKS = 12


@dataclass(frozen=True)
class HistogramConfig:
    """How the histogram is binned and labelled.

    bins: None (automatic), a number of bins, or explicit edges. bin_width: the
    width of every bin; it takes the place of `bins`. discrete: True or False to
    force whole-number binning, None to detect it (every value a whole number).
    For discrete data a bin is `bin_width` whole numbers wide, and at most
    `max_bars` bars are drawn (wider bins are chosen automatically beyond that).
    """

    bins: int | tuple[float, ...] | None = None
    bin_width: float | None = None
    discrete: bool | None = None
    max_bars: int = 40
    title: str | None = None
    xlabel: str = "Species richness (species recorded per site)"
    ylabel: str = "Number of sites"
    unit: str = "sites"
    figsize: tuple[float, float] = (8.0, 4.8)
    dpi: int = 150

    def __post_init__(self):
        if self.bin_width is not None and not (
            math.isfinite(self.bin_width) and self.bin_width > 0
        ):
            raise ValueError(f"bin_width must be positive, got {self.bin_width}")
        if self.bin_width is not None and self.bins is not None:
            raise ValueError("give bins or bin_width, not both")
        if isinstance(self.bins, bool) or (
            isinstance(self.bins, int) and self.bins < 1
        ):
            raise ValueError(f"bins must be at least 1, got {self.bins}")
        if not isinstance(self.bins, int | type(None)):
            edges = np.asarray(self.bins, dtype=float)
            if len(edges) < 2 or not np.all(np.diff(edges) > 0):
                raise ValueError("bin edges must be increasing, at least two")
        if self.max_bars < 1:
            raise ValueError("max_bars must be at least 1")
        if self.dpi < 50:
            raise ValueError("dpi must be at least 50")


def is_discrete(values: np.ndarray) -> bool:
    """True when every value is a whole number (a count)."""
    return len(values) > 0 and bool(np.all(values == np.round(values)))


def histogram_bins(values, config: HistogramConfig | None = None) -> np.ndarray:
    """Bin edges for `values`.

    Whole-number data: edges sit half-way between integers, so each bar is
    centred on its value(s) and no bar is split. Other data: numpy's rules.
    """
    config = config or HistogramConfig()
    data, _ = clean_values(values)
    if len(data) == 0:
        raise ValueError("no values to plot")
    lo, hi = float(data.min()), float(data.max())

    if isinstance(config.bins, tuple | list | np.ndarray):
        edges = np.asarray(config.bins, dtype=float)
        if lo < edges[0] or hi > edges[-1]:
            raise ValueError(
                f"bin edges [{edges[0]:g}, {edges[-1]:g}] do not cover the data "
                f"[{lo:g}, {hi:g}]"
            )
        return edges

    discrete = is_discrete(data) if config.discrete is None else config.discrete
    if discrete:
        if config.discrete and not is_discrete(data):
            raise ValueError("discrete=True but some values are not whole numbers")
        if config.bins is not None:
            raise ValueError("a number of bins cannot be used with discrete data")
        width = config.bin_width if config.bin_width is not None else 1
        if width != int(width):
            raise ValueError("bin_width must be a whole number for count data")
        width = int(width)
        span = int(hi) - int(lo) + 1
        if config.bin_width is None and span > config.max_bars:
            width = math.ceil(span / config.max_bars)
        count = math.ceil(span / width)
        start = int(lo) - 0.5
        return start + width * np.arange(count + 1)

    if config.bin_width is not None:
        count = max(1, math.ceil((hi - lo) / config.bin_width))
        return lo + config.bin_width * np.arange(count + 1)
    if hi == lo:
        return np.array([lo - 0.5, hi + 0.5])
    return np.histogram_bin_edges(data, bins=config.bins or "auto")


def _x_ticks(edges: np.ndarray, discrete: bool) -> tuple[np.ndarray, list[str] | None]:
    """Tick positions (and labels) that read cleanly for the bars drawn."""
    if not discrete:
        return np.array([]), None
    width = int(round(edges[1] - edges[0]))
    centres = (edges[:-1] + edges[1:]) / 2
    first = int(round(edges[0] + 0.5))
    labels = [
        (
            str(first + i * width)
            if width == 1
            else f"{first + i * width}-{first + (i + 1) * width - 1}"
        )
        for i in range(len(centres))
    ]
    step = math.ceil(len(centres) / MAX_TICKS)
    return centres[::step], labels[::step]


def draw_histogram(
    values, source: str, config: HistogramConfig | None = None
) -> Figure:
    """Build the figure. The caller owns it and must close it (plot_histogram does)."""
    config = config or HistogramConfig()
    if not source or not source.strip():
        raise ValueError("a source label is required (what data is this?)")
    data, n_missing = clean_values(values)
    if len(data) == 0:
        raise ValueError("no values to plot")
    edges = histogram_bins(data, config)
    discrete = (
        is_discrete(data) if config.discrete is None else config.discrete
    ) and not isinstance(config.bins, tuple | list | np.ndarray)
    mean, median = float(np.mean(data)), float(np.median(data))

    fig, ax = plt.subplots(figsize=config.figsize, dpi=config.dpi)
    try:
        ax.hist(data, bins=edges, color=BAR_COLOUR, edgecolor="white", linewidth=1)
        ax.axvline(mean, color=MEAN_COLOUR, lw=2, label=f"Mean = {mean:.2f}")
        ax.axvline(
            median, color=MEDIAN_COLOUR, lw=2, ls="--", label=f"Median = {median:g}"
        )
        fig.suptitle(
            config.title or "Distribution of species richness across sites",
            fontsize=14,
            fontweight="bold",
            x=0.01,
            ha="left",
        )
        ax.set_title(f"Source: {source.strip()}", fontsize=10, color="#444", loc="left")
        ax.set_xlabel(config.xlabel, fontsize=11)
        ax.set_ylabel(config.ylabel, fontsize=11)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.tick_params(labelsize=10)
        ax.grid(axis="y", color="#ddd", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        positions, labels = _x_ticks(edges, discrete)
        if labels is not None:
            ax.set_xticks(positions, labels)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=MAX_TICKS))
        note = f"n = {len(data):,} {config.unit}"
        if n_missing:
            note += f" ({n_missing} without a value excluded)"
        ax.text(
            0.98,
            0.97,
            note,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
            bbox={"boxstyle": "round", "fc": "white", "ec": "#bbb"},
        )
        ax.legend(loc="upper left", frameon=False, fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_histogram(
    values,
    source: str,
    path: Path | str,
    config: HistogramConfig | None = None,
) -> Path:
    """Draw the histogram and save it as a PNG at `path`; the figure is closed."""
    path = _check_png(path)
    config = config or HistogramConfig()
    return _save_png(draw_histogram(values, source, config), path, config.dpi)


def _check_png(path: Path | str) -> Path:
    path = Path(path)
    if path.suffix.lower() != ".png":
        raise ValueError(f"output must be a .png file, got {path.name!r}")
    return path


def _save_png(fig: Figure, path: Path, dpi: int) -> Path:
    """Save and always close `fig`."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, format="png")
    finally:
        plt.close(fig)
    return path


# --- box plots ----------------------------------------------------------------------


@dataclass(frozen=True)
class BoxplotConfig:
    """Whiskers reach the furthest value within whisker_multiplier x IQR of the box.

    The default is the same multiplier as the outlier rule, so whiskers and flags
    agree. Values beyond the whiskers are drawn as open circles.
    """

    whisker_multiplier: float = IQR_MULTIPLIER
    title: str | None = None
    xlabel: str = "Species richness (species recorded per site)"
    unit: str = "sites"
    figsize: tuple[float, float] | None = None  # None: sized to the number of boxes
    dpi: int = 150
    note: str | None = None  # extra caption text, e.g. a caveat about the groups

    def __post_init__(self):
        if not (math.isfinite(self.whisker_multiplier) and self.whisker_multiplier > 0):
            raise ValueError(
                f"whisker_multiplier must be positive, got {self.whisker_multiplier}"
            )
        if self.dpi < 50:
            raise ValueError("dpi must be at least 50")


@dataclass(frozen=True)
class BoxStats:
    """The numbers a box plot draws. Quartiles use statistics.QUARTILE_METHOD."""

    n: int
    q1: float
    median: float
    q3: float
    iqr: float
    lower_fence: float
    upper_fence: float
    whisker_low: float  # smallest value inside the fences
    whisker_high: float  # largest value inside the fences
    beyond: tuple[float, ...]  # values outside the fences, ascending

    @property
    def notes(self) -> tuple[str, ...]:
        notes = []
        if self.n < 4:
            notes.append(f"only {self.n} value(s): quartiles say little")
        if not self.beyond and self.whisker_low == self.whisker_high:
            notes.append("all values equal: the box has no width")
        elif self.iqr == 0:
            notes.append(
                "IQR is 0: any value different from the median is beyond a whisker"
            )
        return tuple(notes)


def box_stats(values, whisker_multiplier: float = IQR_MULTIPLIER) -> BoxStats:
    """Median, quartiles, IQR fences, whisker ends and the values beyond them."""
    if not (math.isfinite(whisker_multiplier) and whisker_multiplier > 0):
        raise ValueError(
            f"whisker_multiplier must be positive, got {whisker_multiplier}"
        )
    data, _ = clean_values(values)
    if len(data) == 0:
        raise ValueError("no values to plot")
    q1, median, q3 = (
        float(q) for q in np.quantile(data, [0.25, 0.5, 0.75], method=QUARTILE_METHOD)
    )
    iqr = q3 - q1
    lower, upper = q1 - whisker_multiplier * iqr, q3 + whisker_multiplier * iqr
    inside = data[(data >= lower) & (data <= upper)]
    beyond = np.sort(data[(data < lower) | (data > upper)])
    return BoxStats(
        n=len(data),
        q1=q1,
        median=median,
        q3=q3,
        iqr=iqr,
        lower_fence=lower,
        upper_fence=upper,
        whisker_low=float(inside.min()),
        whisker_high=float(inside.max()),
        beyond=tuple(float(v) for v in beyond),
    )


def _groups(values) -> dict[str, object]:
    """One sample (a sequence) or several (a mapping of label to values)."""
    if isinstance(values, dict):
        if not values:
            raise ValueError("no groups to plot")
        return {str(label): group for label, group in values.items()}
    return {"All sites": values}


def _draw_boxes(ax, items: list[dict], positions=None) -> None:
    """Draw horizontal boxes from bxp item dicts in the project's box plot style."""
    ax.bxp(
        items,
        positions=positions,
        orientation="horizontal",
        widths=0.5,
        patch_artist=True,
        boxprops={"facecolor": BAR_COLOUR, "edgecolor": "#333", "linewidth": 1.2},
        medianprops={"color": MEDIAN_COLOUR, "linewidth": 2.5},
        whiskerprops={"color": "#333", "linewidth": 1.2},
        capprops={"color": "#333", "linewidth": 1.2},
        flierprops={
            "marker": "o",
            "markerfacecolor": "none",
            "markeredgecolor": MEAN_COLOUR,
            "markersize": 7,
        },
    )


def _box_item(label: str, st: BoxStats) -> dict:
    return {
        "label": label,
        "q1": st.q1,
        "med": st.median,
        "q3": st.q3,
        "whislo": st.whisker_low,
        "whishi": st.whisker_high,
        "fliers": list(st.beyond),
    }


def draw_boxplot(values, source: str, config: BoxplotConfig | None = None) -> Figure:
    """Horizontal box plot, one box per group. The caller must close the figure.

    `values` is one sequence, or a dict of group label to sequence. Each box shows
    the median, the quartiles and whiskers set by the configured IQR multiplier;
    values beyond the whiskers are open circles. Each label carries its n.
    """
    config = config or BoxplotConfig()
    if not source or not source.strip():
        raise ValueError("a source label is required (what data is this?)")
    stats_by_group = {}
    for label, group in _groups(values).items():
        try:
            stats_by_group[label] = box_stats(group, config.whisker_multiplier)
        except ValueError as error:
            raise ValueError(f"{label!r}: {error}") from error

    boxes = len(stats_by_group)
    figsize = config.figsize or (8.0, min(2.6 + 0.7 * boxes, 9.0))
    fig, ax = plt.subplots(figsize=figsize, dpi=config.dpi)
    try:
        bxp = [
            {
                "label": f"{label} (n = {st.n:,})" if boxes > 1 else label,
                "q1": st.q1,
                "med": st.median,
                "q3": st.q3,
                "whislo": st.whisker_low,
                "whishi": st.whisker_high,
                "fliers": list(st.beyond),
            }
            for label, st in stats_by_group.items()
        ]
        _draw_boxes(ax, bxp)
        for position, st in enumerate(stats_by_group.values(), start=1):
            ax.annotate(
                f"median {st.median:g}",
                (st.median, position - 0.3),  # the y axis is inverted: above the box
                ha="center",
                va="bottom",
                fontsize=9,
                color=MEDIAN_COLOUR,
            )
            if boxes == 1:
                for x, text in ((st.q1, f"Q1 {st.q1:g}"), (st.q3, f"Q3 {st.q3:g}")):
                    ax.annotate(
                        text,
                        (x, position + 0.3),
                        ha="center",
                        va="top",
                        fontsize=9,
                        color="#333",
                    )
        k = config.whisker_multiplier
        fig.suptitle(
            config.title or "Spread of species richness across sites",
            fontsize=14,
            fontweight="bold",
            x=0.01,
            ha="left",
        )
        ax.set_title(f"Source: {source.strip()}", fontsize=10, color="#444", loc="left")
        ax.set_xlabel(config.xlabel, fontsize=11)
        ax.tick_params(labelsize=10)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=MAX_TICKS, integer=True))
        ax.grid(axis="x", color="#ddd", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.invert_yaxis()  # first group at the top

        total = sum(st.n for st in stats_by_group.values())
        beyond = sum(len(st.beyond) for st in stats_by_group.values())
        lines = [
            f"n = {total:,} {config.unit}. Box: Q1 to Q3 with the median; "
            f"whiskers: furthest value within {k:g} x IQR of the box "
            f"(quartiles by the {QUARTILE_METHOD} method).",
            f"Open circles ({beyond}) lie beyond the whiskers: flagged for "
            "review, not removed. Unusual is not the same as wrong.",
        ]
        if boxes > 1:
            lines.append(
                "Quartiles, whiskers and circles are worked out within each group, "
                "so a circle here need not be flagged in the all-sites rule."
            )
        for label, st in stats_by_group.items():
            lines.extend(f"{label}: {note}" for note in st.notes)
        if config.note:
            lines.extend(textwrap.wrap(config.note, CAPTION_WIDTH))
        fig.text(0.01, 0.01, "\n".join(lines), fontsize=8, color="#444", va="bottom")
        fig.tight_layout(rect=(0, 0.04 + 0.025 * len(lines), 1, 0.95))
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_boxplot(
    values,
    source: str,
    path: Path | str,
    config: BoxplotConfig | None = None,
) -> Path:
    """Draw the box plot and save it as a PNG at `path`; the figure is closed."""
    path = _check_png(path)
    config = config or BoxplotConfig()
    return _save_png(draw_boxplot(values, source, config), path, config.dpi)


# --- KDE, ECDF and normal Q-Q plots ----------------------------------------------

KDE_POINTS = 512
FEW_VALUES = 10  # below this the shape of a density curve or ECDF is mostly noise
QQ_FEW_VALUES = 8
CAPTION_WIDTH = 110  # characters per caption line


@dataclass(frozen=True)
class ShapePlotConfig:
    """Labels and size shared by the KDE, ECDF and Q-Q plots."""

    title: str | None = None
    xlabel: str = "Species richness (species recorded per site)"
    unit: str = "sites"
    figsize: tuple[float, float] = (8.0, 5.0)
    dpi: int = 150

    def __post_init__(self):
        if self.dpi < 50:
            raise ValueError("dpi must be at least 50")


@dataclass(frozen=True)
class KdeConfig(ShapePlotConfig):
    """bandwidth: the kernel's standard deviation in the units of the data (species).

    None uses Silverman's rule. A larger bandwidth smooths more.
    """

    bandwidth: float | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.bandwidth is not None and not (
            math.isfinite(self.bandwidth) and self.bandwidth > 0
        ):
            raise ValueError(f"bandwidth must be positive, got {self.bandwidth}")


@dataclass(frozen=True, eq=False)
class KdeCurve:
    """A Gaussian kernel density estimate evaluated on a grid."""

    x: np.ndarray
    density: np.ndarray
    bandwidth: float  # standard deviation of the kernel, in the units of the data
    cut_at_zero: bool  # the grid stops at 0 because the data are never negative


@dataclass(frozen=True, eq=False)
class QQStats:
    """The points and reference line of a normal Q-Q plot.

    theoretical: standard normal quantiles at the plotting positions (i - 0.5) / n.
    slope and intercept describe the line through the sample quartiles and the
    matching normal quartiles; both are None when the quartiles are equal (constant
    or spiked data), because no line can be drawn then.
    """

    n: int
    theoretical: np.ndarray
    observed: np.ndarray
    slope: float | None
    intercept: float | None
    has_ties: bool


def _require_source(source: str) -> str:
    if not source or not source.strip():
        raise ValueError("a source label is required (what data is this?)")
    return source.strip()


def _values(values) -> np.ndarray:
    data, _ = clean_values(values)
    if len(data) == 0:
        raise ValueError("no values to plot")
    return data


def kde_curve(
    values, bandwidth: float | None = None, points: int = KDE_POINTS
) -> KdeCurve:
    """Gaussian kernel density estimate; needs at least two different values."""
    data = _values(values)
    if len(data) < 2 or np.ptp(data) == 0:
        raise ValueError("a density curve needs at least 2 different values")
    spread = float(np.std(data, ddof=1))
    kde = gaussian_kde(
        data, bw_method="silverman" if bandwidth is None else bandwidth / spread
    )
    h = math.sqrt(float(kde.covariance[0, 0]))
    low, high = float(data.min()) - 3 * h, float(data.max()) + 3 * h
    cut = bool(data.min() >= 0 and low < 0)
    if cut:
        low = 0.0
    x = np.linspace(low, high, points)
    return KdeCurve(x=x, density=kde(x), bandwidth=h, cut_at_zero=cut)


def ecdf(values) -> tuple[np.ndarray, np.ndarray]:
    """Distinct sorted values and the share of the sample at or below each."""
    data = _values(values)
    x, counts = np.unique(data, return_counts=True)
    return x, np.cumsum(counts) / len(data)


def qq_stats(values) -> QQStats:
    """Sorted values against standard normal quantiles, plus the quartile line."""
    data = np.sort(_values(values))
    n = len(data)
    theoretical = norm.ppf((np.arange(1, n + 1) - 0.5) / n)
    q1, q3 = (float(q) for q in np.quantile(data, [0.25, 0.75], method=QUARTILE_METHOD))
    slope = intercept = None
    if q3 > q1:
        z1, z3 = norm.ppf([0.25, 0.75])
        slope = float((q3 - q1) / (z3 - z1))
        intercept = float(q1 - slope * z1)
    return QQStats(
        n=n,
        theoretical=theoretical,
        observed=data,
        slope=slope,
        intercept=intercept,
        has_ties=len(np.unique(data)) < n,
    )


def _new_axes(config: ShapePlotConfig):
    return plt.subplots(figsize=config.figsize, dpi=config.dpi)


def _finish(
    fig: Figure,
    ax,
    source: str,
    config: ShapePlotConfig,
    title: str,
    ylabel: str,
    lines: list[str],
) -> None:
    """Titles, labels, grid and the caption shared by the three plots."""
    fig.suptitle(
        config.title or title, fontsize=14, fontweight="bold", x=0.01, ha="left"
    )
    ax.set_title(f"Source: {source}", fontsize=10, color="#444", loc="left")
    ax.set_xlabel(config.xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.tick_params(labelsize=10)
    ax.grid(color="#ddd", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    wrapped = [part for line in lines for part in textwrap.wrap(line, CAPTION_WIDTH)]
    fig.text(0.01, 0.01, "\n".join(wrapped), fontsize=8, color="#444", va="bottom")
    fig.tight_layout(rect=(0, 0.04 + 0.027 * len(wrapped), 1, 0.95))


def draw_kde(values, source: str, config: KdeConfig | None = None) -> Figure:
    """Kernel density curve over density-scaled histogram bars. Caller closes it.

    Counts are whole numbers, so the curve is a smoothed summary of the shape that
    spills between the integers; the bars carry the actual counts. A sample with
    fewer than 2 different values has no spread to smooth: the bars are drawn with
    a note and no curve.
    """
    config = config or KdeConfig()
    source = _require_source(source)
    data = _values(values)
    n = len(data)
    discrete = is_discrete(data)
    curve = None
    if n >= 2 and np.ptp(data) > 0:
        curve = kde_curve(data, config.bandwidth)
    fig, ax = _new_axes(config)
    try:
        ax.hist(
            data,
            bins=histogram_bins(data),
            density=True,
            color=BAR_COLOUR,
            edgecolor="white",
            alpha=0.75,
            label="Observed values (bars)",
        )
        lines = [f"n = {n:,} {config.unit}."]
        if curve is not None:
            rule = "set by you" if config.bandwidth else "Silverman's rule"
            ax.plot(
                curve.x,
                curve.density,
                color=MEDIAN_COLOUR,
                lw=2.4,
                label=f"Kernel density (bandwidth {curve.bandwidth:.2f})",
            )
            lines[0] += (
                f" Curve: Gaussian kernel, bandwidth {curve.bandwidth:.3g} "
                f"species ({rule}); a larger bandwidth smooths more."
            )
            if curve.cut_at_zero:
                lines.append("The curve stops at 0: counts cannot be negative.")
        else:
            reason = "only one value" if n == 1 else "all values are equal"
            lines.append(
                f"No density curve: {reason}, so there is no spread to smooth."
            )
        if discrete:
            lines.append(
                "Counts are whole numbers: the curve smooths between them and rises "
                "over values no site can have. Read the bars for the counts and the "
                "curve for the overall shape only."
            )
        if n < FEW_VALUES:
            lines.append(
                f"Only {n} value(s): the curve mostly reflects the bandwidth, "
                "not the population."
            )
        if discrete:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=MAX_TICKS, integer=True))
        ax.legend(frameon=False, loc="upper right", fontsize=9)
        _finish(
            fig,
            ax,
            source,
            config,
            "Smoothed distribution of species richness",
            "Density",
            lines,
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def draw_ecdf(values, source: str, config: ShapePlotConfig | None = None) -> Figure:
    """Empirical cumulative distribution: share of sites at or below each value.

    A step function with one step per distinct value, so nothing is binned or
    smoothed and it works for whole-number counts as they are. A constant sample is
    a single step from 0% to 100%. The caller closes the figure.
    """
    config = config or ShapePlotConfig()
    source = _require_source(source)
    data = _values(values)
    n = len(data)
    x, cumulative = ecdf(data)
    median = float(np.median(data))
    span = float(x[-1] - x[0])
    pad = 0.05 * span if span > 0 else 1.0
    fig, ax = _new_axes(config)
    try:
        ax.step(
            np.concatenate(([x[0] - pad], x, [x[-1] + pad])),
            np.concatenate(([0.0], cumulative, [1.0])),
            where="post",
            color=MEDIAN_COLOUR,
            lw=2.2,
        )
        if len(x) <= 30:
            ax.plot(x, cumulative, "o", color=MEDIAN_COLOUR, ms=4)
        ax.axvline(
            median, color=MEAN_COLOUR, ls="--", lw=1.6, label=f"median {median:g}"
        )
        ax.axhline(0.5, color="#999", ls=":", lw=1)
        ax.set_ylim(-0.02, 1.02)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        if is_discrete(data):
            ax.xaxis.set_major_locator(MaxNLocator(nbins=MAX_TICKS, integer=True))
        ax.legend(frameon=False, loc="lower right", fontsize=9)
        lines = [
            f"n = {n:,} {config.unit}. Height at x = share of sites with richness at "
            f"or below x. One step per distinct value ({len(x)}); nothing is binned "
            "or smoothed."
        ]
        if len(x) == 1:
            lines.append("All values equal: a single step from 0% to 100%.")
        if n < FEW_VALUES:
            lines.append(
                f"Only {n} value(s): each step is large and the curve is rough."
            )
        _finish(
            fig,
            ax,
            source,
            config,
            "Cumulative distribution of species richness",
            "Share of sites at or below this richness",
            lines,
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def draw_qq(values, source: str, config: ShapePlotConfig | None = None) -> Figure:
    """Normal Q-Q plot: sorted values against normal quantiles. Caller closes it.

    Points near the line are consistent with a normal shape; systematic curvature
    or points leaving the line at the ends are departures from it. Whole-number
    counts form flat runs of tied points. A constant sample has no line.
    """
    config = config or ShapePlotConfig(xlabel="Theoretical normal quantile (z)")
    source = _require_source(source)
    stats = qq_stats(values)
    fig, ax = _new_axes(config)
    try:
        if stats.slope is not None:
            ends = np.array([stats.theoretical[0], stats.theoretical[-1]])
            ax.plot(
                ends,
                stats.intercept + stats.slope * ends,
                color=MEAN_COLOUR,
                lw=1.8,
                label="Line through the quartiles",
                zorder=1,
            )
            ax.legend(frameon=False, loc="upper left", fontsize=9)
        ax.scatter(
            stats.theoretical,
            stats.observed,
            s=22,
            color=MEDIAN_COLOUR,
            alpha=0.8,
            edgecolor="white",
            linewidth=0.4,
            zorder=2,
        )
        lines = [
            f"n = {stats.n:,} {config.unit}. Observed values against normal quantiles "
            "at positions (i - 0.5) / n. Points close to the line fit a normal shape; "
            "curves, S-shapes or ends that leave the line mean skew or heavy tails."
        ]
        if stats.slope is None:
            lines.append(
                "No reference line: the quartiles are equal, so there is no spread "
                "to compare with a normal curve."
            )
        if stats.has_ties:
            lines.append(
                "Tied counts form flat runs of points: expected for whole numbers and "
                "not a departure from normality by itself."
            )
        if stats.n < QQ_FEW_VALUES:
            lines.append(
                f"Only {stats.n} value(s): even normal data look irregular on a plot "
                "this small."
            )
        _finish(
            fig,
            ax,
            source,
            config,
            "Normal Q-Q plot of species richness",
            "Observed species richness",
            lines,
        )
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_kde(
    values, source: str, path: Path | str, config: KdeConfig | None = None
) -> Path:
    """Draw the density plot and save it as a PNG; the figure is closed."""
    path = _check_png(path)
    config = config or KdeConfig()
    return _save_png(draw_kde(values, source, config), path, config.dpi)


def plot_ecdf(
    values, source: str, path: Path | str, config: ShapePlotConfig | None = None
) -> Path:
    """Draw the ECDF and save it as a PNG; the figure is closed."""
    path = _check_png(path)
    config = config or ShapePlotConfig()
    return _save_png(draw_ecdf(values, source, config), path, config.dpi)


def plot_qq(
    values, source: str, path: Path | str, config: ShapePlotConfig | None = None
) -> Path:
    """Draw the normal Q-Q plot and save it as a PNG; the figure is closed."""
    path = _check_png(path)
    config = config or ShapePlotConfig(xlabel="Theoretical normal quantile (z)")
    return _save_png(draw_qq(values, source, config), path, config.dpi)


# --- regional comparisons ------------------------------------------------------------

REGION_CAVEAT = (
    "Regions were not sampled in the same way (site choice, effort, habitat mix), so "
    "these differences describe the sites that were surveyed. They are not estimates "
    "for the regions as a whole and they do not show what causes them."
)
UNKNOWN_REGION_NOTE = (
    f"Sites with no region are shown as {UNKNOWN_REGION!r} and are not assigned to "
    "any region."
)
REGIONAL_COLUMNS = (
    "region",
    "n_sites",
    "mean",
    "ci_low",
    "ci_high",
    "confidence_level",
)


@dataclass(frozen=True)
class RegionalBarConfig(ShapePlotConfig):
    """A horizontal bar per region: mean richness with an interval for the mean."""

    figsize: tuple[float, float] | None = None  # None: sized to the number of bars


def regional_groups(sites: pd.DataFrame, column: str = DEFAULT_COLUMN) -> dict:
    """Richness values by region for a site table; missing regions go last."""
    labels = region_labels(sites)
    names = sorted(set(labels) - {UNKNOWN_REGION})
    if (labels == UNKNOWN_REGION).any():
        names.append(UNKNOWN_REGION)
    return {name: sites.loc[labels == name, column] for name in names}


def _regional_note(names) -> str:
    return REGION_CAVEAT + (
        " " + UNKNOWN_REGION_NOTE if UNKNOWN_REGION in names else ""
    )


def draw_regional_bar(
    summary: pd.DataFrame,
    source: str,
    config: RegionalBarConfig | None = None,
    sites: pd.DataFrame | None = None,
) -> Figure:
    """Mean richness per region (bars) with the interval for the mean (lines).

    `summary` is analysis.regional_summary(). Each label carries the number of
    sites. If `sites` (the site table) is given, every site is drawn as a dot so
    the spread is visible, not only the mean. A one-site region has no interval,
    and a small region's interval is unreliable; both are noted. Caller closes it.
    """
    config = config or RegionalBarConfig()
    source = _require_source(source)
    missing = [c for c in REGIONAL_COLUMNS if c not in summary.columns]
    if missing:
        raise ValueError(f"regional summary is missing columns: {', '.join(missing)}")
    if summary.empty:
        raise ValueError("no regions to plot")
    rows = summary.reset_index(drop=True)
    count = len(rows)
    figsize = config.figsize or (8.0, min(2.8 + 0.7 * count, 9.0))
    fig, ax = plt.subplots(figsize=figsize, dpi=config.dpi)
    try:
        y = np.arange(count)
        means = rows["mean"].astype(float)
        ax.barh(y, means, height=0.55, color=BAR_COLOUR, edgecolor="#333", zorder=2)
        for i, row in rows.iterrows():
            if pd.notna(row["ci_low"]) and pd.notna(row["ci_high"]):
                ax.plot(
                    [row["ci_low"], row["ci_high"]],
                    [i, i],
                    color="#222",
                    lw=2.2,
                    solid_capstyle="butt",
                    zorder=4,
                )
                for end in (row["ci_low"], row["ci_high"]):
                    ax.plot(
                        [end, end], [i - 0.12, i + 0.12], color="#222", lw=2, zorder=4
                    )
            ax.annotate(
                f"mean {row['mean']:.1f}",
                (0, i),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="#222",
                zorder=5,
            )
        if sites is not None:
            labels = region_labels(sites)
            rng = np.random.default_rng(0)  # fixed: the same dots on every run
            for i, name in enumerate(rows["region"]):
                points = pd.to_numeric(
                    sites.loc[labels == name, DEFAULT_COLUMN], errors="coerce"
                ).dropna()
                ax.scatter(
                    points,
                    i + rng.uniform(-0.2, 0.2, len(points)),
                    s=10,
                    color=MEDIAN_COLOUR,
                    alpha=0.55,
                    zorder=3,
                    linewidths=0,
                )
        ax.set_yticks(
            y, [f"{r.region} (n = {int(r.n_sites):,})" for r in rows.itertuples()]
        )
        ax.invert_yaxis()
        ax.set_xlim(left=0)  # bars start at zero so their lengths can be compared
        ax.xaxis.set_major_locator(MaxNLocator(nbins=MAX_TICKS, integer=True))
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        level = float(rows["confidence_level"].iloc[0])
        total = int(rows["n_sites"].sum())
        lines = [
            f"n = {total:,} {config.unit} in {count} group(s). "
            "Bar: mean species richness. "
            f"Line: {level:.0%} t confidence interval for the mean"
            + (". Dots: individual sites." if sites is not None else "."),
            _regional_note(set(rows["region"])),
        ]
        for row in rows.itertuples():
            if row.n_sites == 1:
                lines.append(f"{row.region}: one site, so no interval can be shown.")
            elif row.n_sites < FEW_VALUES:
                lines.append(
                    f"{row.region}: only {int(row.n_sites)} sites, so the interval is "
                    "unreliable."
                )
        _finish(
            fig,
            ax,
            source,
            config,
            "Mean species richness by region",
            "",
            lines,
        )
        ax.grid(axis="y", visible=False)
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_regional_bar(
    summary: pd.DataFrame,
    source: str,
    path: Path | str,
    config: RegionalBarConfig | None = None,
    sites: pd.DataFrame | None = None,
) -> Path:
    """Draw the regional bar plot and save it as a PNG; the figure is closed."""
    path = _check_png(path)
    config = config or RegionalBarConfig()
    return _save_png(
        draw_regional_bar(summary, source, config, sites), path, config.dpi
    )


def draw_regional_boxplot(
    sites: pd.DataFrame, source: str, config: BoxplotConfig | None = None
) -> Figure:
    """One box per region (n in each label), with the sampling caveat in the caption."""
    config = config or BoxplotConfig(title="Species richness by region")
    groups = regional_groups(sites)
    if not groups:
        raise ValueError("no regions to plot")
    note = " ".join(filter(None, (config.note, _regional_note(groups))))
    return draw_boxplot(groups, source, replace(config, note=note))


def plot_regional_boxplot(
    sites: pd.DataFrame,
    source: str,
    path: Path | str,
    config: BoxplotConfig | None = None,
) -> Path:
    """Draw the regional box plot and save it as a PNG; the figure is closed."""
    path = _check_png(path)
    config = config or BoxplotConfig(title="Species richness by region")
    return _save_png(draw_regional_boxplot(sites, source, config), path, config.dpi)


# --- raw richness versus richness per survey hour ------------------------------------

RATE_NOTE = (
    "Rate = species per survey hour, each survey's effort counted once. It is not "
    "rarefaction and not a full correction for effort or sampling bias: richness "
    "does not grow in proportion to effort, so the rate favours low-effort sites, "
    "and it cannot remove differences in habitat, recorder or site choice."
)
RATE_COLUMNS_NEEDED = (
    "habitat_type",
    "species_richness",
    "eligible",
    "total_effort_minutes",
    "richness_per_hour",
)


def draw_rate_comparison(
    rates: pd.DataFrame, source: str, config: ShapePlotConfig | None = None
) -> Figure:
    """Raw richness (all sites) beside richness per survey hour (eligible sites).

    `rates` is analysis.rate_eligibility(). One box per habitat in each panel, so
    the two panels show the same habitats on different scales: species per site
    on the left, species per survey hour on the right. Each label shows the number
    of sites and how many have a rate. Sites that are not eligible (effort
    unavailable, incomplete, not positive or not comparable) appear on the left
    only. A habitat with no eligible site is labelled as such. Caller closes it.
    """
    config = config or ShapePlotConfig(figsize=(11.0, 5.5))
    source = _require_source(source)
    missing = [c for c in RATE_COLUMNS_NEEDED if c not in rates.columns]
    if missing:
        raise ValueError(f"rate table is missing columns: {', '.join(missing)}")
    if rates.empty:
        raise ValueError("no sites to plot")
    labels = habitat_labels(rates).reset_index(drop=True)
    table = rates.reset_index(drop=True)
    eligible = table["eligible"].astype(str).str.lower().eq("true")
    raw = pd.to_numeric(table["species_richness"], errors="coerce")
    rate = pd.to_numeric(table["richness_per_hour"], errors="coerce")
    names = sorted(set(labels) - {UNKNOWN_HABITAT})
    if (labels == UNKNOWN_HABITAT).any():
        names.append(UNKNOWN_HABITAT)

    raw_items, rate_items, raw_pos, rate_pos, rate_empty, ticks = [], [], [], [], [], []
    for position, name in enumerate(names, start=1):
        in_habitat = labels == name
        raw_values = raw[in_habitat].dropna()
        rate_values = rate[in_habitat & eligible].dropna()
        ticks.append(
            f"{name}\n(n = {len(raw_values):,}; {len(rate_values):,} with rate)"
        )
        if len(raw_values):
            raw_items.append(_box_item(name, box_stats(raw_values)))
            raw_pos.append(position)
        if len(rate_values):
            rate_items.append(_box_item(name, box_stats(rate_values)))
            rate_pos.append(position)
        else:
            rate_empty.append(position)

    height = min(2.8 + 0.8 * len(names), 9.0)
    figsize = config.figsize or (11.0, height)
    fig, (left, right) = plt.subplots(
        1, 2, figsize=figsize, dpi=config.dpi, sharey=True
    )
    try:
        if raw_items:
            _draw_boxes(left, raw_items, raw_pos)
        if rate_items:
            _draw_boxes(right, rate_items, rate_pos)
        for position in rate_empty:
            right.text(
                0.5,
                position,
                "no eligible site",
                transform=right.get_yaxis_transform(),
                ha="center",
                va="center",
                color="#777",
                fontsize=9,
                style="italic",
            )
        left.set_yticks(range(1, len(names) + 1), ticks)
        left.set_ylim(len(names) + 0.6, 0.4)  # first habitat at the top
        left.set_title("Raw richness (all sites)", fontsize=11, loc="left")
        right.set_title(
            "Richness per survey hour (eligible sites)", fontsize=11, loc="left"
        )
        left.set_xlabel(config.xlabel, fontsize=11)
        right.set_xlabel("Species per survey hour", fontsize=11)
        left.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        for ax in (left, right):
            ax.tick_params(labelsize=10)
            ax.grid(axis="x", color="#ddd", lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.tick_params(axis="y", length=0)
        fig.suptitle(
            config.title or "Raw richness and richness per survey hour by habitat",
            fontsize=14,
            fontweight="bold",
            x=0.01,
            ha="left",
        )
        effort = pd.to_numeric(table["total_effort_minutes"], errors="coerce")[eligible]
        total, kept = len(table), int(eligible.sum())
        lines = [
            f"Source: {source}",
            f"n = {total:,} {config.unit}; {kept:,} eligible for a rate, "
            f"{total - kept:,} excluded.",
        ]
        if kept:
            lines.append(
                "Eligible: complete, positive and comparable effort "
                f"({effort.min():g} to {effort.max():g} minutes per site). "
                "Excluded sites have no rate and are not estimated."
            )
        else:
            lines.append(
                "No site is eligible for a rate (effort missing, incomplete or not "
                "comparable), so no rate is shown."
            )
        lines.append(
            "Boxes: Q1 to Q3 with the median; whiskers within "
            f"{IQR_MULTIPLIER:g} x IQR; open circles lie beyond them (flagged for "
            "review, not removed)."
        )
        lines.extend(textwrap.wrap(RATE_NOTE, CAPTION_WIDTH + 10))
        wrapped = [w for line in lines for w in textwrap.wrap(line, CAPTION_WIDTH + 10)]
        fig.text(0.01, 0.01, "\n".join(wrapped), fontsize=8, color="#444", va="bottom")
        fig.tight_layout(rect=(0, 0.04 + 0.027 * len(wrapped), 1, 0.93))
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_rate_comparison(
    rates: pd.DataFrame,
    source: str,
    path: Path | str,
    config: ShapePlotConfig | None = None,
) -> Path:
    """Draw the raw-versus-rate figure and save it as a PNG; the figure is closed."""
    path = _check_png(path)
    config = config or ShapePlotConfig(figsize=(11.0, 5.5))
    return _save_png(draw_rate_comparison(rates, source, config), path, config.dpi)


PLOTS = ("histogram", "boxplot", "kde", "ecdf", "qq")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=ANALYSIS_DIR / RICHNESS_FILE)
    parser.add_argument("--column", default=DEFAULT_COLUMN)
    parser.add_argument(
        "--plot",
        choices=(*PLOTS, "regional", "rate", "both", "all"),
        default="histogram",
        help="both = histogram and box plot; all = those and KDE, ECDF, Q-Q; "
        "regional = bar and box plot by region; "
        "rate = raw richness beside richness per survey hour by habitat",
    )
    parser.add_argument(
        "--source", help="label shown on the figure (default: the input file name)"
    )
    parser.add_argument("--bin-width", type=float, help="histogram bin width")
    parser.add_argument("--bins", type=int, help="histogram number of bins")
    parser.add_argument(
        "--whisker-multiplier", type=float, default=IQR_MULTIPLIER, help="box plot k"
    )
    parser.add_argument(
        "--group-by",
        help="box plot: one box per value of this column, e.g. habitat_type",
    )
    parser.add_argument(
        "--bandwidth",
        type=float,
        help="KDE kernel bandwidth in species (default: Silverman)",
    )
    parser.add_argument(
        "--max-effort-ratio",
        type=float,
        default=COMPARABLE_EFFORT_RATIO,
        help="rate plot: effort must be within this factor of the median "
        "(default %(default)s)",
    )
    parser.add_argument(
        "--output", type=Path, help="PNG path (one plot only, not with both or all)"
    )
    args = parser.parse_args(argv)
    if not args.input.is_file():
        raise SystemExit(f"not found: {args.input}\nRun: python -m src.analysis")
    if args.plot in ("both", "all", "regional") and args.output:
        raise SystemExit(f"error: --output cannot be used with --plot {args.plot}")
    chosen = {"both": PLOTS[:2], "all": PLOTS, "regional": ("regional",)}.get(
        args.plot, (args.plot,)
    )
    source = args.source or args.input.name
    saved = []
    try:
        values = read_column(args.input, args.column)
        if "histogram" in chosen:
            output = args.output or DEFAULT_OUTPUT / f"{args.column}_histogram.png"
            config = HistogramConfig(bins=args.bins, bin_width=args.bin_width)
            saved.append(plot_histogram(values, source, output, config))
        if "boxplot" in chosen:
            output = args.output or DEFAULT_OUTPUT / f"{args.column}_boxplot.png"
            data = values
            if args.group_by:
                table = pd.read_csv(args.input, dtype=str, keep_default_na=False)
                if args.group_by not in table.columns:
                    raise ValueError(
                        f"{args.input.name} has no column {args.group_by!r}"
                    )
                labels = table[args.group_by].replace("", "(not available)")
                data = {
                    str(name): group[args.column]
                    for name, group in table.groupby(labels, sort=True)
                }
            config = BoxplotConfig(whisker_multiplier=args.whisker_multiplier)
            saved.append(plot_boxplot(data, source, output, config))
        if "kde" in chosen:
            output = args.output or DEFAULT_OUTPUT / f"{args.column}_kde.png"
            config = KdeConfig(bandwidth=args.bandwidth)
            saved.append(plot_kde(values, source, output, config))
        if "ecdf" in chosen:
            output = args.output or DEFAULT_OUTPUT / f"{args.column}_ecdf.png"
            saved.append(plot_ecdf(values, source, output))
        if "regional" in chosen:
            sites = pd.read_csv(args.input, dtype=str, keep_default_na=False)
            if "region" not in sites.columns:
                raise ValueError(f"{args.input.name} has no column 'region'")
            run = load_config()
            summary = regional_summary(
                sites,
                run.confidence.level,
                run.confidence.bootstrap_resamples,
                run.random.seed,
                args.column,
            )
            bar = DEFAULT_OUTPUT / f"{args.column}_regional_bar.png"
            box = DEFAULT_OUTPUT / f"{args.column}_regional_box.png"
            saved.append(plot_regional_bar(summary, source, bar, sites=sites))
            saved.append(plot_regional_boxplot(sites, source, box))
        if "rate" in chosen:
            output = args.output or DEFAULT_OUTPUT / "species_richness_rate.png"
            sites = pd.read_csv(args.input, dtype=str, keep_default_na=False)
            rates = rate_eligibility(sites, args.max_effort_ratio)
            saved.append(plot_rate_comparison(rates, source, output))
        if "qq" in chosen:
            output = args.output or DEFAULT_OUTPUT / f"{args.column}_qq.png"
            saved.append(plot_qq(values, source, output))
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error
    for path in saved:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
