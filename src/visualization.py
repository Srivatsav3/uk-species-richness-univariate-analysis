"""Histograms and box plots of a site-level variable, saved as PNG files.

Whole-number counts such as species richness get one bar per value (or per
`bin_width` values), so bars are not split by empty bins. Each figure shows the
sample size, the source of the data, and the mean and median. Figures are drawn
with matplotlib's non-interactive Agg backend and always closed after saving.

Box plots use the same quartiles and IQR fences as src/outlier_detection.py, so a
point beyond a whisker is exactly a site that rule flags for review. It is a prompt
to look, not a verdict (docs/data_definitions.txt, FIGURES).

Run with: python -m src.visualization [--plot histogram|boxplot|both]
[--source LABEL] [--bin-width N] [--whisker-multiplier K] [--group-by COLUMN]
"""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only: no windows, safe on machines with no display

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from src.analysis import DEFAULT_OUTPUT as ANALYSIS_DIR  # noqa: E402
from src.analysis import RICHNESS_FILE  # noqa: E402
from src.config import ROOT  # noqa: E402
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
        ax.bxp(
            bxp,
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
        for position, st in enumerate(stats_by_group.values(), start=1):
            ax.annotate(
                f"median {st.median:g}",
                (st.median, position + 0.3),
                ha="center",
                va="bottom",
                fontsize=9,
                color=MEDIAN_COLOUR,
            )
            if boxes == 1:
                for x, text in ((st.q1, f"Q1 {st.q1:g}"), (st.q3, f"Q3 {st.q3:g}")):
                    ax.annotate(
                        text,
                        (x, position - 0.3),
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=ANALYSIS_DIR / RICHNESS_FILE)
    parser.add_argument("--column", default=DEFAULT_COLUMN)
    parser.add_argument(
        "--plot", choices=("histogram", "boxplot", "both"), default="histogram"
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
    parser.add_argument("--output", type=Path, help="PNG path (not with --plot both)")
    args = parser.parse_args(argv)
    if not args.input.is_file():
        raise SystemExit(f"not found: {args.input}\nRun: python -m src.analysis")
    if args.plot == "both" and args.output:
        raise SystemExit("error: --output cannot be used with --plot both")
    source = args.source or args.input.name
    saved = []
    try:
        values = read_column(args.input, args.column)
        if args.plot in ("histogram", "both"):
            output = args.output or DEFAULT_OUTPUT / f"{args.column}_histogram.png"
            config = HistogramConfig(bins=args.bins, bin_width=args.bin_width)
            saved.append(plot_histogram(values, source, output, config))
        if args.plot in ("boxplot", "both"):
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
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error
    for path in saved:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
