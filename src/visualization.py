"""Histograms of a site-level variable, saved as PNG files.

Whole-number counts such as species richness get one bar per value (or per
`bin_width` values), so bars are not split by empty bins. Each figure shows the
sample size, the source of the data, and the mean and median. Figures are drawn
with matplotlib's non-interactive Agg backend and always closed after saving.

Run with: python -m src.visualization [--source LABEL] [--bin-width N]
"""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only: no windows, safe on machines with no display

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from src.analysis import DEFAULT_OUTPUT as ANALYSIS_DIR  # noqa: E402
from src.analysis import RICHNESS_FILE  # noqa: E402
from src.config import ROOT  # noqa: E402
from src.statistics import DEFAULT_COLUMN, clean_values, read_column  # noqa: E402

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
    path = Path(path)
    if path.suffix.lower() != ".png":
        raise ValueError(f"output must be a .png file, got {path.name!r}")
    config = config or HistogramConfig()
    fig = draw_histogram(values, source, config)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=config.dpi, format="png")
    finally:
        plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=ANALYSIS_DIR / RICHNESS_FILE)
    parser.add_argument("--column", default=DEFAULT_COLUMN)
    parser.add_argument(
        "--source", help="label shown on the figure (default: the input file name)"
    )
    parser.add_argument("--bin-width", type=float)
    parser.add_argument("--bins", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not args.input.is_file():
        raise SystemExit(f"not found: {args.input}\nRun: python -m src.analysis")
    try:
        config = HistogramConfig(bins=args.bins, bin_width=args.bin_width)
        values = read_column(args.input, args.column)
        output = args.output or DEFAULT_OUTPUT / f"{args.column}_histogram.png"
        saved = plot_histogram(values, args.source or args.input.name, output, config)
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error
    print(f"Wrote {saved}")


if __name__ == "__main__":
    main()
