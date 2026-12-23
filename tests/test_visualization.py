"""Smoke and unit tests for the histogram module (no display needed)."""

import math

import matplotlib
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.visualization import (
    HistogramConfig,
    draw_histogram,
    histogram_bins,
    is_discrete,
    main,
    plot_histogram,
)

COUNTS = [60, 62, 62, 63, 63, 63, 65, 70, 70, 71]
SOURCE = "Synthetic test data"


@pytest.fixture(autouse=True)
def no_leftover_figures():
    before = set(plt.get_fignums())
    yield
    assert set(plt.get_fignums()) == before, "a test left a figure open"


# --- backend and saving -------------------------------------------------------------


def test_backend_is_non_interactive():
    assert matplotlib.get_backend().lower() == "agg"


def test_saves_a_png_and_closes_the_figure(tmp_path):
    path = plot_histogram(COUNTS, SOURCE, tmp_path / "out" / "hist.png")
    assert path.is_file() and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    height, width = mpimg.imread(path).shape[:2]
    config = HistogramConfig()
    assert (width, height) == (
        int(config.figsize[0] * config.dpi),
        int(config.figsize[1] * config.dpi),
    )
    assert plt.get_fignums() == []


def test_figure_is_closed_even_when_saving_fails(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    with pytest.raises(OSError):
        plot_histogram(COUNTS, SOURCE, blocker / "hist.png")  # parent is a file
    assert plt.get_fignums() == []


def test_other_open_figures_are_left_alone(tmp_path):
    other = plt.figure()
    try:
        plot_histogram(COUNTS, SOURCE, tmp_path / "h.png")
        assert other.number in plt.get_fignums()
    finally:
        plt.close(other)


def test_dpi_and_size_are_configurable(tmp_path):
    config = HistogramConfig(figsize=(4, 3), dpi=100)
    path = plot_histogram(COUNTS, SOURCE, tmp_path / "small.png", config)
    assert mpimg.imread(path).shape[:2] == (300, 400)


def test_output_must_be_a_png(tmp_path):
    with pytest.raises(ValueError, match=r"\.png"):
        plot_histogram(COUNTS, SOURCE, tmp_path / "hist.svg")
    assert not list(tmp_path.iterdir())


# --- labels and content -------------------------------------------------------------


def labels_of(fig):
    ax = fig.axes[0]
    texts = [t.get_text() for t in ax.texts]
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    return ax, texts, legend


def test_figure_shows_n_source_mean_median_and_axis_labels():
    fig = draw_histogram(COUNTS, SOURCE)
    try:
        ax, texts, legend = labels_of(fig)
        assert "n = 10 sites" in texts
        assert ax.get_title(loc="left") == f"Source: {SOURCE}"
        assert legend == [
            f"Mean = {np.mean(COUNTS):.2f}",
            f"Median = {np.median(COUNTS):g}",
        ]
        assert "species" in ax.get_xlabel().lower()
        assert ax.get_ylabel() == "Number of sites"
        xs = sorted(line.get_xdata()[0] for line in ax.lines)
        assert xs == pytest.approx([np.median(COUNTS), np.mean(COUNTS)])
        assert sum(p.get_height() for p in ax.patches) == len(COUNTS)
    finally:
        plt.close(fig)


def test_title_unit_and_labels_are_configurable():
    config = HistogramConfig(
        title="Richness", xlabel="Species", ylabel="Cells", unit="grid cells"
    )
    fig = draw_histogram(COUNTS, SOURCE, config)
    try:
        ax, texts, _ = labels_of(fig)
        assert "n = 10 grid cells" in texts
        assert (ax.get_xlabel(), ax.get_ylabel()) == ("Species", "Cells")
        assert fig._suptitle.get_text() == "Richness"
    finally:
        plt.close(fig)


def test_a_source_label_is_required():
    for source in ("", "   "):
        with pytest.raises(ValueError, match="source label"):
            draw_histogram(COUNTS, source)
    assert plt.get_fignums() == []


def test_missing_values_are_excluded_and_reported():
    fig = draw_histogram([*COUNTS, None, "", float("nan")], SOURCE)
    try:
        assert "n = 10 sites (3 without a value excluded)" in labels_of(fig)[1]
    finally:
        plt.close(fig)


# --- bins ---------------------------------------------------------------------------


def test_counts_get_one_bar_per_whole_number():
    assert is_discrete(np.array(COUNTS, dtype=float))
    edges = histogram_bins(COUNTS)
    assert edges[0] == 59.5 and edges[-1] == 71.5 and set(np.diff(edges)) == {1.0}
    # every integer sits in the middle of its own bar, empty ones included
    counts, _ = np.histogram(COUNTS, bins=edges)
    assert counts.sum() == len(COUNTS)
    assert counts[63 - 60] == 3 and counts[61 - 60] == 0


def test_bin_width_groups_whole_numbers_and_labels_ranges():
    config = HistogramConfig(bin_width=2)
    edges = histogram_bins(COUNTS, config)
    assert list(edges) == [59.5, 61.5, 63.5, 65.5, 67.5, 69.5, 71.5]
    fig = draw_histogram(COUNTS, SOURCE, config)
    try:
        labels = [t.get_text() for t in fig.axes[0].get_xticklabels()]
        assert labels[:3] == ["60-61", "62-63", "64-65"]
    finally:
        plt.close(fig)


def test_wide_ranges_are_grouped_automatically():
    wide = list(range(0, 400, 3))
    edges = histogram_bins(wide, HistogramConfig(max_bars=40))
    assert len(edges) - 1 <= 40
    width = edges[1] - edges[0]
    assert width == int(width) > 1 and np.histogram(wide, bins=edges)[0].sum() == len(
        wide
    )


def test_tick_labels_stay_readable_for_many_bars():
    fig = draw_histogram(list(range(200)), SOURCE, HistogramConfig(bin_width=1))
    try:
        labels = [t.get_text() for t in fig.axes[0].get_xticklabels()]
        assert 1 < len(labels) <= 12
        assert all(label.lstrip("-").isdigit() for label in labels)
    finally:
        plt.close(fig)


def test_continuous_data_uses_automatic_or_requested_bins():
    values = np.random.default_rng(3).normal(10, 2, 300)
    assert not is_discrete(values)
    assert len(histogram_bins(values, HistogramConfig(bins=12))) == 13
    edges = histogram_bins(values, HistogramConfig(bin_width=0.5))
    assert set(np.round(np.diff(edges), 9)) == {0.5}
    assert edges[0] == values.min() and edges[-1] >= values.max()
    assert len(histogram_bins(values)) > 3  # numpy "auto"


def test_explicit_edges_must_cover_the_data():
    assert list(histogram_bins(COUNTS, HistogramConfig(bins=(55, 65, 75)))) == [
        55,
        65,
        75,
    ]
    with pytest.raises(ValueError, match="do not cover"):
        histogram_bins(COUNTS, HistogramConfig(bins=(61, 65, 75)))


def test_forcing_discrete_on_fractions_is_an_error():
    with pytest.raises(ValueError, match="not whole numbers"):
        histogram_bins([1.5, 2.5], HistogramConfig(discrete=True))
    # discrete=False bins whole numbers as continuous data
    assert len(histogram_bins(COUNTS, HistogramConfig(discrete=False, bins=4))) == 5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bin_width": 0},
        {"bin_width": -1},
        {"bin_width": math.nan},
        {"bins": 0},
        {"bins": 5, "bin_width": 1},
        {"bins": (3, 2, 1)},
        {"bins": (1,)},
        {"max_bars": 0},
        {"dpi": 10},
    ],
)
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        HistogramConfig(**kwargs)


def test_fractional_width_or_bin_count_on_counts_is_rejected():
    with pytest.raises(ValueError, match="whole number"):
        histogram_bins(COUNTS, HistogramConfig(bin_width=1.5))
    with pytest.raises(ValueError, match="number of bins"):
        histogram_bins(COUNTS, HistogramConfig(bins=5))


# --- unusual samples ----------------------------------------------------------------


@pytest.mark.parametrize("values", [[], [None, ""], [math.nan]])
def test_nothing_to_plot_is_an_error_and_leaves_no_figure(values):
    with pytest.raises(ValueError, match="no values to plot"):
        draw_histogram(values, SOURCE)


@pytest.mark.parametrize("values", [[5], [5, 5, 5], [0.1] * 4])
def test_single_and_constant_samples_still_draw(values, tmp_path):
    path = plot_histogram(values, SOURCE, tmp_path / "c.png")
    assert path.stat().st_size > 0


def test_non_numeric_and_infinite_values_are_errors():
    with pytest.raises(ValueError):
        draw_histogram([1, "many"], SOURCE)
    with pytest.raises(ValueError, match="finite"):
        draw_histogram([1, math.inf], SOURCE)
    assert plt.get_fignums() == []


# --- command line -------------------------------------------------------------------


def write_table(path):
    pd.DataFrame(
        {
            "sampling_site": [f"S{i}" for i in range(len(COUNTS))],
            "species_richness": COUNTS,
        }
    ).to_csv(path, index=False)
    return path


def test_cli_writes_a_figure(tmp_path, capsys):
    source = write_table(tmp_path / "site_table.csv")
    output = tmp_path / "figs" / "h.png"
    main(["--input", str(source), "--output", str(output), "--source", "Test run"])
    assert output.read_bytes()[:4] == b"\x89PNG"
    assert "Wrote" in capsys.readouterr().out
    assert plt.get_fignums() == []


def test_cli_defaults_the_source_label_to_the_file_name(tmp_path, monkeypatch):
    import src.visualization as viz

    captured = {}
    real = viz.plot_histogram

    def spy(values, source, path, config=None):
        captured["source"] = source
        return real(values, source, path, config)

    monkeypatch.setattr(viz, "plot_histogram", spy)
    source = write_table(tmp_path / "site_table.csv")
    main(
        [
            "--input",
            str(source),
            "--output",
            str(tmp_path / "h.png"),
            "--bin-width",
            "2",
        ]
    )
    assert captured["source"] == "site_table.csv"


def test_cli_errors(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        main(["--input", str(tmp_path / "none.csv")])
    source = write_table(tmp_path / "t.csv")
    with pytest.raises(SystemExit, match="no column"):
        main(["--input", str(source), "--column", "nope"])
    with pytest.raises(SystemExit, match="bin_width"):
        main(["--input", str(source), "--bin-width", "-1"])
