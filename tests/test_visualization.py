"""Smoke and unit tests for the histogram module (no display needed)."""

import math

import matplotlib
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.analysis import (
    UNKNOWN_HABITAT,
    UNKNOWN_REGION,
    rate_eligibility,
    regional_summary,
)
from src.visualization import (
    HistogramConfig,
    KdeConfig,
    RegionalBarConfig,
    ShapePlotConfig,
    draw_ecdf,
    draw_histogram,
    draw_kde,
    draw_qq,
    draw_rate_comparison,
    draw_regional_bar,
    draw_regional_boxplot,
    ecdf,
    histogram_bins,
    is_discrete,
    kde_curve,
    main,
    plot_ecdf,
    plot_histogram,
    plot_kde,
    plot_qq,
    plot_rate_comparison,
    plot_regional_bar,
    plot_regional_boxplot,
    qq_stats,
    regional_groups,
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


# --- box plots ----------------------------------------------------------------------

from src.outlier_detection import OutlierConfig, find_outliers  # noqa: E402
from src.visualization import (  # noqa: E402
    BoxplotConfig,
    box_stats,
    draw_boxplot,
    plot_boxplot,
)

# 1..9 and 30: q1 3.25, median 5.5, q3 7.75, IQR 4.5, fences -3.5 and 14.5.
KNOWN = [*range(1, 10), 30]


def test_box_stats_known_values():
    st = box_stats(KNOWN)
    assert (st.n, st.q1, st.median, st.q3, st.iqr) == (10, 3.25, 5.5, 7.75, 4.5)
    assert (st.lower_fence, st.upper_fence) == (-3.5, 14.5)
    assert (st.whisker_low, st.whisker_high) == (1.0, 9.0)  # furthest inside, not fence
    assert st.beyond == (30.0,) and st.notes == ()


def test_whisker_multiplier_is_configurable():
    far = box_stats(KNOWN, 3.0)
    assert far.upper_fence == pytest.approx(21.25) and far.beyond == (30.0,)
    farther = box_stats(KNOWN, 5.0)
    assert farther.upper_fence == pytest.approx(30.25)
    assert farther.beyond == () and farther.whisker_high == 30.0
    tight = box_stats(KNOWN, 0.4)  # lower fence 1.45
    assert tight.beyond == (1.0, 30.0) and tight.whisker_low == 2.0


@pytest.mark.parametrize("multiplier", [1.5, 3.0, 0.5])
def test_whiskers_agree_with_the_outlier_rule(multiplier):
    values = np.random.default_rng(4).exponential(10, 200)
    table = pd.DataFrame(
        {"sampling_site": [f"S{i}" for i in range(200)], "species_richness": values}
    )
    flagged = find_outliers(table, config=OutlierConfig(iqr_multiplier=multiplier))
    st = box_stats(values, multiplier)
    assert sorted(st.beyond) == pytest.approx(
        sorted(flagged.table.loc[flagged.table["iqr_flag"], "value"])
    )
    assert (st.lower_fence, st.upper_fence) == pytest.approx(
        (flagged.boundaries.iqr_lower, flagged.boundaries.iqr_upper)
    )


def test_values_on_a_fence_stay_inside_the_whiskers():
    st = box_stats([1, 2, 3, 4, 5, 6, 7, 8.0 + 0.0])
    on_fence = box_stats([1, 2, 3, 4, 5, 6, 7, 6.25 + 1.5 * 3.5])
    assert on_fence.beyond == () and on_fence.whisker_high == on_fence.upper_fence
    assert st.beyond == ()


def test_constant_single_and_zero_iqr_samples():
    constant = box_stats([4, 4, 4, 4])
    assert (constant.iqr, constant.whisker_low, constant.whisker_high) == (0, 4, 4)
    assert constant.beyond == () and "all values equal" in constant.notes[0]
    one = box_stats([9])
    assert (one.q1, one.median, one.q3) == (9, 9, 9)
    assert any("only 1 value" in note for note in one.notes)
    spiked = box_stats([5] * 10 + [9])
    assert spiked.iqr == 0 and spiked.beyond == (9.0,)
    assert any("IQR is 0" in note for note in spiked.notes)


@pytest.mark.parametrize("values", [[], [None, ""], [math.nan]])
def test_boxplot_empty_data_is_an_error(values):
    with pytest.raises(ValueError, match="no values to plot"):
        box_stats(values)
    with pytest.raises(ValueError, match="no values to plot"):
        draw_boxplot(values, SOURCE)
    assert plt.get_fignums() == []


def test_boxplot_saves_a_closed_png(tmp_path):
    path = plot_boxplot(KNOWN, SOURCE, tmp_path / "b" / "box.png")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert mpimg.imread(path).shape[0] > 100 and plt.get_fignums() == []
    with pytest.raises(ValueError, match=r"\.png"):
        plot_boxplot(KNOWN, SOURCE, tmp_path / "box.pdf")


def test_boxplot_labels_and_elements():
    fig = draw_boxplot(KNOWN, SOURCE, BoxplotConfig(whisker_multiplier=1.5))
    try:
        ax = fig.axes[0]
        assert ax.get_title(loc="left") == f"Source: {SOURCE}"
        assert "species" in ax.get_xlabel().lower()
        annotations = {t.get_text() for t in ax.texts}
        assert {"median 5.5", "Q1 3.25", "Q3 7.75"} <= annotations
        caption = [t.get_text() for t in fig.texts][-1]
        assert "n = 10 sites" in caption and "1.5 x IQR" in caption
        assert "flagged for review, not removed" in caption and "(1)" in caption
        medians = [ln for ln in ax.lines if ln.get_xdata().tolist() == [5.5, 5.5]]
        assert medians, "median line missing"
        fliers = [ln for ln in ax.lines if ln.get_xdata().tolist() == [30.0]]
        assert fliers, "the value beyond the whisker is not drawn"
    finally:
        plt.close(fig)


def test_boxplot_groups_show_n_and_work_within_each_group():
    groups = {"woodland": [10, 11, 12, 13, 14, 60], "urban": [20, 21, 22, 23]}
    fig = draw_boxplot(groups, SOURCE)
    try:
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        assert labels == ["woodland (n = 6)", "urban (n = 4)"]
        caption = [t.get_text() for t in fig.texts][-1]
        assert "within each group" in caption and "n = 10 sites" in caption
    finally:
        plt.close(fig)


def test_boxplot_constant_data_draws_with_a_note(tmp_path):
    fig = draw_boxplot([7, 7, 7, 7], SOURCE)
    try:
        assert "all values equal" in [t.get_text() for t in fig.texts][-1]
    finally:
        plt.close(fig)
    assert plot_boxplot([7], SOURCE, tmp_path / "one.png").stat().st_size > 0


def test_boxplot_input_validation():
    for bad in (0, -1, math.nan, math.inf):
        with pytest.raises(ValueError, match="whisker_multiplier"):
            BoxplotConfig(whisker_multiplier=bad)
        with pytest.raises(ValueError, match="whisker_multiplier"):
            box_stats(KNOWN, bad)
    with pytest.raises(ValueError, match="dpi"):
        BoxplotConfig(dpi=1)
    with pytest.raises(ValueError, match="source label"):
        draw_boxplot(KNOWN, " ")
    with pytest.raises(ValueError, match="no groups"):
        draw_boxplot({}, SOURCE)
    with pytest.raises(ValueError, match="'empty': no values"):
        draw_boxplot({"ok": KNOWN, "empty": []}, SOURCE)
    assert plt.get_fignums() == []


def test_cli_boxplot_and_both(tmp_path, capsys):
    table = tmp_path / "t.csv"
    pd.DataFrame(
        {
            "sampling_site": [f"S{i}" for i in range(10)],
            "species_richness": KNOWN,
            "habitat_type": ["a"] * 5 + ["b"] * 4 + [""],
        }
    ).to_csv(table, index=False)
    out = tmp_path / "box.png"
    main(
        [
            "--input",
            str(table),
            "--plot",
            "boxplot",
            "--output",
            str(out),
            "--source",
            "T",
        ]
    )
    assert out.read_bytes()[:4] == b"\x89PNG"
    grouped = tmp_path / "grouped.png"
    main(
        [
            "--input",
            str(table),
            "--plot",
            "boxplot",
            "--group-by",
            "habitat_type",
            "--whisker-multiplier",
            "3",
            "--output",
            str(grouped),
        ]
    )
    assert grouped.is_file()
    assert capsys.readouterr().out.count("Wrote") == 2
    assert plt.get_fignums() == []


def test_cli_boxplot_errors(tmp_path):
    table = write_table(tmp_path / "t.csv")
    with pytest.raises(SystemExit, match="cannot be used with --plot both"):
        main(
            [
                "--input",
                str(table),
                "--plot",
                "both",
                "--output",
                str(tmp_path / "x.png"),
            ]
        )
    with pytest.raises(SystemExit, match="no column 'nope'"):
        main(["--input", str(table), "--plot", "boxplot", "--group-by", "nope"])
    with pytest.raises(SystemExit, match="whisker_multiplier"):
        main(["--input", str(table), "--plot", "boxplot", "--whisker-multiplier", "0"])


# --- KDE, ECDF and normal Q-Q plots -------------------------------------------------

SHAPE_PLOTS = [
    (draw_kde, plot_kde),
    (draw_ecdf, plot_ecdf),
    (draw_qq, plot_qq),
]
EMPTY = [[], [None, ""], [math.nan]]


def caption_of(fig):
    return [t.get_text() for t in fig.texts][-1]


def test_ecdf_known_values():
    x, cumulative = ecdf([3, 1, 2, 2, 4, None])
    assert x.tolist() == [1, 2, 3, 4]
    assert cumulative.tolist() == [0.2, 0.6, 0.8, 1.0]


def test_ecdf_constant_and_single_value():
    for values in ([5, 5, 5], [5]):
        x, cumulative = ecdf(values)
        assert x.tolist() == [5] and cumulative.tolist() == [1.0]


def test_kde_curve_integrates_to_one_and_peaks_near_the_centre():
    rng = np.random.default_rng(1)
    data = rng.normal(100, 5, 400)
    curve = kde_curve(data)
    area = np.trapezoid(curve.density, curve.x)
    assert area == pytest.approx(1.0, abs=0.01)
    assert abs(curve.x[np.argmax(curve.density)] - 100) < 3
    # Silverman: h = (n * 3 / 4) ** (-1/5) * sd
    assert curve.bandwidth == pytest.approx((400 * 3 / 4) ** -0.2 * data.std(ddof=1))
    assert not curve.cut_at_zero


def test_kde_bandwidth_is_configurable_and_smooths_more_when_larger():
    data = [60, 62, 62, 63, 63, 63, 65, 70, 70, 71]
    narrow, wide = kde_curve(data, 0.5), kde_curve(data, 4.0)
    assert narrow.bandwidth == pytest.approx(0.5)
    assert wide.bandwidth == pytest.approx(4.0)
    assert narrow.density.max() > wide.density.max()


def test_kde_curve_stops_at_zero_for_non_negative_data():
    curve = kde_curve([0, 1, 1, 2, 3, 5])
    assert curve.cut_at_zero and curve.x[0] == 0.0
    assert not kde_curve([-3, -1, 0, 2, 4]).cut_at_zero


@pytest.mark.parametrize("values", [[7], [7, 7, 7], [4.5, 4.5]])
def test_kde_curve_needs_two_different_values(values):
    with pytest.raises(ValueError, match="at least 2 different values"):
        kde_curve(values)


def test_qq_stats_line_goes_through_the_quartiles():
    rng = np.random.default_rng(2)
    data = rng.normal(70, 4, 300)
    stats = qq_stats(data)
    assert stats.n == 300 and not stats.has_ties
    assert np.all(np.diff(stats.theoretical) > 0)
    assert stats.observed.tolist() == sorted(data)
    # for normal data the line is close to mean + sd * z
    assert stats.intercept == pytest.approx(70, abs=1)
    assert stats.slope == pytest.approx(4, abs=0.6)


def test_qq_stats_normal_quantiles_are_symmetric_hazen_positions():
    stats = qq_stats([1, 2, 3, 4])
    # positions 0.125, 0.375, 0.625, 0.875
    assert stats.theoretical == pytest.approx(
        [-1.1503, -0.3186, 0.3186, 1.1503], abs=1e-3
    )


def test_qq_stats_constant_and_spiked_data_have_no_line():
    constant = qq_stats([7, 7, 7, 7])
    assert constant.slope is None and constant.intercept is None and constant.has_ties
    spiked = qq_stats([5] * 8 + [9, 1])
    assert spiked.slope is None


@pytest.mark.parametrize("values", EMPTY)
def test_shape_plots_reject_empty_data(values):
    for draw, _ in SHAPE_PLOTS:
        with pytest.raises(ValueError, match="no values to plot"):
            draw(values, SOURCE)
    for function in (ecdf, qq_stats, kde_curve):
        with pytest.raises(ValueError, match="no values to plot"):
            function(values)
    assert plt.get_fignums() == []


@pytest.mark.parametrize(("draw", "plot"), SHAPE_PLOTS)
def test_shape_plots_save_a_closed_png(draw, plot, tmp_path):
    path = plot(COUNTS, SOURCE, tmp_path / "sub" / "fig.png")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    height, width = mpimg.imread(path).shape[:2]
    config = ShapePlotConfig()
    assert (width, height) == (
        int(config.figsize[0] * config.dpi),
        int(config.figsize[1] * config.dpi),
    )
    assert plt.get_fignums() == []
    with pytest.raises(ValueError, match=r"\.png"):
        plot(COUNTS, SOURCE, tmp_path / "fig.pdf")
    assert plt.get_fignums() == []


@pytest.mark.parametrize(("draw", "plot"), SHAPE_PLOTS)
def test_shape_plots_close_the_figure_when_saving_fails(draw, plot, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    with pytest.raises(OSError):
        plot(COUNTS, SOURCE, blocker / "fig.png")
    assert plt.get_fignums() == []


@pytest.mark.parametrize(("draw", "plot"), SHAPE_PLOTS)
def test_shape_plots_need_a_source_label(draw, plot):
    for bad in ("", "   "):
        with pytest.raises(ValueError, match="source label"):
            draw(COUNTS, bad)
    assert plt.get_fignums() == []


@pytest.mark.parametrize(("draw", "plot"), SHAPE_PLOTS)
@pytest.mark.parametrize("values", [[7], [7, 7, 7, 7], [3, 9]])
def test_shape_plots_handle_tiny_and_constant_samples(draw, plot, values, tmp_path):
    fig = draw(values, SOURCE)
    try:
        assert "Only" in caption_of(fig)  # fewer than 10 values: flagged
    finally:
        plt.close(fig)
    assert plot(values, SOURCE, tmp_path / "tiny.png").stat().st_size > 0


def test_kde_without_a_curve_says_why_and_still_draws_the_bars():
    fig = draw_kde([7, 7, 7, 7], SOURCE)
    try:
        ax = fig.axes[0]
        assert "all values are equal" in caption_of(fig)
        assert len(ax.patches) >= 1 and len(ax.lines) == 0
    finally:
        plt.close(fig)
    fig = draw_kde([7], SOURCE)
    try:
        assert "only one value" in caption_of(fig)
    finally:
        plt.close(fig)


def test_kde_figure_labels_and_discrete_warning():
    fig = draw_kde(COUNTS, SOURCE, KdeConfig(bandwidth=2.0))
    try:
        ax = fig.axes[0]
        assert ax.get_title(loc="left") == f"Source: {SOURCE}"
        assert "species" in ax.get_xlabel().lower() and ax.get_ylabel() == "Density"
        assert len(ax.lines) == 1 and len(ax.patches) >= 5
        caption = caption_of(fig).replace("\n", " ")
        assert "n = 10 sites" in caption and "bandwidth 2" in caption
        assert "set by you" in caption
        assert "whole numbers" in caption and "values no site can have" in caption
    finally:
        plt.close(fig)


def test_kde_continuous_data_has_no_whole_number_warning_and_uses_silverman():
    rng = np.random.default_rng(3)
    fig = draw_kde(rng.normal(10.5, 2.2, 200), SOURCE)
    try:
        caption = caption_of(fig).replace("\n", " ")
        assert "whole numbers" not in caption and "Silverman" in caption
    finally:
        plt.close(fig)


def test_ecdf_figure_is_a_step_function_ending_at_100_percent():
    fig = draw_ecdf(COUNTS, SOURCE)
    try:
        ax = fig.axes[0]
        assert ax.get_title(loc="left") == f"Source: {SOURCE}"
        step = ax.lines[0]
        y = step.get_ydata()
        assert y[0] == 0.0 and y[-1] == 1.0 and np.all(np.diff(y) >= 0)
        assert ax.get_ylim()[1] > 1.0
        assert any("median 63" in t.get_text() for t in ax.get_legend().get_texts())
        assert "at or below" in caption_of(fig) and "n = 10 sites" in caption_of(fig)
    finally:
        plt.close(fig)


def test_ecdf_constant_sample_is_one_step():
    fig = draw_ecdf([7, 7, 7, 7], SOURCE)
    try:
        assert "single step from 0% to 100%" in caption_of(fig)
    finally:
        plt.close(fig)


def test_qq_figure_elements_and_notes():
    fig = draw_qq(COUNTS, SOURCE)
    try:
        ax = fig.axes[0]
        assert ax.get_title(loc="left") == f"Source: {SOURCE}"
        assert "normal quantile" in ax.get_xlabel().lower()
        assert len(ax.collections[0].get_offsets()) == 10
        assert len(ax.lines) == 1  # the quartile line
        caption = caption_of(fig).replace("\n", " ")
        assert "Tied counts" in caption and "skew or heavy tails" in caption
    finally:
        plt.close(fig)


def test_qq_constant_sample_has_points_but_no_line():
    fig = draw_qq([7, 7, 7, 7, 7, 7, 7, 7, 7, 7], SOURCE)
    try:
        ax = fig.axes[0]
        assert len(ax.lines) == 0 and len(ax.collections[0].get_offsets()) == 10
        assert "No reference line" in caption_of(fig).replace("\n", " ")
    finally:
        plt.close(fig)


def test_shape_plot_config_validation():
    with pytest.raises(ValueError, match="dpi"):
        ShapePlotConfig(dpi=1)
    for bad in (0, -1, math.nan, math.inf):
        with pytest.raises(ValueError, match="bandwidth"):
            KdeConfig(bandwidth=bad)
    assert KdeConfig(bandwidth=1.5).bandwidth == 1.5


def test_shape_plot_size_and_title_are_configurable(tmp_path):
    config = ShapePlotConfig(title="My title", figsize=(4, 3), dpi=100)
    fig = draw_ecdf(COUNTS, SOURCE, config)
    try:
        assert fig.get_suptitle() == "My title"
    finally:
        plt.close(fig)
    path = plot_ecdf(COUNTS, SOURCE, tmp_path / "s.png", config)
    assert mpimg.imread(path).shape[:2] == (300, 400)


def test_cli_draws_kde_ecdf_and_qq(tmp_path, capsys):
    table = write_table(tmp_path / "t.csv")
    for name in ("kde", "ecdf", "qq"):
        out = tmp_path / f"{name}.png"
        extra = ["--bandwidth", "2"] if name == "kde" else []
        main(["--input", str(table), "--plot", name, "--output", str(out), *extra])
        assert out.read_bytes()[:4] == b"\x89PNG"
    assert capsys.readouterr().out.count("Wrote") == 3
    assert plt.get_fignums() == []


def test_cli_all_writes_every_plot_and_refuses_one_output(
    tmp_path, monkeypatch, capsys
):
    import src.visualization as module

    monkeypatch.setattr(module, "DEFAULT_OUTPUT", tmp_path / "figures")
    table = write_table(tmp_path / "t.csv")
    main(["--input", str(table), "--plot", "all", "--source", "T"])
    names = sorted(p.name for p in (tmp_path / "figures").iterdir())
    assert names == [
        f"species_richness_{kind}.png"
        for kind in ("boxplot", "ecdf", "histogram", "kde", "qq")
    ]
    assert capsys.readouterr().out.count("Wrote") == 5
    with pytest.raises(SystemExit, match="cannot be used with --plot all"):
        main(
            [
                "--input",
                str(table),
                "--plot",
                "all",
                "--output",
                str(tmp_path / "x.png"),
            ]
        )
    with pytest.raises(SystemExit, match="bandwidth"):
        main(["--input", str(table), "--plot", "kde", "--bandwidth", "-1"])
    assert plt.get_fignums() == []


# --- regional bar and box plots -----------------------------------------------------

SITES = pd.DataFrame(
    {
        "sampling_site": [f"S{i}" for i in range(14)],
        "region": ["Wales"] * 5
        + ["England"] * 4
        + ["Scotland"]
        + [""] * 2
        + [None] * 2,
        "species_richness": [60, 62, 64, 66, 90, 70, 71, 72, 73, 50, 55, 56, 57, 58],
    }
)
CAVEATS = ("not sampled in the same way", "not estimates for the regions", "cause")


def regional_caption(fig):
    return " ".join(caption_of(fig).split())


def summary_of(sites=SITES):
    return regional_summary(sites)


def test_regional_groups_order_and_missing_region():
    groups = regional_groups(SITES)
    assert list(groups) == ["England", "Scotland", "Wales", UNKNOWN_REGION]
    assert [len(g) for g in groups.values()] == [4, 1, 5, 4]


def test_regional_bar_labels_sample_sizes_and_elements():
    fig = draw_regional_bar(summary_of(), SOURCE, sites=SITES)
    try:
        ax = fig.axes[0]
        labels = [t.get_text() for t in ax.get_yticklabels()]
        assert labels == [
            "England (n = 4)",
            "Scotland (n = 1)",
            "Wales (n = 5)",
            f"{UNKNOWN_REGION} (n = 4)",
        ]
        assert ax.get_title(loc="left") == f"Source: {SOURCE}"
        assert len(ax.patches) == 4 and ax.get_xlim()[0] == 0
        widths = [bar.get_width() for bar in ax.patches]
        assert widths == pytest.approx(list(summary_of()["mean"]))
        assert len(ax.collections) == 4  # one dot cloud per region
        caption = regional_caption(fig)
        assert "n = 14 sites in 4 group(s)" in caption and "95% t confidence" in caption
        assert "Dots: individual sites" in caption
        for phrase in CAVEATS:
            assert phrase in caption
        assert "not assigned to any region" in caption
    finally:
        plt.close(fig)


def test_regional_bar_interval_lines_follow_the_summary():
    summary = summary_of()
    fig = draw_regional_bar(summary, SOURCE)
    try:
        spans = {
            tuple(ln.get_xdata())
            for ln in fig.axes[0].lines
            if len(ln.get_xdata()) == 2 and ln.get_ydata()[0] == ln.get_ydata()[1]
        }
        wales = summary.set_index("region").loc["Wales"]
        assert (wales.ci_low, wales.ci_high) in spans
        assert "Dots" not in regional_caption(fig)  # no site table given
    finally:
        plt.close(fig)


def test_regional_bar_notes_one_site_and_small_groups():
    fig = draw_regional_bar(summary_of(), SOURCE)
    try:
        caption = regional_caption(fig)
        assert "Scotland: one site, so no interval can be shown." in caption
        assert "England: only 4 sites, so the interval is unreliable." in caption
    finally:
        plt.close(fig)


def test_regional_bar_without_a_missing_region_has_no_unknown_note():
    sites = SITES[SITES["region"] != ""].dropna(subset=["region"])
    fig = draw_regional_bar(summary_of(sites), SOURCE)
    try:
        assert "not assigned to any region" not in regional_caption(fig)
    finally:
        plt.close(fig)


def test_regional_bar_input_errors():
    with pytest.raises(ValueError, match="no regions to plot"):
        draw_regional_bar(summary_of().iloc[0:0], SOURCE)
    with pytest.raises(ValueError, match="missing columns: ci_low"):
        draw_regional_bar(summary_of().drop(columns="ci_low"), SOURCE)
    with pytest.raises(ValueError, match="source label"):
        draw_regional_bar(summary_of(), " ")
    with pytest.raises(ValueError, match="dpi"):
        RegionalBarConfig(dpi=1)
    assert plt.get_fignums() == []


def test_regional_bar_saves_a_closed_png(tmp_path):
    path = plot_regional_bar(
        summary_of(), SOURCE, tmp_path / "r" / "bar.png", sites=SITES
    )
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert mpimg.imread(path).shape[0] > 100 and plt.get_fignums() == []
    with pytest.raises(ValueError, match=r"\.png"):
        plot_regional_bar(summary_of(), SOURCE, tmp_path / "bar.svg")
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(OSError):
        plot_regional_bar(summary_of(), SOURCE, blocker / "bar.png")
    assert plt.get_fignums() == []


def test_regional_bar_with_a_single_region(tmp_path):
    one = SITES[SITES["region"] == "Wales"]
    assert plot_regional_bar(summary_of(one), SOURCE, tmp_path / "one.png").is_file()


def test_regional_boxplot_labels_groups_and_carries_the_caveat():
    fig = draw_regional_boxplot(SITES, SOURCE)
    try:
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        assert labels == [
            "England (n = 4)",
            "Scotland (n = 1)",
            "Wales (n = 5)",
            f"{UNKNOWN_REGION} (n = 4)",
        ]
        assert fig.get_suptitle() == "Species richness by region"
        caption = regional_caption(fig)
        for phrase in CAVEATS:
            assert phrase in caption
        assert (
            "within each group" in caption and "not assigned to any region" in caption
        )
        assert "Scotland: only 1 value(s)" in caption
    finally:
        plt.close(fig)


def test_regional_boxplot_flags_the_value_beyond_the_whisker_in_its_group():
    fig = draw_regional_boxplot(SITES, SOURCE)
    try:
        fliers = [ln for ln in fig.axes[0].lines if ln.get_xdata().tolist() == [90.0]]
        assert fliers, "Wales 90 should be a circle within Wales"
    finally:
        plt.close(fig)


def test_regional_boxplot_keeps_a_user_note_and_saves(tmp_path):
    from src.visualization import BoxplotConfig

    config = BoxplotConfig(title="T", note="Extra context.")
    fig = draw_regional_boxplot(SITES, SOURCE, config)
    try:
        assert "Extra context." in regional_caption(fig)
    finally:
        plt.close(fig)
    path = plot_regional_boxplot(SITES, SOURCE, tmp_path / "box.png")
    assert path.stat().st_size > 0 and plt.get_fignums() == []


def test_regional_boxplot_with_no_sites_is_an_error():
    with pytest.raises(ValueError, match="no regions to plot"):
        draw_regional_boxplot(SITES.iloc[0:0], SOURCE)
    assert plt.get_fignums() == []


def test_cli_regional_writes_both_figures(tmp_path, monkeypatch, capsys):
    import src.visualization as module

    monkeypatch.setattr(module, "DEFAULT_OUTPUT", tmp_path / "figures")
    table = tmp_path / "sites.csv"
    SITES.to_csv(table, index=False)
    main(["--input", str(table), "--plot", "regional", "--source", "T"])
    names = sorted(p.name for p in (tmp_path / "figures").iterdir())
    assert names == [
        "species_richness_regional_bar.png",
        "species_richness_regional_box.png",
    ]
    assert capsys.readouterr().out.count("Wrote") == 2
    assert plt.get_fignums() == []


def test_cli_regional_errors(tmp_path):
    table = tmp_path / "sites.csv"
    SITES.to_csv(table, index=False)
    with pytest.raises(SystemExit, match="cannot be used with --plot regional"):
        main(["--input", str(table), "--plot", "regional", "--output", "x.png"])
    no_region = write_table(tmp_path / "no_region.csv")
    with pytest.raises(SystemExit, match="no column 'region'"):
        main(["--input", str(no_region), "--plot", "regional"])
    assert plt.get_fignums() == []


# --- raw richness versus richness per survey hour -----------------------------------


def rate_input():
    """Wood: 5 sites (4 rates). Fen: 3 sites (no rate). 2 sites with no habitat."""
    rows = (
        [("wood", 60 + 2 * i, "complete", 120 + 6 * i) for i in range(4)]
        + [("wood", 70, "unavailable", pd.NA)]
        + [("fen", 50 + i, "incomplete", pd.NA) for i in range(3)]
        + [("", 40, "complete", 120), (None, 44, "complete", 130)]
    )
    sites = pd.DataFrame(
        {
            "sampling_site": [f"S{i}" for i in range(len(rows))],
            "region": "England",
            "habitat_type": [r[0] for r in rows],
            "species_richness": [r[1] for r in rows],
            "n_surveys": 2,
            "effort_status": [r[2] for r in rows],
            "total_effort_minutes": [r[3] for r in rows],
        }
    )
    return rate_eligibility(sites)


def test_rate_figure_has_two_panels_with_labels_and_sample_sizes():
    fig = draw_rate_comparison(rate_input(), SOURCE)
    try:
        left, right = fig.axes[:2]
        assert [t.get_text() for t in left.get_yticklabels()] == [
            "fen\n(n = 3; 0 with rate)",
            "wood\n(n = 5; 4 with rate)",
            f"{UNKNOWN_HABITAT}\n(n = 2; 2 with rate)",
        ]
        assert "Raw richness" in left.get_title(loc="left")
        assert "per survey hour" in right.get_title(loc="left")
        assert "species" in left.get_xlabel().lower()
        assert right.get_xlabel() == "Species per survey hour"
        assert fig.get_suptitle().startswith("Raw richness and richness per")
    finally:
        plt.close(fig)


def test_rate_figure_draws_every_habitat_raw_but_only_eligible_sites_for_the_rate():
    fig = draw_rate_comparison(rate_input(), SOURCE)
    try:
        left, right = fig.axes[:2]
        medians_left = [ln for ln in left.lines if len(set(ln.get_ydata())) == 2]
        assert len(left.patches) == 3  # fen, wood, unknown: all have raw values
        assert len(right.patches) == 2  # fen has no eligible site: no box
        assert any(t.get_text() == "no eligible site" for t in right.texts)
        assert medians_left
    finally:
        plt.close(fig)


def test_rate_figure_caption_reports_counts_and_that_rate_is_not_rarefaction():
    fig = draw_rate_comparison(rate_input(), SOURCE)
    try:
        caption = " ".join(caption_of(fig).split())
        assert f"Source: {SOURCE}" in caption
        assert "n = 10 sites; 6 eligible for a rate, 4 excluded" in caption
        assert "complete, positive and comparable effort" in caption
        assert "not rarefaction" in caption and "full correction" in caption
        assert "each survey's effort counted once" in caption
        assert "favours low-effort sites" in caption
    finally:
        plt.close(fig)


def test_rate_figure_with_no_eligible_site_says_so():
    table = rate_input().assign(eligible=False, richness_per_hour=float("nan"))
    fig = draw_rate_comparison(table, SOURCE)
    try:
        assert "No site is eligible" in " ".join(caption_of(fig).split())
        assert len(fig.axes[1].patches) == 0
    finally:
        plt.close(fig)


def test_rate_figure_accepts_text_columns_as_read_from_csv(tmp_path):
    path = tmp_path / "rates.csv"
    rate_input().to_csv(path, index=False)
    text = pd.read_csv(path, dtype=str, keep_default_na=False)
    fig = draw_rate_comparison(text, SOURCE)
    try:
        assert "6 eligible" in " ".join(caption_of(fig).split())
    finally:
        plt.close(fig)


def test_rate_figure_input_errors():
    with pytest.raises(ValueError, match="no sites to plot"):
        draw_rate_comparison(rate_input().iloc[0:0], SOURCE)
    with pytest.raises(ValueError, match="missing columns: richness_per_hour"):
        draw_rate_comparison(rate_input().drop(columns="richness_per_hour"), SOURCE)
    with pytest.raises(ValueError, match="source label"):
        draw_rate_comparison(rate_input(), " ")
    assert plt.get_fignums() == []


def test_rate_figure_saves_a_closed_png(tmp_path):
    path = plot_rate_comparison(rate_input(), SOURCE, tmp_path / "r" / "rate.png")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert mpimg.imread(path).shape[1] > mpimg.imread(path).shape[0]  # wide: 2 panels
    with pytest.raises(ValueError, match=r"\.png"):
        plot_rate_comparison(rate_input(), SOURCE, tmp_path / "rate.pdf")
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(OSError):
        plot_rate_comparison(rate_input(), SOURCE, blocker / "rate.png")
    assert plt.get_fignums() == []


def test_cli_rate_writes_the_figure(tmp_path, monkeypatch, capsys):
    import src.visualization as module

    monkeypatch.setattr(module, "DEFAULT_OUTPUT", tmp_path / "figures")
    table = tmp_path / "sites.csv"
    pd.DataFrame(
        {
            "sampling_site": [f"S{i}" for i in range(6)],
            "habitat_type": ["a", "a", "a", "b", "b", ""],
            "species_richness": [60, 62, 64, 70, 71, 55],
            "effort_status": ["complete"] * 5 + ["unavailable"],
            "total_effort_minutes": ["120", "125", "130", "120", "400", ""],
        }
    ).to_csv(table, index=False)
    main(
        [
            "--input",
            str(table),
            "--plot",
            "rate",
            "--source",
            "T",
            "--max-effort-ratio",
            "3",
        ]
    )
    out = tmp_path / "figures" / "species_richness_rate.png"
    assert out.read_bytes()[:4] == b"\x89PNG" and "Wrote" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="max_effort_ratio"):
        main(["--input", str(table), "--plot", "rate", "--max-effort-ratio", "0.5"])
    assert plt.get_fignums() == []
