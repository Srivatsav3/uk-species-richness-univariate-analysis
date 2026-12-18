"""Tests for univariate statistics against hand-worked and published values."""

import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.statistics import bootstrap_mean, describe, main

# n = 8, mean 5, squared deviations sum to 32, so SD = sqrt(32 / 7).
SAMPLE = [2, 4, 4, 4, 5, 5, 7, 9]
T_975_DF7 = 2.364624  # standard t-table value
T_95_DF7 = 1.894579


def test_known_results():
    d = describe(SAMPLE)
    se = math.sqrt(32 / 7) / math.sqrt(8)
    assert (d.n, d.n_missing, d.mean, d.median) == (8, 0, 5.0, 4.5)
    assert d.modes == (4.0,) and d.mode_count == 3
    assert d.std_dev == pytest.approx(math.sqrt(32 / 7))
    assert d.standard_error == pytest.approx(se)
    assert d.ci_low == pytest.approx(5 - T_975_DF7 * se, abs=1e-5)
    assert d.ci_high == pytest.approx(5 + T_975_DF7 * se, abs=1e-5)


def test_confidence_level_is_configurable():
    d90, d95, d99 = (describe(SAMPLE, level) for level in (0.90, 0.95, 0.99))
    assert d90.confidence_level == 0.90
    assert d90.ci_high == pytest.approx(5 + T_95_DF7 * d90.standard_error, abs=1e-5)
    assert d99.ci_low < d95.ci_low < d90.ci_low
    assert d99.ci_high > d95.ci_high > d90.ci_high


def test_interval_agrees_with_scipy():
    values = np.random.default_rng(1).integers(40, 90, 25)
    d = describe(values, 0.95)
    low, high = stats.t.interval(
        0.95, len(values) - 1, loc=values.mean(), scale=stats.sem(values)
    )
    assert (d.ci_low, d.ci_high) == pytest.approx((low, high))


@pytest.mark.parametrize("level", [0, 1, -0.5, 95])
def test_invalid_level_is_rejected(level):
    with pytest.raises(ValueError, match="between 0 and 1"):
        describe(SAMPLE, level)
    with pytest.raises(ValueError, match="between 0 and 1"):
        bootstrap_mean(SAMPLE, level)


# --- spread -------------------------------------------------------------------------


def test_spread_reference_values():
    d = describe(SAMPLE)
    assert (d.minimum, d.maximum, d.value_range) == (2.0, 9.0, 7.0)
    # positions 1.75 and 5.25 in [2, 4, 4, 4, 5, 5, 7, 9]
    assert (d.q1, d.q3, d.iqr) == (4.0, 5.5, 1.5)
    assert d.quartile_method == "linear"
    assert d.variance == pytest.approx(32 / 7)
    assert d.std_dev == pytest.approx(2.1380899353)
    assert d.coefficient_of_variation == pytest.approx(42.7617987, abs=1e-6)


@pytest.mark.parametrize(
    ("values", "q1", "median", "q3"),
    [
        ([1, 2, 3, 4], 1.75, 2.5, 3.25),  # R quantile(type = 7)
        ([1, 2, 3, 4, 5], 2.0, 3.0, 4.0),
        ([7, 15, 36, 39, 40, 41], 20.25, 37.5, 39.75),
        ([10, 20], 12.5, 15.0, 17.5),
    ],
)
def test_linear_quartiles_match_published_values(values, q1, median, q3):
    d = describe(values[::-1])
    assert (d.q1, d.median, d.q3) == (q1, median, q3)


def test_textbook_variance():
    d = describe([600, 470, 170, 430, 300])
    assert (d.mean, d.variance) == (394.0, 27130.0)
    assert d.std_dev == pytest.approx(164.7119, abs=1e-4)


def test_cv_does_not_depend_on_units():
    a, b = describe(SAMPLE), describe([v * 60 for v in SAMPLE])
    assert a.coefficient_of_variation == pytest.approx(b.coefficient_of_variation)


@pytest.mark.parametrize("values", [[-1, 1], [0, 0, 0], [0.1, 0.2, -0.3]])
def test_zero_mean_leaves_cv_undefined(values):
    d = describe(values)
    assert d.coefficient_of_variation is None
    assert d.variance is not None
    assert any("mean is zero" in note for note in d.notes)


def test_negative_values_are_flagged():
    d = describe([-4, -6])
    assert d.coefficient_of_variation < 0
    assert any("negative values" in note for note in d.notes)


def test_constant_sample_spread():
    d = describe([0.1] * 5)
    assert d.value_range == d.iqr == d.variance == d.coefficient_of_variation == 0.0


def test_insufficient_samples():
    empty, one = describe([]), describe([8])
    for name in (
        "minimum",
        "maximum",
        "value_range",
        "q1",
        "q3",
        "iqr",
        "variance",
        "std_dev",
        "coefficient_of_variation",
    ):
        assert getattr(empty, name) is None, name
    assert (one.minimum, one.maximum, one.value_range) == (8.0, 8.0, 0.0)
    assert one.q1 is one.q3 is one.iqr is None
    assert one.variance is one.std_dev is one.coefficient_of_variation is None


# --- shape and normality ------------------------------------------------------------

# Published example (Wikipedia / Real Statistics): W = 0.79, p = 0.0067.
WEIGHTS = [148, 154, 158, 160, 161, 162, 166, 170, 182, 195, 236]


def hand_shape(values):
    """G1 and G2 from the textbook formulas, independent of scipy."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    m2, m3, m4 = (((x - x.mean()) ** k).mean() for k in (2, 3, 4))
    g1, g2 = m3 / m2**1.5, m4 / m2**2 - 3
    skew = g1 * math.sqrt(n * (n - 1)) / (n - 2)
    kurt = (n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * g2 + 6)
    return skew, kurt


def test_skewness_and_kurtosis_match_the_formulas():
    d = describe(SAMPLE)
    skew, kurt = hand_shape(SAMPLE)
    assert (d.skewness, d.excess_kurtosis) == pytest.approx((skew, kurt))
    assert d.skewness == pytest.approx(0.8184876, abs=1e-6)
    assert d.excess_kurtosis == pytest.approx(0.940625, abs=1e-6)


def test_shapiro_wilk_reference_values():
    d = describe(WEIGHTS)
    assert d.shapiro_w == pytest.approx(0.7888, abs=1e-4)
    assert d.shapiro_p == pytest.approx(0.0067, abs=1e-4)
    assert d.skewness == pytest.approx(1.95608, abs=1e-5)
    assert d.excess_kurtosis == pytest.approx(4.15216, abs=1e-5)
    # n = 3 has an exact p-value: evenly spaced values give W = 1, p = 1.
    three = describe([1, 2, 3])
    assert (three.shapiro_w, three.shapiro_p) == pytest.approx((1.0, 1.0))


def test_shape_statistics_know_their_direction():
    right = describe([1, 1, 2, 2, 3, 10])
    left = describe([-v for v in [1, 1, 2, 2, 3, 10]])
    assert right.skewness > 0 > left.skewness
    assert left.skewness == pytest.approx(-right.skewness)
    assert left.excess_kurtosis == pytest.approx(right.excess_kurtosis)
    assert describe([1, 2, 3, 4, 5]).skewness == pytest.approx(0, abs=1e-12)


def test_known_distributions_over_large_samples():
    rng = np.random.default_rng(5)
    normal = describe(rng.normal(70, 5, 4000))
    assert abs(normal.skewness) < 0.15 and abs(normal.excess_kurtosis) < 0.3
    assert normal.shapiro_p > 0.01
    uniform = describe(rng.uniform(0, 1, 4000))
    assert uniform.excess_kurtosis == pytest.approx(-1.2, abs=0.1)
    assert uniform.shapiro_p < 1e-6  # large samples detect small departures
    skewed = describe(rng.exponential(1, 4000))
    assert skewed.skewness == pytest.approx(2.0, abs=0.4)
    assert skewed.shapiro_p < 1e-6


def test_shape_is_invariant_to_location_and_scale_and_order():
    a = describe(WEIGHTS)
    b = describe([3 * v + 100 for v in WEIGHTS[::-1]])
    assert (b.skewness, b.excess_kurtosis, b.shapiro_w) == pytest.approx(
        (a.skewness, a.excess_kurtosis, a.shapiro_w)
    )


@pytest.mark.parametrize("values", [[], [4], [4, 9]])
def test_shape_is_undefined_below_three_values(values):
    d = describe(values)
    assert d.skewness is d.excess_kurtosis is d.shapiro_w is d.shapiro_p is None
    assert (len(values) == 2) == any("fewer than 3 values" in n for n in d.notes)


def test_three_values_have_skewness_and_shapiro_but_no_kurtosis():
    d = describe([1, 2, 4])
    assert d.skewness is not None and d.excess_kurtosis is None
    assert 0 < d.shapiro_w <= 1 and 0 < d.shapiro_p <= 1
    assert any("fewer than 4 values" in note for note in d.notes)
    assert describe([1, 2, 4, 9]).excess_kurtosis is not None


@pytest.mark.parametrize("values", [[5, 5, 5], [0.1] * 40, [0, 0, 0, 0]])
def test_constant_sample_has_no_shape_statistics(values, recwarn):
    d = describe(values)
    assert d.skewness is d.excess_kurtosis is d.shapiro_w is d.shapiro_p is None
    assert any("constant sample: skewness" in note for note in d.notes)
    assert not recwarn.list  # no scipy warnings leak out


def test_shapiro_size_limits():
    rng = np.random.default_rng(0)
    at_limit = describe(rng.normal(size=5000))
    assert at_limit.shapiro_p is not None
    over = describe(rng.normal(size=5001))
    assert over.shapiro_w is None and over.shapiro_p is None
    assert over.skewness is not None and over.excess_kurtosis is not None
    assert any("not computed" in note for note in over.notes)


def test_tied_discrete_counts_still_run():
    counts = [3, 4, 4, 5, 5, 5, 6, 6, 7, 20] * 3
    d = describe(counts)
    assert d.shapiro_p < 0.05 and d.skewness > 0
    assert len(set(counts)) < len(counts)  # many ties, as in real count data


def test_missing_values_do_not_enter_shape_statistics():
    assert describe([*WEIGHTS, None, ""]).shapiro_w == describe(WEIGHTS).shapiro_w


# --- modes --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "modes", "count"),
    [
        ([1, 1, 2, 2, 3], (1.0, 2.0), 2),
        ([3, 1, 3, 1], (1.0, 3.0), 2),
        ([1, 2, 3], (), 1),
        ([7], (7.0,), 1),
        ([5, 5, 5], (5.0,), 3),
    ],
)
def test_multiple_and_absent_modes(values, modes, count):
    d = describe(values)
    assert (d.modes, d.mode_count) == (modes, count)


# --- empty, constant and small samples ----------------------------------------------


@pytest.mark.parametrize("values", [[], [None, np.nan, "", pd.NA]])
def test_empty_sample(values):
    d = describe(values)
    assert (d.n, d.n_missing, d.modes) == (0, len(values), ())
    assert d.mean is d.median is d.standard_error is d.ci_low is d.ci_high is None
    assert "empty sample" in d.notes[0]


def test_single_value_has_no_standard_error_or_interval():
    d = describe([12])
    assert (d.n, d.mean, d.median, d.modes) == (1, 12.0, 12.0, (12.0,))
    assert d.std_dev is d.standard_error is d.ci_low is d.ci_high is None
    assert any("undefined" in note for note in d.notes)


def test_two_values():
    d = describe([10, 14])
    assert d.standard_error == pytest.approx(2.0)
    assert d.ci_high == pytest.approx(12 + 12.706205 * 2, abs=1e-4)
    assert any("small sample" in note for note in d.notes)


@pytest.mark.parametrize("value", [6, 0.1])
def test_constant_sample_has_zero_width_interval(value):
    d = describe([value] * 10)
    assert d.std_dev == d.standard_error == 0.0
    assert d.ci_low == d.ci_high == d.mean == pytest.approx(value)
    assert any("constant sample" in note for note in d.notes)


def test_large_varied_sample_has_no_warnings():
    assert describe([1, 2, 2, 3] * 10).notes == ()


def test_missing_values_are_excluded_and_counted():
    d = describe(["2", "4", "", None, "6"])
    assert (d.n, d.n_missing, d.mean) == (3, 2, 4.0)


@pytest.mark.parametrize("values", [[1, "many"], [1, math.inf]])
def test_non_numeric_and_infinite_values_are_errors(values):
    with pytest.raises(ValueError):
        describe(values)


# --- bootstrap ----------------------------------------------------------------------


def test_bootstrap_is_seeded_and_ignores_row_order():
    a = bootstrap_mean(SAMPLE, seed=7)
    assert a == bootstrap_mean(SAMPLE, seed=7) == bootstrap_mean(SAMPLE[::-1], seed=7)
    assert a != bootstrap_mean(SAMPLE, seed=8)


def test_bootstrap_is_close_to_theory():
    values = np.random.default_rng(2).normal(70, 5, 200)
    b = bootstrap_mean(values, resamples=4000, seed=1)
    d = describe(values)
    assert b.standard_error == pytest.approx(d.standard_error, rel=0.06)
    assert b.ci_low == pytest.approx(d.ci_low, abs=0.2)
    assert b.ci_high == pytest.approx(d.ci_high, abs=0.2)
    assert b.ci_low < d.mean < b.ci_high


@pytest.mark.parametrize("values", [[], [3]])
def test_bootstrap_is_undefined_below_two_sites(values):
    b = bootstrap_mean(values)
    assert b.standard_error is b.ci_low is b.ci_high is None


def test_bootstrap_of_a_constant_sample_and_one_resample():
    b = bootstrap_mean([4, 4, 4])
    assert (b.ci_low, b.ci_high, b.standard_error) == (4.0, 4.0, 0.0)
    assert bootstrap_mean(SAMPLE, resamples=1).standard_error is None
    with pytest.raises(ValueError, match="at least 1"):
        bootstrap_mean(SAMPLE, resamples=0)


# --- command line -------------------------------------------------------------------


def write_sites(path, values):
    sites = [f"S{i}" for i in range(len(values))]
    pd.DataFrame({"sampling_site": sites, "species_richness": values}).to_csv(
        path, index=False
    )
    return path


def test_cli_writes_json(tmp_path, capsys):
    source = write_sites(tmp_path / "r.csv", SAMPLE)
    main(["--input", str(source), "--output-dir", str(tmp_path), "--level", "0.9"])
    saved = json.loads((tmp_path / "species_richness_statistics.json").read_text())
    assert saved == json.loads(capsys.readouterr().out)
    assert saved["description"]["n"] == 8
    assert saved["description"]["iqr"] == 1.5
    assert saved["description"]["quartile_method"] == "linear"
    assert saved["description"]["confidence_level"] == 0.9
    assert "bootstrap" not in saved


def test_cli_bootstrap_uses_configured_defaults(tmp_path):
    source = write_sites(tmp_path / "r.csv", SAMPLE)
    main(["--input", str(source), "--output-dir", str(tmp_path), "--bootstrap"])
    saved = json.loads((tmp_path / "species_richness_statistics.json").read_text())
    assert saved["bootstrap"]["resamples"] == 2000
    assert saved["bootstrap"]["seed"] == 20261203
    assert saved["description"]["confidence_level"] == 0.95


def test_cli_errors(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        main(["--input", str(tmp_path / "absent.csv")])
    source = write_sites(tmp_path / "r.csv", SAMPLE)
    with pytest.raises(SystemExit, match="no column"):
        main(["--input", str(source), "--column", "nope"])
    repeated = tmp_path / "twice.csv"
    pd.DataFrame({"sampling_site": ["A", "A"], "species_richness": [1, 2]}).to_csv(
        repeated, index=False
    )
    with pytest.raises(SystemExit, match="one row per sampling_site"):
        main(["--input", str(repeated)])
