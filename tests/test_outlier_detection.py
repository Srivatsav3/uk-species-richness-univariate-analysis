"""Tests for IQR and Z-score outlier flagging (known answers, edge cases)."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from src.analysis import RICHNESS_FILE, site_richness
from src.data_generator import generate_baseline, load_generator_config
from src.outlier_detection import (
    FLAGGED_FILE,
    MIN_VALUES,
    REVIEW_TEXT,
    SUMMARY_FILE,
    OutlierConfig,
    export_outliers,
    find_outliers,
    main,
)

COLUMN = "species_richness"


def sites(values, **extra):
    frame = pd.DataFrame(
        {"sampling_site": [f"S{i:03d}" for i in range(len(values))], COLUMN: values}
    )
    for name, column in extra.items():
        frame[name] = column
    return frame


# 1..9 and 30. Linear quartiles: q1 = 3.25, q3 = 7.75, IQR = 4.5.
# Mean 7.5, sum of squared deviations 622.5, so SD = sqrt(622.5 / 9) = 8.317.
KNOWN = sites([*range(1, 10), 30])
KNOWN_SD = math.sqrt(622.5 / 9)


def test_iqr_known_boundaries_and_flag():
    result = find_outliers(KNOWN)
    b = result.boundaries
    assert (b.q1, b.q3, b.iqr) == (3.25, 7.75, 4.5)
    assert b.iqr_lower == pytest.approx(3.25 - 6.75)
    assert b.iqr_upper == pytest.approx(14.5)
    flagged = result.flagged
    assert list(flagged["sampling_site"]) == ["S009"]
    assert flagged.loc[0, ["value", "direction", "flagged_by"]].tolist() == [
        30.0,
        "high",
        "iqr",
    ]


def test_zscore_known_values_and_threshold():
    # |z| of the value 30 is 22.5 / 8.317 = 2.705: flagged at 2.5, not at 3.
    strict = find_outliers(KNOWN, config=OutlierConfig(z_threshold=2.5))
    assert strict.boundaries.mean == 7.5
    assert strict.boundaries.std_dev == pytest.approx(KNOWN_SD)
    assert strict.boundaries.z_upper == pytest.approx(7.5 + 2.5 * KNOWN_SD)
    assert strict.boundaries.z_lower == pytest.approx(7.5 - 2.5 * KNOWN_SD)
    row = strict.table.set_index("sampling_site").loc["S009"]
    assert row.z_score == pytest.approx(22.5 / KNOWN_SD)
    assert bool(row.z_flag) and row.flagged_by == "both"
    default = find_outliers(KNOWN)
    assert not default.table["z_flag"].any()
    assert default.flagged.loc[0, "flagged_by"] == "iqr"


def test_iqr_multiplier_is_configurable():
    far = find_outliers(KNOWN, config=OutlierConfig(iqr_multiplier=3.0))
    assert far.boundaries.iqr_upper == pytest.approx(7.75 + 13.5)
    assert far.config.iqr_multiplier == 3.0 and len(far.flagged) == 1
    farther = find_outliers(KNOWN, config=OutlierConfig(iqr_multiplier=5.0))
    assert farther.boundaries.iqr_upper == pytest.approx(30.25)
    assert farther.flagged.empty  # 30 is no longer beyond the fence


def test_low_outliers_and_both_directions():
    frame = sites([-40, *([10, 11, 12, 13, 14, 10, 11, 12, 13, 14] * 3), 90])
    result = find_outliers(frame, config=OutlierConfig(z_threshold=2.5))
    by_site = result.flagged.set_index("sampling_site")
    assert by_site.loc["S000", "direction"] == "low"
    assert by_site.loc["S031", "direction"] == "high"
    assert set(by_site["flagged_by"]) == {"both"}


def test_values_on_the_fence_are_not_flagged():
    frame = sites([1.0, 2, 3, 4, 5, 6, 7, 8])  # q1 = 2.75, q3 = 6.25, IQR = 3.5
    upper = 6.25 + 1.5 * 3.5
    on_fence = frame.copy()
    on_fence.loc[7, COLUMN] = upper
    assert find_outliers(on_fence).flagged.empty
    on_fence.loc[7, COLUMN] = upper + 0.001
    assert list(find_outliers(on_fence).flagged["sampling_site"]) == ["S007"]


def test_a_symmetric_sample_flags_nothing_and_both_methods_agree_on_a_clear_case():
    normal = np.random.default_rng(11).uniform(60, 80, 500)
    assert find_outliers(sites(normal)).flagged.empty
    spiked = np.append(normal, [150])
    result = find_outliers(sites(spiked))
    assert result.flagged.loc[0, "flagged_by"] == "both"
    assert len(result.flagged) == 1


# --- zero SD, insufficient and unusual samples --------------------------------------


@pytest.mark.parametrize("value", [5, 0.1, 0])
def test_zero_sd_flags_nothing_and_reports_why(value):
    result = find_outliers(sites([value] * 10))
    assert result.boundaries.std_dev == 0.0
    assert result.boundaries.z_lower is None and result.boundaries.z_upper is None
    assert result.table["z_score"].isna().all()
    assert result.flagged.empty and len(result.table) == 10
    assert any("zero standard deviation" in note for note in result.notes)
    assert result.boundaries.iqr == 0.0  # fences collapse onto the one value


def test_zero_iqr_with_variation_flags_every_different_value():
    result = find_outliers(sites([5] * 10 + [9]))
    assert result.boundaries.iqr == 0.0
    assert list(result.flagged["sampling_site"]) == ["S010"]
    assert any("IQR is zero" in note for note in result.notes)


@pytest.mark.parametrize("count", [0, 1, 2, 3])
def test_too_few_values_flag_nothing(count):
    result = find_outliers(sites([1, 2, 3, 500][:count]))
    assert result.n == count and result.flagged.empty
    assert result.boundaries.iqr is None and result.boundaries.mean is None
    assert any(f"at least {MIN_VALUES}" in note for note in result.notes)


def test_four_values_are_enough_to_assess():
    result = find_outliers(sites([1, 2, 3, 100]))
    assert result.boundaries.iqr is not None
    assert any("small sample" in note for note in result.notes)


def test_zscore_threshold_that_cannot_be_reached_is_reported():
    # With n = 10 the largest possible |Z| is 9 / sqrt(10) = 2.85, below 3.
    result = find_outliers(sites([0] * 9 + [1000]))
    assert not result.table["z_flag"].any()
    assert result.table["iqr_flag"].sum() == 1  # the IQR rule still sees it
    assert any("cannot flag anything" in note for note in result.notes)


def test_missing_values_are_not_assessed_or_flagged():
    values = ["10", "11", "12", "13", "", None, "14", "200"]
    result = find_outliers(sites(values))
    assert (result.n, result.n_missing) == (6, 2)
    assert "S004" not in set(result.table["sampling_site"])
    assert any("without a value" in note for note in result.notes)
    assert list(result.flagged["sampling_site"]) == ["S007"]


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError, match="needs sampling_site"):
        find_outliers(sites([1, 2, 3, 4]), column="nope")
    with pytest.raises(ValueError, match="one row per sampling_site"):
        find_outliers(pd.DataFrame({"sampling_site": ["A", "A"], COLUMN: [1, 2]}))
    with pytest.raises(ValueError):
        find_outliers(sites([1, 2, "many", 4]))
    with pytest.raises(ValueError, match="finite"):
        find_outliers(sites([1, 2, 3, math.inf]))


@pytest.mark.parametrize("bad", [0, -1.5, math.nan, math.inf])
def test_invalid_thresholds_are_rejected(bad):
    with pytest.raises(ValueError, match="positive number"):
        OutlierConfig(iqr_multiplier=bad)
    with pytest.raises(ValueError, match="positive number"):
        OutlierConfig(z_threshold=bad)


# --- skewed data: why the rules over-flag -------------------------------------------


def test_skewed_data_is_flagged_mostly_on_the_long_tail_by_the_iqr_rule():
    skewed = np.random.default_rng(11).exponential(10, 500)
    result = find_outliers(sites(skewed))
    iqr_flags, z_flags = result.table["iqr_flag"].sum(), result.table["z_flag"].sum()
    assert iqr_flags >= 2 * z_flags > 0  # the Z rule is dragged by the tail
    assert (result.flagged["direction"] == "high").all()
    # Nothing here is an error: these are draws from one ordinary distribution.
    assert iqr_flags / 500 > 0.05  # many times the rate seen for symmetric data


def test_log_scale_changes_which_values_look_unusual():
    skewed = np.random.default_rng(11).exponential(10, 500)
    raw = find_outliers(sites(skewed))
    logged = find_outliers(sites(np.log(skewed)))
    assert set(raw.flagged["direction"]) == {"high"}
    assert "low" in set(logged.flagged["direction"])


# --- never removes ------------------------------------------------------------------


def test_input_is_never_modified_and_all_sites_stay():
    frame = sites([*range(1, 10), 30], region=["England"] * 10)
    before = frame.copy(deep=True)
    result = find_outliers(frame)
    pd.testing.assert_frame_equal(frame, before)
    assert len(result.table) == len(frame)  # flagged sites are still in the table
    assert set(result.flagged["sampling_site"]) <= set(frame["sampling_site"])
    assert set(result.table["sampling_site"]) == set(frame["sampling_site"])


def test_flagged_export_says_review_and_carries_context(tmp_path):
    frame = sites(
        [*range(1, 10), 30],
        region=["England"] * 10,
        habitat_type=["urban"] * 10,
        effort_status=["complete"] * 10,
    )
    result = find_outliers(frame)
    flagged_path, summary_path = export_outliers(result, COLUMN, tmp_path)
    flagged = pd.read_csv(flagged_path, dtype=str)
    assert flagged.loc[0, "sampling_site"] == "S009"
    assert flagged.loc[0, "review"] == REVIEW_TEXT
    assert flagged.loc[0, "iqr_upper"] == "14.5"
    assert flagged.loc[0, ["region", "habitat_type"]].tolist() == ["England", "urban"]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["n_removed"] == 0 and summary["n_assessed"] == 10
    assert summary["flagged_sites"] == ["S009"]
    assert summary["boundaries"]["iqr_upper"] == 14.5
    assert summary["config"] == {"iqr_multiplier": 1.5, "z_threshold": 3.0}


def test_export_with_nothing_flagged_writes_a_header_only_file(tmp_path):
    result = find_outliers(sites([5] * 10))
    path, _ = export_outliers(result, COLUMN, tmp_path)
    assert pd.read_csv(path).empty and "sampling_site" in path.read_text()


# --- the generated data -------------------------------------------------------------


def test_generated_data_matches_an_independent_computation(tmp_path):
    table = site_richness(pd.DataFrame(generate_baseline(load_generator_config())))
    result = find_outliers(table)
    x = table[COLUMN].to_numpy(dtype=float)
    q1, q3 = np.quantile(x, [0.25, 0.75])
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    expected = set(table.loc[(x < low) | (x > high), "sampling_site"])
    z = (x - x.mean()) / x.std(ddof=1)
    expected_z = set(table.loc[np.abs(z) > 3, "sampling_site"])
    assert set(result.table.loc[result.table["iqr_flag"], "sampling_site"]) == expected
    assert set(result.table.loc[result.table["z_flag"], "sampling_site"]) == expected_z
    assert len(result.table) == len(table) == 120


# --- command line -------------------------------------------------------------------


def test_cli_end_to_end(tmp_path, capsys):
    source = tmp_path / RICHNESS_FILE
    KNOWN.assign(region="England").to_csv(source, index=False)
    before = source.read_bytes()
    out = tmp_path / "out"
    main(
        [
            "--input",
            str(source),
            "--output-dir",
            str(out),
            "--z-threshold",
            "2.5",
            "--iqr-multiplier",
            "1.5",
        ]
    )
    assert source.read_bytes() == before
    summary = json.loads((out / SUMMARY_FILE).read_text(encoding="utf-8"))
    assert summary["config"]["z_threshold"] == 2.5
    assert summary["n_flagged_both"] == 1
    assert (out / FLAGGED_FILE).is_file()
    assert "none removed" in capsys.readouterr().out


def test_cli_errors(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        main(["--input", str(tmp_path / "none.csv")])
    source = tmp_path / "s.csv"
    KNOWN.to_csv(source, index=False)
    with pytest.raises(SystemExit, match="positive number"):
        main(["--input", str(source), "--z-threshold", "0"])
    with pytest.raises(SystemExit, match="needs sampling_site"):
        main(["--input", str(source), "--column", "nope"])
