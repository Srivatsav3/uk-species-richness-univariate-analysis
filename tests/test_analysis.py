"""Tests for site-level richness, counts and unique-survey effort (known answers)."""

import json
import tomllib

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis import (
    COMPARABLE_EFFORT_RATIO,
    EXCLUSION_REASONS,
    HABITAT_COLUMNS,
    HABITAT_FILE,
    RATE_COLUMNS,
    RATE_FILE,
    REGION_COLUMNS,
    REGIONAL_FILE,
    RICHNESS_FILE,
    SITE_COLUMNS,
    SUMMARY_FILE,
    UNKNOWN_HABITAT,
    UNKNOWN_REGION,
    eligibility_report,
    export_analysis,
    habitat_labels,
    habitat_summary,
    main,
    missing_sites,
    rate_eligibility,
    region_labels,
    regional_summary,
    site_richness,
    survey_effort,
)
from src.config import ROOT
from src.data_cleaning import clean, default_cleaning_config, occurrence_cleaning_config
from src.data_generator import generate_baseline, load_generator_config
from src.occurrence_loader import (
    DEFAULT_CONFIG,
    load_occurrences,
    parse_occurrence_config,
)

COLUMNS = [
    "observation_id",
    "species_id",
    "species_name",
    "sampling_site",
    "region",
    "habitat_type",
    "observation_date",
    "survey_id",
    "survey_effort_minutes",
]


def make(rows):
    """rows: (obs, species, site, survey, effort[, region, habitat]) tuples."""
    out = []
    for row in rows:
        obs, species, site, survey, effort, *rest = row
        region, habitat = rest if rest else ("England", "woodland")
        out.append(
            [obs, species, f"name {species}", site, region, habitat]
            + ["2025-05-01", survey, effort]
        )
    return pd.DataFrame(out, columns=COLUMNS)


def row_for(table, site):
    return table.set_index("sampling_site").loc[site]


# A: 3 surveys. S1 (60 min) sees sp1 three times and sp2; S2 (45) sees sp1; S3 (30)
# sees sp3. B: one survey (90 min) with two observations of one species.
KNOWN = make(
    [
        ("o1", "sp1", "A", "S1", "60"),
        ("o2", "sp1", "A", "S1", "60"),
        ("o3", "sp1", "A", "S1", "60"),
        ("o4", "sp2", "A", "S1", "60"),
        ("o5", "sp1", "A", "S2", "45"),
        ("o6", "sp3", "A", "S3", "30"),
        ("o7", "sp9", "B", "S4", "90", "Wales", "wetland"),
        ("o8", "sp9", "B", "S4", "90", "Wales", "wetland"),
    ]
)


def test_known_counts():
    table = site_richness(KNOWN)
    a, b = row_for(table, "A"), row_for(table, "B")
    assert (a.species_richness, a.n_observations, a.n_surveys) == (3, 6, 3)
    assert (b.species_richness, b.n_observations, b.n_surveys) == (1, 2, 1)
    assert list(table.columns) == list(SITE_COLUMNS)
    assert table["sampling_site"].is_unique


def test_effort_is_summed_once_per_survey_not_per_row():
    table = site_richness(KNOWN)
    assert row_for(table, "A").total_effort_minutes == 60 + 45 + 30  # not 4*60+45+30
    assert row_for(table, "B").total_effort_minutes == 90  # not 180


def test_repeat_sightings_add_observations_but_not_richness_or_effort():
    more = make([("o10", "sp1", "A", "S1", "60")] * 1)
    table = site_richness(pd.concat([KNOWN, more], ignore_index=True))
    a = row_for(table, "A")
    assert (a.species_richness, a.n_observations, a.total_effort_minutes) == (3, 7, 135)


def test_richness_does_not_depend_on_row_order():
    shuffled = KNOWN.sample(frac=1, random_state=3)
    assert site_richness(shuffled).equals(site_richness(KNOWN))


def test_region_and_habitat_come_from_the_site_when_available():
    table = site_richness(KNOWN)
    assert row_for(table, "A").region == "England"
    assert row_for(table, "B").habitat_type == "wetland"


def test_missing_or_conflicting_region_and_habitat_stay_blank():
    frame = make(
        [
            ("o1", "sp1", "A", "S1", "60", "", ""),
            ("o2", "sp2", "A", "S1", "60", "", ""),
            ("o3", "sp1", "B", "S2", "60", "England", "woodland"),
            ("o4", "sp2", "B", "S2", "60", "Wales", "wetland"),
            ("o5", "sp1", "C", "S3", "60", "Scotland", ""),
            ("o6", "sp2", "C", "S3", "60", "", "urban"),
        ]
    )
    table = site_richness(frame)
    assert (row_for(table, "A").region, row_for(table, "A").habitat_type) == ("", "")
    assert (row_for(table, "B").region, row_for(table, "B").habitat_type) == ("", "")
    # One blank cell does not hide the value the other rows carry.
    assert (row_for(table, "C").region, row_for(table, "C").habitat_type) == (
        "Scotland",
        "urban",
    )


# --- unavailable effort -------------------------------------------------------------


def test_survey_with_no_effort_makes_the_site_total_unavailable_not_zero():
    frame = make(
        [
            ("o1", "sp1", "A", "S1", "60"),
            ("o2", "sp2", "A", "S2", ""),
            ("o3", "sp3", "A", "S2", ""),
        ]
    )
    a = row_for(site_richness(frame), "A")
    assert pd.isna(a.total_effort_minutes)
    assert a.effort_minutes_known == 60
    assert (a.n_surveys, a.surveys_with_effort, a.surveys_effort_unavailable) == (
        2,
        1,
        1,
    )
    assert a.effort_status == "incomplete"
    assert a.species_richness == 3  # observations still count


def test_site_with_no_effort_at_all_is_unavailable():
    frame = make([("o1", "sp1", "A", "S1", ""), ("o2", "sp2", "A", "S2", "")])
    a = row_for(site_richness(frame), "A")
    assert pd.isna(a.total_effort_minutes) and pd.isna(a.effort_minutes_known)
    assert a.effort_status == "unavailable" and a.surveys_with_effort == 0


@pytest.mark.parametrize("bad", ["0", "-30", "abc", "1.5", "60 mins"])
def test_invalid_effort_is_unavailable(bad):
    frame = make([("o1", "sp1", "A", "S1", bad), ("o2", "sp2", "A", "S2", "50")])
    a = row_for(site_richness(frame), "A")
    assert pd.isna(a.total_effort_minutes)
    assert a.effort_minutes_known == 50 and a.surveys_effort_unavailable == 1


def test_conflicting_effort_within_a_survey_is_unavailable():
    frame = make([("o1", "sp1", "A", "S1", "60"), ("o2", "sp2", "A", "S1", "75")])
    a = row_for(site_richness(frame), "A")
    assert pd.isna(a.total_effort_minutes) and a.surveys_effort_unavailable == 1


def test_one_blank_row_in_a_survey_does_not_hide_its_recorded_effort():
    frame = make(
        [
            ("o1", "sp1", "A", "S1", "60"),
            ("o2", "sp2", "A", "S1", ""),
            ("o3", "sp3", "A", "S2", "30"),
        ]
    )
    a = row_for(site_richness(frame), "A")
    assert a.total_effort_minutes == 90 and a.effort_status == "complete"


def test_records_without_a_survey_are_counted_but_have_no_effort():
    frame = make([("o1", "sp1", "A", "", ""), ("o2", "sp2", "A", "", "")])
    a = row_for(site_richness(frame), "A")
    assert (a.species_richness, a.n_observations, a.n_surveys) == (2, 2, 0)
    assert a.effort_status == "unavailable" and pd.isna(a.total_effort_minutes)


def test_survey_effort_table():
    table = survey_effort(KNOWN).set_index("survey_id")
    assert table["effort_minutes"].to_dict() == {"S1": 60, "S2": 45, "S3": 30, "S4": 90}
    assert table["n_observations"].to_dict() == {"S1": 4, "S2": 1, "S3": 1, "S4": 2}


# --- no zero-observation sites ------------------------------------------------------


def test_sites_come_only_from_observations_so_none_has_zero():
    table = site_richness(KNOWN)
    assert (table["n_observations"] >= 1).all() and (
        table["species_richness"] >= 1
    ).all()
    assert set(table["sampling_site"]) == {"A", "B"}


def test_a_site_with_no_records_is_absent_and_reported_as_missing():
    table = site_richness(KNOWN)
    assert missing_sites(table, {"A", "B", "C"}) == ["C"]
    assert "C" not in set(table["sampling_site"])  # absent, not a row of zeros


def test_empty_input_gives_an_empty_table_and_export_refuses(tmp_path):
    empty = KNOWN.iloc[0:0]
    assert site_richness(empty).empty
    with pytest.raises(ValueError, match="nothing to analyse"):
        export_analysis(empty, tmp_path)


# --- generated data: independent known answers --------------------------------------


@pytest.fixture(scope="module")
def baseline():
    return pd.DataFrame(generate_baseline(load_generator_config()))


def test_generated_baseline_matches_an_independent_computation(baseline):
    table = site_richness(baseline).set_index("sampling_site")
    config = load_generator_config()
    assert len(table) == config.dataset.sites  # every generated site has records
    for site, group in baseline.groupby("sampling_site"):
        row = table.loc[site]
        assert row.species_richness == group["species_id"].nunique()
        assert row.n_observations == len(group)
        assert row.n_surveys == group["survey_id"].nunique()
        per_survey = group.drop_duplicates("survey_id")["survey_effort_minutes"].astype(
            int
        )
        assert row.total_effort_minutes == per_survey.sum()
        assert row.effort_status == "complete"
    # Summing over rows would give a very different, wrong answer.
    row_sum = baseline.assign(m=baseline["survey_effort_minutes"].astype(int))
    assert (
        row_sum.groupby("sampling_site")["m"]
        .sum()
        .gt(table["total_effort_minutes"])
        .all()
    )


def test_generated_baseline_region_and_habitat_match(baseline):
    table = site_richness(baseline).set_index("sampling_site")
    truth = baseline.drop_duplicates("sampling_site").set_index("sampling_site")
    assert table["region"].to_dict() == truth["region"].to_dict()
    assert table["habitat_type"].to_dict() == truth["habitat_type"].to_dict()


def test_cleaned_defective_data_keeps_every_site_and_unavailable_effort():
    config = load_generator_config()
    from src.data_generator import inject_defects

    rows, _ = inject_defects(generate_baseline(config), config)
    result = clean(pd.DataFrame(rows), default_cleaning_config("blank"))
    table = site_richness(result.cleaned)
    assert len(table) == config.dataset.sites
    assert (table["n_observations"] > 0).all()
    # Surveys whose effort was invalid on every row were blanked, so those sites
    # have unavailable effort rather than a total that is silently too small.
    surveys = survey_effort(result.cleaned)
    unavailable = surveys[surveys["effort_minutes"].isna()]
    assert len(unavailable) == 14
    incomplete = table[table["effort_status"] == "incomplete"]
    assert set(incomplete["sampling_site"]) == set(unavailable["sampling_site"])
    assert incomplete["total_effort_minutes"].isna().all()
    assert incomplete["effort_minutes_known"].notna().all()
    assert (
        table.loc[table["effort_status"] == "complete", "total_effort_minutes"]
        .notna()
        .all()
    )


# --- real-format data ---------------------------------------------------------------


def test_real_format_sites_have_richness_but_no_effort_or_habitat():
    with open(DEFAULT_CONFIG, "rb") as handle:
        raw = tomllib.load(handle)
    raw["provenance"] = {k: "fixture" for k in raw["provenance"]}
    raw["provenance"]["download_date"] = "2026-01-01"
    raw["source"]["adapter"] = "gbif"
    path = ROOT / "tests" / "fixtures" / "occurrences" / "gbif_cleaning.csv"
    frame, _ = load_occurrences(parse_occurrence_config(raw), path)
    cleaned = clean(frame, occurrence_cleaning_config()).cleaned
    table = site_richness(cleaned).set_index("sampling_site")
    assert len(table) == 5 and (table["species_richness"] == 1).all()
    cell = table.loc["10km_E450000_N200000"]
    assert (cell.species_richness, cell.n_observations) == (1, 5)
    assert (table["n_surveys"] == 0).all()
    assert (table["effort_status"] == "unavailable").all()
    assert (table["habitat_type"] == "").all()
    # A grid cell holding England and Wales records has no single region.
    assert table.loc["10km_E320000_N270000", "region"] == ""


# --- export and command line --------------------------------------------------------


def test_export_writes_blank_cells_for_unavailable_values(tmp_path):
    frame = make([("o1", "sp1", "A", "S1", ""), ("o2", "sp2", "B", "S2", "40", "", "")])
    table, summary = export_analysis(frame, tmp_path, expected_sites={"A", "B", "Z"})
    text = pd.read_csv(tmp_path / RICHNESS_FILE, dtype=str, keep_default_na=False)
    assert list(text.columns) == list(SITE_COLUMNS)
    a = text.set_index("sampling_site").loc["A"]
    assert a.total_effort_minutes == "" and a.effort_minutes_known == ""
    b = text.set_index("sampling_site").loc["B"]
    assert (b.region, b.habitat_type, b.total_effort_minutes) == ("", "", "40")
    saved = json.loads((tmp_path / SUMMARY_FILE).read_text(encoding="utf-8"))
    assert saved == summary
    assert saved["zero_observation_sites_in_table"] == 0
    assert saved["expected_sites_without_observations"] == ["Z"]
    assert saved["sites_by_effort_status"] == {
        "complete": 1,
        "incomplete": 0,
        "unavailable": 1,
    }


def test_cli_end_to_end_and_input_unchanged(tmp_path, capsys):
    source = tmp_path / "cleaned.csv"
    KNOWN.to_csv(source, index=False)
    baseline = tmp_path / "baseline.csv"
    pd.concat([KNOWN, make([("o99", "sp1", "C", "S9", "10")])]).to_csv(
        baseline, index=False
    )
    before = source.read_bytes()
    out = tmp_path / "out"
    main(
        [
            "--input",
            str(source),
            "--output-dir",
            str(out),
            "--expected-sites",
            str(baseline),
        ]
    )
    assert source.read_bytes() == before
    assert (out / RICHNESS_FILE).is_file() and (out / "survey_effort.csv").is_file()
    assert json.loads((out / SUMMARY_FILE).read_text(encoding="utf-8"))[
        "expected_sites_without_observations"
    ] == ["C"]
    assert "Wrote" in capsys.readouterr().out


def test_cli_reports_a_missing_input(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        main(["--input", str(tmp_path / "none.csv"), "--output-dir", str(tmp_path)])


# --- regional summary ---------------------------------------------------------------


def sites_table(rows):
    """rows: (region, richness[, effort_status, total_effort]) tuples."""
    out = []
    for i, (region, richness, *rest) in enumerate(rows):
        status, effort = rest if rest else ("complete", 100)
        out.append(
            {
                "sampling_site": f"S{i}",
                "region": region,
                "species_richness": richness,
                "effort_status": status,
                "total_effort_minutes": effort,
            }
        )
    return pd.DataFrame(out)


REGIONAL = sites_table(
    [("Wales", v) for v in (2, 4, 6, 8)]
    + [("England", v) for v in (10, 10, 10)]
    + [("Scotland", 5)]
    + [("", 7), (None, 9)]
)


def region_row(summary, name):
    return summary.set_index("region").loc[name]


def test_regional_known_statistics():
    summary = regional_summary(REGIONAL)
    assert list(summary.columns) == list(REGION_COLUMNS)
    wales = region_row(summary, "Wales")
    assert wales.n_sites == 4 and bool(wales.region_known)
    assert (wales["mean"], wales["median"]) == (5.0, 5.0)
    assert (wales.minimum, wales.maximum) == (2.0, 8.0)
    sd = np.sqrt(20 / 3)
    assert wales.std_dev == pytest.approx(sd, abs=1e-4)
    assert wales.cv_percent == pytest.approx(sd / 5 * 100, abs=1e-3)
    se = sd / 2
    assert wales.standard_error == pytest.approx(se, abs=1e-4)
    t = stats.t.ppf(0.975, 3)
    assert wales.ci_low == pytest.approx(5 - t * se, abs=1e-3)
    assert wales.ci_high == pytest.approx(5 + t * se, abs=1e-3)
    assert wales.confidence_level == 0.95
    assert "small sample" in wales.notes


def test_regional_confidence_level_is_configurable():
    narrow = region_row(regional_summary(REGIONAL, level=0.80), "Wales")
    wide = region_row(regional_summary(REGIONAL, level=0.99), "Wales")
    assert wide.ci_high - wide.ci_low > narrow.ci_high - narrow.ci_low
    assert narrow.confidence_level == 0.80


def test_regional_bootstrap_interval_is_seeded_and_inside_the_data():
    first = regional_summary(REGIONAL, resamples=500, seed=7)
    again = regional_summary(REGIONAL, resamples=500, seed=7)
    pd.testing.assert_frame_equal(first, again)
    wales = region_row(first, "Wales")
    assert 2 <= wales.bootstrap_ci_low <= wales["mean"] <= wales.bootstrap_ci_high <= 8


def test_regional_rows_are_alphabetical_with_missing_region_last():
    summary = regional_summary(REGIONAL)
    assert list(summary["region"]) == ["England", "Scotland", "Wales", UNKNOWN_REGION]
    assert list(summary["region_known"]) == [True, True, True, False]


def test_missing_region_is_its_own_group_and_never_merged_or_guessed():
    summary = regional_summary(REGIONAL)
    unknown = region_row(summary, UNKNOWN_REGION)
    assert unknown.n_sites == 2 and unknown["mean"] == 8.0
    assert "not assigned to any region" in unknown.notes
    assert summary["n_sites"].sum() == len(REGIONAL)
    # whitespace-only and missing values are also "no region"
    labels = region_labels(pd.DataFrame({"region": [" ", None, "Wales ", ""]}))
    assert list(labels) == [UNKNOWN_REGION, UNKNOWN_REGION, "Wales", UNKNOWN_REGION]


def test_regional_without_any_missing_region_has_no_unknown_row():
    summary = regional_summary(sites_table([("Wales", 3), ("England", 5)]))
    assert list(summary["region"]) == ["England", "Wales"]
    assert summary["region_known"].all()


def test_regional_one_site_group_has_blank_spread_and_intervals():
    scotland = region_row(regional_summary(REGIONAL), "Scotland")
    assert scotland.n_sites == 1 and scotland["mean"] == 5.0
    assert scotland.minimum == scotland.maximum == 5.0
    for column in ("std_dev", "cv_percent", "standard_error", "ci_low", "ci_high"):
        assert pd.isna(scotland[column])
    assert pd.isna(scotland.bootstrap_ci_low) and "one value" in scotland.notes


def test_regional_constant_group_has_zero_spread_and_a_warning():
    england = region_row(regional_summary(REGIONAL), "England")
    assert england.std_dev == 0 and england.cv_percent == 0
    assert england.ci_low == england.ci_high == 10.0
    assert "constant sample" in england.notes


def test_regional_zero_mean_group_has_no_cv():
    zero = regional_summary(sites_table([("Wales", 0), ("Wales", 0)]))
    assert pd.isna(zero.loc[0, "cv_percent"])


def test_regional_effort_describes_sampling_among_complete_sites():
    table = sites_table(
        [
            ("Wales", 5, "complete", 100),
            ("Wales", 6, "complete", 300),
            ("Wales", 7, "incomplete", pd.NA),
            ("England", 8, "unavailable", pd.NA),
        ]
    )
    summary = regional_summary(table)
    wales, england = region_row(summary, "Wales"), region_row(summary, "England")
    assert wales.n_sites_effort_complete == 2
    assert wales.median_total_effort_minutes == 200.0
    assert england.n_sites_effort_complete == 0
    assert pd.isna(england.median_total_effort_minutes)


def test_regional_accepts_text_values_as_read_from_csv(tmp_path):
    path = tmp_path / "t.csv"
    REGIONAL.to_csv(path, index=False)
    text = pd.read_csv(path, dtype=str, keep_default_na=False)
    from_text = regional_summary(text)
    pd.testing.assert_frame_equal(from_text, regional_summary(REGIONAL))


def test_regional_empty_table_gives_an_empty_summary():
    empty = regional_summary(sites_table([]).reindex(columns=REGIONAL.columns))
    assert empty.empty and list(empty.columns) == list(REGION_COLUMNS)


def test_regional_from_real_site_table_matches_site_counts():
    summary = regional_summary(site_richness(KNOWN))
    assert list(summary["region"]) == ["England", "Wales"]
    assert list(summary["n_sites"]) == [1, 1]  # A in England, B in Wales
    assert list(summary["mean"]) == [3.0, 1.0]


def test_export_writes_the_regional_csv_with_blank_cells(tmp_path):
    frame = make(
        [
            ("o1", "sp1", "A", "S1", "60"),
            ("o2", "sp2", "B", "S2", "40", "Wales", "wetland"),
            ("o3", "sp3", "C", "S3", "", "", ""),
        ]
    )
    table, summary = export_analysis(frame, tmp_path, level=0.9, resamples=100, seed=1)
    text = pd.read_csv(tmp_path / REGIONAL_FILE, dtype=str, keep_default_na=False)
    assert list(text.columns) == list(REGION_COLUMNS)
    assert list(text["region"]) == ["England", "Wales", UNKNOWN_REGION]
    england = text.set_index("region").loc["England"]
    assert england.n_sites == "1" and england.std_dev == "" and england.ci_low == ""
    assert england.confidence_level == "0.9"
    saved = json.loads((tmp_path / SUMMARY_FILE).read_text(encoding="utf-8"))
    assert saved == summary
    assert saved["regional"] == {
        "groups": 2,
        "sites_without_region": 1,
        "confidence_level": 0.9,
        "bootstrap_resamples": 100,
        "seed": 1,
    }


def test_export_regional_defaults_come_from_the_config(tmp_path):
    with (ROOT / "config" / "default.toml").open("rb") as handle:
        config = tomllib.load(handle)
    _, summary = export_analysis(KNOWN, tmp_path)
    assert summary["regional"]["confidence_level"] == config["confidence"]["level"]
    assert summary["regional"]["seed"] == config["random"]["seed"]


def test_cli_writes_the_regional_table(tmp_path, capsys):
    source = tmp_path / "cleaned.csv"
    KNOWN.to_csv(source, index=False)
    main(["--input", str(source), "--output-dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / REGIONAL_FILE).is_file()
    assert REGIONAL_FILE in capsys.readouterr().out


def test_regional_works_without_the_effort_columns():
    summary = regional_summary(
        REGIONAL[["sampling_site", "region", "species_richness"]]
    )
    assert (summary["n_sites_effort_complete"] == 0).all()
    assert summary["median_total_effort_minutes"].isna().all()


# --- habitat summary and richness per survey hour -----------------------------------


def rate_sites(rows):
    """rows: (habitat, richness, effort_status, total_effort_minutes) tuples."""
    return pd.DataFrame(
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


def reasons(rates):
    return dict(zip(rates["sampling_site"], rates["exclusion_reason"], strict=True))


def test_rate_is_species_per_survey_hour_for_eligible_sites():
    rates = rate_eligibility(rate_sites([("a", 30, "complete", 120)]))
    row = rates.iloc[0]
    assert list(rates.columns) == list(RATE_COLUMNS)
    assert row.survey_hours == 2.0 and row.richness_per_hour == 15.0
    assert bool(row.eligible) and row.exclusion_reason == ""


def test_effort_counted_once_per_survey_gives_the_hours_behind_the_rate():
    # One 60-minute survey with 3 rows plus one 30-minute survey: 90 minutes, not 210.
    frame = make(
        [
            ("o1", "sp1", "A", "S1", "60"),
            ("o2", "sp2", "A", "S1", "60"),
            ("o3", "sp3", "A", "S1", "60"),
            ("o4", "sp4", "A", "S2", "30"),
        ]
    )
    rates = rate_eligibility(site_richness(frame))
    row = rates.iloc[0]
    assert row.total_effort_minutes == 90 and row.survey_hours == 1.5
    assert row.species_richness == 4
    assert row.richness_per_hour == pytest.approx(4 / 1.5, abs=1e-4)


def test_sites_without_complete_positive_effort_are_excluded_with_a_reason():
    table = rate_sites(
        [
            ("a", 10, "complete", 100),
            ("a", 11, "complete", 100),
            ("a", 12, "unavailable", pd.NA),
            ("a", 13, "incomplete", pd.NA),
            ("a", 14, "complete", 0),
            ("a", 15, "complete", pd.NA),
        ]
    )
    rates = rate_eligibility(table)
    assert reasons(rates) == {
        "S0": "",
        "S1": "",
        "S2": "effort unavailable",
        "S3": "effort incomplete",
        "S4": "effort not positive",
        "S5": "effort not positive",
    }
    assert list(rates["eligible"]) == [True, True, False, False, False, False]
    excluded = rates[~rates["eligible"]]
    assert excluded["richness_per_hour"].isna().all()  # blank, never a guess
    assert set(excluded["exclusion_reason"]) <= set(EXCLUSION_REASONS)


def test_incomplete_effort_is_not_scaled_up_or_used_as_a_partial_rate():
    table = rate_sites([("a", 20, "incomplete", 60), ("a", 20, "complete", 60)])
    rates = rate_eligibility(table)
    assert pd.isna(rates.loc[0, "richness_per_hour"])
    assert rates.loc[1, "richness_per_hour"] == 20.0


def test_comparable_effort_window_is_median_over_and_under_the_ratio_inclusive():
    efforts = [100, 100, 100, 50, 200, 49, 201]
    rates = rate_eligibility(rate_sites([("a", 10, "complete", m) for m in efforts]))
    assert list(rates["eligible"]) == [True] * 5 + [False, False]
    assert set(rates["exclusion_reason"][5:]) == {"effort not comparable"}


def test_comparable_ratio_is_configurable_and_validated():
    table = rate_sites([("a", 10, "complete", m) for m in (100, 100, 100, 150)])
    assert rate_eligibility(table, 2.0)["eligible"].all()
    strict = rate_eligibility(table, 1.0)
    assert list(strict["eligible"]) == [True, True, True, False]
    assert COMPARABLE_EFFORT_RATIO == 2.0
    for bad in (0.5, 0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_effort_ratio"):
            rate_eligibility(table, bad)


def test_median_for_comparability_ignores_sites_without_usable_effort():
    table = rate_sites(
        [("a", 5, "complete", 100)] * 3
        + [("a", 5, "unavailable", pd.NA)] * 5
        + [("a", 5, "complete", 900)]
    )
    rates = rate_eligibility(table)
    assert list(rates["eligible"]) == [True] * 3 + [False] * 5 + [False]
    assert rates["exclusion_reason"].iloc[-1] == "effort not comparable"


def test_no_site_eligible_gives_blank_rates_and_a_report():
    rates = rate_eligibility(rate_sites([("a", 5, "unavailable", pd.NA)] * 3))
    assert not rates["eligible"].any() and rates["richness_per_hour"].isna().all()
    report = eligibility_report(rates, 2.0)
    assert report["eligible_sites"] == 0 and report["excluded_sites"] == 3
    assert report["eligible_effort_minutes_min"] is None


def test_eligibility_report_counts_reasons_and_effort_range():
    table = rate_sites(
        [("a", 9, "complete", 100)] * 3
        + [("a", 9, "complete", 400), ("a", 9, "incomplete", 10)]
        + [("a", 9, "unavailable", pd.NA), ("a", 9, "complete", 120)]
    )
    report = eligibility_report(rate_eligibility(table), 2.0)
    assert report["sites"] == 7 and report["eligible_sites"] == 4
    assert report["excluded_sites"] == 3
    assert report["excluded_by_reason"] == {
        "effort unavailable": 1,
        "effort incomplete": 1,
        "effort not positive": 0,
        "effort not comparable": 1,
    }
    assert report["eligible_effort_minutes_min"] == 100.0
    assert report["eligible_effort_minutes_max"] == 120.0
    assert sum(report["excluded_by_reason"].values()) == report["excluded_sites"]


def test_rate_without_effort_columns_excludes_every_site():
    table = rate_sites([("a", 5, "complete", 60)]).drop(
        columns=["effort_status", "total_effort_minutes"]
    )
    rates = rate_eligibility(table)
    assert set(rates["exclusion_reason"]) == {"effort unavailable"}


def test_generated_baseline_rate_uses_independent_survey_hours(baseline):
    rates = rate_eligibility(site_richness(baseline)).set_index("sampling_site")
    assert rates["eligible"].all()
    for site, group in baseline.groupby("sampling_site"):
        minutes = group.drop_duplicates("survey_id")["survey_effort_minutes"]
        hours = minutes.astype(int).sum() / 60
        expected = group["species_id"].nunique() / hours
        assert rates.loc[site, "richness_per_hour"] == pytest.approx(expected, abs=1e-3)


def test_habitat_known_statistics_for_raw_and_rate():
    table = rate_sites(
        [("wood", v, "complete", 60) for v in (2, 4, 6, 8)]  # rate = richness
        + [("wood", 99, "unavailable", pd.NA)]
        + [("fen", 5, "complete", 120)]
    )
    summary = habitat_summary(table)
    assert list(summary.columns) == list(HABITAT_COLUMNS)
    wood = summary.set_index("habitat_type").loc["wood"]
    assert wood.n_sites == 5 and wood.n_eligible == 4 and wood.n_excluded == 1
    # raw statistics use every site, the rate only the eligible ones
    assert wood["mean"] == pytest.approx((2 + 4 + 6 + 8 + 99) / 5)
    assert wood["median"] == 6.0 and wood.maximum == 99.0
    assert wood.rate_mean == 5.0 and wood.rate_median == 5.0
    sd = np.sqrt(20 / 3)
    assert wood.rate_std_dev == pytest.approx(sd, abs=1e-4)
    assert wood.rate_cv_percent == pytest.approx(sd / 5 * 100, abs=1e-3)
    fen = summary.set_index("habitat_type").loc["fen"]
    assert fen.rate_mean == 2.5 and pd.isna(fen.rate_std_dev)
    assert pd.isna(fen.std_dev) and pd.isna(fen.cv_percent)


def test_habitat_raw_sd_and_cv_match_the_definitions():
    table = rate_sites([("a", v, "complete", 60) for v in (2, 4, 6, 8)])
    row = habitat_summary(table).iloc[0]
    assert row.std_dev == pytest.approx(np.sqrt(20 / 3), abs=1e-4)
    assert row.cv_percent == pytest.approx(np.sqrt(20 / 3) / 5 * 100, abs=1e-3)
    assert (row.minimum, row.maximum) == (2.0, 8.0)


def test_habitat_missing_habitat_is_its_own_group_and_counts_add_up():
    table = rate_sites(
        [
            ("wood", 5, "complete", 60),
            ("", 6, "complete", 60),
            (None, 7, "unavailable", pd.NA),
        ]
        + [("  ", 8, "complete", 60), ("fen", 9, "complete", 60)]
    )
    summary = habitat_summary(table)
    assert list(summary["habitat_type"]) == ["fen", "wood", UNKNOWN_HABITAT]
    assert list(summary["habitat_known"]) == [True, True, False]
    unknown = summary.set_index("habitat_type").loc[UNKNOWN_HABITAT]
    assert unknown.n_sites == 3 and unknown.n_eligible == 2 and unknown.n_excluded == 1
    assert "not assigned to any habitat" in unknown.notes
    assert summary["n_sites"].sum() == len(table)
    assert summary["n_eligible"].sum() + summary["n_excluded"].sum() == len(table)
    labels = habitat_labels(pd.DataFrame({"habitat_type": [" ", None, "fen "]}))
    assert list(labels) == [UNKNOWN_HABITAT, UNKNOWN_HABITAT, "fen"]


def test_habitat_with_no_eligible_site_has_blank_rate_statistics():
    summary = habitat_summary(rate_sites([("a", 5, "unavailable", pd.NA)] * 2))
    row = summary.iloc[0]
    assert row.n_eligible == 0 and row.n_excluded == 2
    for column in ("rate_mean", "rate_median", "rate_std_dev", "rate_cv_percent"):
        assert pd.isna(row[column])
    assert "rate:" in row.notes


def test_habitat_constant_group_has_zero_sd_and_small_groups_are_noted():
    table = rate_sites([("a", 10, "complete", 60)] * 4)
    row = habitat_summary(table).iloc[0]
    assert row.std_dev == 0 and row.cv_percent == 0 and row.rate_cv_percent == 0
    assert "only 4 site(s)" in row.notes and "only 4 eligible site(s)" in row.notes
    big = habitat_summary(rate_sites([("a", v, "complete", 60) for v in range(12)]))
    assert "unreliable" not in big.iloc[0].notes


def test_habitat_zero_mean_has_no_cv():
    row = habitat_summary(rate_sites([("a", 0, "complete", 60)] * 3)).iloc[0]
    assert pd.isna(row.cv_percent) and pd.isna(row.rate_cv_percent)


def test_habitat_summary_works_from_csv_text(tmp_path):
    table = rate_sites([("a", v, "complete", 60 + v) for v in (2, 4, 6, 8)])
    path = tmp_path / "t.csv"
    table.to_csv(path, index=False)
    text = pd.read_csv(path, dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(habitat_summary(text), habitat_summary(table))


def test_export_writes_habitat_and_rate_csvs_and_the_eligibility_summary(tmp_path):
    frame = make(
        [
            ("o1", "sp1", "A", "S1", "60"),
            ("o2", "sp2", "A", "S1", "60"),
            ("o3", "sp3", "B", "S2", "60", "England", "fen"),
            ("o4", "sp4", "C", "S3", "", "England", "fen"),
            ("o5", "sp5", "D", "S4", "600", "England", "fen"),
            ("o6", "sp6", "E", "S5", "60", "England", ""),
        ]
    )
    _, summary = export_analysis(frame, tmp_path)
    rates = pd.read_csv(tmp_path / RATE_FILE, dtype=str, keep_default_na=False)
    assert list(rates.columns) == list(RATE_COLUMNS)
    by_site = rates.set_index("sampling_site")
    assert by_site.loc["A", "richness_per_hour"] == "2.0"  # 2 species in 1 hour
    assert by_site.loc["C", "exclusion_reason"] == "effort unavailable"
    assert by_site.loc["C", "richness_per_hour"] == ""
    assert by_site.loc["D", "exclusion_reason"] == "effort not comparable"
    habitats = pd.read_csv(tmp_path / HABITAT_FILE, dtype=str, keep_default_na=False)
    assert list(habitats.columns) == list(HABITAT_COLUMNS)
    assert list(habitats["habitat_type"]) == ["fen", "woodland", UNKNOWN_HABITAT]
    saved = json.loads((tmp_path / SUMMARY_FILE).read_text(encoding="utf-8"))
    assert saved == summary
    rate = saved["rate_per_survey_hour"]
    assert (rate["sites"], rate["eligible_sites"], rate["excluded_sites"]) == (5, 3, 2)
    assert rate["excluded_by_reason"]["effort not comparable"] == 1


def test_export_max_effort_ratio_changes_eligibility(tmp_path):
    frame = make(
        [
            ("o1", "sp1", "A", "S1", "60"),
            ("o2", "sp2", "B", "S2", "60"),
            ("o3", "sp3", "C", "S3", "100"),
        ]
    )
    _, strict = export_analysis(frame, tmp_path / "strict", max_effort_ratio=1.0)
    _, loose = export_analysis(frame, tmp_path / "loose", max_effort_ratio=2.0)
    assert strict["rate_per_survey_hour"]["eligible_sites"] == 2
    assert loose["rate_per_survey_hour"]["eligible_sites"] == 3


def test_cli_writes_habitat_and_rate_tables_and_rejects_a_bad_ratio(tmp_path, capsys):
    source = tmp_path / "cleaned.csv"
    KNOWN.to_csv(source, index=False)
    out = tmp_path / "out"
    main(["--input", str(source), "--output-dir", str(out), "--max-effort-ratio", "3"])
    assert (out / HABITAT_FILE).is_file() and (out / RATE_FILE).is_file()
    printed = capsys.readouterr().out
    assert HABITAT_FILE in printed and RATE_FILE in printed
    saved = json.loads((out / SUMMARY_FILE).read_text(encoding="utf-8"))
    assert saved["rate_per_survey_hour"]["max_effort_ratio"] == 3.0
    with pytest.raises(SystemExit, match="max_effort_ratio"):
        main(
            [
                "--input",
                str(source),
                "--output-dir",
                str(out),
                "--max-effort-ratio",
                "0.5",
            ]
        )
