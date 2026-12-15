"""Tests for site-level richness, counts and unique-survey effort (known answers)."""

import json
import tomllib

import pandas as pd
import pytest

from src.analysis import (
    RICHNESS_FILE,
    SITE_COLUMNS,
    SUMMARY_FILE,
    export_analysis,
    main,
    missing_sites,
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
