"""Tests for data cleaning and its validation against the defect manifest."""

import copy
import hashlib
import json
from datetime import date  # noqa: I001

import pandas as pd
import pytest

from src.data_cleaning import (
    CLEANED_FILE,
    COUNTS_FILE,
    RAW_DIR,
    REASONS_FILE,
    REJECTS_FILE,
    SUMMARY_FILE,
    VALIDATION_FILE,
    CleaningConfig,
    clean,
    default_cleaning_config,
    export_cleaning,
    main,
    validate_cleaning,
)
from src.data_generator import (
    BASELINE_FILE,
    DEFECTIVE_FILE,
    MANIFEST_FILE,
    generate_baseline,
    inject_defects,
    load_generator_config,
    save_dataset,
)
from src.data_quality import QualityConfig, find_issues

QUALITY = QualityConfig(date(2025, 4, 1), date(2025, 9, 30), 10, 480)
CONFIG = CleaningConfig(QUALITY)


def make_frame(edits=None, n=5, **columns):
    """n rows of one survey at one site; edits maps (row, field) to a value."""
    rows = [
        {
            "observation_id": f"OBS{i}",
            "species_id": "SP1",
            "species_name": "Alpha",
            "sampling_site": "SITE1",
            "region": "England",
            "habitat_type": "woodland",
            "observation_date": "2025-05-01",
            "survey_id": "SUR1",
            "survey_effort_minutes": "60",
        }
        for i in range(n)
    ]
    for (row, field), value in (edits or {}).items():
        rows[row][field] = value
    return pd.DataFrame(rows).assign(**columns)


def reasons_for(result, action):
    found = result.reasons[result.reasons["action"] == action]
    return {(r.row_number, r.reason) for r in found.itertuples()}


# --- duplicates and legitimate repeats ------------------------------------------


def test_clean_data_passes_through_unchanged():
    frame = make_frame()
    result = clean(frame, CONFIG)
    assert result.cleaned.reset_index(drop=True).equals(frame.astype("string"))
    assert result.rejects.empty
    assert result.reasons.empty


def test_exact_duplicate_removed_and_first_copy_kept():
    frame = pd.concat([make_frame(), make_frame().iloc[[2]]], ignore_index=True)
    result = clean(frame, CONFIG)
    assert reasons_for(result, "removed") == {(6, "exact_duplicate")}
    assert list(result.cleaned.index) == [0, 1, 2, 3, 4]
    assert list(result.rejects["disposition"]) == ["removed"]


def test_repeat_sightings_with_different_ids_are_kept():
    # Same species, same survey: five legitimate observations, none a duplicate.
    result = clean(make_frame(), CONFIG)
    assert len(result.cleaned) == 5
    assert result.cleaned["species_id"].eq("SP1").all()


def test_conflicting_ids_quarantine_every_record_involved():
    frame = make_frame({(3, "observation_id"): "OBS0", (3, "species_id"): "SP2"})
    result = clean(frame, CONFIG)
    assert reasons_for(result, "quarantined") >= {
        (1, "conflicting_id"),
        (4, "conflicting_id"),
    }
    assert set(result.rejects["row_number"]) == {1, 4}


# --- missing values --------------------------------------------------------------


@pytest.mark.parametrize(
    "field",
    [
        "observation_id",
        "species_id",
        "sampling_site",
        "region",
        "observation_date",
        "survey_id",
    ],
)
def test_blank_required_field_is_quarantined(field):
    result = clean(make_frame({(2, field): ""}), CONFIG)
    assert (3, "missing_essential") in reasons_for(result, "quarantined")
    assert 2 not in result.cleaned.index
    assert result.rejects.set_index("row_number").loc[3, field] == ""


def test_blank_optional_metadata_is_kept_and_never_filled():
    edits = {
        (1, "species_name"): "",
        (2, "habitat_type"): "",
        (3, "survey_effort_minutes"): "",
    }
    result = clean(make_frame(edits), CONFIG)
    assert len(result.cleaned) == 5 and result.rejects.empty
    assert result.cleaned.loc[1, "species_name"] == ""
    assert result.cleaned.loc[2, "habitat_type"] == ""
    assert result.cleaned.loc[3, "survey_effort_minutes"] == ""
    assert result.reasons.empty


def test_wholly_absent_optional_columns_are_preserved():
    frame = make_frame(habitat_type="", survey_effort_minutes="", species_name="")
    result = clean(frame, CONFIG)
    assert len(result.cleaned) == 5
    counts = result.counts.set_index(["category", "item"])["count"]
    for field in ("species_name", "habitat_type", "survey_effort_minutes"):
        assert counts[("optional_blank_preserved", field)] == 5


# --- dates -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("2025-02-30", "invalid_date"),
        ("not recorded", "invalid_date"),
        ("2099-01-01", "date_out_of_range"),
    ],
)
def test_bad_dates_are_quarantined(value, reason):
    result = clean(make_frame({(0, "observation_date"): value}), CONFIG)
    assert (1, reason) in reasons_for(result, "quarantined")
    assert 0 not in result.cleaned.index


def test_day_first_date_is_converted_when_it_matches_the_survey():
    result = clean(make_frame({(0, "observation_date"): "01/05/2025"}), CONFIG)
    assert result.cleaned.loc[0, "observation_date"] == "2025-05-01"
    assert (1, "date_format") in reasons_for(result, "normalized")


def test_day_first_date_that_disagrees_with_the_survey_is_quarantined():
    # Read day-first this is 5 January; the survey is on 1 May (or 5 Jan if US).
    result = clean(make_frame({(0, "observation_date"): "05/01/2025"}), CONFIG)
    assert (1, "ambiguous_date_format") in reasons_for(result, "quarantined")


# --- effort ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("-30", "non_positive_effort"),
        ("0", "non_positive_effort"),
        ("about an hour", "invalid_effort"),
        ("5000", "effort_out_of_range"),
    ],
)
def test_invalid_effort_is_quarantined_by_default(value, reason):
    result = clean(make_frame({(0, "survey_effort_minutes"): value}), CONFIG)
    assert (1, reason) in reasons_for(result, "quarantined")
    assert (
        result.rejects.set_index("row_number").loc[1, "survey_effort_minutes"] == value
    )


def test_blank_policy_keeps_the_observation_and_blanks_the_effort():
    config = CleaningConfig(QUALITY, "blank")
    result = clean(make_frame({(0, "survey_effort_minutes"): "-30"}), config)
    assert result.rejects.empty
    assert result.cleaned.loc[0, "survey_effort_minutes"] == ""
    assert (1, "non_positive_effort") in reasons_for(result, "blanked")


def test_effort_unit_suffix_is_removed():
    result = clean(make_frame({(0, "survey_effort_minutes"): "60 mins"}), CONFIG)
    assert result.cleaned.loc[0, "survey_effort_minutes"] == "60"
    assert (1, "effort_format") in reasons_for(result, "normalized")


def test_unknown_effort_policy_is_rejected():
    with pytest.raises(ValueError, match="effort_policy"):
        CleaningConfig(QUALITY, "guess")


# --- categories and metadata -------------------------------------------------------


def test_regions_and_habitats_are_normalised():
    edits = {(0, "region"): " england", (1, "habitat_type"): "WOODLAND "}
    result = clean(make_frame(edits), CONFIG)
    assert result.cleaned.loc[0, "region"] == "England"
    assert result.cleaned.loc[1, "habitat_type"] == "woodland"
    assert reasons_for(result, "normalized") == {
        (1, "category_normalised"),
        (2, "category_normalised"),
    }


def test_unrecognised_region_is_quarantined():
    result = clean(make_frame(region="Atlantis"), CONFIG)
    assert reasons_for(result, "quarantined") == {
        (n, "invalid_region") for n in range(1, 6)
    }
    assert result.cleaned.empty


def test_unrecognised_region_is_reported_even_with_another_reason():
    result = clean(make_frame({(0, "region"): "Atlantis"}), CONFIG)
    found = reasons_for(result, "quarantined")
    assert {(1, "invalid_region"), (1, "site_region_conflict")} <= found


def test_unknown_habitat_is_kept_as_written_and_listed():
    result = clean(make_frame(habitat_type="peat bog"), CONFIG)
    assert len(result.cleaned) == 5
    assert set(result.cleaned["habitat_type"]) == {"peat bog"}
    assert result.unrecognised_habitats == ["peat bog"]


def test_species_name_variant_is_restored_and_conflict_quarantined():
    edits = {(1, "species_name"): "  ALPHA ", (2, "species_name"): "Beta"}
    result = clean(make_frame(edits), CONFIG)
    assert result.cleaned.loc[1, "species_name"] == "Alpha"
    assert (2, "species_name_normalised") in reasons_for(result, "normalized")
    assert (3, "species_name_conflict") in reasons_for(result, "quarantined")


def test_other_conflicts_are_quarantined():
    edits = {(4, "sampling_site"): "SITE9", (3, "region"): "Wales"}
    result = clean(make_frame(edits), CONFIG)
    found = reasons_for(result, "quarantined")
    assert (5, "survey_site_conflict") in found
    assert (4, "site_region_conflict") in found


def test_whitespace_is_trimmed_everywhere():
    result = clean(make_frame({(0, "observation_id"): " OBS0 "}), CONFIG)
    assert result.cleaned.loc[0, "observation_id"] == "OBS0"
    assert (1, "whitespace_trimmed") in reasons_for(result, "normalized")


# --- accounting and raw preservation ---------------------------------------------


def test_input_is_not_modified_and_rejects_keep_raw_values():
    frame = make_frame({(0, "survey_effort_minutes"): "-30", (1, "region"): " england"})
    before = copy.deepcopy(frame)
    result = clean(frame, CONFIG)
    assert frame.equals(before)
    rejected = result.rejects.set_index("row_number")
    assert rejected.loc[1, "survey_effort_minutes"] == "-30"


def test_every_row_is_accounted_for(generated_pair):
    result = generated_pair["result"]
    counts = result.counts.set_index(["category", "item"])["count"]
    total = (
        counts[("rows", "cleaned")]
        + counts[("rows", "removed_exact_duplicates")]
        + counts[("rows", "quarantined")]
    )
    assert counts[("rows", "raw")] == total == result.raw_rows
    assert len(result.cleaned) + len(result.rejects) == result.raw_rows
    assert set(result.cleaned.index).isdisjoint(result.rejects["row_number"] - 1)


# --- validation against generated defects ----------------------------------------


@pytest.fixture(scope="module")
def generated_pair():
    config = load_generator_config()
    baseline = pd.DataFrame(generate_baseline(config))
    defective, manifest = inject_defects(baseline.to_dict("records"), config)
    defective, manifest = pd.DataFrame(defective), pd.DataFrame(manifest)
    result = clean(defective, CONFIG)
    return {
        "baseline": baseline,
        "defective": defective,
        "manifest": manifest,
        "result": result,
        "validation": validate_cleaning(result, baseline, manifest),
    }


def test_every_injected_defect_is_handled_as_expected(generated_pair):
    table, overall = generated_pair["validation"]
    assert (table["not_as_expected"] == 0).all()
    assert dict(table["injected"]) == (
        generated_pair["manifest"]["defect_type"].value_counts().to_dict()
    )
    assert overall["all_defects_handled_as_expected"]


def test_cleaned_rows_match_the_clean_baseline_exactly(generated_pair):
    _, overall = generated_pair["validation"]
    assert overall["cleaned_rows_not_in_baseline"] == 0
    assert overall["cell_differences_from_baseline"] == 0
    assert overall["baseline_rows_lost_unexpectedly"] == 0
    assert overall["baseline_rows_lost"] == overall["baseline_rows_lost_by_design"]


def test_legitimate_repeats_are_preserved(generated_pair):
    _, overall = generated_pair["validation"]
    assert overall["legitimate_repeat_rows_in_baseline"] > 1000
    assert overall["legitimate_repeat_rows_lost_unexpectedly"] == 0
    assert (
        overall["legitimate_repeat_rows_kept"]
        > 0.9 * overall["legitimate_repeat_rows_in_baseline"]
    )


def test_missing_optional_metadata_is_preserved(generated_pair):
    _, overall = generated_pair["validation"]
    assert overall["optional_blanks_preserved"] == 120  # 3 optional fields x 40
    assert overall["findings_remaining_after_cleaning_non_info"] == 0


def test_donor_rows_of_reused_ids_are_collateral(generated_pair):
    _, overall = generated_pair["validation"]
    assert overall["collateral_donor_rows_quarantined"] == 60


def test_validation_with_blank_effort_policy():
    gen = load_generator_config()
    baseline = pd.DataFrame(generate_baseline(gen))
    defective, manifest = inject_defects(baseline.to_dict("records"), gen)
    config = CleaningConfig(QUALITY, "blank")
    result = clean(pd.DataFrame(defective), config)
    table, overall = validate_cleaning(result, baseline, pd.DataFrame(manifest))
    assert (table["not_as_expected"] == 0).all()
    assert overall["cell_differences_from_baseline"] == 0
    assert overall["baseline_rows_lost_unexpectedly"] == 0
    quarantining = clean(pd.DataFrame(defective), CleaningConfig(QUALITY))
    assert len(result.cleaned) - len(quarantining.cleaned) == 234  # rows kept, not lost


def test_validation_detects_a_wrong_manifest_entry(generated_pair):
    manifest = generated_pair["manifest"].copy()
    target = manifest.index[manifest["defect_type"] == "formatting"][0]
    manifest.loc[target, "original_value"] = "something else"
    table, overall = validate_cleaning(
        generated_pair["result"], generated_pair["baseline"], manifest
    )
    assert table.loc["formatting", "not_as_expected"] == 1
    assert not overall["all_defects_handled_as_expected"]


def test_validation_detects_cleaning_that_altered_data(generated_pair):
    result = copy.copy(generated_pair["result"])
    result.cleaned = generated_pair["result"].cleaned.copy()
    row = result.cleaned.index[0]
    result.cleaned.loc[row, "region"] = (
        "Wales" if result.cleaned.loc[row, "region"] != "Wales" else "England"
    )
    _, overall = validate_cleaning(
        result, generated_pair["baseline"], generated_pair["manifest"]
    )
    assert overall["cell_differences_from_baseline"] == 1


def test_cleaned_output_has_no_remaining_problems(generated_pair):
    after = find_issues(generated_pair["result"].cleaned, QUALITY)
    assert (after["severity"] == "info").all()


# --- export and command line -----------------------------------------------------


def test_export_writes_all_files(generated_pair, tmp_path):
    written = export_cleaning(
        generated_pair["result"], tmp_path, generated_pair["validation"]
    )
    assert {p.name for p in written} == {
        CLEANED_FILE,
        REJECTS_FILE,
        REASONS_FILE,
        COUNTS_FILE,
        VALIDATION_FILE,
        SUMMARY_FILE,
    }
    cleaned = pd.read_csv(tmp_path / CLEANED_FILE, dtype=str, keep_default_na=False)
    rejects = pd.read_csv(tmp_path / REJECTS_FILE, dtype=str, keep_default_na=False)
    assert len(cleaned) + len(rejects) == generated_pair["result"].raw_rows
    summary = json.loads((tmp_path / SUMMARY_FILE).read_text(encoding="utf-8"))
    assert summary["validation"]["all_defects_handled_as_expected"] is True


def test_export_refuses_to_write_into_raw_data(generated_pair):
    with pytest.raises(ValueError, match="data/raw"):
        export_cleaning(generated_pair["result"], RAW_DIR)
    with pytest.raises(ValueError, match="data/raw"):
        export_cleaning(generated_pair["result"], RAW_DIR / "sub")


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_cli_cleans_validates_and_leaves_raw_files_alone(tmp_path, capsys):
    raw, out = tmp_path / "raw", tmp_path / "out"
    save_dataset(load_generator_config(), raw)
    before = {p.name: _digest(p) for p in raw.iterdir()}
    main(
        [
            "--input", str(raw / DEFECTIVE_FILE),
            "--baseline", str(raw / BASELINE_FILE),
            "--manifest", str(raw / MANIFEST_FILE),
            "--output-dir", str(out),
        ]
    )  # fmt: skip
    assert {p.name: _digest(p) for p in raw.iterdir()} == before
    printed = capsys.readouterr().out
    assert "Raw input unchanged: True" in printed
    assert "all_defects_handled_as_expected: True" in printed
    assert (out / VALIDATION_FILE).is_file()


def test_cli_without_baseline_skips_validation(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    save_dataset(load_generator_config(), raw)
    main(["--input", str(raw / DEFECTIVE_FILE), "--output-dir", str(out)])
    assert (out / CLEANED_FILE).is_file()
    assert not (out / VALIDATION_FILE).exists()


def test_cli_missing_file_exits_with_hint(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        main(["--input", str(tmp_path / "absent.csv")])


def test_default_config_uses_project_bounds():
    config = default_cleaning_config()
    assert config.effort_policy == "quarantine"
    assert config.quality.start_date == date(2025, 4, 1)


# --- rows that are invalid and also duplicated or otherwise held back ---------------


def test_a_duplicate_of_an_invalid_row_is_removed_not_double_counted():
    frame = make_frame({(0, "region"): ""})
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    result = clean(frame, CONFIG)
    assert reasons_for(result, "quarantined") == {(1, "missing_essential")}
    assert reasons_for(result, "removed") == {(6, "exact_duplicate")}


def test_duplicate_of_an_unrecognised_region_is_only_removed():
    frame = make_frame(region="Atlantis")
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    result = clean(frame, CONFIG)
    assert (6, "invalid_region") not in reasons_for(result, "quarantined")
    assert (6, "exact_duplicate") in reasons_for(result, "removed")


def test_day_first_date_on_an_already_rejected_row_is_left_alone():
    edits = {(0, "observation_date"): "01/05/2025", (0, "species_id"): ""}
    result = clean(make_frame(edits), CONFIG)
    assert reasons_for(result, "quarantined") == {(1, "missing_essential")}
    assert reasons_for(result, "normalized") == set()


def test_blank_policy_does_not_blank_a_row_that_is_rejected_anyway():
    edits = {(0, "survey_effort_minutes"): "-30", (0, "species_id"): ""}
    result = clean(make_frame(edits), CleaningConfig(QUALITY, "blank"))
    assert reasons_for(result, "blanked") == set()
    assert reasons_for(result, "quarantined") == {(1, "missing_essential")}


def test_validation_rejects_an_unknown_defect_type(generated_pair):
    manifest = generated_pair["manifest"].copy()
    manifest.loc[manifest.index[0], "defect_type"] = "cosmic_rays"
    with pytest.raises(ValueError, match="unknown defect type"):
        validate_cleaning(
            generated_pair["result"], generated_pair["baseline"], manifest
        )
