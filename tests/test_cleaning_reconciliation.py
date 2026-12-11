"""End-to-end checks on cleaned data: schema, consistency, optional metadata,
repeats, unchanged raw files, and counts reconciled with inputs and manifest."""

import copy
import hashlib
import os
import tomllib
from datetime import date

import pandas as pd
import pytest

from src.config import ROOT
from src.data_cleaning import (
    CLEANED_FILE,
    COUNTS_FILE,
    REASONS_FILE,
    REJECTS_FILE,
    CleaningConfig,
    clean,
    default_cleaning_config,
    export_cleaning,
    main,
    occurrence_cleaning_config,
)
from src.data_generator import (
    DEFECTIVE_FILE,
    HABITATS,
    generate_baseline,
    inject_defects,
    load_generator_config,
    save_dataset,
)
from src.data_quality import (
    ESSENTIAL,
    OPTIONAL,
    QualityConfig,
    completeness_table,
    default_quality_config,
    find_issues,
    occurrence_quality_config,
)
from src.occurrence_loader import (
    DEFAULT_CONFIG as OCCURRENCE_CONFIG,
)
from src.occurrence_loader import (
    load_occurrences,
    parse_occurrence_config,
)
from src.schema import FIELD_NAMES, REGIONS

FIXTURES = ROOT / "tests" / "fixtures" / "occurrences"
GENERATOR = load_generator_config()
QUALITY = default_quality_config()
LOST_TYPES = {"conflicting_observation_id", "conflicting_species_id", "bad_date"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def counts_of(result):
    return result.counts.set_index(["category", "item"])["count"]


def expected_quarantined_rows(manifest, defective, policy="quarantine"):
    """Defective-file row numbers the manifest says must be held back."""
    types = LOST_TYPES | ({"negative_effort"} if policy == "quarantine" else set())
    rows = set(manifest.loc[manifest["defect_type"].isin(types), "row_number"])
    required_blank = (manifest["defect_type"] == "missing_value") & manifest[
        "field"
    ].isin(ESSENTIAL)
    rows |= set(manifest.loc[required_blank, "row_number"])
    reused = set(
        manifest.loc[
            manifest["defect_type"] == "conflicting_observation_id", "injected_value"
        ]
    )
    # The record whose ID was reused is held back too: either could be the wrong one.
    rows |= set(defective.index[defective["observation_id"].isin(reused)] + 1)
    return {int(r) for r in rows}


@pytest.fixture(scope="module")
def data():
    baseline = pd.DataFrame(generate_baseline(GENERATOR))
    rows, entries = inject_defects(baseline.to_dict("records"), GENERATOR)
    defective, manifest = pd.DataFrame(rows), pd.DataFrame(entries)
    manifest["row_number"] = manifest["row_number"].astype(int)
    snapshot = defective.copy(deep=True)
    result = clean(defective, CleaningConfig(QUALITY))
    return {
        "baseline": baseline,
        "defective": defective,
        "snapshot": snapshot,
        "manifest": manifest,
        "result": result,
    }


# --- schema after cleaning --------------------------------------------------------


def test_cleaned_schema(data):
    cleaned = data["result"].cleaned
    assert list(cleaned.columns) == list(FIELD_NAMES)
    assert all(str(t) == "string" for t in cleaned.dtypes)
    assert cleaned.index.is_unique


def test_required_fields_are_complete_and_ids_unique(data):
    cleaned = data["result"].cleaned
    for field in ESSENTIAL:
        assert cleaned[field].str.strip().ne("").all(), field
    assert cleaned["observation_id"].is_unique
    assert cleaned["observation_id"].str.fullmatch(r"OBS\d{7}").all()


def test_values_are_in_canonical_form(data):
    cleaned = data["result"].cleaned
    dates = pd.to_datetime(cleaned["observation_date"], format="%Y-%m-%d")
    assert cleaned["observation_date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
    assert dates.between(
        pd.Timestamp(QUALITY.start_date), pd.Timestamp(QUALITY.end_date)
    ).all()
    effort = cleaned["survey_effort_minutes"]
    present = effort[effort != ""]
    assert present.str.fullmatch(r"\d+").all()
    assert (
        present.astype(int)
        .between(QUALITY.min_effort_minutes, QUALITY.max_effort_minutes)
        .all()
    )
    assert set(cleaned["region"]) <= set(REGIONS)
    assert set(cleaned["habitat_type"]) - {""} <= set(HABITATS)
    for column in cleaned.columns:
        assert cleaned[column].eq(cleaned[column].str.strip()).all(), column


# --- site, survey and species consistency -----------------------------------------


def _one_value(frame, key, field):
    present = frame[(frame[key] != "") & (frame[field] != "")]
    return present.groupby(key)[field].nunique().max()


@pytest.mark.parametrize(
    ("key", "field"),
    [
        ("sampling_site", "region"),
        ("sampling_site", "habitat_type"),
        ("survey_id", "sampling_site"),
        ("survey_id", "observation_date"),
        ("survey_id", "survey_effort_minutes"),
        ("species_id", "species_name"),
    ],
)
def test_metadata_is_consistent_after_cleaning(data, key, field):
    assert _one_value(data["result"].cleaned, key, field) == 1


def test_defective_data_was_inconsistent_before_cleaning(data):
    raw = data["defective"]
    assert _one_value(raw, "species_id", "species_name") > 1
    assert _one_value(raw, "sampling_site", "habitat_type") > 1


@pytest.mark.parametrize(
    ("key", "field"),
    [
        ("sampling_site", "region"),
        ("sampling_site", "habitat_type"),
        ("survey_id", "sampling_site"),
        ("survey_id", "observation_date"),
        ("species_id", "species_name"),
    ],
)
def test_cleaned_metadata_is_the_correct_metadata(data, key, field):
    """Consistent is not enough: it must match the clean baseline."""
    cleaned = data["result"].cleaned
    truth = data["baseline"].drop_duplicates(key).set_index(key)[field]
    mapped = cleaned[cleaned[field] != ""].drop_duplicates(key).set_index(key)[field]
    assert mapped.to_dict() == truth.reindex(mapped.index).to_dict()


def test_nothing_remains_for_the_quality_checks(data):
    after = find_issues(data["result"].cleaned, QUALITY)
    assert set(after["check"]) <= {"optional_absent"}


# --- optional metadata ------------------------------------------------------------


def test_blank_optional_values_are_preserved_exactly(data):
    cleaned, manifest = data["result"].cleaned, data["manifest"]
    optional_blanks = manifest[
        (manifest["defect_type"] == "missing_value") & manifest["field"].isin(OPTIONAL)
    ]
    assert len(optional_blanks) == 120
    for entry in optional_blanks.itertuples():
        assert cleaned.loc[entry.row_number - 1, entry.field] == ""
    # Nothing was filled in, and no other optional value was blanked.
    for field in OPTIONAL:
        expected = (optional_blanks["field"] == field).sum()
        assert (cleaned[field] == "").sum() == expected, field


def test_optional_blanks_do_not_cause_rejection(data):
    rejects = data["result"].rejects
    optional_rows = data["manifest"].query("defect_type == 'missing_value'")
    optional_rows = optional_rows[optional_rows["field"].isin(OPTIONAL)]
    assert set(optional_rows["row_number"]).isdisjoint(rejects["row_number"])


# --- repeats ----------------------------------------------------------------------


def test_repeat_sightings_survive_cleaning(data):
    baseline, cleaned = data["baseline"], data["result"].cleaned
    repeats = baseline[baseline.duplicated(["survey_id", "species_id"], keep=False)]
    assert len(repeats) > 1000  # repeats are common in this data
    lost = set(baseline["observation_id"]) - set(cleaned["observation_id"])
    expected_lost = lost & set(repeats["observation_id"])
    kept = repeats[~repeats["observation_id"].isin(lost)]
    assert len(kept) == len(repeats) - len(expected_lost)

    # Every surviving repeat group still has the members that were not defective.
    groups = cleaned.groupby(["survey_id", "species_id"]).size()
    base_groups = (
        baseline[~baseline["observation_id"].isin(lost)]
        .groupby(["survey_id", "species_id"])
        .size()
    )
    assert groups.to_dict() == base_groups.to_dict()


def test_a_duplicated_repeat_loses_only_the_copy():
    rows = [
        {
            "observation_id": f"OBS{i}",
            "species_id": "SP1",
            "species_name": "Alpha",
            "sampling_site": "S1",
            "region": "England",
            "habitat_type": "woodland",
            "observation_date": "2025-05-01",
            "survey_id": "SUR1",
            "survey_effort_minutes": "60",
        }
        for i in range(3)
    ]
    frame = pd.DataFrame([*rows, rows[1]])  # three sightings, one line repeated
    result = clean(frame, CleaningConfig(QUALITY))
    assert list(result.cleaned["observation_id"]) == ["OBS0", "OBS1", "OBS2"]
    assert list(result.rejects["row_number"]) == [4]


# --- raw data is never changed ----------------------------------------------------


def test_cleaning_does_not_modify_its_input(data):
    assert data["defective"].equals(data["snapshot"])


def test_export_and_cli_leave_raw_files_untouched(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    save_dataset(GENERATOR, raw)
    stamps = {p.name: (digest(p), os.stat(p).st_mtime_ns) for p in raw.iterdir()}
    main(["--input", str(raw / DEFECTIVE_FILE), "--output-dir", str(out)])
    assert {
        p.name: (digest(p), os.stat(p).st_mtime_ns) for p in raw.iterdir()
    } == stamps
    assert {p.name for p in raw.iterdir()} == set(stamps)  # nothing added there


def test_repo_raw_data_is_untouched_by_cleaning(tmp_path):
    raw_dir = ROOT / "data" / "raw"
    files = sorted(raw_dir.glob("*.csv")) if raw_dir.exists() else []
    defective = raw_dir / DEFECTIVE_FILE
    if not defective.exists():
        pytest.skip("no generated raw data in data/raw")
    before = {p.name: digest(p) for p in files}
    frame = pd.read_csv(defective, dtype=str, keep_default_na=False)
    export_cleaning(clean(frame, CleaningConfig(QUALITY)), tmp_path)
    assert {p.name: digest(p) for p in files} == before


# --- counts reconciled with inputs and the manifest -------------------------------


def test_row_counts_reconcile_with_inputs_and_manifest(data):
    manifest, result = data["manifest"], data["result"]
    baseline_rows, raw_rows = len(data["baseline"]), len(data["defective"])
    duplicates = (manifest["defect_type"] == "duplicate_row").sum()
    quarantined = expected_quarantined_rows(manifest, data["defective"])

    counts = counts_of(result)
    assert raw_rows == baseline_rows + duplicates == counts[("rows", "raw")]
    assert counts[("rows", "removed_exact_duplicates")] == duplicates
    assert counts[("rows", "quarantined")] == len(quarantined)
    assert counts[("rows", "cleaned")] == raw_rows - duplicates - len(quarantined)
    assert counts[("rows", "cleaned")] == len(result.cleaned)


def test_retained_rows_are_exactly_the_baseline_minus_the_lost_rows(data):
    manifest, defective = data["manifest"], data["defective"]
    lost_rows = expected_quarantined_rows(manifest, defective)
    lost_ids = set(
        data["baseline"].loc[
            [r - 1 for r in lost_rows if r <= len(data["baseline"])], "observation_id"
        ]
    ) | set(
        manifest.loc[
            manifest["defect_type"] == "conflicting_observation_id", "injected_value"
        ]
    )
    kept = set(data["result"].cleaned["observation_id"])
    assert kept == set(data["baseline"]["observation_id"]) - lost_ids
    assert len(kept) == len(data["baseline"]) - len(lost_ids)


def test_reason_counts_reconcile_with_the_manifest(data):
    manifest, counts = data["manifest"], counts_of(data["result"])
    by_type = manifest["defect_type"].value_counts()
    required_missing = manifest[
        (manifest["defect_type"] == "missing_value") & manifest["field"].isin(ESSENTIAL)
    ]
    q = "quarantined_by_reason"
    assert counts[(q, "conflicting_id")] == 2 * by_type["conflicting_observation_id"]
    assert counts[(q, "species_name_conflict")] == by_type["conflicting_species_id"]
    assert (
        counts[(q, "invalid_date")] + counts[(q, "date_out_of_range")]
        == by_type["bad_date"]
    )
    assert counts[(q, "non_positive_effort")] == by_type["negative_effort"]
    assert counts[(q, "missing_essential")] == len(required_missing)
    assert counts[("removed_by_reason", "exact_duplicate")] == by_type["duplicate_row"]


def test_normalisations_reconcile_with_formatting_defects(data):
    formatting = data["manifest"].query("defect_type == 'formatting'")
    by_field = formatting["field"].value_counts()
    counts = counts_of(data["result"])
    n = "normalized_cells"
    assert counts[(n, "species_name_normalised")] == by_field["species_name"]
    assert counts[(n, "category_normalised")] == by_field["habitat_type"]
    assert counts[(n, "date_format")] == by_field["observation_date"]
    assert counts[(n, "effort_format")] == by_field["survey_effort_minutes"]
    assert sum(v for (c, _), v in counts.items() if c == n) == len(formatting)
    assert counts[("optional_blank_preserved", "species_name")] == 40


def _read_csv(folder, name):
    return pd.read_csv(folder / name, dtype=str, keep_default_na=False)


def test_exported_files_reconcile(data, tmp_path):
    result = data["result"]
    export_cleaning(result, tmp_path)
    cleaned = _read_csv(tmp_path, CLEANED_FILE)
    rejects = _read_csv(tmp_path, REJECTS_FILE)
    reasons = _read_csv(tmp_path, REASONS_FILE)
    counts = _read_csv(tmp_path, COUNTS_FILE).set_index(["category", "item"])["count"]

    assert len(cleaned) + len(rejects) == len(data["defective"])
    assert cleaned.equals(result.cleaned.reset_index(drop=True).astype(str))
    by_disposition = rejects["disposition"].value_counts()
    assert by_disposition["removed"] == int(
        counts[("rows", "removed_exact_duplicates")]
    )
    assert by_disposition["quarantined"] == int(counts[("rows", "quarantined")])
    rejected_in_reasons = reasons[reasons["action"].isin(["removed", "quarantined"])]
    assert set(rejected_in_reasons["row_number"]) == set(rejects["row_number"])
    assert reasons["row_number"].astype(int).between(1, len(data["defective"])).all()
    raw_values = data["defective"].loc[rejects["row_number"].astype(int) - 1]
    assert (
        rejects[list(FIELD_NAMES)]
        .reset_index(drop=True)
        .equals(raw_values.reset_index(drop=True).astype(str))
    )  # rejects keep the raw values exactly


def test_blank_effort_policy_reconciles(data):
    manifest, defective = data["manifest"], data["defective"]
    result = clean(defective, CleaningConfig(QUALITY, "blank"))
    counts = counts_of(result)
    quarantined = expected_quarantined_rows(manifest, defective, "blank")
    negatives = (manifest["defect_type"] == "negative_effort").sum()
    assert counts[("rows", "quarantined")] == len(quarantined)
    assert counts[("blanked_cells", "non_positive_effort")] == negatives
    assert (
        counts[("rows", "raw")]
        == counts[("rows", "cleaned")]
        + counts[("rows", "removed_exact_duplicates")]
        + counts[("rows", "quarantined")]
    )
    assert len(result.cleaned) == len(data["result"].cleaned) + negatives


def test_clean_input_passes_through_and_cleaning_is_idempotent(data):
    clean_run = clean(data["baseline"], CleaningConfig(QUALITY))
    assert clean_run.rejects.empty and clean_run.reasons.empty
    assert clean_run.cleaned.reset_index(drop=True).equals(
        data["baseline"].astype("string")
    )
    again = clean(data["result"].cleaned, CleaningConfig(QUALITY))
    assert again.rejects.empty and again.reasons.empty
    assert again.cleaned.equals(data["result"].cleaned.reset_index(drop=True))


# --- real-format fixtures ---------------------------------------------------------


def _load(adapter, filename):
    with open(OCCURRENCE_CONFIG, "rb") as handle:
        raw = tomllib.load(handle)
    raw["provenance"] = {k: "synthetic fixture" for k in raw["provenance"]}
    raw["provenance"]["download_date"] = "2026-01-01"
    raw["source"]["adapter"] = adapter
    return load_occurrences(parse_occurrence_config(raw), FIXTURES / filename)


@pytest.fixture(scope="module")
def gbif():
    frame, report = _load("gbif", "gbif_cleaning.csv")
    return frame, report, clean(frame, occurrence_cleaning_config())


@pytest.fixture(scope="module")
def nbn():
    frame, report = _load("nbn", "nbn_cleaning.csv")
    return frame, report, clean(frame, occurrence_cleaning_config())


def test_gbif_counts_reconcile_from_file_to_cleaned(gbif):
    frame, report, result = gbif
    assert report.rows_read == 17
    assert report.rows_read == (
        report.exact_duplicates_removed
        + sum(report.dropped.values())
        + report.rows_kept
    )
    assert report.dropped == {
        "absent_record": 1,
        "not_species_rank": 1,
        "outside_uk": 1,
        "uncertainty_too_large": 1,
    }
    counts = counts_of(result)
    assert report.rows_kept == len(frame) == counts[("rows", "raw")] == 12
    assert counts[("rows", "cleaned")] == 12
    assert (
        counts[("rows", "quarantined")]
        == counts[("rows", "removed_exact_duplicates")]
        == 0
    )


def test_gbif_repeat_sightings_and_border_cells_are_kept(gbif):
    _, _, result = gbif
    cleaned = result.cleaned
    alpha_cell = cleaned[cleaned["species_name"] == "Synthetica alpha"]
    top = alpha_cell["sampling_site"].value_counts()
    assert top.iloc[0] == 5  # five alpha records share one 10 km cell
    border = cleaned[cleaned["species_name"] == "Synthetica beta"]
    assert border["sampling_site"].eq(border["sampling_site"].iloc[0]).all()
    assert set(border["region"]) == {"England", "Wales"}  # a cell can span nations
    assert result.cleaned["observation_id"].is_unique


def test_real_format_optional_metadata_is_never_invented(gbif, nbn):
    for frame, _, result in (gbif, nbn):
        cleaned = result.cleaned
        for field in ("habitat_type", "survey_id", "survey_effort_minutes"):
            assert (cleaned[field] == "").all(), field
        assert list(cleaned.columns) == list(FIELD_NAMES)  # extra columns not carried
        assert len(cleaned) == len(frame)
    blank_dates = gbif[2].cleaned["observation_date"] == ""
    assert blank_dates.sum() == 2  # a month-long range and a year-only date
    assert (gbif[2].cleaned["region"] == "").sum() == 1
    assert (nbn[2].cleaned["observation_date"] == "").sum() == 1


def test_nbn_case_variant_name_is_normalised_not_rejected(nbn):
    _, report, result = nbn
    assert report.rows_kept == 6 and len(result.cleaned) == 6
    assert set(
        result.cleaned.loc[
            result.cleaned["species_id"].str.endswith("101"), "species_name"
        ]
    ) == {"Synthetica delta"}
    changes = result.reasons[result.reasons["action"] == "normalized"]
    assert list(changes["reason"]) == ["species_name_normalised"]
    assert list(changes["original_value"]) == ["synthetica delta"]


def test_the_synthetic_profile_would_reject_every_real_record(gbif):
    """Why the occurrence profile exists: no surveys, regions or study period."""
    frame, _, _ = gbif
    result = clean(frame, default_cleaning_config())
    assert result.cleaned.empty
    assert counts_of(result)[("rows", "quarantined")] == len(frame)


def test_occurrence_profile_checks(gbif):
    frame, _, _ = gbif
    config = occurrence_quality_config()
    assert config.required_fields == ("observation_id", "species_id", "sampling_site")
    findings = find_issues(frame, config)
    assert set(findings["check"]) <= {"optional_absent"}
    table = completeness_table(frame, config.required_fields).set_index("field")
    assert table.loc["survey_id", "status"] == "not provided (optional column is empty)"
    assert not table.loc["survey_id", "required"]
    assert table.loc["species_id", "status"] == "complete"


def test_occurrence_profile_still_catches_real_defects():
    rows = [
        {
            "observation_id": f"O{i}",
            "species_id": "gbif:1",
            "species_name": "Alpha",
            "sampling_site": "10km_E1_N1",
            "region": "",
            "habitat_type": "",
            "observation_date": "2024-05-01",
            "survey_id": "",
            "survey_effort_minutes": "",
        }
        for i in range(4)
    ]
    rows[1]["species_id"] = ""
    rows[2]["observation_date"] = "2024-02-30"
    rows[3]["observation_id"] = "O0"  # same ID as row 1, different content
    rows[3]["observation_date"] = "2024-05-02"
    result = clean(pd.DataFrame(rows), occurrence_cleaning_config())
    found = {(r.row_number, r.reason) for r in result.reasons.itertuples()}
    assert (2, "missing_essential") in found
    assert (3, "invalid_date") in found
    assert (1, "conflicting_id") in found and (4, "conflicting_id") in found


def test_quality_config_rejects_unknown_required_fields():
    with pytest.raises(ValueError, match="required_fields"):
        QualityConfig(None, None, None, None, required_fields=("nope",))
    with pytest.raises(ValueError, match="required_fields"):
        QualityConfig(None, None, None, None, required_fields=())


def test_site_metadata_check_can_be_switched_off():
    rows = pd.DataFrame(
        {
            "observation_id": ["a", "b", "c"],
            "species_id": ["s"] * 3,
            "species_name": ["n"] * 3,
            "sampling_site": ["x"] * 3,
            "region": ["England", "England", "Wales"],
            "habitat_type": [""] * 3,
            "observation_date": ["2025-05-01"] * 3,
            "survey_id": ["v"] * 3,
            "survey_effort_minutes": ["60"] * 3,
        }
    )
    on = find_issues(rows, QualityConfig(None, None, None, None))
    off = find_issues(
        rows, QualityConfig(None, None, None, None, check_site_metadata=False)
    )
    assert "site_region_conflict" in set(on["check"])
    assert "site_region_conflict" not in set(off["check"])


def test_cli_occurrence_profile_end_to_end(gbif, tmp_path, capsys):
    frame, _, _ = gbif
    source = tmp_path / "occurrences_gbif.csv"
    frame.to_csv(source, index=False)
    before = digest(source)
    out = tmp_path / "out"
    main(["--profile", "occurrence", "--input", str(source), "--output-dir", str(out)])
    assert digest(source) == before
    assert "Raw input unchanged: True" in capsys.readouterr().out
    cleaned = pd.read_csv(out / CLEANED_FILE, dtype=str, keep_default_na=False)
    assert len(cleaned) == 12
    assert not (out / "cleaning_validation.csv").exists()


def test_cli_occurrence_profile_needs_an_input_and_no_manifest(tmp_path):
    with pytest.raises(SystemExit, match="--profile occurrence needs --input"):
        main(["--profile", "occurrence"])
    with pytest.raises(SystemExit, match="--profile occurrence needs --input"):
        main(["--profile", "occurrence", "--input", "x.csv", "--manifest", "m.csv"])


def test_loader_accepts_case_variants_but_not_real_name_conflicts(tmp_path):
    header, row = (
        (FIXTURES / "nbn_cleaning.csv").read_text(encoding="utf-8-sig").splitlines()[:2]
    )
    assert "Synthetica delta" in row
    clash = row.replace('"N1"', '"N99"').replace("Synthetica delta", "Synthetica omega")
    path = tmp_path / "clash.csv"
    path.write_text("\n".join([header, row, clash]) + "\n", encoding="utf-8-sig")
    with open(OCCURRENCE_CONFIG, "rb") as handle:
        raw = tomllib.load(handle)
    raw["provenance"] = {k: "x" for k in raw["provenance"]}
    raw["provenance"]["download_date"] = "2026-01-01"
    raw["source"]["adapter"] = "nbn"
    config = parse_occurrence_config(copy.deepcopy(raw))
    from src.occurrence_loader import OccurrenceLoadError

    with pytest.raises(OccurrenceLoadError, match="more than one species_name"):
        load_occurrences(config, path)


def test_date_range_of_fixture_data_is_outside_the_synthetic_study_period(gbif):
    frame, _, _ = gbif
    years = frame["observation_date"].dropna().str[:4].astype(int)
    assert (years == 2024).all() and QUALITY.start_date.year == 2025
    assert isinstance(QUALITY.start_date, date)
