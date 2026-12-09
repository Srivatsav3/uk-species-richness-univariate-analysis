"""Tests for the data-quality checks and the manifest comparison."""

import json
from datetime import date

import pandas as pd
import pytest

from src.data_generator import (
    BASELINE_FILE,
    DEFECTIVE_FILE,
    MANIFEST_FILE,
    generate_baseline,
    inject_defects,
    load_generator_config,
    save_dataset,
)
from src.data_quality import (
    CHECKS,
    ESSENTIAL,
    MANIFEST_EXPECTED,
    OPTIONAL,
    QualityConfig,
    compare_with_manifest,
    completeness_table,
    default_quality_config,
    export_reports,
    find_issues,
    main,
    prepare,
    run_quality,
    survey_effort_status,
)

CONFIG = QualityConfig(date(2025, 4, 1), date(2025, 9, 30), 10, 480)


def make_frame(edits=None, n=5, **columns):
    """n rows of one survey at one site.

    `edits` maps (row index, field) to a value; `columns` set a whole column.
    """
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


def checks_for(frame, config=CONFIG):
    findings = find_issues(frame, config)
    return {(r.check, r.row_number, r.field) for r in findings.itertuples()}


def edit(**cells):
    """Build changes like edit(r2_species_name="x") -> {(2, "species_name"): "x"}."""
    return {
        (int(key[1 : key.index("_")]), key[key.index("_") + 1 :]): value
        for key, value in cells.items()
    }


def test_clean_frame_has_no_findings():
    assert find_issues(make_frame(), CONFIG).empty


def test_every_check_is_documented_and_severity_valid():
    assert {s for s, _ in CHECKS.values()} <= {"error", "warning", "info"}
    for checks, _ in MANIFEST_EXPECTED.values():
        assert set(checks) <= set(CHECKS)


# --- required vs optional ------------------------------------------------------


def test_blank_required_field_is_an_error():
    found = checks_for(make_frame(edit(r1_region="", r2_survey_id="  ")))
    assert ("missing_essential", 2, "region") in found
    assert ("missing_essential", 3, "survey_id") in found


def test_every_required_field_is_checked():
    for field in ESSENTIAL:
        found = checks_for(make_frame({(0, field): ""}))
        assert ("missing_essential", 1, field) in found, field


def test_sporadic_optional_blank_is_info_not_error():
    findings = find_issues(make_frame(edit(r1_habitat_type="")), CONFIG)
    row = findings[findings["field"] == "habitat_type"].iloc[0]
    assert (row["check"], row["severity"]) == ("optional_absent", "info")
    assert not (findings["severity"] == "error").any()


def test_wholly_absent_optional_columns_are_not_defects():
    frame = make_frame().assign(habitat_type="", survey_id="", survey_effort_minutes="")
    frame["survey_id"] = ["SUR1"] * len(frame)  # keep survey_id, blank the optionals
    frame["survey_effort_minutes"] = ""
    findings = find_issues(frame, CONFIG)
    assert findings.empty
    table = completeness_table(frame).set_index("field")
    for field in ("habitat_type", "survey_effort_minutes"):
        assert table.loc[field, "status"] == "not provided (optional column is empty)"
    status = survey_effort_status(frame, CONFIG)
    assert list(status["status"]) == ["absent"]


def test_completeness_statuses():
    frame = make_frame(edit(r0_species_name="", r1_region=""))
    table = completeness_table(frame).set_index("field")
    assert table.loc["region", "status"] == "defect: required value missing"
    assert table.loc["species_name", "status"] == "partially absent (optional)"
    assert table.loc["observation_id", "status"] == "complete"
    assert set(table.index) == set(ESSENTIAL) | set(OPTIONAL)


# --- duplicates and IDs --------------------------------------------------------


def test_exact_duplicate_flags_only_the_copy():
    frame = pd.concat([make_frame(), make_frame().iloc[[2]]], ignore_index=True)
    findings = find_issues(frame, CONFIG)
    dup = findings[findings["check"] == "exact_duplicate"]
    assert list(dup["row_number"]) == [6]
    assert dup["detail"].iloc[0] == "copy of row 3"
    assert "conflicting_id" not in set(findings["check"])


def test_conflicting_id_flags_both_records_but_not_exact_copies():
    changes = edit(r3_observation_id="OBS0", r3_species_id="SP2")
    found = checks_for(make_frame(changes))
    assert ("conflicting_id", 1, "observation_id") in found
    assert ("conflicting_id", 4, "observation_id") in found


# --- metadata consistency ------------------------------------------------------


def test_species_name_conflict_flags_the_minority():
    found = checks_for(make_frame(edit(r2_species_name="Beta")))
    assert ("species_name_conflict", 3, "species_name") in found
    assert not any(c == "species_name_conflict" and r != 3 for c, r, _ in found)


@pytest.mark.parametrize(
    ("field", "value", "check"),
    [
        ("region", "Wales", "site_region_conflict"),
        ("habitat_type", "urban", "site_habitat_conflict"),
        ("sampling_site", "SITE9", "survey_site_conflict"),
        ("observation_date", "2025-06-01", "survey_date_conflict"),
        ("survey_effort_minutes", "75", "survey_effort_conflict"),
    ],
)
def test_metadata_conflicts_flag_the_disagreeing_row(field, value, check):
    found = checks_for(make_frame({(4, field): value}))
    assert (check, 5, field) in found


def test_case_and_spacing_variants_are_formatting_not_conflicts():
    changes = edit(r1_species_name="  ALPHA ", r2_habitat_type="Woodland ")
    found = checks_for(make_frame(changes))
    assert ("inconsistent_format", 2, "species_name") in found
    assert ("inconsistent_format", 3, "habitat_type") in found
    assert not {c for c, _, _ in found} & {
        "species_name_conflict",
        "site_habitat_conflict",
        "padded_value",  # not reported twice for the same cell
    }


def test_padded_value_when_not_a_variant():
    found = checks_for(make_frame(edit(r0_observation_id=" OBS0 ")))
    assert ("padded_value", 1, "observation_id") in found


# --- dates ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "check"),
    [
        ("2025-02-30", "invalid_date"),
        ("2025-13-01", "invalid_date"),
        ("not recorded", "invalid_date"),
        ("2025-5-1", "invalid_date"),
        ("30/04/2025", "date_format"),
        ("2099-01-01", "date_out_of_range"),
        ("2025-03-31", "date_out_of_range"),
    ],
)
def test_date_checks(value, check):
    found = checks_for(make_frame(edit(r0_observation_date=value)))
    assert (check, 1, "observation_date") in found


def test_dates_on_period_edges_are_valid():
    for value in ("2025-04-01", "2025-09-30"):
        frame = make_frame({(r, "observation_date"): value for r in range(5)})
        assert find_issues(frame, CONFIG).empty


def test_date_range_can_be_disabled():
    config = QualityConfig(None, None, None, None)
    frame = make_frame(edit(r0_observation_date="2099-01-01"))
    assert find_issues(frame, config)["check"].isin(["survey_date_conflict"]).all()


# --- effort --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "check"),
    [
        ("0", "non_positive_effort"),
        ("-30", "non_positive_effort"),
        ("58 mins", "effort_format"),
        ("58 Minutes", "effort_format"),
        ("about an hour", "invalid_effort"),
        ("60.5", "invalid_effort"),
        ("5", "effort_out_of_range"),
        ("5000", "effort_out_of_range"),
    ],
)
def test_effort_checks(value, check):
    found = checks_for(make_frame(edit(r0_survey_effort_minutes=value)))
    assert (check, 1, "survey_effort_minutes") in found


def test_survey_effort_status_distinguishes_causes():
    frames = []
    for survey, values in {
        "S_ok": ["60", "60"],
        "S_absent": ["", ""],
        "S_neg": ["-60", "-60"],
        "S_conflict": ["60", "75", "60"],
        "S_bad": ["lots", "lots"],
        "S_range": ["5000", "5000"],
        "S_unit": ["60 mins", "60"],
    }.items():
        frame = make_frame(n=len(values), survey_id=survey)
        frame["survey_id"] = survey
        frame["survey_effort_minutes"] = values
        frame["observation_id"] = [f"{survey}-{i}" for i in range(len(values))]
        frames.append(frame)
    status = survey_effort_status(pd.concat(frames, ignore_index=True), CONFIG)
    assert dict(zip(status["survey_id"], status["status"], strict=True)) == {
        "S_absent": "absent",
        "S_bad": "malformed",
        "S_conflict": "conflicting",
        "S_neg": "non_positive",
        "S_ok": "usable",
        "S_range": "out_of_range",
        "S_unit": "usable",
    }


# --- input handling ------------------------------------------------------------


def test_prepare_rejects_missing_columns_and_normalises_blanks():
    with pytest.raises(ValueError, match="missing columns"):
        prepare(pd.DataFrame({"observation_id": ["a"]}))
    frame = make_frame().astype(object)
    frame.loc[0, "region"] = None
    assert prepare(frame).loc[0, "region"] == ""


def test_default_quality_config_matches_project_config():
    config = default_quality_config()
    assert (config.start_date, config.end_date) == (date(2025, 4, 1), date(2025, 9, 30))
    assert (config.min_effort_minutes, config.max_effort_minutes) == (10, 480)


# --- manifest comparison on generated data -------------------------------------


@pytest.fixture(scope="module")
def generated():
    config = load_generator_config()
    baseline = generate_baseline(config)
    defective, manifest = inject_defects(baseline, config)
    return (
        pd.DataFrame(baseline),
        pd.DataFrame(defective),
        pd.DataFrame(manifest),
    )


@pytest.fixture(scope="module")
def reports(generated):
    clean, defective, manifest = generated
    clean_report = run_quality(clean, CONFIG)
    defective_report = run_quality(defective, CONFIG)
    comparison = compare_with_manifest(
        defective_report, manifest, clean_report, defective
    )
    return clean_report, defective_report, comparison


def test_clean_baseline_has_no_findings(reports):
    clean, _, _ = reports
    assert clean.findings.empty
    assert set(clean.survey_effort["status"]) == {"usable"}
    assert (clean.completeness["status"] == "complete").all()


def test_every_manifest_defect_is_detected(reports, generated):
    _, _, (table, missed, _) = reports
    manifest = generated[2]
    assert missed.empty
    assert (table["missed"] == 0).all()
    assert (table["detection_rate_pct"] == 100.0).all()
    assert dict(table["injected"]) == manifest["defect_type"].value_counts().to_dict()


def test_nothing_is_flagged_outside_the_manifest(reports):
    _, _, (_, _, extras) = reports
    assert extras["clean_findings_non_info"] == 0
    assert extras["clean_findings_total"] == 0
    assert extras["unexplained_findings"] == 0


def test_defective_summary_separates_required_and_optional(reports):
    _, defective, _ = reports
    summary = defective.summary
    assert summary.loc["missing_essential", "findings"] == 120  # 3 fields x 40
    assert summary.loc["optional_absent", "findings"] == 120
    assert summary.loc["optional_absent", "severity"] == "info"
    status = defective.completeness.set_index("field")["status"]
    assert status["region"] == "defect: required value missing"
    assert status["habitat_type"] == "partially absent (optional)"


def test_survey_effort_reflects_negative_surveys(reports, generated):
    _, defective, _ = reports
    negative_surveys = generated[2].query("defect_type == 'negative_effort'")
    expected = (
        generated[1]
        .loc[negative_surveys["row_number"].astype(int) - 1, "survey_id"]
        .nunique()
    )
    counts = defective.survey_effort["status"].value_counts()
    assert counts["non_positive"] == expected


def test_comparison_reports_a_missed_defect(reports, generated):
    _, defective, _ = reports
    clean_frame, defective_frame, manifest = generated
    fake = pd.DataFrame(
        [
            {
                "defect_id": "DEF99999",
                "defect_type": "bad_date",
                "row_number": "1",
                "observation_id": "OBS0000001",
                "field": "observation_date",
                "original_value": "2025-05-27",
                "injected_value": "2025-05-28",  # looks fine: nothing to detect
                "source_row_number": "",
            }
        ]
    )
    table, missed, _ = compare_with_manifest(
        defective, pd.concat([manifest, fake], ignore_index=True), None, defective_frame
    )
    assert table.loc["bad_date", "missed"] == 1
    assert list(missed["defect_id"]) == ["DEF99999"]


def test_unexplained_findings_are_reported(reports, generated):
    _, defective, _ = reports
    trimmed = generated[2][generated[2]["defect_type"] != "bad_date"]
    _, _, extras = compare_with_manifest(defective, trimmed, None, generated[1])
    assert extras["unexplained_findings"] > 0
    assert "invalid_date" in extras["unexplained_by_check"]


# --- export --------------------------------------------------------------------


def test_export_reports(reports, tmp_path):
    clean, defective, comparison = reports
    written = export_reports(
        {"clean": clean, "defective": defective}, tmp_path, comparison
    )
    names = {p.name for p in written}
    assert {
        "clean_findings.csv",
        "defective_summary.csv",
        "defective_completeness.csv",
        "defective_survey_effort.csv",
        "manifest_comparison.csv",
        "manifest_missed.csv",
        "quality_summary.json",
    } <= names
    summary = json.loads(
        (tmp_path / "quality_summary.json").read_text(encoding="utf-8")
    )
    assert summary["datasets"]["clean"]["findings_by_severity"] == {}
    assert summary["manifest_comparison"]["unexplained_findings"] == 0
    assert summary["manifest_comparison"]["by_defect_type"]["bad_date"]["missed"] == 0
    table = pd.read_csv(tmp_path / "manifest_comparison.csv")
    assert (table["missed"] == 0).all()


def test_cli_end_to_end(tmp_path, capsys):
    data, out = tmp_path / "data", tmp_path / "out"
    save_dataset(load_generator_config(), data)
    main(
        [
            "--clean", str(data / BASELINE_FILE),
            "--defective", str(data / DEFECTIVE_FILE),
            "--manifest", str(data / MANIFEST_FILE),
            "--output-dir", str(out),
        ]
    )  # fmt: skip
    printed = capsys.readouterr().out
    assert "Clean data findings: 0" in printed
    assert "Unexplained findings: 0" in printed
    assert (out / "quality_summary.json").is_file()


def test_cli_missing_file_exits_with_hint(tmp_path):
    with pytest.raises(SystemExit, match="data_generator"):
        main(["--clean", str(tmp_path / "absent.csv")])
