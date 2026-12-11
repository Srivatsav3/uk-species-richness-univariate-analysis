"""Data-quality checks for observation tables, with a manifest comparison.

Usage: python -m src.data_quality [--clean PATH] [--defective PATH]
                                  [--manifest PATH] [--output-dir DIR]

Every check reports *findings*: one row per problem cell or record, with the
1-based data row number used by the defect manifest. Nothing is repaired.

Missing values are split in two. A blank **required** field is a defect. A
blank **optional** field (species_name, habitat_type, survey_effort_minutes)
is not: if the whole column is blank the data simply does not provide it (a
dataset-level fact, reported in the completeness table); only sporadic blanks
in an otherwise filled column are reported, as info.

Consistency checks (a species has one name, a site one region and habitat, a
survey one site, date and effort) cannot know which row is wrong, so they flag
the rows that disagree with the usual value. Ties are broken by sort order.
"""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from src.config import ROOT, load_config
from src.data_generator import (
    BASELINE_FILE,
    DEFECTIVE_FILE,
    MANIFEST_FILE,
    load_generator_config,
)
from src.data_generator import DEFAULT_CONFIG as GENERATOR_CONFIG
from src.schema import FIELD_NAMES, FIELDS

DEFAULT_DATA_DIR = ROOT / "data" / "raw"
DEFAULT_OUTPUT = ROOT / "outputs" / "reports" / "data_quality"

ESSENTIAL = tuple(f.name for f in FIELDS if f.required)
OPTIONAL = tuple(f.name for f in FIELDS if not f.required)

CHECKS: dict[str, tuple[str, str]] = {
    "missing_essential": ("error", "A required field is blank"),
    "optional_absent": ("info", "An optional field is blank in some rows only"),
    "exact_duplicate": ("error", "Row identical to an earlier row"),
    "conflicting_id": ("error", "observation_id used by different records"),
    "species_name_conflict": ("error", "species_id with a different species_name"),
    "site_region_conflict": ("error", "sampling_site with a different region"),
    "site_habitat_conflict": ("error", "sampling_site with a different habitat_type"),
    "survey_site_conflict": ("error", "survey_id at a different sampling_site"),
    "survey_date_conflict": ("error", "survey_id on a different date"),
    "survey_effort_conflict": ("error", "survey_id with a different effort"),
    "inconsistent_format": (
        "warning",
        "Differs from the usual value only by case/space",
    ),
    "padded_value": ("warning", "Leading or trailing whitespace"),
    "invalid_date": ("error", "Not a real calendar date"),
    "date_format": ("warning", "Real date, but not written YYYY-MM-DD"),
    "date_out_of_range": ("error", "Valid date outside the study period"),
    "non_positive_effort": ("error", "Effort is zero or negative"),
    "effort_format": ("warning", "Effort has a unit suffix, e.g. '58 mins'"),
    "invalid_effort": ("error", "Effort is not a whole number of minutes"),
    "effort_out_of_range": ("error", "Effort outside the plausible range"),
}

FINDING_COLUMNS = (
    "check",
    "severity",
    "row_number",
    "observation_id",
    "field",
    "value",
    "detail",
)

# Which checks should catch each manifest defect type, and whether the finding
# must be on the same field as the injected change.
MANIFEST_EXPECTED: dict[str, tuple[tuple[str, ...], bool]] = {
    "missing_value": (("missing_essential", "optional_absent"), True),
    "duplicate_row": (("exact_duplicate",), False),
    "conflicting_observation_id": (("conflicting_id",), False),
    "conflicting_species_id": (("species_name_conflict",), False),
    "bad_date": (("invalid_date", "date_out_of_range"), True),
    "negative_effort": (("non_positive_effort",), True),
    "formatting": (
        ("inconsistent_format", "padded_value", "date_format", "effort_format"),
        True,
    ),
}


@dataclass(frozen=True)
class QualityConfig:
    """What the checks expect of a dataset. None disables a date or effort bound.

    `required_fields` are the fields whose blank value is a defect; every other
    field is optional. `check_site_metadata` turns off the rule that a site has
    one region and habitat (not true of grid cells in occurrence data).
    """

    start_date: date | None
    end_date: date | None
    min_effort_minutes: int | None
    max_effort_minutes: int | None
    required_fields: tuple[str, ...] = ESSENTIAL
    check_site_metadata: bool = True

    def __post_init__(self):
        unknown = set(self.required_fields) - set(FIELD_NAMES)
        if unknown or not self.required_fields:
            raise ValueError(f"required_fields must be schema fields: {unknown}")

    @property
    def optional_fields(self) -> tuple[str, ...]:
        return tuple(f for f in FIELD_NAMES if f not in self.required_fields)


# Occurrence records (GBIF / NBN) have no survey, effort or habitat, and a grid
# cell can span regions, so only identity and place are required.
OCCURRENCE_REQUIRED = ("observation_id", "species_id", "sampling_site")


def occurrence_quality_config() -> QualityConfig:
    """Profile for data from src/occurrence_loader.py (no study-period bounds)."""
    return QualityConfig(
        None,
        None,
        None,
        None,
        required_fields=OCCURRENCE_REQUIRED,
        check_site_metadata=False,
    )


def default_quality_config() -> QualityConfig:
    """Study period from config/generator.toml, effort range from default.toml."""
    dataset = load_generator_config(GENERATOR_CONFIG).dataset
    limits = load_config().thresholds
    return QualityConfig(
        dataset.start_date,
        dataset.end_date,
        limits.min_effort_minutes,
        limits.max_effort_minutes,
    )


@dataclass
class QualityReport:
    rows: int
    findings: pd.DataFrame
    summary: pd.DataFrame
    completeness: pd.DataFrame
    survey_effort: pd.DataFrame


# --- helpers -----------------------------------------------------------------


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    """All columns as text with blanks as "", in schema order, row index 0..n-1."""
    missing = [c for c in FIELD_NAMES if c not in frame.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    return (
        frame[list(FIELD_NAMES)]
        .reset_index(drop=True)
        .astype("string")
        .fillna("")
        .astype("string")
    )


def is_blank(series: pd.Series) -> pd.Series:
    return series.str.strip().eq("")


def normalise_text(series: pd.Series) -> pd.Series:
    return series.str.strip().str.replace(r"\s+", " ", regex=True).str.casefold()


def _finding(df, mask, check, field="", detail="") -> pd.DataFrame | None:
    sub = df[mask]
    if sub.empty:
        return None
    return pd.DataFrame(
        {
            "check": check,
            "severity": CHECKS[check][0],
            "row_number": sub.index + 1,
            "observation_id": sub["observation_id"].to_numpy(),
            "field": field,
            "value": sub[field].to_numpy() if field else "",
            "detail": detail.to_numpy() if hasattr(detail, "to_numpy") else detail,
        }
    )


def effort_parts(df: pd.DataFrame) -> pd.DataFrame:
    """Classify each effort value: blank, int, unit, or invalid (plus the number)."""
    text = df["survey_effort_minutes"].str.strip()
    plain = text.str.fullmatch(r"-?\d+").fillna(False)
    unit = text.str.fullmatch(r"\d+\s*(?:mins?|minutes?)", case=False).fillna(False)
    number = pd.to_numeric(
        text.where(plain).fillna(text.str.extract(r"(\d+)", expand=False).where(unit)),
        errors="coerce",
    )
    kind = pd.Series("invalid", index=df.index)
    kind[unit] = "unit"
    kind[plain] = "int"
    kind[text.eq("")] = "blank"
    return pd.DataFrame({"kind": kind, "number": number})


def date_parts(df: pd.DataFrame) -> pd.DataFrame:
    """Classify each date: blank, iso, dayfirst or invalid (plus the parsed date)."""
    text = df["observation_date"].str.strip()
    iso_shape = text.str.fullmatch(r"\d{4}-\d{2}-\d{2}").fillna(False)
    iso = pd.to_datetime(text.where(iso_shape), format="%Y-%m-%d", errors="coerce")
    day_shape = text.str.fullmatch(r"\d{2}/\d{2}/\d{4}").fillna(False)
    dayfirst = pd.to_datetime(text.where(day_shape), format="%d/%m/%Y", errors="coerce")
    kind = pd.Series("invalid", index=df.index)
    kind[dayfirst.notna()] = "dayfirst"
    kind[iso.notna()] = "iso"
    kind[text.eq("")] = "blank"
    return pd.DataFrame({"kind": kind, "date": iso})


def usual_values(df, key, field, eligible=None) -> pd.DataFrame:
    """The usual value of `field` for each `key`, for rows where both are filled.

    Returns a frame indexed like `df` (eligible rows only) with `norm` (the value
    normalised for case and spacing), `usual` (the most common spelling of the
    most common normalised value) and `is_usual` (True when `norm` matches it).
    Ties are broken by sort order, so the result is deterministic.
    """
    ok = ~is_blank(df[key]) & ~is_blank(df[field])
    if eligible is not None:
        ok &= eligible
    sub = df.loc[ok, [key, field]].copy()
    sub["norm"] = normalise_text(sub[field])
    counts = (
        sub.groupby([key, "norm"])
        .size()
        .rename("n")
        .reset_index()
        .sort_values([key, "n", "norm"], ascending=[True, False, True])
    )
    sub["usual_norm"] = sub[key].map(counts.drop_duplicates(key).set_index(key)["norm"])
    sub["is_usual"] = sub["norm"] == sub["usual_norm"]
    raw = (
        sub[sub["is_usual"]]
        .groupby([key, field])
        .size()
        .rename("n")
        .reset_index()
        .sort_values([key, "n", field], ascending=[True, False, True])
    )
    sub["usual"] = sub[key].map(raw.drop_duplicates(key).set_index(key)[field])
    return sub[[key, field, "norm", "usual", "is_usual"]]


def _dependent(df, key, field, conflict_check, eligible=None):
    """Rows whose `field` disagrees with the usual value for the same `key`.

    Returns (conflicts, variants): conflicts differ in content, variants only in
    case or spacing from the usual spelling.
    """
    sub = usual_values(df, key, field, eligible)
    if sub.empty:
        return [], set()
    is_usual = sub["is_usual"]
    detail = key + " " + sub[key] + " is usually '" + sub["usual"] + "'"
    found = []
    conflict = _finding(df, df.index.isin(sub.index[~is_usual]), conflict_check, field)
    if conflict is not None:
        conflict["detail"] = detail[~is_usual].to_numpy()
        found.append(conflict)
    variant_rows = sub.index[is_usual & (sub[field] != sub["usual"])]
    variant = _finding(df, df.index.isin(variant_rows), "inconsistent_format", field)
    if variant is not None:
        variant["detail"] = detail[variant_rows].to_numpy()
        found.append(variant)
    return found, {(i, field) for i in variant_rows}


# --- checks ------------------------------------------------------------------


def find_issues(frame: pd.DataFrame, config: QualityConfig) -> pd.DataFrame:
    """Run every check and return the findings table (empty if the data is clean)."""
    df = prepare(frame)
    found: list[pd.DataFrame | None] = []

    for field in config.required_fields:
        found.append(_finding(df, is_blank(df[field]), "missing_essential", field))
    for field in config.optional_fields:
        blank = is_blank(df[field])
        if not blank.all():  # an empty column is "not provided", not a defect
            found.append(_finding(df, blank, "optional_absent", field))

    first_row = (
        df.reset_index()
        .groupby(list(FIELD_NAMES), sort=False)["index"]
        .transform("first")
    )
    duplicate = df.duplicated(keep="first")
    found.append(
        _finding(
            df,
            duplicate,
            "exact_duplicate",
            detail="copy of row " + (first_row[duplicate] + 1).astype(str),
        )
    )

    distinct = df[~duplicate]
    shared = distinct["observation_id"].duplicated(keep=False) & ~is_blank(
        distinct["observation_id"]
    )
    found.append(
        _finding(
            df,
            df.index.isin(distinct.index[shared]),
            "conflicting_id",
            "observation_id",
            "same observation_id on a record with different content",
        )
    )

    dates, efforts = date_parts(df), effort_parts(df)
    variants: set[tuple[int, str]] = set()
    for key, field, check, eligible in (
        ("species_id", "species_name", "species_name_conflict", None),
        *(
            [
                ("sampling_site", "region", "site_region_conflict", None),
                ("sampling_site", "habitat_type", "site_habitat_conflict", None),
            ]
            if config.check_site_metadata
            else []
        ),
        ("survey_id", "sampling_site", "survey_site_conflict", None),
        (
            "survey_id",
            "observation_date",
            "survey_date_conflict",
            dates["kind"] == "iso",
        ),
        (
            "survey_id",
            "survey_effort_minutes",
            "survey_effort_conflict",
            efforts["kind"] == "int",
        ),
    ):
        results, cells = _dependent(df, key, field, check, eligible)
        found.extend(results)
        variants |= cells

    for field in FIELD_NAMES:
        padded = ~is_blank(df[field]) & df[field].ne(df[field].str.strip())
        padded &= ~pd.Series([(i, field) in variants for i in df.index], index=df.index)
        found.append(_finding(df, padded, "padded_value", field))

    found.append(
        _finding(df, dates["kind"] == "invalid", "invalid_date", "observation_date")
    )
    found.append(
        _finding(df, dates["kind"] == "dayfirst", "date_format", "observation_date")
    )
    out_of_range = pd.Series(False, index=df.index)
    if config.start_date is not None:
        out_of_range |= dates["date"] < pd.Timestamp(config.start_date)
    if config.end_date is not None:
        out_of_range |= dates["date"] > pd.Timestamp(config.end_date)
    found.append(_finding(df, out_of_range, "date_out_of_range", "observation_date"))

    number, is_int = efforts["number"], efforts["kind"] == "int"
    field = "survey_effort_minutes"
    found.append(_finding(df, is_int & (number <= 0), "non_positive_effort", field))
    found.append(_finding(df, efforts["kind"] == "unit", "effort_format", field))
    found.append(_finding(df, efforts["kind"] == "invalid", "invalid_effort", field))
    too_low = (
        number < config.min_effort_minutes
        if config.min_effort_minutes is not None
        else pd.Series(False, index=df.index)
    )
    too_high = (
        number > config.max_effort_minutes
        if config.max_effort_minutes is not None
        else pd.Series(False, index=df.index)
    )
    found.append(
        _finding(
            df,
            is_int & (number > 0) & (too_low | too_high),
            "effort_out_of_range",
            field,
        )
    )

    parts = [f for f in found if f is not None]
    if not parts:
        return pd.DataFrame(columns=list(FINDING_COLUMNS))
    findings = pd.concat(parts, ignore_index=True)
    order = {name: i for i, name in enumerate(CHECKS)}
    findings["_o"] = findings["check"].map(order)
    return (
        findings.sort_values(["row_number", "_o", "field"], kind="stable")
        .drop(columns="_o")
        .reset_index(drop=True)[list(FINDING_COLUMNS)]
    )


def completeness_table(
    frame: pd.DataFrame, required: tuple[str, ...] = ESSENTIAL
) -> pd.DataFrame:
    """Per field: how many values are blank, and what that blank means."""
    df = prepare(frame)
    rows = []
    for f in FIELDS:
        blank = int(is_blank(df[f.name]).sum())
        if f.name in required:
            status = "complete" if blank == 0 else "defect: required value missing"
        elif blank == len(df):
            status = "not provided (optional column is empty)"
        elif blank == 0:
            status = "complete"
        else:
            status = "partially absent (optional)"
        rows.append(
            {
                "field": f.name,
                "required": f.name in required,
                "blank": blank,
                "blank_pct": round(100 * blank / max(len(df), 1), 2),
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def survey_effort_status(frame: pd.DataFrame, config: QualityConfig) -> pd.DataFrame:
    """One row per survey: is its effort usable for unique-survey effort sums?"""
    df = prepare(frame)
    parts = effort_parts(df)
    df = df.assign(kind=parts["kind"], number=parts["number"])
    rows = []
    for survey, group in df[~is_blank(df["survey_id"])].groupby("survey_id", sort=True):
        valid = group["number"].dropna()
        distinct = sorted(set(valid))
        if (group["kind"] == "blank").all():
            status = "absent"
        elif len(distinct) > 1:
            status = "conflicting"
        elif not distinct:
            status = "malformed"
        elif distinct[0] <= 0:
            status = "non_positive"
        elif (
            config.min_effort_minutes and distinct[0] < config.min_effort_minutes
        ) or (config.max_effort_minutes and distinct[0] > config.max_effort_minutes):
            status = "out_of_range"
        else:
            status = "usable"
        rows.append(
            {
                "survey_id": survey,
                "rows": len(group),
                "status": status,
                "effort_minutes": distinct[0] if status == "usable" else None,
            }
        )
    return pd.DataFrame(rows, columns=["survey_id", "rows", "status", "effort_minutes"])


def summarise(findings: pd.DataFrame, rows: int) -> pd.DataFrame:
    """Findings per check, in the order checks are defined."""
    grouped = findings.groupby("check")
    table = pd.DataFrame(
        {
            "severity": [CHECKS[c][0] for c in CHECKS],
            "description": [CHECKS[c][1] for c in CHECKS],
            "findings": [int(grouped.size().get(c, 0)) for c in CHECKS],
            "rows_affected": [
                int(grouped["row_number"].nunique().get(c, 0)) for c in CHECKS
            ],
        },
        index=pd.Index(list(CHECKS), name="check"),
    )
    table["rows_affected_pct"] = (100 * table["rows_affected"] / max(rows, 1)).round(2)
    return table


def run_quality(
    frame: pd.DataFrame, config: QualityConfig | None = None
) -> QualityReport:
    config = config or default_quality_config()
    findings = find_issues(frame, config)
    rows = len(frame)
    return QualityReport(
        rows=rows,
        findings=findings,
        summary=summarise(findings, rows),
        completeness=completeness_table(frame, config.required_fields),
        survey_effort=survey_effort_status(frame, config),
    )


# --- manifest comparison -----------------------------------------------------


def compare_with_manifest(
    defective: QualityReport,
    manifest: pd.DataFrame,
    clean: QualityReport | None = None,
    defective_frame: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Did the checks find what the manifest says was injected?

    Returns (per-type table, missed manifest entries, extra counts). Extras are
    findings on the clean data (should be 0) and findings on the defective data
    in rows the manifest does not account for (should be 0).
    """
    index: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for row in defective.findings.itertuples():
        index[row.row_number].append((row.check, row.field))

    entries = manifest.assign(row_number=manifest["row_number"].astype(int))
    detected = []
    for entry in entries.itertuples():
        checks, same_field = MANIFEST_EXPECTED[entry.defect_type]
        detected.append(
            any(
                check in checks and (not same_field or field == entry.field)
                for check, field in index.get(entry.row_number, [])
            )
        )
    entries = entries.assign(detected=detected)

    table = (
        entries.groupby("defect_type")["detected"]
        .agg(injected="size", detected="sum")
        .assign(missed=lambda t: t["injected"] - t["detected"])
        .reindex(list(MANIFEST_EXPECTED))
        .fillna(0)
        .astype(int)
    )
    table["detection_rate_pct"] = (
        100 * table["detected"] / table["injected"].where(table["injected"] > 0)
    ).round(1)
    table["expected_checks"] = [", ".join(MANIFEST_EXPECTED[t][0]) for t in table.index]
    table.index.name = "defect_type"
    missed = entries[~entries["detected"]].drop(columns="detected")

    # Rows the manifest accounts for: injected rows, plus the other record that
    # shares a reused observation_id (the checks cannot tell which one is wrong).
    explained = set(entries["row_number"])
    if defective_frame is not None:
        reused = entries.loc[
            entries["defect_type"] == "conflicting_observation_id", "injected_value"
        ]
        explained |= set(
            defective_frame.reset_index(drop=True).index[
                defective_frame["observation_id"].reset_index(drop=True).isin(reused)
            ]
            + 1
        )
    actionable = defective.findings[defective.findings["severity"] != "info"]
    unexplained = actionable[~actionable["row_number"].isin(explained)]
    extras = {
        "clean_findings_non_info": (
            0 if clean is None else int((clean.findings["severity"] != "info").sum())
        ),
        "clean_findings_total": None if clean is None else len(clean.findings),
        "unexplained_findings": len(unexplained),
        "unexplained_by_check": unexplained["check"].value_counts().to_dict(),
    }
    return table, missed, extras


# --- export ------------------------------------------------------------------


def export_reports(
    reports: dict[str, QualityReport],
    output_dir: Path,
    comparison: tuple[pd.DataFrame, pd.DataFrame, dict] | None = None,
) -> list[Path]:
    """Write CSV tables per dataset, the manifest comparison and one JSON summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []

    def write(frame: pd.DataFrame, name: str, index: bool = False) -> None:
        path = output_dir / name
        frame.to_csv(path, index=index, lineterminator="\n")
        written.append(path)

    summary: dict = {"datasets": {}}
    for label, report in reports.items():
        write(report.findings, f"{label}_findings.csv")
        write(report.summary, f"{label}_summary.csv", index=True)
        write(report.completeness, f"{label}_completeness.csv")
        write(report.survey_effort, f"{label}_survey_effort.csv")
        summary["datasets"][label] = {
            "rows": report.rows,
            "findings_by_severity": report.findings["severity"]
            .value_counts()
            .to_dict(),
            "findings_by_check": report.summary["findings"][
                report.summary["findings"] > 0
            ].to_dict(),
            "survey_effort_status": report.survey_effort["status"]
            .value_counts()
            .to_dict(),
        }
    if comparison is not None:
        table, missed, extras = comparison
        write(table, "manifest_comparison.csv", index=True)
        write(missed, "manifest_missed.csv")
        summary["manifest_comparison"] = {
            "by_defect_type": table[["injected", "detected", "missed"]].to_dict(
                "index"
            ),
            **extras,
        }
    path = output_dir / "quality_summary.json"
    path.write_text(json.dumps(summary, indent=2, default=int) + "\n", encoding="utf-8")
    written.append(path)
    return written


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clean", type=Path, default=DEFAULT_DATA_DIR / BASELINE_FILE)
    parser.add_argument(
        "--defective", type=Path, default=DEFAULT_DATA_DIR / DEFECTIVE_FILE
    )
    parser.add_argument(
        "--manifest", type=Path, default=DEFAULT_DATA_DIR / MANIFEST_FILE
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    for path in (args.clean, args.defective, args.manifest):
        if not path.is_file():
            raise SystemExit(f"not found: {path}\nRun: python -m src.data_generator")
    config = default_quality_config()
    clean_frame, defective_frame = read_table(args.clean), read_table(args.defective)
    clean, defective = (
        run_quality(clean_frame, config),
        run_quality(defective_frame, config),
    )
    comparison = compare_with_manifest(
        defective, read_table(args.manifest), clean, defective_frame
    )
    written = export_reports(
        {"clean": clean, "defective": defective}, args.output_dir, comparison
    )

    print("Clean data findings:", len(clean.findings))
    print("\nDefective data vs manifest:")
    print(
        comparison[0][
            ["injected", "detected", "missed", "detection_rate_pct"]
        ].to_string()
    )
    print("\nUnexplained findings:", comparison[2]["unexplained_findings"])
    print(f"\nWrote {len(written)} files to {args.output_dir}")


if __name__ == "__main__":
    main()
