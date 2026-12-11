"""Clean an observation table without touching the raw file.

Usage: python -m src.data_cleaning [--input PATH] [--baseline PATH]
                                   [--manifest PATH] [--output-dir DIR]
                                   [--effort-policy quarantine|blank]

Every raw row ends in exactly one place:

- **cleaned**: kept, with safe formatting fixes only (each one logged);
- **removed**: an exact duplicate of an earlier row (the first copy is kept);
- **quarantined**: not trusted, held back unchanged with the reasons why.

Quarantine covers blank required fields, an observation_id shared by different
records (all of them, since the checks cannot tell which is wrong), species,
site or survey metadata that disagrees with the usual value, impossible or
out-of-period dates, invalid effort and unrecognised regions.

Fixed in place: stray whitespace, the spelling of regions and habitats, species
names that differ from the usual name only by case or spacing, day-first
dates (checked against the survey's other rows) and effort written with a unit.

Never done: imputing or inferring values. Blank optional metadata stays blank,
and repeat sightings of a species in a survey (different observation_id) are
real observations and are kept.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import ROOT
from src.data_generator import BASELINE_FILE, DEFECTIVE_FILE, MANIFEST_FILE
from src.data_quality import (
    ESSENTIAL,
    OPTIONAL,
    QualityConfig,
    date_parts,
    default_quality_config,
    effort_parts,
    find_issues,
    is_blank,
    normalise_text,
    occurrence_quality_config,
    prepare,
    read_table,
    usual_values,
)
from src.schema import FIELD_NAMES, HABITAT_TYPES, REGIONS

RAW_DIR = ROOT / "data" / "raw"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "cleaning"

CLEANED_FILE = "observations_cleaned.csv"
REJECTS_FILE = "observations_rejects.csv"
REASONS_FILE = "cleaning_reasons.csv"
COUNTS_FILE = "cleaning_counts.csv"
VALIDATION_FILE = "cleaning_validation.csv"
SUMMARY_FILE = "cleaning_summary.json"

QUARANTINE_CHECKS = (
    "missing_essential",
    "conflicting_id",
    "species_name_conflict",
    "site_region_conflict",
    "site_habitat_conflict",
    "survey_site_conflict",
    "survey_date_conflict",
    "survey_effort_conflict",
    "invalid_date",
    "date_out_of_range",
)
EFFORT_CHECKS = ("non_positive_effort", "invalid_effort", "effort_out_of_range")
EFFORT_POLICIES = ("quarantine", "blank")

REGION_VOCAB = {r.casefold(): r for r in REGIONS}
HABITAT_VOCAB = {h.casefold(): h for h in HABITAT_TYPES}

REASON_COLUMNS = (
    "row_number",
    "observation_id",
    "action",
    "reason",
    "field",
    "original_value",
    "new_value",
    "detail",
)


@dataclass(frozen=True)
class CleaningConfig:
    quality: QualityConfig
    effort_policy: str = "quarantine"  # "blank" keeps the row and blanks the effort

    def __post_init__(self):
        if self.effort_policy not in EFFORT_POLICIES:
            raise ValueError(f"effort_policy must be one of {EFFORT_POLICIES}")


def default_cleaning_config(effort_policy: str = "quarantine") -> CleaningConfig:
    """For the synthetic dataset: study period and effort range from the config."""
    return CleaningConfig(default_quality_config(), effort_policy)


def occurrence_cleaning_config(effort_policy: str = "quarantine") -> CleaningConfig:
    """For GBIF / NBN data from the occurrence loader (no study period)."""
    return CleaningConfig(occurrence_quality_config(), effort_policy)


PROFILES = {
    "synthetic": default_cleaning_config,
    "occurrence": occurrence_cleaning_config,
}


@dataclass
class CleaningResult:
    raw_rows: int
    cleaned: pd.DataFrame  # indexed by the raw 0-based row index (row_number - 1)
    rejects: pd.DataFrame
    reasons: pd.DataFrame
    counts: pd.DataFrame
    unrecognised_habitats: list[str]
    config: CleaningConfig


# --- cleaning ----------------------------------------------------------------


def clean(frame: pd.DataFrame, config: CleaningConfig | None = None) -> CleaningResult:
    config = config or default_cleaning_config()
    raw = prepare(frame)
    findings = find_issues(raw, config.quality)
    log: list[dict] = []

    def add(idx, action, reason, field="", original="", new="", detail=""):
        log.append(
            {
                "row_number": int(idx) + 1,
                "observation_id": raw.loc[idx, "observation_id"],
                "action": action,
                "reason": reason,
                "field": field,
                "original_value": original,
                "new_value": new,
                "detail": detail,
            }
        )

    def rows_of(check):
        found = findings[findings["check"] == check]
        return found.assign(idx=found["row_number"] - 1)

    # 1. Exact duplicates: the first copy stays, later copies are removed.
    removed = set()
    for row in rows_of("exact_duplicate").itertuples():
        removed.add(row.idx)
        add(row.idx, "removed", "exact_duplicate", detail=row.detail)

    # 2. Quarantine. Duplicates are skipped: their original carries the findings.
    quarantined: set[int] = set()
    checks = QUARANTINE_CHECKS
    if config.effort_policy == "quarantine":
        checks += EFFORT_CHECKS
    # When bad effort is blanked, a row is kept even if that bad value also makes
    # it disagree with the rest of its survey.
    blanked = set()
    if config.effort_policy == "blank":
        blanked = {i for c in EFFORT_CHECKS for i in rows_of(c)["idx"]}
    for check in checks:
        for row in rows_of(check).itertuples():
            if row.idx in removed:
                continue
            if check == "survey_effort_conflict" and row.idx in blanked:
                continue
            quarantined.add(row.idx)
            add(row.idx, "quarantined", check, row.field, row.value, detail=row.detail)

    region_norm = normalise_text(raw["region"])
    unknown_region = ~is_blank(raw["region"]) & ~region_norm.isin(REGION_VOCAB)
    for idx in raw.index[unknown_region]:
        if idx not in removed:
            quarantined.add(idx)
            add(idx, "quarantined", "invalid_region", "region", raw.loc[idx, "region"])

    # A day-first date is only trusted if it matches the survey's other rows.
    dates = date_parts(raw)
    dayfirst = dates["kind"] == "dayfirst"
    iso_dayfirst = pd.to_datetime(
        raw["observation_date"].str.strip().where(dayfirst),
        format="%d/%m/%Y",
        errors="coerce",
    ).dt.strftime("%Y-%m-%d")
    survey_date = usual_values(
        raw, "survey_id", "observation_date", eligible=dates["kind"] == "iso"
    )
    survey_date = survey_date.drop_duplicates("survey_id").set_index("survey_id")[
        "usual"
    ]
    for idx in dayfirst.index[dayfirst]:
        if idx in removed or idx in quarantined:
            continue
        usual = survey_date.get(raw.loc[idx, "survey_id"])
        if usual is not None and usual != iso_dayfirst[idx]:
            quarantined.add(idx)
            add(
                idx,
                "quarantined",
                "ambiguous_date_format",
                "observation_date",
                raw.loc[idx, "observation_date"],
                detail=f"read day-first as {iso_dayfirst[idx]}, survey is on {usual}",
            )

    # 3. Safe fixes on the rows that remain. One log entry per changed cell.
    keep = raw.index.difference(list(removed | quarantined))
    out = raw.loc[keep].copy()

    def change(field, new, reason):
        old = out[field]
        trimmed = old.str.strip()
        for idx in out.index[old.ne(new).fillna(False)]:
            cause = "whitespace_trimmed" if new[idx] == trimmed[idx] else reason
            add(idx, "normalized", cause, field, old[idx], new[idx])
        out[field] = new

    if config.effort_policy == "blank":
        for check in EFFORT_CHECKS:
            for row in rows_of(check).itertuples():
                if row.idx in out.index and out.loc[row.idx, row.field] != "":
                    add(row.idx, "blanked", check, row.field, row.value)
                    out.loc[row.idx, row.field] = ""

    for field in FIELD_NAMES:
        trimmed = out[field].str.strip()
        if field == "region":
            new = normalise_text(out[field]).map(REGION_VOCAB).fillna(trimmed)
            change(field, new, "category_normalised")
        elif field == "habitat_type":
            new = normalise_text(out[field]).map(HABITAT_VOCAB).fillna(trimmed)
            change(field, new, "category_normalised")
        elif field == "species_name":
            usual = usual_values(raw, "species_id", "species_name")["usual"]
            new = (
                usual.reindex(out.index)
                .where(~is_blank(out[field]), "")
                .fillna(trimmed)
            )
            change(field, new, "species_name_normalised")
        elif field == "observation_date":
            new = iso_dayfirst.reindex(out.index).fillna(trimmed)
            change(field, new, "date_format")
        elif field == "survey_effort_minutes":
            parts = effort_parts(out)
            number = parts["number"].astype("Int64").astype("string")
            new = number.where(parts["kind"] == "unit").fillna(trimmed)
            change(field, new, "effort_format")
        else:
            change(field, trimmed, "whitespace_trimmed")

    cleaned = out[list(FIELD_NAMES)].astype("string")
    reasons = pd.DataFrame(log, columns=list(REASON_COLUMNS))
    reasons = reasons.sort_values(
        ["row_number", "action", "reason", "field"], kind="stable"
    )
    reasons = reasons.reset_index(drop=True)

    rejected = sorted(removed | quarantined)
    why = (
        reasons[reasons["action"].isin(["removed", "quarantined"])]
        .groupby("row_number")["reason"]
        .agg(lambda r: ";".join(sorted(set(r))))
    )
    rejects = raw.loc[rejected].copy()
    rejects.insert(0, "reasons", [why[i + 1] for i in rejected])
    rejects.insert(
        0,
        "disposition",
        ["removed" if i in removed else "quarantined" for i in rejected],
    )
    rejects.insert(0, "row_number", [i + 1 for i in rejected])

    unrecognised = sorted(
        set(cleaned.loc[~is_blank(cleaned["habitat_type"]), "habitat_type"])
        - set(HABITAT_TYPES)
    )
    result = CleaningResult(
        raw_rows=len(raw),
        cleaned=cleaned,
        rejects=rejects.reset_index(drop=True),
        reasons=reasons,
        counts=pd.DataFrame(),
        unrecognised_habitats=unrecognised,
        config=config,
    )
    result.counts = count_table(result, len(removed), len(quarantined))
    return result


def count_table(result: CleaningResult, removed: int, quarantined: int) -> pd.DataFrame:
    """Row and cell counts, reconciled so raw = cleaned + removed + quarantined."""
    cleaned = len(result.cleaned)
    assert result.raw_rows == cleaned + removed + quarantined, "rows went missing"
    rows = [
        ("rows", "raw", result.raw_rows),
        ("rows", "cleaned", cleaned),
        ("rows", "removed_exact_duplicates", removed),
        ("rows", "quarantined", quarantined),
    ]
    reasons = result.reasons
    for action in ("removed", "quarantined"):
        by_reason = (
            reasons[reasons["action"] == action]
            .groupby("reason")["row_number"]
            .nunique()
        )
        rows += [
            (f"{action}_by_reason", reason, int(n)) for reason, n in by_reason.items()
        ]
    for action in ("normalized", "blanked"):
        by_reason = reasons[reasons["action"] == action].groupby("reason").size()
        rows += [(f"{action}_cells", reason, int(n)) for reason, n in by_reason.items()]
    for field in result.config.quality.optional_fields:
        blank = int(is_blank(result.cleaned[field]).sum())
        rows.append(("optional_blank_preserved", field, blank))
    rows.append(
        (
            "habitat_values_outside_schema_kept",
            "distinct",
            len(result.unrecognised_habitats),
        )
    )
    return pd.DataFrame(rows, columns=["category", "item", "count"])


# --- validation against the defect manifest ----------------------------------

# Required fields whose blank value quarantines a row; optional ones survive.
EXPECTED_OUTCOME = {
    "missing_value": "required field: quarantined; optional: kept and still blank",
    "duplicate_row": "removed as exact_duplicate",
    "conflicting_observation_id": "quarantined as conflicting_id",
    "conflicting_species_id": "quarantined as species_name_conflict",
    "bad_date": "quarantined as invalid_date or date_out_of_range",
    "negative_effort": "quarantined as non_positive_effort (or effort blanked)",
    "formatting": "kept, with the baseline value restored",
}


def validate_cleaning(
    result: CleaningResult,
    baseline: pd.DataFrame,
    manifest: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Check the cleaning against the clean baseline and the defect manifest.

    Returns (per defect type table, overall figures).
    """
    base = prepare(baseline)
    cleaned = result.cleaned
    reasons = result.reasons
    outcomes: dict[int, set[tuple[str, str]]] = {}
    for row in reasons.itertuples():
        outcomes.setdefault(row.row_number, set()).add((row.action, row.reason))

    def handled(entry) -> bool:
        number, idx = int(entry.row_number), int(entry.row_number) - 1
        seen = outcomes.get(number, set())
        kept = idx in cleaned.index
        kind = entry.defect_type
        if kind == "duplicate_row":
            return ("removed", "exact_duplicate") in seen and not kept
        if kind == "conflicting_observation_id":
            return ("quarantined", "conflicting_id") in seen and not kept
        if kind == "conflicting_species_id":
            return ("quarantined", "species_name_conflict") in seen and not kept
        if kind == "bad_date":
            wanted = {
                ("quarantined", "invalid_date"),
                ("quarantined", "date_out_of_range"),
            }
            return bool(seen & wanted) and not kept
        if kind == "negative_effort":
            if result.config.effort_policy == "blank":
                return kept and cleaned.loc[idx, entry.field] == ""
            return ("quarantined", "non_positive_effort") in seen and not kept
        if kind == "missing_value":
            if entry.field in ESSENTIAL:
                return ("quarantined", "missing_essential") in seen and not kept
            return kept and cleaned.loc[idx, entry.field] == ""
        if kind == "formatting":
            return kept and cleaned.loc[idx, entry.field] == entry.original_value
        raise ValueError(f"unknown defect type {kind!r}")

    entries = manifest.assign(row_number=manifest["row_number"].astype(int))
    entries["as_expected"] = [handled(e) for e in entries.itertuples()]
    table = (
        entries.groupby("defect_type")["as_expected"]
        .agg(injected="size", as_expected="sum")
        .assign(not_as_expected=lambda t: t["injected"] - t["as_expected"])
        .reindex(list(EXPECTED_OUTCOME))
        .fillna(0)
        .astype(int)
    )
    table["expected_outcome"] = [EXPECTED_OUTCOME[t] for t in table.index]
    table.index.name = "defect_type"

    # Whole-table comparison with the clean baseline, by observation_id.
    base_ids = base.set_index("observation_id")
    kept = cleaned.set_index("observation_id")
    assert kept.index.is_unique, "cleaned data still has repeated observation_ids"
    spurious = kept.index.difference(base_ids.index)
    common = kept.index.intersection(base_ids.index)

    blanked_effort = result.config.effort_policy == "blank"
    allowed_blank = {
        (e.observation_id, e.field)
        for e in entries.itertuples()
        if (e.defect_type == "missing_value" and e.field in OPTIONAL)
        or (e.defect_type == "negative_effort" and blanked_effort)
    }
    differing = 0
    for column in FIELD_NAMES[1:]:
        diff = kept.loc[common, column].ne(base_ids.loc[common, column])
        for obs_id in common[diff.to_numpy()]:
            if not (
                kept.loc[obs_id, column] == "" and (obs_id, column) in allowed_blank
            ):
                differing += 1

    donors = set(
        entries.loc[
            entries["defect_type"] == "conflicting_observation_id", "injected_value"
        ]
    )
    lost_by_design = (
        set(
            entries.loc[
                entries["defect_type"].isin(
                    ["conflicting_observation_id", "conflicting_species_id", "bad_date"]
                )
                | (
                    (entries["defect_type"] == "negative_effort")
                    & (result.config.effort_policy == "quarantine")
                )
                | (
                    (entries["defect_type"] == "missing_value")
                    & entries["field"].isin(ESSENTIAL)
                ),
                "observation_id",
            ]
        )
        | donors
    )
    lost = set(base_ids.index) - set(kept.index)
    unexpectedly_lost = lost - lost_by_design

    repeats = base[base.duplicated(["survey_id", "species_id"], keep=False)]
    repeat_ids = set(repeats["observation_id"])
    repeats_lost_unexpectedly = (repeat_ids & lost) - lost_by_design

    after = find_issues(result.cleaned, result.config.quality)
    overall = {
        "raw_rows": result.raw_rows,
        "baseline_rows": len(base),
        "cleaned_rows": len(cleaned),
        "all_defects_handled_as_expected": bool(entries["as_expected"].all()),
        "cleaned_rows_not_in_baseline": len(spurious),
        "cell_differences_from_baseline": differing,
        "baseline_rows_lost": len(lost),
        "baseline_rows_lost_by_design": len(lost & lost_by_design),
        "baseline_rows_lost_unexpectedly": len(unexpectedly_lost),
        "collateral_donor_rows_quarantined": len(donors & lost),
        "legitimate_repeat_rows_in_baseline": len(repeat_ids),
        "legitimate_repeat_rows_kept": len(repeat_ids - lost),
        "legitimate_repeat_rows_lost_unexpectedly": len(repeats_lost_unexpectedly),
        "findings_remaining_after_cleaning_non_info": int(
            (after["severity"] != "info").sum()
        ),
        "optional_blanks_preserved": int(
            sum(is_blank(cleaned[f]).sum() for f in OPTIONAL)
        ),
    }
    return table, overall


# --- export ------------------------------------------------------------------


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_cleaning(
    result: CleaningResult,
    output_dir: Path,
    validation: tuple[pd.DataFrame, dict] | None = None,
    input_file: Path | None = None,
) -> list[Path]:
    """Write cleaned data, rejects, reasons, counts and validation to output_dir."""
    resolved = output_dir.resolve()
    if resolved == RAW_DIR.resolve() or RAW_DIR.resolve() in resolved.parents:
        raise ValueError("refusing to write cleaning output inside data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []

    def write(frame, name, index=False):
        path = output_dir / name
        frame.to_csv(path, index=index, lineterminator="\n")
        written.append(path)

    write(result.cleaned, CLEANED_FILE)
    write(result.rejects, REJECTS_FILE)
    write(result.reasons, REASONS_FILE)
    write(result.counts, COUNTS_FILE)
    summary = {
        "effort_policy": result.config.effort_policy,
        "counts": {
            f"{c}:{i}": n
            for c, i, n in result.counts.itertuples(index=False, name=None)
        },
        "habitat_values_outside_schema": result.unrecognised_habitats,
    }
    if input_file is not None:
        summary["input"] = {"file": input_file.name, "sha256": sha256(input_file)}
    if validation is not None:
        table, overall = validation
        write(table, VALIDATION_FILE, index=True)
        summary["validation"] = {
            "by_defect_type": table[
                ["injected", "as_expected", "not_as_expected"]
            ].to_dict("index"),
            **overall,
        }
    path = output_dir / SUMMARY_FILE
    path.write_text(json.dumps(summary, indent=2, default=int) + "\n", encoding="utf-8")
    written.append(path)
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input", type=Path, help="raw table (default: defective data)"
    )
    parser.add_argument(
        "--baseline", type=Path, help="clean table, to validate against"
    )
    parser.add_argument(
        "--manifest", type=Path, help="defect manifest, to validate against"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--effort-policy", choices=EFFORT_POLICIES, default="quarantine"
    )
    parser.add_argument(
        "--profile",
        choices=list(PROFILES),
        default="synthetic",
        help="'occurrence' for loader output from GBIF / NBN (needs --input)",
    )
    args = parser.parse_args(argv)

    if args.profile == "occurrence" and (
        args.input is None or args.baseline or args.manifest
    ):
        raise SystemExit(
            "--profile occurrence needs --input (the loader's CSV) "
            "and has no baseline or manifest to validate against"
        )
    defaults = args.input is None
    input_file = args.input or RAW_DIR / DEFECTIVE_FILE
    baseline_file = args.baseline or (RAW_DIR / BASELINE_FILE if defaults else None)
    manifest_file = args.manifest or (RAW_DIR / MANIFEST_FILE if defaults else None)
    validate = baseline_file is not None and manifest_file is not None
    for path in (input_file, baseline_file, manifest_file):
        if path is not None and not path.is_file():
            raise SystemExit(f"not found: {path}\nRun: python -m src.data_generator")

    before = sha256(input_file)
    result = clean(read_table(input_file), PROFILES[args.profile](args.effort_policy))
    validation = (
        validate_cleaning(result, read_table(baseline_file), read_table(manifest_file))
        if validate
        else None
    )
    written = export_cleaning(result, args.output_dir, validation, input_file)
    unchanged = sha256(input_file) == before

    print(result.counts.to_string(index=False))
    if validation is not None:
        print("\nValidation against the manifest:")
        print(validation[0][["injected", "as_expected", "not_as_expected"]].to_string())
        for key, value in validation[1].items():
            print(f"  {key}: {value}")
    print(f"\nRaw input unchanged: {unchanged}")
    print(f"Wrote {len(written)} files to {args.output_dir}")


if __name__ == "__main__":
    main()
