"""Site-level observed species richness, observations, surveys and effort.

Reads the cleaned observation table and writes site_species_richness.csv with one
row per site that has at least one observation. Definitions are in
docs/data_definitions.txt (SITE-LEVEL RICHNESS, UNIQUE-SURVEY EFFORT).

Run: python -m src.analysis
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import ROOT
from src.data_cleaning import CLEANED_FILE
from src.data_cleaning import DEFAULT_OUTPUT as CLEANING_DIR
from src.data_quality import effort_parts, is_blank, prepare, read_table

DEFAULT_OUTPUT = ROOT / "outputs" / "reports" / "analysis"
RICHNESS_FILE = "site_species_richness.csv"
SURVEY_FILE = "survey_effort.csv"
SUMMARY_FILE = "analysis_summary.json"

EFFORT_STATUSES = ("complete", "incomplete", "unavailable")

SITE_COLUMNS = (
    "sampling_site",
    "region",
    "habitat_type",
    "species_richness",
    "n_observations",
    "n_surveys",
    "total_effort_minutes",
    "effort_minutes_known",
    "surveys_with_effort",
    "surveys_effort_unavailable",
    "effort_status",
)


def survey_effort(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per distinct survey_id: its site and its effort, once.

    Effort is available when the survey's rows carry exactly one positive whole
    number of minutes. Blank cells on other rows of the same survey do not
    contradict it. A survey with no value, a non-positive or malformed value, or
    two different values has unavailable effort (a blank, never a guess).
    A survey spanning several sites is attributed to each site separately.
    """
    df = prepare(frame)
    parts = effort_parts(df)
    valid = parts["kind"].eq("int") & parts["number"].gt(0)
    present = ~is_blank(df["survey_effort_minutes"])
    df = df.assign(_minutes=parts["number"].where(valid), _bad=present & ~valid)
    df = df[~is_blank(df["survey_id"]) & ~is_blank(df["sampling_site"])]

    rows = []
    for (site, survey), group in df.groupby(["sampling_site", "survey_id"], sort=True):
        values = set(group["_minutes"].dropna().astype(int))
        usable = len(values) == 1 and not group["_bad"].any()
        rows.append(
            {
                "sampling_site": site,
                "survey_id": survey,
                "n_observations": len(group),
                "effort_minutes": values.pop() if usable else pd.NA,
            }
        )
    out = pd.DataFrame(
        rows,
        columns=["sampling_site", "survey_id", "n_observations", "effort_minutes"],
    )
    out["effort_minutes"] = out["effort_minutes"].astype("Int64")
    return out


def _single_value(series: pd.Series) -> str:
    """The one non-blank value of a site attribute, or "" if absent or conflicting."""
    values = series[~is_blank(series)].str.strip().unique()
    return str(values[0]) if len(values) == 1 else ""


def site_richness(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per site with observed richness, counts and effort (see SITE_COLUMNS).

    species_richness: distinct species_id at the site. n_observations: distinct
    observation_id (repeat sightings each count). n_surveys: distinct survey_id.
    total_effort_minutes: effort summed once per survey, and only when every
    survey has available effort; otherwise blank (unavailable). The partial sum
    of the known surveys is kept in effort_minutes_known.
    """
    df = prepare(frame)
    df = df[~is_blank(df["sampling_site"])]
    surveys = survey_effort(df)

    grouped = df.groupby("sampling_site", sort=True)
    sites = pd.DataFrame(
        {
            "region": grouped["region"].agg(_single_value),
            "habitat_type": grouped["habitat_type"].agg(_single_value),
            "species_richness": grouped["species_id"].agg(
                lambda s: s[~is_blank(s)].nunique()
            ),
            "n_observations": grouped["observation_id"].nunique(),
        }
    )
    by_site = surveys.groupby("sampling_site")
    sites["n_surveys"] = by_site["survey_id"].nunique()
    sites["effort_minutes_known"] = by_site["effort_minutes"].sum(min_count=1)
    sites["surveys_with_effort"] = by_site["effort_minutes"].count()
    sites[["n_surveys", "surveys_with_effort"]] = (
        sites[["n_surveys", "surveys_with_effort"]].fillna(0).astype(int)
    )
    sites["surveys_effort_unavailable"] = (
        sites["n_surveys"] - sites["surveys_with_effort"]
    )
    complete = (sites["n_surveys"] > 0) & (sites["surveys_effort_unavailable"] == 0)
    sites["effort_status"] = "unavailable"
    sites.loc[sites["surveys_with_effort"] > 0, "effort_status"] = "incomplete"
    sites.loc[complete, "effort_status"] = "complete"
    sites["total_effort_minutes"] = sites["effort_minutes_known"].where(complete)
    for column in ("total_effort_minutes", "effort_minutes_known"):
        sites[column] = sites[column].astype("Int64")
    return sites.reset_index()[list(SITE_COLUMNS)]


def missing_sites(table: pd.DataFrame, expected_sites) -> list[str]:
    """Expected sites with no observation. They are absent from the table, not zero."""
    return sorted(set(expected_sites) - set(table["sampling_site"]))


def summarise(table: pd.DataFrame, expected_sites=None) -> dict:
    out = {
        "sites_with_observations": len(table),
        "min_observations_per_site": int(table["n_observations"].min()),
        "min_species_richness": int(table["species_richness"].min()),
        "max_species_richness": int(table["species_richness"].max()),
        "median_species_richness": float(table["species_richness"].median()),
        "zero_observation_sites_in_table": int((table["n_observations"] == 0).sum()),
        "sites_by_effort_status": {
            s: int((table["effort_status"] == s).sum()) for s in EFFORT_STATUSES
        },
        "sites_with_region": int((table["region"] != "").sum()),
        "sites_with_habitat": int((table["habitat_type"] != "").sum()),
    }
    if expected_sites is not None:
        absent = missing_sites(table, expected_sites)
        out["expected_sites"] = len(set(expected_sites))
        out["expected_sites_without_observations"] = absent
    return out


def export_analysis(
    frame: pd.DataFrame, output_dir: Path, expected_sites=None
) -> tuple[pd.DataFrame, dict]:
    table = site_richness(frame)
    if table.empty:
        raise ValueError("no observations with a sampling_site: nothing to analyse")
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / RICHNESS_FILE, index=False, lineterminator="\n")
    survey_effort(frame).to_csv(
        output_dir / SURVEY_FILE, index=False, lineterminator="\n"
    )
    summary = summarise(table, expected_sites)
    (output_dir / SUMMARY_FILE).write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return table, summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=CLEANING_DIR / CLEANED_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--expected-sites",
        type=Path,
        help="a table with a sampling_site column (e.g. the baseline) to report "
        "sites that ended with no observations",
    )
    args = parser.parse_args(argv)
    if not args.input.is_file():
        raise SystemExit(f"not found: {args.input}\nRun: python -m src.data_cleaning")
    expected = None
    if args.expected_sites:
        expected = set(read_table(args.expected_sites)["sampling_site"])
    table, summary = export_analysis(read_table(args.input), args.output_dir, expected)
    print(table.head(10).to_string(index=False))
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {args.output_dir / RICHNESS_FILE}")


if __name__ == "__main__":
    main()
