"""Site-level observed species richness, observations, surveys and effort.

Reads the cleaned observation table and writes site_species_richness.csv with one
row per site that has at least one observation, and regional_species_richness.csv
with one row per region (sites with no region form their own labelled group).
Definitions are in docs/data_definitions.txt (SITE-LEVEL RICHNESS, UNIQUE-SURVEY
EFFORT, REGIONAL SUMMARY).

Run: python -m src.analysis
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.data_cleaning import CLEANED_FILE
from src.data_cleaning import DEFAULT_OUTPUT as CLEANING_DIR
from src.data_quality import effort_parts, is_blank, prepare, read_table

DEFAULT_OUTPUT = ROOT / "outputs" / "reports" / "analysis"
RICHNESS_FILE = "site_species_richness.csv"
SURVEY_FILE = "survey_effort.csv"
SUMMARY_FILE = "analysis_summary.json"
REGIONAL_FILE = "regional_species_richness.csv"
UNKNOWN_REGION = "(region not available)"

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

REGION_COLUMNS = (
    "region",
    "region_known",
    "n_sites",
    "mean",
    "median",
    "minimum",
    "maximum",
    "std_dev",
    "cv_percent",
    "standard_error",
    "confidence_level",
    "ci_low",
    "ci_high",
    "bootstrap_ci_low",
    "bootstrap_ci_high",
    "n_sites_effort_complete",
    "median_total_effort_minutes",
    "notes",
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


def region_labels(table: pd.DataFrame) -> pd.Series:
    """Each site's region, with blank or missing regions labelled UNKNOWN_REGION."""
    region = table["region"].fillna("").astype(str).str.strip()
    return region.where(region != "", UNKNOWN_REGION)


def regional_summary(
    table: pd.DataFrame,
    level: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
    column: str = "species_richness",
) -> pd.DataFrame:
    """Richness by region: site count, centre, spread and intervals for the mean.

    One row per region, alphabetical, with sites that have no region last under
    UNKNOWN_REGION (region_known False): a missing region is never guessed or
    merged into another region. For each group: n_sites, mean, median, minimum,
    maximum, sample SD, CV (percent), standard error, a t interval for the mean
    (ci_low, ci_high) and a seeded percentile bootstrap interval that resamples
    sites (bootstrap_ci_low, bootstrap_ci_high). Statistics that need two sites
    are blank for a one-site group; `notes` carries the reasons and small-sample
    warnings. n_sites_effort_complete and median_total_effort_minutes describe
    sampling effort among sites whose effort is fully known (blank if none).
    Groups are compared by description only: sites are not a random sample.
    """
    # Imported here because src.statistics imports this module for its defaults.
    from src.statistics import bootstrap_mean, describe

    labels = region_labels(table)
    values = pd.to_numeric(table[column], errors="coerce")
    # Effort columns are optional: without them the effort figures are blank.
    effort = pd.to_numeric(
        table.get("total_effort_minutes", pd.Series(np.nan, index=table.index)),
        errors="coerce",
    )
    complete = table.get("effort_status", pd.Series("", index=table.index)).eq(
        "complete"
    )
    names = sorted(set(labels) - {UNKNOWN_REGION})
    if (labels == UNKNOWN_REGION).any():
        names.append(UNKNOWN_REGION)
    rows = []
    for name in names:
        mask = labels == name
        data = values[mask]
        d = describe(data, level)
        boot = bootstrap_mean(data, level, resamples, seed)
        notes = list(d.notes)
        if name == UNKNOWN_REGION:
            notes.insert(0, "sites with no region: not assigned to any region")
        known_effort = effort[mask & complete].dropna()
        rows.append(
            {
                "region": name,
                "region_known": name != UNKNOWN_REGION,
                "n_sites": d.n,
                "mean": d.mean,
                "median": d.median,
                "minimum": d.minimum,
                "maximum": d.maximum,
                "std_dev": d.std_dev,
                "cv_percent": d.coefficient_of_variation,
                "standard_error": d.standard_error,
                "confidence_level": level,
                "ci_low": d.ci_low,
                "ci_high": d.ci_high,
                "bootstrap_ci_low": boot.ci_low,
                "bootstrap_ci_high": boot.ci_high,
                "n_sites_effort_complete": int((mask & complete).sum()),
                "median_total_effort_minutes": (
                    float(np.median(known_effort)) if len(known_effort) else None
                ),
                "notes": "; ".join(notes),
            }
        )
    out = pd.DataFrame(rows, columns=list(REGION_COLUMNS))
    numeric = out.select_dtypes("number").columns.difference(["n_sites"])
    out[numeric] = out[numeric].round(4)
    return out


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
    frame: pd.DataFrame,
    output_dir: Path,
    expected_sites=None,
    level: float | None = None,
    resamples: int | None = None,
    seed: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Write the site, survey and regional tables and the summary.

    level, resamples and seed default to the [confidence] and [random] settings.
    """
    config = load_config()
    level = config.confidence.level if level is None else level
    resamples = (
        config.confidence.bootstrap_resamples if resamples is None else resamples
    )
    seed = config.random.seed if seed is None else seed
    table = site_richness(frame)
    if table.empty:
        raise ValueError("no observations with a sampling_site: nothing to analyse")
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / RICHNESS_FILE, index=False, lineterminator="\n")
    survey_effort(frame).to_csv(
        output_dir / SURVEY_FILE, index=False, lineterminator="\n"
    )
    regions = regional_summary(table, level, resamples, seed)
    regions.to_csv(output_dir / REGIONAL_FILE, index=False, lineterminator="\n")
    summary = summarise(table, expected_sites)
    summary["regional"] = {
        "groups": int(regions["region_known"].sum()),
        "sites_without_region": int(
            regions.loc[~regions["region_known"], "n_sites"].sum()
        ),
        "confidence_level": level,
        "bootstrap_resamples": resamples,
        "seed": seed,
    }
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
    print(f"Wrote {args.output_dir / REGIONAL_FILE}")


if __name__ == "__main__":
    main()
