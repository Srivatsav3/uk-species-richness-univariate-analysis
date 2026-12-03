"""Generate the synthetic observation sample described by the configuration.

Usage: python -m src.synthetic [--config config/default.toml]

All values are artificial: no real species, places or survey records.
"""

import argparse
import csv
from datetime import timedelta
from pathlib import Path

import numpy as np

from src.config import DEFAULT_CONFIG, ROOT, Config, load_config
from src.schema import FIELD_NAMES, HABITAT_TYPES, REGIONS


def generate_rows(config: Config) -> list[dict]:
    """Return deterministic synthetic rows for the given configuration."""
    rng = np.random.default_rng(config.random.seed)
    counts, limits = config.counts, config.thresholds

    sites = [
        {
            "sampling_site": f"SITE{i:03d}",
            "region": REGIONS[(i - 1) % len(REGIONS)],
            "habitat_type": str(rng.choice(HABITAT_TYPES)),
        }
        for i in range(1, counts.sites + 1)
    ]

    # Every site gets min_surveys_per_site surveys; the rest are random.
    site_of_survey = list(range(counts.sites)) * limits.min_surveys_per_site
    extra = counts.surveys - len(site_of_survey)
    site_of_survey += [int(i) for i in rng.integers(0, counts.sites, size=extra)]

    days = (limits.end_date - limits.start_date).days
    surveys = []
    for number, site_index in enumerate(site_of_survey, start=1):
        offset = int(rng.integers(0, days + 1))
        effort = rng.integers(limits.min_effort_minutes, limits.max_effort_minutes + 1)
        surveys.append(
            {
                **sites[site_index],
                "survey_id": f"SUR{number:04d}",
                "observation_date": (
                    limits.start_date + timedelta(days=offset)
                ).isoformat(),
                "survey_effort_minutes": int(effort),
            }
        )

    # Every survey has at least one observation.
    survey_of_row = list(range(counts.surveys))
    extra = counts.observations - counts.surveys
    survey_of_row += [int(i) for i in rng.integers(0, counts.surveys, size=extra)]
    survey_of_row.sort()

    rows = []
    for number, survey_index in enumerate(survey_of_row, start=1):
        species = int(rng.integers(1, counts.species + 1))
        row = {
            "observation_id": f"OBS{number:06d}",
            "species_id": f"SP{species:03d}",
            "species_name": f"Synthetic species {species:03d}",
            **surveys[survey_index],
        }
        rows.append({name: row[name] for name in FIELD_NAMES})

    if config.defects.enabled:
        _inject_defects(rows, config, rng)
    return rows


def _inject_defects(rows: list[dict], config: Config, rng: np.random.Generator) -> None:
    defects = config.defects
    by_survey: dict[str, list[dict]] = {}
    for row in rows:
        by_survey.setdefault(row["survey_id"], []).append(row)

    # Each survey receives at most one kind of effort defect.
    available = [str(s) for s in rng.permutation(list(by_survey))]

    def take(rate: float, min_rows: int = 1) -> list[list[dict]]:
        wanted = round(rate * len(by_survey))
        chosen = [s for s in available if len(by_survey[s]) >= min_rows][:wanted]
        for survey_id in chosen:
            available.remove(survey_id)
        return [by_survey[s] for s in chosen]

    # Conflicts need at least two rows, so they are picked first.
    for group in take(defects.conflicting_effort_rate, min_rows=2):
        group[0]["survey_effort_minutes"] += 1
    for group in take(defects.missing_effort_rate):
        for row in group:
            row["survey_effort_minutes"] = ""
    for group in take(defects.invalid_effort_rate):
        value = int(rng.choice([-30, 0]))
        for row in group:
            row["survey_effort_minutes"] = value

    total = len(rows)
    blank = round(defects.missing_species_name_rate * total)
    for index in rng.choice(total, size=blank, replace=False):
        rows[index]["species_name"] = ""
    copies = round(defects.duplicate_row_rate * total)
    rows.extend(dict(rows[i]) for i in rng.choice(total, size=copies, replace=False))


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELD_NAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    config = load_config(parser.parse_args(argv).config)
    rows = generate_rows(config)
    target = ROOT / config.paths.sample_file
    write_csv(rows, target)
    print(f"Wrote {len(rows)} rows to {target}")


if __name__ == "__main__":
    main()
