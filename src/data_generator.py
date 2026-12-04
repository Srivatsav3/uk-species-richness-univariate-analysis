"""Generate a large synthetic observation dataset with a traceable defective copy.

Usage: python -m src.data_generator [--config config/generator.toml]
                                    [--output-dir data/raw]

Writes the clean baseline, the defective copy, a defect manifest and run
metadata with SHA-256 checksums. All values are artificial.
"""

import argparse
import csv
import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, fields
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from src.config import ROOT, ConfigError, build_section, check_keys, require
from src.schema import FIELD_NAMES, REGIONS
from src.synthetic import write_csv

DEFAULT_CONFIG = ROOT / "config" / "generator.toml"
DEFAULT_OUTPUT = ROOT / "data" / "raw"

HABITATS: tuple[str, ...] = ("farmland", "grassland", "urban", "wetland", "woodland")

BASELINE_FILE = "observations_baseline.csv"
DEFECTIVE_FILE = "observations_defective.csv"
MANIFEST_FILE = "defect_manifest.csv"
METADATA_FILE = "run_metadata.json"

MANIFEST_FIELDS = (
    "defect_id",
    "defect_type",
    "row_number",  # 1-based data row in the defective file (header excluded)
    "observation_id",  # the row's ID in the baseline
    "field",  # blank for a whole-row duplicate
    "original_value",
    "injected_value",
    "source_row_number",  # duplicates only: the row that was copied
)

MISSING_FIELDS = (
    "species_id",
    "species_name",
    "region",
    "habitat_type",
    "observation_date",
    "survey_effort_minutes",
)


@dataclass(frozen=True)
class Dataset:
    seed: int
    sites: int
    species: int
    surveys_per_site: int
    observations: int
    start_date: date
    end_date: date


@dataclass(frozen=True)
class Effort:
    baseline_minutes: int
    tolerance: float


@dataclass(frozen=True)
class DefectRates:
    missing_value_rate: float
    duplicate_row_rate: float
    conflicting_observation_id_rate: float
    conflicting_species_id_rate: float
    bad_date_rate: float
    negative_effort_rate: float
    formatting_rate: float


@dataclass(frozen=True)
class GeneratorConfig:
    dataset: Dataset
    effort: Effort
    defects: DefectRates


def parse_generator_config(data: dict) -> GeneratorConfig:
    check_keys(data, {f.name for f in fields(GeneratorConfig)}, "config")
    config = GeneratorConfig(
        **{
            f.name: build_section(f.type, data[f.name], f.name)
            for f in fields(GeneratorConfig)
        }
    )
    dataset, effort, rates = config.dataset, config.effort, config.defects
    require(dataset.seed >= 0, "[dataset] seed must be >= 0")
    require(dataset.sites > 0, "[dataset] sites must be > 0")
    require(dataset.species > 1, "[dataset] species must be > 1")
    require(dataset.surveys_per_site > 0, "[dataset] surveys_per_site must be > 0")
    require(
        dataset.observations >= dataset.sites * dataset.surveys_per_site,
        "[dataset] observations must be >= sites * surveys_per_site",
    )
    require(
        dataset.start_date <= dataset.end_date,
        "[dataset] start_date must not be after end_date",
    )
    require(effort.baseline_minutes > 0, "[effort] baseline_minutes must be > 0")
    require(0 <= effort.tolerance < 1, "[effort] tolerance must be in [0, 1)")
    values = asdict(rates)
    for name, value in values.items():
        require(0 <= value <= 1, f"[defects] {name} must be between 0 and 1")
    # Each row takes at most one defect; leave room for donor and source rows.
    require(sum(values.values()) <= 0.5, "[defects] rates must sum to at most 0.5")
    return config


def load_generator_config(path: Path | str = DEFAULT_CONFIG) -> GeneratorConfig:
    try:
        with open(path, "rb") as handle:
            data = tomllib.load(handle)
    except FileNotFoundError as error:
        raise ConfigError(f"config file not found: {path}") from error
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"invalid TOML in {path}: {error}") from error
    return parse_generator_config(data)


def generate_baseline(config: GeneratorConfig) -> list[dict[str, str]]:
    """Return clean rows (all values as strings, exactly as written to CSV)."""
    dataset, effort = config.dataset, config.effort
    rng = np.random.default_rng([dataset.seed, 0])

    species = [
        {"species_id": f"SP{i:04d}", "species_name": f"Synthetic species {i:04d}"}
        for i in range(1, dataset.species + 1)
    ]
    # Habitats cycle every site and regions every five sites, so they are crossed.
    sites = [
        {
            "sampling_site": f"SITE{i + 1:04d}",
            "region": REGIONS[(i // len(HABITATS)) % len(REGIONS)],
            "habitat_type": HABITATS[i % len(HABITATS)],
        }
        for i in range(dataset.sites)
    ]

    low = round(effort.baseline_minutes * (1 - effort.tolerance))
    high = round(effort.baseline_minutes * (1 + effort.tolerance))
    days = (dataset.end_date - dataset.start_date).days
    surveys = []
    for site in sites:
        for _ in range(dataset.surveys_per_site):
            offset = int(rng.integers(0, days + 1))
            surveys.append(
                {
                    **site,
                    "survey_id": f"SUR{len(surveys) + 1:05d}",
                    "observation_date": (
                        dataset.start_date + timedelta(days=offset)
                    ).isoformat(),
                    "survey_effort_minutes": str(int(rng.integers(low, high + 1))),
                }
            )

    # Rows are shared as evenly as possible between surveys.
    per_survey, remainder = divmod(dataset.observations, len(surveys))
    sizes = np.full(len(surveys), per_survey)
    sizes[rng.choice(len(surveys), size=remainder, replace=False)] += 1

    rows = []
    for survey, size in zip(surveys, sizes, strict=True):
        for _ in range(size):
            row = {
                "observation_id": f"OBS{len(rows) + 1:07d}",
                **species[int(rng.integers(0, len(species)))],
                **survey,
            }
            rows.append({name: row[name] for name in FIELD_NAMES})
    return rows


def _bad_date(original: str, rng: np.random.Generator) -> str:
    year = original[:4]
    options = (f"{year}-02-30", f"{year}-13-01", "2099-01-01", "not recorded")
    return options[int(rng.integers(len(options)))]


def _reformat(row: dict[str, str], rng: np.random.Generator) -> tuple[str, str]:
    """Return (field, value): same meaning as the original, written differently."""
    kind = int(rng.integers(4))
    if kind == 0:
        return "species_name", f"  {row['species_name'].upper()} "
    if kind == 1:
        return "habitat_type", row["habitat_type"].title() + " "
    if kind == 2:
        year, month, day = row["observation_date"].split("-")
        return "observation_date", f"{day}/{month}/{year}"
    return "survey_effort_minutes", f"{row['survey_effort_minutes']} mins"


def inject_defects(
    baseline: list[dict[str, str]], config: GeneratorConfig
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Return (defective rows, manifest) without modifying the baseline.

    Deterministic for a given baseline and config. Each row receives at most one
    defect. Duplicates are appended after the original rows.
    """
    rates = config.defects
    rng = np.random.default_rng([config.dataset.seed, 1])
    rows = [dict(row) for row in baseline]
    manifest: list[dict[str, str]] = []
    used: set[int] = set()

    def record(kind: str, index: int, field: str, value: str) -> None:
        manifest.append(
            {
                "defect_id": f"DEF{len(manifest) + 1:05d}",
                "defect_type": kind,
                "row_number": str(index + 1),
                "observation_id": baseline[index]["observation_id"],
                "field": field,
                "original_value": baseline[index][field],
                "injected_value": value,
                "source_row_number": "",
            }
        )
        rows[index][field] = value

    def take(count: int) -> list[int]:
        free = [i for i in range(len(baseline)) if i not in used]
        require(count <= len(free), "not enough rows for the requested defects")
        chosen = [int(i) for i in rng.choice(free, size=count, replace=False)]
        used.update(chosen)
        return chosen

    def rows_for(rate: float) -> list[int]:
        return take(round(rate * len(baseline)))

    # Negative effort goes first because it needs whole surveys.
    by_survey: dict[str, list[int]] = {}
    for index, row in enumerate(baseline):
        by_survey.setdefault(row["survey_id"], []).append(index)
    survey_ids = list(by_survey)
    count = round(rates.negative_effort_rate * len(survey_ids))
    for position in rng.choice(len(survey_ids), size=count, replace=False):
        for index in by_survey[survey_ids[position]]:
            used.add(index)
            value = f"-{baseline[index]['survey_effort_minutes']}"
            record("negative_effort", index, "survey_effort_minutes", value)

    for number, index in enumerate(rows_for(rates.missing_value_rate)):
        record("missing_value", index, MISSING_FIELDS[number % len(MISSING_FIELDS)], "")

    # A row takes the observation_id of a different, untouched record.
    for index in rows_for(rates.conflicting_observation_id_rate):
        donor = take(1)[0]
        value = baseline[donor]["observation_id"]
        record("conflicting_observation_id", index, "observation_id", value)

    # species_id no longer matches species_name.
    all_species = sorted({row["species_id"] for row in baseline})
    for index in rows_for(rates.conflicting_species_id_rate):
        others = [s for s in all_species if s != baseline[index]["species_id"]]
        value = others[int(rng.integers(len(others)))]
        record("conflicting_species_id", index, "species_id", value)

    for index in rows_for(rates.bad_date_rate):
        value = _bad_date(baseline[index]["observation_date"], rng)
        record("bad_date", index, "observation_date", value)

    for index in rows_for(rates.formatting_rate):
        field, value = _reformat(baseline[index], rng)
        record("formatting", index, field, value)

    for source in rows_for(rates.duplicate_row_rate):
        rows.append(dict(baseline[source]))
        manifest.append(
            {
                "defect_id": f"DEF{len(manifest) + 1:05d}",
                "defect_type": "duplicate_row",
                "row_number": str(len(rows)),
                "observation_id": baseline[source]["observation_id"],
                "field": "",
                "original_value": "",
                "injected_value": "",
                "source_row_number": str(source + 1),
            }
        )
    return rows, manifest


def _write_manifest(manifest: list[dict[str, str]], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest)


def save_dataset(config: GeneratorConfig, output_dir: Path) -> dict:
    """Generate and write all four files; return the run metadata."""
    baseline = generate_baseline(config)
    defective, manifest = inject_defects(baseline, config)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(baseline, output_dir / BASELINE_FILE)
    write_csv(defective, output_dir / DEFECTIVE_FILE)
    _write_manifest(manifest, output_dir / MANIFEST_FILE)

    counts: dict[str, int] = {}
    for entry in manifest:
        counts[entry["defect_type"]] = counts.get(entry["defect_type"], 0) + 1
    metadata = {
        "config": asdict(config),
        "numpy_version": np.__version__,
        "baseline_rows": len(baseline),
        "defective_rows": len(defective),
        "manifest_entries_by_type": counts,
        "sha256": {
            name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
            for name in (BASELINE_FILE, DEFECTIVE_FILE, MANIFEST_FILE)
        },
    }
    text = json.dumps(metadata, indent=2, default=str) + "\n"
    (output_dir / METADATA_FILE).write_text(text, encoding="utf-8", newline="\n")
    return metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT, type=Path)
    args = parser.parse_args(argv)
    metadata = save_dataset(load_generator_config(args.config), args.output_dir)
    print(f"Wrote dataset to {args.output_dir.resolve()}")
    print(f"Baseline rows:  {metadata['baseline_rows']}")
    print(f"Defective rows: {metadata['defective_rows']}")
    for kind, count in metadata["manifest_entries_by_type"].items():
        print(f"  {kind}: {count}")


if __name__ == "__main__":
    main()
