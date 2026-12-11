"""Load a UK species-level occurrence download from GBIF or the NBN Atlas.

Usage: python -m src.occurrence_loader [--config config/occurrence.toml]
                                       [--file PATH] [--adapter gbif|nbn]

Each source is read through a configurable adapter that maps its header to the
project schema. Records are validated, filtered to species-level presence
records in the UK, and placed in one square grid cell (the sampling_site).

Occurrence data has no survey structure: habitat_type, survey_id and
survey_effort_minutes are always left blank, never inferred.
"""

import argparse
import csv
import json
import math
import tomllib
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from pyproj.exceptions import CRSError

from src.config import ROOT, ConfigError, check_keys, require
from src.schema import FIELD_NAMES, REGIONS

DEFAULT_CONFIG = ROOT / "config" / "occurrence.toml"

REQUIRED_COLUMNS = (
    "observation_id",
    "species_id",
    "species_name",
    "taxon_rank",
    "latitude",
    "longitude",
)
OPTIONAL_COLUMNS = (
    "coordinate_uncertainty",
    "event_date",
    "country",
    "occurrence_status",
    "region",
)
EXTRA_OUTPUT_COLUMNS = (
    "source",
    "decimal_latitude",
    "decimal_longitude",
    "coordinate_uncertainty_m",
    "grid_easting",
    "grid_northing",
)
OUTPUT_COLUMNS = FIELD_NAMES + EXTRA_OUTPUT_COLUMNS
NEVER_INFERRED = ("habitat_type", "survey_id", "survey_effort_minutes")
NUMERIC_COLUMNS = (
    "decimal_latitude",
    "decimal_longitude",
    "coordinate_uncertainty_m",
    "grid_easting",
    "grid_northing",
)
RECORD_COLUMNS = tuple(
    c
    for c in OUTPUT_COLUMNS
    if c not in ("sampling_site", "grid_easting", "grid_northing", *NEVER_INFERRED)
)

DELIMITERS = {"tab": "\t", "comma": ","}
QUOTING = {"none": csv.QUOTE_NONE, "minimal": csv.QUOTE_MINIMAL}


class OccurrenceLoadError(ValueError):
    """The occurrence file is missing, malformed or inconsistent."""


@dataclass(frozen=True)
class Adapter:
    name: str
    delimiter: str
    quoting: str
    encoding: str
    species_ranks: tuple[str, ...]
    absent_values: tuple[str, ...]
    country_values: tuple[str, ...]
    date_formats: tuple[str, ...]
    columns: dict[str, str]


@dataclass(frozen=True)
class Provenance:
    source_name: str
    source_url: str
    download_date: str
    license: str
    attribution: str
    scope: str


@dataclass(frozen=True)
class OccurrenceConfig:
    adapter: str
    file: str
    provenance: Provenance
    grid_crs: str
    cell_size_m: int
    min_latitude: float
    max_latitude: float
    min_longitude: float
    max_longitude: float
    max_coordinate_uncertainty_m: float
    keep_missing_uncertainty: bool
    adapters: dict[str, Adapter]

    @property
    def active_adapter(self) -> Adapter:
        return self.adapters[self.adapter]


@dataclass
class LoadReport:
    file: str
    adapter: str
    rows_read: int = 0
    exact_duplicates_removed: int = 0
    dropped: dict[str, int] = field(default_factory=dict)
    rows_kept: int = 0
    dates_unparsed: int = 0
    species: int = 0
    grid_cells: int = 0


# --- configuration -----------------------------------------------------------


def _value(table: dict, key: str, kind: type, where: str):
    value = table[key]
    if kind is float and type(value) is int:
        value = float(value)
    if kind is tuple:
        require(
            isinstance(value, list) and all(isinstance(v, str) for v in value),
            f"{where} {key} must be a list of strings",
        )
        return tuple(value)
    require(type(value) is kind, f"{where} {key} must be {kind.__name__}")
    return value


def _table(data: dict, key: str, where: str) -> dict:
    require(isinstance(data.get(key), dict), f"{where}: [{key}] must be a table")
    return data[key]


def _parse_adapter(name: str, table: dict) -> Adapter:
    where = f"[adapters.{name}]"
    keys = {f.name for f in Adapter.__dataclass_fields__.values()} - {"name"}
    check_keys(table, keys, where)
    columns = _table(table, "columns", where)
    check_keys(columns, set(REQUIRED_COLUMNS + OPTIONAL_COLUMNS), f"{where}.columns")
    for key in REQUIRED_COLUMNS:
        require(
            bool(_value(columns, key, str, f"{where}.columns").strip()),
            f"{where}.columns {key} must not be empty",
        )
    for key in OPTIONAL_COLUMNS:
        _value(columns, key, str, f"{where}.columns")
    mapped = [v for v in columns.values() if v]
    require(
        len(mapped) == len(set(mapped)),
        f"{where}.columns maps two fields to one column",
    )
    adapter = Adapter(
        name=name,
        delimiter=_value(table, "delimiter", str, where),
        quoting=_value(table, "quoting", str, where),
        encoding=_value(table, "encoding", str, where),
        species_ranks=_value(table, "species_ranks", tuple, where),
        absent_values=_value(table, "absent_values", tuple, where),
        country_values=_value(table, "country_values", tuple, where),
        date_formats=_value(table, "date_formats", tuple, where),
        columns=dict(columns),
    )
    require(
        adapter.delimiter in (*DELIMITERS, "auto"),
        f"{where} delimiter must be tab, comma or auto",
    )
    require(adapter.quoting in QUOTING, f"{where} quoting must be none or minimal")
    try:
        "".encode(adapter.encoding)
    except LookupError as error:
        raise ConfigError(f"{where} unknown encoding {adapter.encoding!r}") from error
    require(bool(adapter.species_ranks), f"{where} species_ranks must not be empty")
    return adapter


def parse_occurrence_config(data: dict) -> OccurrenceConfig:
    """Build a validated OccurrenceConfig from parsed TOML data."""
    check_keys(data, {"source", "provenance", "grid", "filters", "adapters"}, "config")
    source = _table(data, "source", "config")
    check_keys(source, {"adapter", "file"}, "[source]")
    provenance = _table(data, "provenance", "config")
    check_keys(provenance, set(Provenance.__dataclass_fields__), "[provenance]")
    grid = _table(data, "grid", "config")
    check_keys(grid, {"crs", "cell_size_m"}, "[grid]")
    filters = _table(data, "filters", "config")
    filter_keys = {
        "min_latitude",
        "max_latitude",
        "min_longitude",
        "max_longitude",
        "max_coordinate_uncertainty_m",
        "keep_missing_uncertainty",
    }
    check_keys(filters, filter_keys, "[filters]")
    adapters_table = _table(data, "adapters", "config")
    require(bool(adapters_table), "[adapters] must define at least one adapter")

    config = OccurrenceConfig(
        adapter=_value(source, "adapter", str, "[source]"),
        file=_value(source, "file", str, "[source]"),
        provenance=Provenance(
            **{k: _value(provenance, k, str, "[provenance]") for k in provenance}
        ),
        grid_crs=_value(grid, "crs", str, "[grid]"),
        cell_size_m=_value(grid, "cell_size_m", int, "[grid]"),
        **{
            key: _value(
                filters, key, bool if key.startswith("keep") else float, "[filters]"
            )
            for key in filter_keys
        },
        adapters={
            name: _parse_adapter(name, _table(adapters_table, name, "[adapters]"))
            for name in adapters_table
        },
    )
    require(
        config.adapter in config.adapters,
        f"[source] adapter {config.adapter!r} is not defined under [adapters]",
    )
    require(bool(config.file.strip()), "[source] file must not be empty")
    require(config.cell_size_m > 0, "[grid] cell_size_m must be > 0")
    require(
        -90 <= config.min_latitude < config.max_latitude <= 90,
        "[filters] need -90 <= min_latitude < max_latitude <= 90",
    )
    require(
        -180 <= config.min_longitude < config.max_longitude <= 180,
        "[filters] need -180 <= min_longitude < max_longitude <= 180",
    )
    require(
        config.max_coordinate_uncertainty_m > 0,
        "[filters] max_coordinate_uncertainty_m must be > 0",
    )
    try:
        _transformer(config.grid_crs)
    except CRSError as error:
        raise ConfigError(f"[grid] unknown crs {config.grid_crs!r}") from error
    return config


def load_occurrence_config(path: Path | str = DEFAULT_CONFIG) -> OccurrenceConfig:
    try:
        with open(path, "rb") as handle:
            data = tomllib.load(handle)
    except FileNotFoundError as error:
        raise ConfigError(f"config file not found: {path}") from error
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"invalid TOML in {path}: {error}") from error
    return parse_occurrence_config(data)


def check_provenance(provenance: Provenance) -> None:
    """Refuse real data whose source, date, license or attribution is unrecorded."""
    blank = [k for k, v in asdict(provenance).items() if not v.strip()]
    require(not blank, f"[provenance] record these before loading: {blank}")
    try:
        downloaded = date.fromisoformat(provenance.download_date)
    except ValueError as error:
        raise ConfigError("[provenance] download_date must be YYYY-MM-DD") from error
    require(downloaded <= date.today(), "[provenance] download_date is in the future")


# --- reading -----------------------------------------------------------------


def _transformer(crs: str) -> Transformer:
    return Transformer.from_crs("EPSG:4326", crs, always_xy=True)


def _detect_delimiter(header_line: str) -> str:
    tabs, commas = header_line.count("\t"), header_line.count(",")
    if tabs == commas == 0:
        raise OccurrenceLoadError("cannot detect delimiter: header has one column")
    return "\t" if tabs >= commas else ","


def read_records(path: Path, adapter: Adapter) -> tuple[list[str], list[list[str]]]:
    """Return (header, rows), rejecting files that are not a clean table."""
    if not path.is_file():
        raise OccurrenceLoadError(f"file not found: {path}")
    with open(path, "rb") as handle:
        start = handle.read(4)
    if start.startswith(b"PK"):
        raise OccurrenceLoadError(f"{path} is a zip archive: extract the table first")
    try:
        with open(path, encoding=adapter.encoding, newline="") as handle:
            first = handle.readline()
            if not first.strip():
                raise OccurrenceLoadError(f"{path} is empty or has a blank header")
            handle.seek(0)
            delimiter = (
                _detect_delimiter(first)
                if adapter.delimiter == "auto"
                else DELIMITERS[adapter.delimiter]
            )
            reader = csv.reader(
                handle,
                delimiter=delimiter,
                quoting=QUOTING[adapter.quoting],
                strict=adapter.quoting != "none",
            )
            header = [name.strip() for name in next(reader)]
            if len(header) == 1:
                raise OccurrenceLoadError(
                    f"{path} has a single column: is the delimiter setting right?"
                )
            rows = []
            for row in reader:
                if not row or row == [""]:
                    continue
                if len(row) != len(header):
                    raise OccurrenceLoadError(
                        f"{path} line {reader.line_num}: expected {len(header)} "
                        f"fields, found {len(row)}"
                    )
                rows.append(row)
    except UnicodeDecodeError as error:
        raise OccurrenceLoadError(
            f"{path} is not valid {adapter.encoding} text"
        ) from error
    except csv.Error as error:
        raise OccurrenceLoadError(f"{path} is malformed: {error}") from error

    duplicated = sorted(n for n, c in Counter(header).items() if c > 1)
    if duplicated:
        raise OccurrenceLoadError(f"{path} has duplicate columns {duplicated}")
    missing = [c for c in adapter.columns.values() if c and c not in header]
    if missing:
        raise OccurrenceLoadError(
            f"{path} lacks columns {missing} required by adapter {adapter.name!r}"
        )
    if not rows:
        raise OccurrenceLoadError(f"{path} has a header but no records")
    return header, rows


def parse_event_date(value: str, formats: tuple[str, ...] = ()) -> str | None:
    """ISO date, ISO datetime or same-day range, or a listed format; else None."""
    text = value.strip()
    if not text:
        return None
    parts = text.split("/")
    if len(parts) <= 2:
        try:
            days = {date.fromisoformat(part.strip()[:10]) for part in parts}
        except ValueError:
            days = set()
        if len(days) == 1:
            return days.pop().isoformat()
        if days:  # a range spanning several days has no single date
            return None
    for pattern in formats:
        try:
            return datetime.strptime(text, pattern).date().isoformat()
        except ValueError:
            continue
    return None


def _number(value: str) -> float | None:
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


# --- loading -----------------------------------------------------------------


def load_occurrences(
    config: OccurrenceConfig,
    path: Path | str | None = None,
    require_provenance: bool = True,
) -> tuple[pd.DataFrame, LoadReport]:
    """Read, validate and grid one occurrence file. Returns (records, report)."""
    if require_provenance:
        check_provenance(config.provenance)
    adapter = config.active_adapter
    path = Path(path) if path is not None else ROOT / config.file
    header, rows = read_records(path, adapter)
    report = LoadReport(file=str(path), adapter=adapter.name, rows_read=len(rows))

    position = {name: header.index(col) for name, col in adapter.columns.items() if col}

    def get(row: list[str], name: str) -> str:
        return row[position[name]].strip() if name in position else ""

    # Identical repeats are removed; the same ID with different content is an error.
    by_id: dict[str, list[str]] = {}
    unique_rows, blank_ids = [], 0
    for row in rows:
        record_id = get(row, "observation_id")
        if not record_id:
            blank_ids += 1
            continue
        if record_id in by_id:
            if by_id[record_id] != row:
                raise OccurrenceLoadError(
                    f"observation_id {record_id!r} appears with different content"
                )
            report.exact_duplicates_removed += 1
            continue
        by_id[record_id] = row
        unique_rows.append(row)

    dropped = Counter({"missing_observation_id": blank_ids})
    ranks = {r.casefold() for r in adapter.species_ranks}
    absent = {v.casefold() for v in adapter.absent_values}
    countries = {v.casefold() for v in adapter.country_values}
    records = []
    for row in unique_rows:
        if get(row, "occurrence_status").casefold() in absent - {""}:
            dropped["absent_record"] += 1
            continue
        if get(row, "taxon_rank").casefold() not in ranks:
            dropped["not_species_rank"] += 1
            continue
        if not get(row, "species_id"):
            dropped["missing_species_id"] += 1
            continue
        lat, lon = _number(get(row, "latitude")), _number(get(row, "longitude"))
        if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            dropped["invalid_coordinates"] += 1
            continue
        country = get(row, "country").casefold()
        in_box = (
            config.min_latitude <= lat <= config.max_latitude
            and config.min_longitude <= lon <= config.max_longitude
        )
        if not in_box or (country and countries and country not in countries):
            dropped["outside_uk"] += 1
            continue
        uncertainty_text = get(row, "coordinate_uncertainty")
        uncertainty = _number(uncertainty_text) if uncertainty_text else None
        if uncertainty_text and (uncertainty is None or uncertainty < 0):
            dropped["invalid_uncertainty"] += 1
            continue
        if uncertainty is None and not config.keep_missing_uncertainty:
            dropped["missing_uncertainty"] += 1
            continue
        if (
            uncertainty is not None
            and uncertainty > config.max_coordinate_uncertainty_m
        ):
            dropped["uncertainty_too_large"] += 1
            continue
        region = get(row, "region")
        records.append(
            {
                "observation_id": get(row, "observation_id"),
                "species_id": f"{adapter.name}:{get(row, 'species_id')}",
                "species_name": get(row, "species_name") or None,
                "region": next(
                    (r for r in REGIONS if r.casefold() == region.casefold()), None
                ),
                "observation_date": parse_event_date(
                    get(row, "event_date"), adapter.date_formats
                ),
                "source": adapter.name,
                "decimal_latitude": lat,
                "decimal_longitude": lon,
                "coordinate_uncertainty_m": uncertainty,
            }
        )

    frame = pd.DataFrame.from_records(records, columns=RECORD_COLUMNS)
    frame = _assign_grid(frame, config, dropped)
    for column in NEVER_INFERRED:
        frame[column] = pd.NA
    frame = frame[list(OUTPUT_COLUMNS)].reset_index(drop=True)
    for column in OUTPUT_COLUMNS:
        if column not in NUMERIC_COLUMNS:
            frame[column] = frame[column].astype("string")
    _check_species_identity(frame)

    report.dropped = {k: v for k, v in sorted(dropped.items()) if v}
    report.rows_kept = len(frame)
    report.dates_unparsed = int(frame["observation_date"].isna().sum())
    report.species = int(frame["species_id"].nunique())
    report.grid_cells = int(frame["sampling_site"].nunique())
    return frame, report


def grid_cell_id(easting: float, northing: float, size_m: int) -> str:
    """Name of the cell containing the point, by its south-west corner."""
    label = f"{size_m // 1000}km" if size_m % 1000 == 0 else f"{size_m}m"
    east = math.floor(easting / size_m) * size_m
    north = math.floor(northing / size_m) * size_m
    return f"{label}_E{east}_N{north}"


def _assign_grid(
    frame: pd.DataFrame, config: OccurrenceConfig, dropped: Counter
) -> pd.DataFrame:
    if frame.empty:
        frame["grid_easting"] = pd.Series(dtype=float)
        frame["grid_northing"] = pd.Series(dtype=float)
        frame["sampling_site"] = pd.Series(dtype="string")
        return frame
    easting, northing = _transformer(config.grid_crs).transform(
        frame["decimal_longitude"].to_numpy(), frame["decimal_latitude"].to_numpy()
    )
    ok = np.isfinite(easting) & np.isfinite(northing)
    dropped["projection_failed"] += int((~ok).sum())
    frame = frame.loc[ok].copy()
    frame["grid_easting"] = np.round(easting[ok], 1)
    frame["grid_northing"] = np.round(northing[ok], 1)
    frame["sampling_site"] = [
        grid_cell_id(e, n, config.cell_size_m)
        for e, n in zip(easting[ok], northing[ok], strict=True)
    ]
    return frame


def _check_species_identity(frame: pd.DataFrame) -> None:
    """One species_id, one name. Names differing only by case or spacing are
    spelling variants, not a conflict: data cleaning normalises them."""
    named = frame.dropna(subset=["species_name"])
    spelling = named["species_name"].str.split().str.join(" ").str.casefold()
    conflicts = spelling.groupby(named["species_id"]).nunique()
    conflicts = sorted(conflicts[conflicts > 1].index)
    if conflicts:
        raise OccurrenceLoadError(
            f"species_id with more than one species_name: {conflicts[:5]}"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    parser.add_argument("--file", type=Path, help="overrides [source] file")
    parser.add_argument("--adapter", help="overrides [source] adapter")
    args = parser.parse_args(argv)
    config = load_occurrence_config(args.config)
    if args.adapter:
        require(args.adapter in config.adapters, f"unknown adapter {args.adapter!r}")
        config = replace(config, adapter=args.adapter)

    frame, report = load_occurrences(config, args.file)
    out_dir = ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"occurrences_{config.adapter}"
    frame.to_csv(out_dir / f"{stem}.csv", index=False, lineterminator="\n")
    summary = {"report": asdict(report), "provenance": asdict(config.provenance)}
    (out_dir / f"{stem}_report.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary["report"], indent=2))


if __name__ == "__main__":
    main()
