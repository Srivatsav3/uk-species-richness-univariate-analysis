"""Load and validate the TOML project configuration."""

import tomllib
from dataclasses import dataclass, fields
from datetime import date
from pathlib import Path, PurePosixPath, PureWindowsPath

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "default.toml"


class ConfigError(ValueError):
    """The configuration file is missing, malformed or out of range."""


@dataclass(frozen=True)
class Paths:
    raw_dir: str
    processed_dir: str
    sample_file: str
    figures_dir: str
    reports_dir: str


@dataclass(frozen=True)
class Random:
    seed: int


@dataclass(frozen=True)
class Counts:
    sites: int
    species: int
    surveys: int
    observations: int


@dataclass(frozen=True)
class Thresholds:
    min_surveys_per_site: int
    min_effort_minutes: int
    max_effort_minutes: int
    start_date: date
    end_date: date


@dataclass(frozen=True)
class Confidence:
    level: float
    bootstrap_resamples: int


@dataclass(frozen=True)
class Defects:
    enabled: bool
    missing_species_name_rate: float
    duplicate_row_rate: float
    missing_effort_rate: float
    invalid_effort_rate: float
    conflicting_effort_rate: float


@dataclass(frozen=True)
class Config:
    paths: Paths
    random: Random
    counts: Counts
    thresholds: Thresholds
    confidence: Confidence
    defects: Defects


def _check_keys(table: dict, expected: set[str], where: str) -> None:
    missing = sorted(expected - table.keys())
    unknown = sorted(table.keys() - expected)
    if missing:
        raise ConfigError(f"{where}: missing keys {missing}")
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}")


def _build_section(cls: type, table: object, name: str):
    if not isinstance(table, dict):
        raise ConfigError(f"[{name}] must be a table")
    _check_keys(table, {f.name for f in fields(cls)}, f"[{name}]")
    values = {}
    for f in fields(cls):
        value = table[f.name]
        # Exact type match: bool is not an int, datetime is not a date.
        allowed = (int, float) if f.type is float else (f.type,)
        if type(value) not in allowed:
            raise ConfigError(
                f"[{name}] {f.name} must be {f.type.__name__}, "
                f"got {type(value).__name__}"
            )
        values[f.name] = float(value) if f.type is float else value
    return cls(**values)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _validate(config: Config) -> None:
    for f in fields(Paths):
        value = getattr(config.paths, f.name)
        parts = PureWindowsPath(value).parts
        _require(
            bool(parts)
            and not PureWindowsPath(value).anchor
            and not PurePosixPath(value).is_absolute()
            and ".." not in parts,
            f"[paths] {f.name} must be a relative path inside the repository",
        )
    _require(
        config.paths.sample_file.endswith(".csv"),
        "[paths] sample_file must be a .csv file",
    )

    _require(config.random.seed >= 0, "[random] seed must be >= 0")

    counts = config.counts
    for f in fields(Counts):
        _require(getattr(counts, f.name) > 0, f"[counts] {f.name} must be > 0")
    _require(counts.surveys >= counts.sites, "[counts] surveys must be >= sites")
    _require(
        counts.observations >= counts.surveys,
        "[counts] observations must be >= surveys",
    )

    limits = config.thresholds
    _require(
        limits.min_surveys_per_site > 0,
        "[thresholds] min_surveys_per_site must be > 0",
    )
    _require(
        counts.surveys >= counts.sites * limits.min_surveys_per_site,
        "[counts] surveys must be >= sites * min_surveys_per_site",
    )
    _require(
        0 < limits.min_effort_minutes < limits.max_effort_minutes,
        "[thresholds] need 0 < min_effort_minutes < max_effort_minutes",
    )
    _require(
        limits.start_date <= limits.end_date,
        "[thresholds] start_date must not be after end_date",
    )

    _require(
        0 < config.confidence.level < 1,
        "[confidence] level must be between 0 and 1 (exclusive)",
    )
    _require(
        config.confidence.bootstrap_resamples > 0,
        "[confidence] bootstrap_resamples must be > 0",
    )

    defects = config.defects
    for f in fields(Defects):
        if f.type is float:
            _require(
                0 <= getattr(defects, f.name) <= 1,
                f"[defects] {f.name} must be between 0 and 1",
            )
    _require(
        defects.missing_effort_rate
        + defects.invalid_effort_rate
        + defects.conflicting_effort_rate
        <= 1,
        "[defects] effort defect rates must sum to at most 1",
    )


def parse_config(data: dict) -> Config:
    """Build a validated Config from parsed TOML data."""
    _check_keys(data, {f.name for f in fields(Config)}, "config")
    config = Config(
        **{f.name: _build_section(f.type, data[f.name], f.name) for f in fields(Config)}
    )
    _validate(config)
    return config


def load_config(path: Path | str = DEFAULT_CONFIG) -> Config:
    """Read and validate a TOML configuration file."""
    try:
        with open(path, "rb") as handle:
            data = tomllib.load(handle)
    except FileNotFoundError as error:
        raise ConfigError(f"config file not found: {path}") from error
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"invalid TOML in {path}: {error}") from error
    return parse_config(data)
