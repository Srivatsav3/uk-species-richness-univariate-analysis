"""Tests for configuration loading and validation."""

import copy
import tomllib
from datetime import date

import pytest

from src.config import DEFAULT_CONFIG, ConfigError, load_config, parse_config


@pytest.fixture
def data():
    with open(DEFAULT_CONFIG, "rb") as handle:
        return copy.deepcopy(tomllib.load(handle))


def test_default_config_loads():
    config = load_config()
    assert config.paths.sample_file.endswith(".csv")
    assert 0 < config.confidence.level < 1
    assert config.thresholds.start_date <= config.thresholds.end_date


def test_integer_rate_is_accepted_as_float(data):
    data["defects"]["duplicate_row_rate"] = 0
    assert parse_config(data).defects.duplicate_row_rate == 0.0


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("paths", "raw_dir", ""),
        ("paths", "raw_dir", "/etc"),
        ("paths", "raw_dir", "C:/data"),
        ("paths", "raw_dir", "../outside"),
        ("paths", "sample_file", "data/sample/file.txt"),
        ("random", "seed", -1),
        ("random", "seed", True),
        ("random", "seed", "42"),
        ("counts", "sites", 0),
        ("counts", "surveys", 5),
        ("counts", "observations", 10),
        ("thresholds", "min_surveys_per_site", 0),
        ("thresholds", "min_surveys_per_site", 50),
        ("thresholds", "min_effort_minutes", 480),
        ("thresholds", "start_date", date(2030, 1, 1)),
        ("thresholds", "start_date", "2025-04-01"),
        ("confidence", "level", 0.0),
        ("confidence", "level", 95),
        ("confidence", "bootstrap_resamples", 0),
        ("defects", "enabled", 1),
        ("defects", "duplicate_row_rate", -0.1),
        ("defects", "missing_species_name_rate", 1.5),
        ("defects", "missing_effort_rate", 0.99),
    ],
)
def test_invalid_values_are_rejected(data, section, key, value):
    data[section][key] = value
    with pytest.raises(ConfigError):
        parse_config(data)


def test_missing_key_is_rejected(data):
    del data["random"]["seed"]
    with pytest.raises(ConfigError, match="missing keys"):
        parse_config(data)


def test_unknown_key_is_rejected(data):
    data["counts"]["sties"] = 3
    with pytest.raises(ConfigError, match="unknown keys"):
        parse_config(data)


def test_missing_section_is_rejected(data):
    del data["defects"]
    with pytest.raises(ConfigError, match="missing keys"):
        parse_config(data)


def test_section_must_be_a_table(data):
    data["random"] = 5
    with pytest.raises(ConfigError, match="must be a table"):
        parse_config(data)


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "absent.toml")


def test_malformed_toml(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text("[paths\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_config(path)
