"""Tests for the large synthetic dataset generator."""

import copy
import os
import subprocess
import sys
import tomllib
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import date

import pytest

from src.config import ROOT, ConfigError
from src.data_generator import (
    BASELINE_FILE,
    DEFAULT_CONFIG,
    DEFECTIVE_FILE,
    HABITATS,
    MANIFEST_FILE,
    METADATA_FILE,
    generate_baseline,
    inject_defects,
    load_generator_config,
    main,
    parse_generator_config,
)

OUTPUT_FILES = (BASELINE_FILE, DEFECTIVE_FILE, MANIFEST_FILE, METADATA_FILE)


@pytest.fixture(scope="module")
def config():
    return load_generator_config()


@pytest.fixture(scope="module")
def baseline(config):
    return generate_baseline(config)


@pytest.fixture(scope="module")
def injected(baseline, config):
    return inject_defects(baseline, config)


def _distinct(rows, key, *values):
    seen = defaultdict(set)
    for row in rows:
        seen[row[key]].add(tuple(row[v] for v in values))
    return seen


def test_scale(baseline):
    assert len(baseline) >= 10_000
    assert len({r["sampling_site"] for r in baseline}) >= 100
    assert {r["habitat_type"] for r in baseline} == set(HABITATS)
    assert len(HABITATS) == 5


@pytest.mark.parametrize(
    ("key", "values"),
    [
        ("species_id", ("species_name",)),
        ("sampling_site", ("region", "habitat_type")),
        (
            "survey_id",
            ("sampling_site", "observation_date", "survey_effort_minutes"),
        ),
        ("observation_id", ("survey_id", "species_id")),
    ],
)
def test_metadata_is_consistent(baseline, key, values):
    assert all(len(v) == 1 for v in _distinct(baseline, key, *values).values())


def test_baseline_is_clean(baseline, config):
    assert all(
        value and value == value.strip() for r in baseline for value in r.values()
    )
    assert len({r["observation_id"] for r in baseline}) == len(baseline)
    for row in baseline:
        when = date.fromisoformat(row["observation_date"])
        assert config.dataset.start_date <= when <= config.dataset.end_date


def test_effort_is_comparable(baseline, config):
    effort = {
        r["survey_id"]: (r["sampling_site"], int(r["survey_effort_minutes"]))
        for r in baseline
    }
    assert all(54 <= minutes <= 66 for _, minutes in effort.values())
    surveys = Counter(site for site, _ in effort.values())
    assert set(surveys.values()) == {config.dataset.surveys_per_site}
    totals = Counter()
    for site, minutes in effort.values():
        totals[site] += minutes
    assert max(totals.values()) / min(totals.values()) < 1.25


def test_same_seed_same_data_and_new_seed_differs(config, baseline, injected):
    assert generate_baseline(config) == baseline
    assert inject_defects(baseline, config) == injected
    other = replace(config, dataset=replace(config.dataset, seed=1))
    assert generate_baseline(other) != baseline


def test_injection_preserves_baseline(baseline, config):
    before = copy.deepcopy(baseline)
    inject_defects(baseline, config)
    assert baseline == before


def test_manifest_restores_baseline(baseline, injected):
    defective, manifest = injected
    restored = [dict(row) for row in defective]
    duplicates = [e for e in manifest if e["defect_type"] == "duplicate_row"]
    for entry in manifest:
        if entry in duplicates:
            continue
        row = restored[int(entry["row_number"]) - 1]
        assert row[entry["field"]] == entry["injected_value"]
        assert entry["injected_value"] != entry["original_value"]
        row[entry["field"]] = entry["original_value"]
    for entry in duplicates:
        copy_row = defective[int(entry["row_number"]) - 1]
        assert copy_row == defective[int(entry["source_row_number"]) - 1]
    assert restored[: len(baseline)] == baseline
    assert len(restored) == len(baseline) + len(duplicates)


def test_every_defect_type_is_injected(baseline, injected, config):
    defective, manifest = injected
    counts = Counter(e["defect_type"] for e in manifest)
    rates, total = config.defects, len(baseline)
    assert counts["missing_value"] == round(rates.missing_value_rate * total)
    assert counts["duplicate_row"] == round(rates.duplicate_row_rate * total)
    assert counts["bad_date"] == round(rates.bad_date_rate * total)
    assert counts["formatting"] == round(rates.formatting_rate * total)
    assert counts["conflicting_observation_id"] == round(
        rates.conflicting_observation_id_rate * total
    )
    assert counts["conflicting_species_id"] == round(
        rates.conflicting_species_id_rate * total
    )
    assert counts["negative_effort"] > 0
    assert any(r["survey_effort_minutes"].startswith("-") for r in defective)
    species = _distinct(defective, "species_id", "species_name")
    assert any(len(names) > 1 for names in species.values())


def test_zero_rates_leave_data_unchanged(baseline, config):
    zero = replace(config.defects, **dict.fromkeys(vars(config.defects), 0.0))
    defective, manifest = inject_defects(baseline, replace(config, defects=zero))
    assert defective == baseline
    assert manifest == []


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("dataset", "observations", 10),
        ("dataset", "sites", 0),
        ("effort", "tolerance", 1.0),
        ("defects", "bad_date_rate", -0.1),
        ("defects", "missing_value_rate", 0.9),
    ],
)
def test_invalid_config_is_rejected(section, key, value):
    with open(DEFAULT_CONFIG, "rb") as handle:
        data = tomllib.load(handle)
    data[section][key] = value
    with pytest.raises(ConfigError):
        parse_generator_config(data)


def test_missing_config_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_generator_config(tmp_path / "absent.toml")


def test_files_are_byte_identical_across_processes(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    main(["--output-dir", str(first)])
    subprocess.run(
        [sys.executable, "-m", "src.data_generator", "--output-dir", str(second)],
        cwd=ROOT,
        env={**os.environ, "PYTHONHASHSEED": "123"},
        check=True,
        capture_output=True,
    )
    for name in OUTPUT_FILES:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name
