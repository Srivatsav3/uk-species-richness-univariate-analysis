"""Tests for the synthetic sample and the schema documentation."""

import csv
from dataclasses import replace

from src.config import ROOT, load_config
from src.schema import FIELD_NAMES, FIELDS
from src.synthetic import generate_rows, write_csv


def _read(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_committed_sample_matches_config(tmp_path):
    config = load_config()
    fresh = tmp_path / "sample.csv"
    write_csv(generate_rows(config), fresh)
    assert _read(ROOT / config.paths.sample_file) == _read(fresh)


def test_clean_data_satisfies_schema():
    config = load_config()
    clean = replace(config, defects=replace(config.defects, enabled=False))
    rows = generate_rows(clean)

    assert len(rows) == config.counts.observations
    assert len({r["observation_id"] for r in rows}) == len(rows)
    assert len({r["sampling_site"] for r in rows}) == config.counts.sites
    assert len({r["survey_id"] for r in rows}) == config.counts.surveys
    assert all(r[f.name] != "" for r in rows for f in FIELDS)

    survey_facts = {
        (
            r["survey_id"],
            r["sampling_site"],
            r["observation_date"],
            r["survey_effort_minutes"],
        )
        for r in rows
    }
    assert len(survey_facts) == config.counts.surveys


def test_defects_are_injected():
    config = load_config()
    rows = generate_rows(config)
    ids = [r["observation_id"] for r in rows]
    efforts = [r["survey_effort_minutes"] for r in rows]

    assert len(ids) > len(set(ids))
    assert any(r["species_name"] == "" for r in rows)
    assert "" in efforts
    assert any(e != "" and e <= 0 for e in efforts)

    per_survey = {}
    for r in rows:
        per_survey.setdefault(r["survey_id"], set()).add(r["survey_effort_minutes"])
    assert any(len(values) > 1 for values in per_survey.values())


def test_data_dictionary_matches_schema():
    documented = _read(ROOT / "docs" / "data_dictionary.csv")
    assert tuple(d["field"] for d in documented) == FIELD_NAMES
    for entry, field in zip(documented, FIELDS, strict=True):
        assert entry["type"] == field.dtype
        assert entry["required"] == ("yes" if field.required else "no")
