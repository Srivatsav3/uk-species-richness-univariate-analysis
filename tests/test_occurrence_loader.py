"""Tests for the GBIF / NBN Atlas occurrence loader, using synthetic fixtures."""

import copy
import re
import subprocess
import tomllib
from dataclasses import replace
from datetime import date, timedelta

import pandas as pd
import pytest

from src.config import ROOT, ConfigError
from src.occurrence_loader import (
    DEFAULT_CONFIG,
    NEVER_INFERRED,
    OUTPUT_COLUMNS,
    OccurrenceLoadError,
    grid_cell_id,
    load_occurrence_config,
    load_occurrences,
    parse_event_date,
    parse_occurrence_config,
)

FIXTURES = ROOT / "tests" / "fixtures" / "occurrences"
GBIF_FILE = FIXTURES / "gbif_simple.csv"
NBN_FILE = FIXTURES / "nbn_atlas.csv"

PROVENANCE = {
    "source_name": "Synthetic test fixture",
    "source_url": "https://example.invalid/fixture",
    "download_date": "2026-01-01",
    "license": "CC0 1.0",
    "attribution": "Synthetic data, no attribution required",
    "scope": "Test records only",
}


@pytest.fixture
def raw_config():
    with open(DEFAULT_CONFIG, "rb") as handle:
        data = tomllib.load(handle)
    data["provenance"] = dict(PROVENANCE)
    return copy.deepcopy(data)


def make_config(raw, adapter="gbif", **filters):
    data = copy.deepcopy(raw)
    data["source"]["adapter"] = adapter
    data["filters"].update(filters)
    return parse_occurrence_config(data)


@pytest.fixture
def gbif(raw_config):
    return load_occurrences(make_config(raw_config), GBIF_FILE)


@pytest.fixture
def nbn(raw_config):
    return load_occurrences(make_config(raw_config, "nbn"), NBN_FILE)


# --- configuration ------------------------------------------------------------


def test_default_config_is_valid_but_provenance_is_blank():
    config = load_occurrence_config()
    assert config.adapter in config.adapters
    with pytest.raises(ConfigError, match="record these before loading"):
        load_occurrences(config, GBIF_FILE)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("source", "adapter"), "inaturalist"),
        (("grid", "cell_size_m"), 0),
        (("grid", "crs"), "EPSG:999999"),
        (("filters", "min_latitude"), 70.0),
        (("filters", "max_coordinate_uncertainty_m"), 0),
        (("adapters", "gbif", "delimiter"), ";"),
        (("adapters", "gbif", "quoting"), "all"),
        (("adapters", "gbif", "encoding"), "no-such-codec"),
        (("adapters", "gbif", "species_ranks"), []),
        (("adapters", "gbif", "columns", "species_id"), ""),
        (("adapters", "gbif", "columns", "region"), "species"),
    ],
)
def test_invalid_config_is_rejected(raw_config, path, value):
    table = raw_config
    for key in path[:-1]:
        table = table[key]
    table[path[-1]] = value
    with pytest.raises(ConfigError):
        parse_occurrence_config(raw_config)


def test_unknown_column_mapping_is_rejected(raw_config):
    raw_config["adapters"]["gbif"]["columns"]["habitat"] = "habitat"
    with pytest.raises(ConfigError, match="unknown keys"):
        parse_occurrence_config(raw_config)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("license", " ", "record these"),
        ("download_date", "01/02/2026", "YYYY-MM-DD"),
        ("download_date", (date.today() + timedelta(days=1)).isoformat(), "future"),
    ],
)
def test_provenance_is_required(raw_config, key, value, message):
    raw_config["provenance"][key] = value
    config = parse_occurrence_config(raw_config)
    with pytest.raises(ConfigError, match=message):
        load_occurrences(config, GBIF_FILE)
    load_occurrences(config, GBIF_FILE, require_provenance=False)


# --- GBIF adapter -------------------------------------------------------------


def test_gbif_filters_and_report(gbif):
    frame, report = gbif
    assert report.rows_read == 11
    assert report.exact_duplicates_removed == 1
    assert report.dropped == {
        "absent_record": 1,
        "invalid_coordinates": 1,
        "not_species_rank": 1,
        "outside_uk": 2,
        "uncertainty_too_large": 1,
    }
    assert list(frame["observation_id"]) == ["1001", "1002", "1008", "1011"]
    assert report.rows_kept == 4
    assert report.species == 3


def test_gbif_species_identity_and_rollup(gbif):
    frame, _ = gbif
    names = dict(zip(frame["observation_id"], frame["species_id"], strict=True))
    assert names["1001"] == names["1002"] == "gbif:9000001"  # subspecies rolled up
    assert frame.loc[frame["observation_id"] == "1008", "species_name"].item() == (
        "Synthetica beta"
    )


def test_gbif_dates_regions_and_missing_uncertainty(gbif):
    frame, report = gbif
    by_id = frame.set_index("observation_id")
    assert by_id.loc["1001", "observation_date"] == "2023-05-14"
    assert by_id.loc["1002", "observation_date"] == "2023-06-01"
    assert pd.isna(by_id.loc["1008", "observation_date"])  # month-long range
    assert report.dates_unparsed == 1
    assert by_id.loc["1011", "region"] == "Northern Ireland"
    assert pd.isna(by_id.loc["1008", "coordinate_uncertainty_m"])


def test_output_schema_never_invents_effort_or_habitat(gbif, nbn):
    for frame, _ in (gbif, nbn):
        assert tuple(frame.columns) == OUTPUT_COLUMNS
        for column in NEVER_INFERRED:
            assert frame[column].isna().all(), column


def test_grid_cells_are_consistent(gbif, raw_config):
    frame, report = gbif
    sites = dict(zip(frame["observation_id"], frame["sampling_site"], strict=True))
    assert sites["1001"] == sites["1002"]  # about 1 km apart
    assert report.grid_cells == 3
    pattern = re.compile(r"^10km_E-?\d+0000_N-?\d+0000$")
    assert all(pattern.match(site) for site in frame["sampling_site"])
    row = frame.iloc[0]
    assert 440_000 < row["grid_easting"] < 460_000  # near Oxford on the BNG
    assert 200_000 < row["grid_northing"] < 210_000


def test_cell_size_is_configurable(raw_config):
    raw_config["grid"]["cell_size_m"] = 1000
    frame, _ = load_occurrences(parse_occurrence_config(raw_config), GBIF_FILE)
    assert all(site.startswith("1km_E") for site in frame["sampling_site"])


def test_missing_uncertainty_can_be_excluded(raw_config):
    config = make_config(raw_config, keep_missing_uncertainty=False)
    frame, report = load_occurrences(config, GBIF_FILE)
    assert "1008" not in set(frame["observation_id"])
    assert report.dropped["missing_uncertainty"] == 1


def test_auto_delimiter_detects_tab(raw_config):
    raw_config["adapters"]["gbif"]["delimiter"] = "auto"
    frame, _ = load_occurrences(parse_occurrence_config(raw_config), GBIF_FILE)
    assert len(frame) == 4


# --- NBN adapter --------------------------------------------------------------


def test_nbn_quoted_csv_with_bom(nbn):
    frame, report = nbn
    assert list(frame["observation_id"]) == ["N1", "N2", "N6"]
    assert report.dropped == {"absent_record": 1, "not_species_rank": 1}
    by_id = frame.set_index("observation_id")
    assert by_id.loc["N1", "species_id"] == "nbn:SYNTVK0000000001"
    assert by_id.loc["N1", "observation_date"] == "2023-05-14"  # dd/mm/yyyy
    assert pd.isna(by_id.loc["N6", "observation_date"])  # year only
    assert by_id.loc["N2", "region"] == "Scotland"


def test_sources_do_not_share_species_ids(gbif, nbn):
    assert not set(gbif[0]["species_id"]) & set(nbn[0]["species_id"])


# --- malformed files ----------------------------------------------------------


def _write(tmp_path, text, name="file.csv", encoding="utf-8"):
    path = tmp_path / name
    path.write_bytes(text.encode(encoding) if isinstance(text, str) else text)
    return path


def _gbif_text(edit=None):
    lines = GBIF_FILE.read_text(encoding="utf-8").splitlines()
    if edit:
        lines = edit(lines)
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "empty"),
        ("\n\n", "empty"),
        (b"PK\x03\x04rest-of-zip", "zip archive"),
        (b"gbifID\tspecies\n\xff\xfe\x00bad", "not valid utf-8"),
        (_gbif_text(lambda lines: lines[:1]), "no records"),
        (_gbif_text(lambda lines: [*lines, "1099\tshort"]), "expected 14 fields"),
        (
            _gbif_text(
                lambda lines: [lines[0].replace("speciesKey", "taxonKey")] + lines[1:]
            ),
            "lacks columns",
        ),
        (
            _gbif_text(
                lambda lines: [lines[0].replace("license", "species")] + lines[1:]
            ),
            "duplicate columns",
        ),
        (
            _gbif_text(lambda lines: [row.replace("\t", ";") for row in lines]),
            "single column",
        ),
    ],
)
def test_malformed_files_are_rejected(raw_config, tmp_path, content, message):
    config = make_config(raw_config)
    with pytest.raises(OccurrenceLoadError, match=message):
        load_occurrences(config, _write(tmp_path, content))


def test_missing_file_is_rejected(raw_config, tmp_path):
    with pytest.raises(OccurrenceLoadError, match="not found"):
        load_occurrences(make_config(raw_config), tmp_path / "absent.csv")


def test_conflicting_duplicate_ids_are_rejected(raw_config, tmp_path):
    def edit(lines):
        return [*lines, lines[1].replace("2023-05-14", "2023-05-15")]

    with pytest.raises(OccurrenceLoadError, match="different content"):
        load_occurrences(make_config(raw_config), _write(tmp_path, _gbif_text(edit)))


def test_blank_ids_are_dropped(raw_config, tmp_path):
    def edit(lines):
        return [*lines, "\t" + lines[1].split("\t", 1)[1]]

    _, report = load_occurrences(
        make_config(raw_config), _write(tmp_path, _gbif_text(edit))
    )
    assert report.dropped["missing_observation_id"] == 1


def test_species_identity_conflict_is_rejected(raw_config, tmp_path):
    def edit(lines):
        clash = (
            lines[1]
            .replace("1001", "1099")
            .replace("\tSynthetica alpha\t", "\tSynthetica omega\t", 1)
        )
        return [*lines, clash]

    with pytest.raises(OccurrenceLoadError, match="more than one species_name"):
        load_occurrences(make_config(raw_config), _write(tmp_path, _gbif_text(edit)))


def test_wrong_adapter_for_file_is_rejected(raw_config):
    with pytest.raises(OccurrenceLoadError, match="lacks columns|single column"):
        load_occurrences(make_config(raw_config, "nbn"), GBIF_FILE)


# --- helpers ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "formats", "expected"),
    [
        ("2023-05-14", (), "2023-05-14"),
        (" 2023-05-14T23:59:59Z ", (), "2023-05-14"),
        ("2023-05-14/2023-05-14", (), "2023-05-14"),
        ("2023-05-01/2023-05-31", (), None),
        ("2023-05", (), None),
        ("2023-02-30", (), None),
        ("14/05/2023", (), None),
        ("14/05/2023", ("%d/%m/%Y",), "2023-05-14"),
        ("", ("%d/%m/%Y",), None),
    ],
)
def test_parse_event_date(value, formats, expected):
    assert parse_event_date(value, formats) == expected


@pytest.mark.parametrize(
    ("easting", "northing", "size", "expected"),
    [
        (451_234.5, 206_789.0, 10_000, "10km_E450000_N200000"),
        (451_234.5, 206_789.0, 1_000, "1km_E451000_N206000"),
        (-1.0, 5.0, 10_000, "10km_E-10000_N0"),
        (12_345.0, 67_890.0, 2_500, "2500m_E10000_N67500"),
    ],
)
def test_grid_cell_id(easting, northing, size, expected):
    assert grid_cell_id(easting, northing, size) == expected


def test_raw_occurrence_files_are_ignored_by_git():
    result = subprocess.run(
        ["git", "check-ignore", "-q", "data/raw/gbif_occurrences.csv"],
        cwd=ROOT,
        check=False,
    )
    assert result.returncode == 0


def test_replace_keeps_config_frozen(raw_config):
    config = make_config(raw_config)
    assert replace(config, adapter="nbn").active_adapter.name == "nbn"


# --- more error paths and the command line --------------------------------------


def test_config_file_errors(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_occurrence_config(tmp_path / "absent.toml")
    bad = tmp_path / "bad.toml"
    bad.write_text("[source\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_occurrence_config(bad)


def test_auto_delimiter_needs_more_than_one_column(raw_config, tmp_path):
    raw_config["adapters"]["gbif"]["delimiter"] = "auto"
    path = _write(tmp_path, "onlyonecolumn\nvalue\n")
    with pytest.raises(OccurrenceLoadError, match="cannot detect delimiter"):
        load_occurrences(parse_occurrence_config(raw_config), path)


def test_blank_lines_are_skipped(raw_config, tmp_path):
    lines = GBIF_FILE.read_text(encoding="utf-8").splitlines()
    text = "\n".join([lines[0], "", *lines[1:]]) + "\n\n"
    frame, _ = load_occurrences(make_config(raw_config), _write(tmp_path, text))
    assert len(frame) == 4


def test_bad_quoting_is_reported_as_malformed(raw_config, tmp_path):
    text = NBN_FILE.read_text(encoding="utf-8-sig").replace('"N1"', '"N1"x', 1)
    path = _write(tmp_path, text, encoding="utf-8-sig")
    with pytest.raises(OccurrenceLoadError, match="malformed"):
        load_occurrences(make_config(raw_config, "nbn"), path)


def test_blank_species_key_and_bad_uncertainty_are_dropped(raw_config, tmp_path):
    def edit(lines):
        rows = [line.split("\t") for line in lines]
        columns = rows[0]
        keyed, bad, negative = (list(rows[1]) for _ in range(3))
        keyed[0], bad[0], negative[0] = "2001", "2002", "2003"
        keyed[columns.index("speciesKey")] = ""
        bad[columns.index("coordinateUncertaintyInMeters")] = "abc"
        negative[columns.index("coordinateUncertaintyInMeters")] = "-5"
        return ["\t".join(r) for r in (*rows, keyed, bad, negative)]

    _, report = load_occurrences(
        make_config(raw_config), _write(tmp_path, _gbif_text(edit))
    )
    assert report.dropped["missing_species_id"] == 1
    assert report.dropped["invalid_uncertainty"] == 2


def test_file_with_only_dropped_records_gives_an_empty_table(raw_config, tmp_path):
    lines = GBIF_FILE.read_text(encoding="utf-8").splitlines()
    absent = [lines[0], *[line for line in lines[1:] if "ABSENT" in line]]
    frame, report = load_occurrences(
        make_config(raw_config), _write(tmp_path, "\n".join(absent) + "\n")
    )
    assert frame.empty and tuple(frame.columns) == OUTPUT_COLUMNS
    assert report.rows_kept == 0 and report.grid_cells == 0


def _config_file(tmp_path):
    text = DEFAULT_CONFIG.read_text(encoding="utf-8")
    for key in ("source_name", "source_url", "license", "attribution", "scope"):
        text = re.sub(rf'^{key} = ""', f'{key} = "fixture"', text, flags=re.M)
    text = re.sub(
        r'^download_date = ""', 'download_date = "2026-01-01"', text, flags=re.M
    )
    path = tmp_path / "occurrence.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_cli_writes_processed_table_and_report(tmp_path, monkeypatch, capsys):
    import json

    from src import occurrence_loader

    monkeypatch.setattr(occurrence_loader, "ROOT", tmp_path)
    occurrence_loader.main(
        ["--config", str(_config_file(tmp_path)), "--file", str(GBIF_FILE)]
    )
    out = tmp_path / "data" / "processed"
    table = pd.read_csv(out / "occurrences_gbif.csv", dtype=str)
    assert len(table) == 4
    report = json.loads(
        (out / "occurrences_gbif_report.json").read_text(encoding="utf-8")
    )
    assert report["report"]["rows_kept"] == 4
    assert report["provenance"]["license"] == "fixture"
    assert '"rows_kept": 4' in capsys.readouterr().out


def test_cli_adapter_override(tmp_path, monkeypatch):
    from src import occurrence_loader

    monkeypatch.setattr(occurrence_loader, "ROOT", tmp_path)
    config = str(_config_file(tmp_path))
    occurrence_loader.main(
        ["--config", config, "--adapter", "nbn", "--file", str(NBN_FILE)]
    )
    assert (tmp_path / "data" / "processed" / "occurrences_nbn.csv").is_file()
    with pytest.raises(ConfigError, match="unknown adapter"):
        occurrence_loader.main(["--config", config, "--adapter", "inaturalist"])
