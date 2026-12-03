"""Observation record schema. One row is one observation of one species.

The human-readable version, including the definitions of site-level richness
and unique-survey effort, is in docs/data_dictionary.csv and
docs/data_definitions.txt.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Field:
    name: str
    dtype: str  # "string", "date" (ISO 8601) or "integer"
    required: bool


FIELDS: tuple[Field, ...] = (
    Field("observation_id", "string", True),
    Field("species_id", "string", True),
    Field("species_name", "string", False),
    Field("sampling_site", "string", True),
    Field("region", "string", True),
    Field("habitat_type", "string", False),
    Field("observation_date", "date", True),
    Field("survey_id", "string", True),
    Field("survey_effort_minutes", "integer", False),
)

FIELD_NAMES: tuple[str, ...] = tuple(f.name for f in FIELDS)

REGIONS: tuple[str, ...] = ("England", "Northern Ireland", "Scotland", "Wales")

HABITAT_TYPES: tuple[str, ...] = (
    "coastal",
    "farmland",
    "grassland",
    "heathland",
    "urban",
    "wetland",
    "woodland",
)
