"""Flag unusual site values with the IQR rule and Z-scores. Nothing is removed.

Detection only marks sites for review. It never changes or drops a row of the
input, and the flagged-site table says "review" and not "remove". Whether a
flagged site is a mistake or a real, unusual place is a judgement that needs
information outside the numbers (see docs/data_definitions.txt, OUTLIER
DETECTION).

Run with: python -m src.outlier_detection [--iqr-multiplier 1.5] [--z-threshold 3]
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis import DEFAULT_OUTPUT as ANALYSIS_DIR
from src.analysis import RICHNESS_FILE
from src.config import ROOT
from src.statistics import DEFAULT_COLUMN, QUARTILE_METHOD, SMALL_SAMPLE

DEFAULT_OUTPUT = ROOT / "outputs" / "reports" / "outliers"
FLAGGED_FILE = "flagged_sites.csv"
SUMMARY_FILE = "outlier_summary.json"
IQR_MULTIPLIER = 1.5  # Tukey's fences; 3.0 is the usual "far out" rule
Z_THRESHOLD = 3.0
MIN_VALUES = 4  # fewer values cannot say what is unusual
CARRIED = (
    "region",
    "habitat_type",
    "n_observations",
    "n_surveys",
    "total_effort_minutes",
    "effort_status",
)
FLAG_COLUMNS = (
    "sampling_site",
    "value",
    "direction",
    "flagged_by",
    "iqr_flag",
    "z_flag",
    "z_score",
    "iqr_lower",
    "iqr_upper",
    "z_lower",
    "z_upper",
    "review",
)
REVIEW_TEXT = "review: not removed; unusual is not the same as wrong"


@dataclass(frozen=True)
class OutlierConfig:
    iqr_multiplier: float = IQR_MULTIPLIER
    z_threshold: float = Z_THRESHOLD

    def __post_init__(self):
        for name in ("iqr_multiplier", "z_threshold"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be a positive number, got {value}")


@dataclass(frozen=True)
class Boundaries:
    """Cut-offs; None where undefined."""

    q1: float | None
    q3: float | None
    iqr: float | None
    iqr_lower: float | None
    iqr_upper: float | None
    mean: float | None
    std_dev: float | None
    z_lower: float | None
    z_upper: float | None


@dataclass(frozen=True)
class OutlierResult:
    table: pd.DataFrame  # every site with a value, with both flags
    flagged: pd.DataFrame  # sites flagged by either method
    boundaries: Boundaries
    config: OutlierConfig
    n: int
    n_missing: int
    notes: tuple[str, ...]


def _numeric(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    numbers = pd.to_numeric(text.where(text.notna() & (text != "")))
    if not np.isfinite(numbers.dropna()).all():
        raise ValueError("values must be finite")
    return numbers.astype(float)


def find_outliers(
    frame: pd.DataFrame,
    column: str = DEFAULT_COLUMN,
    config: OutlierConfig | None = None,
) -> OutlierResult:
    """Flag values outside the IQR fences or beyond the Z-score threshold.

    IQR rule: below q1 - k*IQR or above q3 + k*IQR (k = iqr_multiplier, quartiles
    by statistics.QUARTILE_METHOD). Z-score: |value - mean| / SD above z_threshold,
    with the sample SD (n - 1). The input frame is never modified.
    """
    config = config or OutlierConfig()
    if column not in frame.columns or "sampling_site" not in frame.columns:
        raise ValueError(f"frame needs sampling_site and {column!r} columns")
    if frame["sampling_site"].duplicated().any():
        raise ValueError("one row per sampling_site is required")

    values = _numeric(frame[column])
    keep = values.notna()
    n, n_missing = int(keep.sum()), int((~keep).sum())
    sites = frame.loc[keep].copy()
    x = values[keep]
    notes: list[str] = []
    if n_missing:
        notes.append(f"{n_missing} site(s) without a value were not assessed")

    empty = Boundaries(*([None] * 9))
    iqr_flag = pd.Series(False, index=x.index)
    z_flag = pd.Series(False, index=x.index)
    z_score = pd.Series(np.nan, index=x.index)
    bounds = empty

    if n < MIN_VALUES:
        notes.append(
            f"only {n} value(s): at least {MIN_VALUES} are needed, nothing flagged"
        )
    else:
        q1, q3 = (
            float(q) for q in np.quantile(x, [0.25, 0.75], method=QUARTILE_METHOD)
        )
        iqr = q3 - q1
        lower = q1 - config.iqr_multiplier * iqr
        upper = q3 + config.iqr_multiplier * iqr
        iqr_flag = (x < lower) | (x > upper)
        mean = float(x.mean())
        sd = 0.0 if x.eq(x.iloc[0]).all() else float(x.std(ddof=1))  # exact
        z_lower = z_upper = None
        if sd == 0:
            notes.append(
                "zero standard deviation (all values equal): Z-scores are "
                "undefined, no Z-score flags"
            )
        else:
            z_score = (x - mean) / sd
            z_flag = z_score.abs() > config.z_threshold
            z_lower = mean - config.z_threshold * sd
            z_upper = mean + config.z_threshold * sd
            reachable = (n - 1) / math.sqrt(n)  # largest possible |z| for n values
            if config.z_threshold >= reachable:
                notes.append(
                    f"with n = {n} no |Z| can exceed {reachable:.2f}, so a threshold "
                    f"of {config.z_threshold:g} cannot flag anything"
                )
        if iqr == 0 and sd != 0:
            notes.append(
                "IQR is zero (the middle half of values are equal): the fences "
                "collapse onto the quartiles and any different value is flagged"
            )
        bounds = Boundaries(q1, q3, iqr, lower, upper, mean, sd, z_lower, z_upper)
        if n < SMALL_SAMPLE:
            notes.append(f"small sample (n < {SMALL_SAMPLE}): both rules are unstable")

    table = _build_table(sites, x, iqr_flag, z_flag, z_score, bounds)
    flagged = table[table["flagged_by"] != ""].reset_index(drop=True)
    return OutlierResult(table, flagged, bounds, config, n, n_missing, tuple(notes))


def _build_table(sites, x, iqr_flag, z_flag, z_score, bounds) -> pd.DataFrame:
    out = pd.DataFrame({"sampling_site": sites["sampling_site"], "value": x})
    median = x.median() if len(x) else float("nan")
    out["direction"] = np.where(
        iqr_flag | z_flag, np.where(x >= median, "high", "low"), ""
    )
    out["flagged_by"] = np.select(
        [iqr_flag & z_flag, iqr_flag, z_flag], ["both", "iqr", "zscore"], ""
    )
    out["iqr_flag"], out["z_flag"] = iqr_flag, z_flag
    out["z_score"] = z_score
    for name in ("iqr_lower", "iqr_upper", "z_lower", "z_upper"):
        out[name] = getattr(bounds, name)
    out["review"] = np.where(out["flagged_by"] != "", REVIEW_TEXT, "")
    for column in CARRIED:
        if column in sites.columns:
            out[column] = sites[column]
    return out.reset_index(drop=True)


def summarise(result: OutlierResult, column: str) -> dict:
    flagged = result.flagged
    return {
        "column": column,
        "unit": "site",
        "config": asdict(result.config),
        "quartile_method": QUARTILE_METHOD,
        "n_assessed": result.n,
        "n_missing": result.n_missing,
        "boundaries": asdict(result.boundaries),
        "n_flagged": len(flagged),
        "n_flagged_iqr": int(result.table["iqr_flag"].sum()),
        "n_flagged_zscore": int(result.table["z_flag"].sum()),
        "n_flagged_both": int((flagged["flagged_by"] == "both").sum()),
        "n_removed": 0,
        "flagged_sites": flagged["sampling_site"].tolist(),
        "notes": list(result.notes),
    }


def export_outliers(
    result: OutlierResult, column: str, output_dir: Path
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    flagged_path = output_dir / FLAGGED_FILE
    extra = [c for c in CARRIED if c in result.flagged.columns]
    result.flagged[[*FLAG_COLUMNS, *extra]].to_csv(
        flagged_path, index=False, lineterminator="\n"
    )
    summary_path = output_dir / SUMMARY_FILE
    summary_path.write_text(
        json.dumps(summarise(result, column), indent=2) + "\n", encoding="utf-8"
    )
    return flagged_path, summary_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=ANALYSIS_DIR / RICHNESS_FILE)
    parser.add_argument("--column", default=DEFAULT_COLUMN)
    parser.add_argument("--iqr-multiplier", type=float, default=IQR_MULTIPLIER)
    parser.add_argument("--z-threshold", type=float, default=Z_THRESHOLD)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if not args.input.is_file():
        raise SystemExit(f"not found: {args.input}\nRun: python -m src.analysis")
    try:
        frame = pd.read_csv(args.input, dtype=str, keep_default_na=False)
        config = OutlierConfig(args.iqr_multiplier, args.z_threshold)
        result = find_outliers(frame, args.column, config)
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error
    flagged_path, _ = export_outliers(result, args.column, args.output_dir)
    print(json.dumps(summarise(result, args.column), indent=2))
    print(f"\nWrote {flagged_path} (flagged for review, none removed)")


if __name__ == "__main__":
    main()
