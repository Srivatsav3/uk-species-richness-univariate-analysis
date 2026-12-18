"""Univariate statistics of a site-level variable (default: species richness).

Sample size, mean, median, all modes, minimum, maximum, range, sample variance
and SD, quartiles, IQR, coefficient of variation, skewness, excess kurtosis,
the Shapiro-Wilk test, standard error and a t-based confidence interval for the
mean, with an optional seeded site bootstrap.
One value per site is assumed. What the interval does and does not mean is set
out in docs/data_definitions.txt (UNIVARIATE STATISTICS).

Run with: python -m src.statistics [--bootstrap]
(As a module only: this file shares its name with a standard-library module.)
"""

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.analysis import DEFAULT_OUTPUT as ANALYSIS_DIR
from src.analysis import RICHNESS_FILE
from src.config import ROOT, load_config

DEFAULT_OUTPUT = ROOT / "outputs" / "reports" / "statistics"
DEFAULT_COLUMN = "species_richness"
SMALL_SAMPLE = 30  # below this the t interval leans heavily on near-normality
# Hyndman and Fan type 7: the quantile p sits at position (n - 1) * p in the
# sorted values, interpolating linearly. Same as numpy and R defaults and
# Excel QUARTILE.INC.
QUARTILE_METHOD = "linear"
SHAPIRO_MIN, SHAPIRO_MAX = 3, 5000  # sizes for which the test is valid
ZERO_MEAN_TOLERANCE = 1e-12  # relative to the largest magnitude in the sample


@dataclass(frozen=True)
class Description:
    """None means the statistic is not defined for this sample."""

    n: int
    n_missing: int
    mean: float | None
    median: float | None
    modes: tuple[float, ...]
    mode_count: int
    minimum: float | None
    maximum: float | None
    value_range: float | None
    q1: float | None
    q3: float | None
    iqr: float | None
    quartile_method: str
    variance: float | None
    std_dev: float | None
    coefficient_of_variation: float | None  # percent: SD / mean x 100
    skewness: float | None  # adjusted Fisher-Pearson G1, needs n >= 3
    excess_kurtosis: float | None  # adjusted G2 (normal = 0), needs n >= 4
    shapiro_w: float | None  # needs 3 <= n <= 5000 and varying values
    shapiro_p: float | None  # tests H0: values come from a normal distribution
    standard_error: float | None
    confidence_level: float
    ci_low: float | None
    ci_high: float | None
    notes: tuple[str, ...]


@dataclass(frozen=True)
class Bootstrap:
    confidence_level: float
    resamples: int
    seed: int
    standard_error: float | None
    ci_low: float | None
    ci_high: float | None


def _check_level(level: float) -> None:
    if not 0 < level < 1:
        raise ValueError(f"confidence level must be between 0 and 1, got {level}")


def clean_values(values) -> tuple[np.ndarray, int]:
    """Finite numbers and the count of missing entries (None, NaN, NA, blank).

    Text that is not a number, and infinity, are errors rather than missing.
    """
    series = pd.Series(list(values), dtype=object)
    missing = series.isna() | series.map(lambda v: isinstance(v, str) and not v.strip())
    numbers = pd.to_numeric(series[~missing]).to_numpy(dtype=float)
    if not np.isfinite(numbers).all():
        raise ValueError("values must be finite")
    return numbers, int(missing.sum())


def modes_of(values: np.ndarray) -> tuple[tuple[float, ...], int]:
    """Every value with the highest frequency, ascending, and that frequency.

    No mode is reported when two or more values each occur only once.
    """
    if len(values) == 0:
        return (), 0
    counts = Counter(values.tolist())
    top = max(counts.values())
    if top == 1 and len(values) > 1:
        return (), 1
    return tuple(sorted(v for v, c in counts.items() if c == top)), top


def shape_statistics(data: np.ndarray) -> tuple[dict, list[str]]:
    """Skewness, excess kurtosis and Shapiro-Wilk W and p, with reasons if undefined.

    skewness is the adjusted Fisher-Pearson G1 and excess_kurtosis the adjusted
    G2 (the sample versions used by Excel and SPSS; scipy bias=False). All are
    undefined for constant data. Shapiro-Wilk needs 3 to 5000 values: above that
    scipy's p-value is not reliable.
    """
    out = {
        "skewness": None,
        "excess_kurtosis": None,
        "shapiro_w": None,
        "shapiro_p": None,
    }
    n = len(data)
    if n < 3:
        return out, [
            "fewer than 3 values: skewness, kurtosis and Shapiro-Wilk undefined"
        ]
    if bool(np.all(data == data[0])):
        return out, ["constant sample: skewness, kurtosis and Shapiro-Wilk undefined"]
    notes = []
    out["skewness"] = float(stats.skew(data, bias=False))
    if n >= 4:
        out["excess_kurtosis"] = float(stats.kurtosis(data, fisher=True, bias=False))
    else:
        notes.append("fewer than 4 values: excess kurtosis undefined")
    if n <= SHAPIRO_MAX:
        result = stats.shapiro(data)
        out["shapiro_w"], out["shapiro_p"] = float(result.statistic), float(
            result.pvalue
        )
    else:
        notes.append(f"more than {SHAPIRO_MAX} values: Shapiro-Wilk not computed")
    return out, notes


def describe(values, level: float = 0.95) -> Description:
    """Summary statistics and a two-sided Student t interval for the mean.

    range = maximum - minimum; variance and SD use the n - 1 denominator;
    iqr = q3 - q1 with QUARTILE_METHOD quartiles (q2 is the median);
    coefficient_of_variation = SD / mean x 100. Quartiles, IQR, variance, SD and
    CV need two values; CV is also undefined when the mean is zero.
    standard_error = sample SD (n - 1 denominator) / sqrt(n);
    interval = mean +/- t(1 - (1 - level) / 2, n - 1) * standard_error.
    """
    _check_level(level)
    data, n_missing = clean_values(values)
    n = len(data)
    modes, mode_count = modes_of(data)
    mean = median = sd = se = low = high = None
    minimum = maximum = value_range = q1 = q3 = iqr = variance = cv = None
    notes = []
    shape, shape_notes = shape_statistics(data)
    if n == 0:
        notes.append("empty sample: no statistics")
    else:
        mean = float(np.mean(data))
        median = float(np.median(data))
        minimum, maximum = float(data.min()), float(data.max())
        value_range = maximum - minimum
        if mode_count == 1 and n > 1:
            notes.append("no mode: every value occurs once")
    if n >= 2:
        notes.extend(shape_notes)
    if n == 1:
        notes.append(
            "one value: quartiles, variance, SD, CV, shape statistics, standard "
            "error and interval are undefined"
        )
    if n >= 2:
        constant = bool(np.all(data == data[0]))
        q1, q3 = (
            float(q) for q in np.quantile(data, [0.25, 0.75], method=QUARTILE_METHOD)
        )
        iqr = q3 - q1
        variance = 0.0 if constant else float(np.var(data, ddof=1))
        sd = math.sqrt(variance)
        if abs(mean) <= ZERO_MEAN_TOLERANCE * float(np.abs(data).max()):
            notes.append("mean is zero: coefficient of variation is undefined")
        else:
            cv = sd / mean * 100
            if data.min() < 0:
                notes.append(
                    "negative values: the coefficient of variation is only "
                    "meaningful for non-negative ratio-scale data"
                )
        se = sd / math.sqrt(n)
        critical = float(stats.t.ppf((1 + level) / 2, n - 1))
        low, high = mean - critical * se, mean + critical * se
        if constant:
            notes.append(
                "constant sample: zero-width interval reflects no observed "
                "variation, not certainty"
            )
        if n < SMALL_SAMPLE:
            notes.append(
                f"small sample (n < {SMALL_SAMPLE}): the t interval assumes "
                "roughly normal values"
            )
    return Description(
        n=n,
        n_missing=n_missing,
        mean=mean,
        median=median,
        modes=modes,
        mode_count=mode_count,
        minimum=minimum,
        maximum=maximum,
        value_range=value_range,
        q1=q1,
        q3=q3,
        iqr=iqr,
        quartile_method=QUARTILE_METHOD,
        variance=variance,
        std_dev=sd,
        coefficient_of_variation=cv,
        **shape,
        standard_error=se,
        confidence_level=level,
        ci_low=low,
        ci_high=high,
        notes=tuple(notes),
    )


def bootstrap_mean(
    values, level: float = 0.95, resamples: int = 2000, seed: int = 0
) -> Bootstrap:
    """Percentile bootstrap of the mean, resampling whole sites with replacement.

    Values are sorted first, so the result depends on the sample and the seed,
    not on row order. Undefined for fewer than two sites.
    """
    _check_level(level)
    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    data = np.sort(clean_values(values)[0])
    se = low = high = None
    if len(data) >= 2:
        rng = np.random.default_rng(seed)
        picks = rng.integers(0, len(data), size=(resamples, len(data)))
        means = data[picks].mean(axis=1)
        tail = (1 - level) / 2
        low, high = (float(q) for q in np.quantile(means, [tail, 1 - tail]))
        se = float(np.std(means, ddof=1)) if resamples > 1 else None
    return Bootstrap(level, resamples, seed, se, low, high)


def read_column(path: Path, column: str) -> pd.Series:
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if column not in table.columns:
        raise ValueError(f"{path.name} has no column {column!r}")
    if "sampling_site" in table.columns and table["sampling_site"].duplicated().any():
        raise ValueError(f"{path.name} must have one row per sampling_site")
    return table[column]


def main(argv: list[str] | None = None) -> None:
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=ANALYSIS_DIR / RICHNESS_FILE)
    parser.add_argument("--column", default=DEFAULT_COLUMN)
    parser.add_argument("--level", type=float, default=config.confidence.level)
    parser.add_argument("--bootstrap", action="store_true", help="also bootstrap sites")
    parser.add_argument(
        "--resamples", type=int, default=config.confidence.bootstrap_resamples
    )
    parser.add_argument("--seed", type=int, default=config.random.seed)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if not args.input.is_file():
        raise SystemExit(f"not found: {args.input}\nRun: python -m src.analysis")

    try:
        values = read_column(args.input, args.column)
        result = {
            "column": args.column,
            "unit": "site",
            "description": asdict(describe(values, args.level)),
        }
        if args.bootstrap:
            result["bootstrap"] = asdict(
                bootstrap_mean(values, args.level, args.resamples, args.seed)
            )
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error

    text = json.dumps(result, indent=2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / f"{args.column}_statistics.json").write_text(
        text + "\n", encoding="utf-8"
    )
    print(text)


if __name__ == "__main__":
    main()
