"""Smoke tests: the environment is importable and the core stack works."""

import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import nbformat  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.stats as stats  # noqa: E402
import seaborn as sns  # noqa: E402


def test_python_version():
    assert sys.version_info[:2] == (3, 11)


def test_src_package_importable():
    import src

    assert src is not None


def test_numpy_pandas_scipy():
    s = pd.Series(np.arange(1, 11, dtype=float), name="richness")
    assert s.mean() == 5.5
    assert stats.describe(s.to_numpy()).nobs == 10


def test_plotting_stack_renders(tmp_path):
    df = pd.DataFrame({"richness": [1, 2, 2, 3, 3, 3, 4, 4, 5]})
    fig, ax = plt.subplots()
    sns.histplot(data=df, x="richness", ax=ax)
    out = tmp_path / "hist.png"
    fig.savefig(out)
    plt.close(fig)
    assert out.stat().st_size > 0


def test_nbformat_roundtrip():
    nb = nbformat.v4.new_notebook()
    nbformat.validate(nb)
