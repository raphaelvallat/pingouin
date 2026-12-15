"""Test multivariate.py.

Tested against the R package MVN.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal as mvn
from sklearn import datasets

from pingouin import read_dataset
from pingouin.multivariate import (
    _hotelling_t2_balanced,
    box_m,
    multivariate_normality,
    multivariate_ttest,
)


@pytest.mark.parametrize("dtype", [np.int16, np.int32, np.int64, np.uint32, np.float32])
def test_multivariate_normality_input_dtype(dtype):
    x = np.array([[2, 3], [3, 1], [6, 4], [7, 2], [9, 8], [6, 9], [3, 5], [2, 1]])
    result = multivariate_normality(x.astype(dtype))
    reference = multivariate_normality(x.astype(np.float64))
    np.testing.assert_allclose(result[:2], reference[:2], rtol=1e-12)
    assert result.normal == reference.normal


data = read_dataset("multivariate")
dvs = ["Fever", "Pressure", "Aches"]
X = data[data["Condition"] == "Drug"][dvs]
Y = data[data["Condition"] == "Placebo"][dvs]
# With missing values
X_na = X.copy()
X_na.iloc[4, 2] = np.nan
# Rank deficient
X_rd = X.copy()
X_rd["Bad"] = 1.08 * X_rd["Fever"] - 0.5 * X_rd["Pressure"]


def test_multivariate_normality():
    """Test function multivariate_normality."""
    rng = np.random.RandomState(123)
    # With 2 variables
    mean, cov, n = [4, 6], [[1, 0.5], [0.5, 1]], 30
    Z = rng.multivariate_normal(mean, cov, n)
    hz, pval, normal = multivariate_normality(Z, alpha=0.05)
    assert round(hz, 7) == 0.3243965
    assert round(pval, 7) == 0.7523511
    assert normal is True
    # With 3 variables
    hz, pval, normal = multivariate_normality(data[dvs], alpha=0.01)
    assert round(hz, 7) == 0.5400861
    assert round(pval, 7) == 0.7173687
    assert normal is True
    # With missing values
    hz, pval, normal = multivariate_normality(X_na, alpha=0.05)
    assert round(hz, 7) == 0.7288211
    assert round(pval, 7) == 0.1120792
    assert normal is True
    # Rank deficient
    # Return a LAPACK singular error in R so we cannot compare
    hz, pval, normal = multivariate_normality(X_rd)
    assert normal is False
    # Invalid inputs
    with pytest.raises(ValueError, match="X must be of shape"):
        multivariate_normality(Z[:, 0])
    with pytest.raises(ValueError, match="at least 3 rows"):
        multivariate_normality(Z[:2])
    with pytest.raises(ValueError, match="at least two columns"):
        multivariate_normality(Z[:, :1])


@pytest.mark.parametrize(
    ("design", "expected"),
    [
        ("one", [18.764397905759162, 8.041884816753927, 2, 6, 0.02005552922770878]),
        ("null", [5.057591623036649, 2.167539267015707, 2, 6, 0.195664666898185]),
        ("paired", [19.96039603960396, 8.554455445544555, 2, 6, 0.0175031138371146]),
        ("independent", [14.036553524804182, 6.51697127937337, 2, 13, 0.0109552467830163]),
    ],
)
def test_multivariate_ttest_scale_invariance(design, expected):
    # Independent reference: rational two-dimensional quadratic and R's F tail.
    x = np.array([[-2, 2], [-1, 0], [0, 2], [1, 1], [2, 4], [-1, 3], [2, 1], [-1, 3]])
    y = np.array([[1, -1], [0, 0], [0, 1], [-1, 0], [1, 1], [0, -1], [-2, 0], [1, 0]])
    if design == "one":
        y = None
    elif design == "null":
        y = np.array([0.25, 1.0])
    for scale, offset in [
        ([1, 1], [0, 0]),
        ([1e8, 1], [0, 0]),
        ([1e8, 1], [0, 1e8]),
    ]:
        if y is None:
            target = offset if any(offset) else None
        else:
            target = y * scale + offset
        stats = multivariate_ttest(x * scale + offset, target, paired=design == "paired")
        assert stats.columns.tolist() == ["T2", "F", "df1", "df2", "pval"]
        np.testing.assert_allclose(stats.loc["hotelling"], expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("design", ["one", "paired", "independent"])
def test_multivariate_ttest_scaled_constant(design):
    x = np.column_stack([[-2, -1, 0, 1, 2, -1, 2, -1], np.full(8, 1e-8)])
    y = None
    if design == "paired":
        y = np.column_stack([[1, 0, 0, -1, 1, 0, -2, 1], np.arange(8) / 4])
        x[:, 1] = y[:, 1] + 0.125
    elif design == "independent":
        y = np.column_stack([[1, 0, 0, -1, 1, 0, -2, 1], np.full(8, -1e-8)])
    scale = [1e8, 1]
    stats = multivariate_ttest(
        x * scale, None if y is None else y * scale, paired=design == "paired"
    )
    assert stats.at["hotelling", "T2"] == pytest.approx(0, abs=1e-12)
    assert stats.at["hotelling", "pval"] == pytest.approx(1)


def test_multivariate_ttest_preserves_fallback_after_integer_rounding():
    # The integer columns are exactly dependent. Converting to float64 rounds
    # the odd values above 2**53, giving the balanced calculation a false direction.
    u = np.arange(8, dtype=np.int64)
    x = np.column_stack([2**53 + u, 2 * u])
    null = np.array([2**53, 4], dtype=np.int64)

    delta = x.mean(0) - null
    cov_inv = np.linalg.pinv(np.cov(x, rowvar=False), hermitian=True)
    expected = len(x) * ((delta @ cov_inv) @ delta)
    result = multivariate_ttest(x, null)

    assert result.at["hotelling", "T2"] == pytest.approx(expected)


def test_hotelling_balanced_defers_complex_null():
    x = np.array([[0, 0], [1, 1], [0, 1], [2, 1], [1, 2]], dtype=float)
    null = np.array([0, 1j])
    # The real-valued helper must defer rather than drop the imaginary component.
    assert _hotelling_t2_balanced(x, null, x, paired=False) is None


def test_multivariate_ttest_accepts_resolvable_integer_rounding():
    u = np.array([-3, -2, -1, 0, 0, 1, 2, 3], dtype=np.int64)
    x = np.column_stack([10**16 * u, [2, 2, 1, 3, 3, 1, 2, 2]])
    x[0, 0] += 1
    assert int(float(x[0, 0])) != int(x[0, 0])

    stats = multivariate_ttest(x).loc["hotelling"]
    # The columns have zero covariance. The first contributes less than 1e-32
    # to T2, and the second gives 8 * 2**2 / (4 / 7) = 56.
    assert stats["T2"] == pytest.approx(56, rel=1e-12)
    assert stats["pval"] == pytest.approx(1 / 729, rel=1e-12)


def test_multivariate_ttest_falls_back_for_dependent_columns():
    u = np.tile([-1.0, 1.0], 4)
    x = np.column_stack([u, 2 * u + 1])
    stats = multivariate_ttest(x).loc["hotelling"]

    # Both variances are positive. The original pseudoinverse of the rank-one
    # covariance yields T2 = 7 * 2**2 / (1 + 2**2)**2.
    assert stats["T2"] == pytest.approx(28 / 25)
    # Preserve the historical output for singular input.
    assert stats["pval"] == pytest.approx((25 / 29) ** 3)


def test_multivariate_ttest_keeps_zero_denominator_degrees_of_freedom():
    x = np.eye(5)
    stats = multivariate_ttest(x, [1, -1, 0, 0, 0]).loc["hotelling"]

    # The sample covariance has eigenvalue 1/4 on the zero-sum subspace.
    # The projected mean difference has squared norm 2.
    assert stats["T2"] == pytest.approx(40)
    assert stats["F"] == 0
    assert stats["df1"] == 5
    assert stats["df2"] == 0
    assert np.isnan(stats["pval"])


def test_multivariate_ttest():
    """Test function multivariate_ttest.
    Tested against the R package Hotelling and real-statistics.com.
    """
    rng = np.random.RandomState(123)
    # With 2 variables
    mean, cov, n = [4, 6], [[1, 0.5], [0.5, 1]], 30
    Z = rng.multivariate_normal(mean, cov, n)
    # One-sample test
    stats = multivariate_ttest(Z, Y=None, paired=False)
    assert stats.at["hotelling", "df1"] == 2
    assert stats.at["hotelling", "df2"] == n - 2
    assert stats.at["hotelling", "pval"] < 0.001  # The true mean is far from 0
    # Testing against a fixed mean is the same as a one-sample test on the centered data
    stats = multivariate_ttest(Z, Y=[4, 5], paired=False)
    pd.testing.assert_frame_equal(stats, multivariate_ttest(Z - [4, 5]))
    # With 3 variables
    # Two-sample independent
    stats = multivariate_ttest(X, Y)
    assert round(stats.at["hotelling", "F"], 3) == 1.327
    assert stats.at["hotelling", "df1"] == 3
    assert stats.at["hotelling", "df2"] == 32
    assert round(stats.loc["hotelling", "pval"], 3) == 0.283
    # Paired test with NaN values
    stats = multivariate_ttest(X_na, Y, paired=True)
    assert stats.at["hotelling", "df1"] == 3
    assert stats.at["hotelling", "df2"] == X.shape[0] - 1 - X.shape[1]
    # Invalid inputs
    with pytest.raises(ValueError, match="X must be of shape"):
        multivariate_ttest(Z[:, 0])
    with pytest.raises(ValueError, match="Y must be 1D or 2D"):
        multivariate_ttest(Z, Y=np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="same number of features"):
        multivariate_ttest(Z, Y=[4, 5, 6])
    with pytest.raises(ValueError, match="same number of rows if paired"):
        multivariate_ttest(X, Y.iloc[:-1], paired=True)
    with pytest.raises(ValueError, match="At least five samples"):
        multivariate_ttest(Z[:4])


def test_box_m():
    """Test function box_m.

    Tested against the R package biotools (iris dataset).
    """
    # Test 1: Iris dataset
    iris = datasets.load_iris()
    df = pd.DataFrame(
        data=np.c_[iris["data"], iris["target"]], columns=iris["feature_names"] + ["target"]
    )
    stats = box_m(
        df,
        dvs=["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"],
        group="target",
    )
    assert round(stats.at["box", "Chi2"], 3) == 140.943
    assert stats.at["box", "df"] == 20
    assert np.isclose(stats.at["box", "pval"], 3.352034e-20)

    # Test 2: Multivariate normal dist with balanced sample size
    # In R:
    # >>> library(biotools)
    # >>> data < - read.csv("data.csv")
    # >>> boxM(data[, c('A', 'B', 'C')], grouping=data[, c('group')])
    data = pd.DataFrame(mvn.rvs(size=(100, 3), random_state=42), columns=["A", "B", "C"])
    data["group"] = [1] * 25 + [2] * 25 + [3] * 25 + [4] * 25
    stats = box_m(data, dvs=["A", "B", "C"], group="group")
    assert round(stats.at["box", "Chi2"], 5) == 11.63419
    assert stats.at["box", "df"] == 18
    assert round(stats.at["box", "pval"], 7) == 0.8655372

    # Test 3: Multivariate normal dist with unbalanced sample size
    data = pd.DataFrame(mvn.rvs(size=(30, 2), random_state=42), columns=["A", "B"])
    data["group"] = [1] * 20 + [2] * 10
    stats = box_m(data, dvs=["A", "B"], group="group")
    assert round(stats.at["box", "Chi2"], 5) == 0.70671
    assert stats.at["box", "df"] == 3
    assert round(stats.at["box", "pval"], 7) == 0.8716249

    # Test 4: with missing values
    # In R, biotools return NA for Chi2 and p-value
    data.loc[[1, 3], ["A", "B"]] = np.nan
    stats = box_m(data, dvs=["A", "B"], group="group")
    assert stats.at["box", "df"] == 3
    # Invalid inputs
    with pytest.raises(TypeError, match="'data' must be a pandas DataFrame"):
        box_m(data.to_numpy(), dvs=["A", "B"], group="group")
    with pytest.raises(ValueError, match="grouping variable is not in data"):
        box_m(data, dvs=["A", "B"], group="wrong")
    with pytest.raises(ValueError, match="DVs are not in data"):
        box_m(data, dvs=["A", "wrong"], group="group")
    with pytest.raises(ValueError, match="at least two groups"):
        box_m(data[data["group"] == 1], dvs=["A", "B"], group="group")


def test_box_m_numerical_stability():
    """Test that box_m does not underflow with large sample sizes.

    Tested against the R package biotools:
    >>> big <- iris[rep(1:150, 10), ]
    >>> boxM(big[, 1:4], big$Species)
    """
    iris = datasets.load_iris()
    df = pd.DataFrame(np.tile(iris["data"], (10, 1)), columns=iris["feature_names"])
    df["target"] = np.tile(iris["target"], 10)
    stats = box_m(df, dvs=iris["feature_names"], group="target")
    assert np.isclose(stats.at["box", "Chi2"], 1487.85044065064, rtol=1e-10)
    assert stats.at["box", "df"] == 20
    assert np.isclose(stats.at["box", "pval"], 1.60938995331184e-303, rtol=1e-8, atol=0)


def test_multivariate_normality_numerical_stability():
    """Test numerical stability of multivariate_normality."""
    rng = np.random.RandomState(123)
    # Test that large datasets do not produce nan
    n, p = 1000, 100
    Z = rng.normal(size=(n, p))
    hz, pval, normal = multivariate_normality(Z, alpha=0.05)
    assert np.isfinite(pval)
