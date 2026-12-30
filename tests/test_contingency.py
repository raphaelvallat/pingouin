import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency

import pingouin as pg

df_ind = pg.read_dataset("chi2_independence")
df_mcnemar = pg.read_dataset("chi2_mcnemar")

data_ct = pd.DataFrame(
    {
        "A": [0, 1, 0, 0],
        "B": [False, True, False, False],
        "C": [1, 2, 3, 4],
        "D": ["No", "Yes", "No", "No"],
        "E": ["y", "y", "y", "y"],
    }
)


@pytest.mark.parametrize(
    ("observed", "expected", "ddof", "chi2", "dof", "pval"),
    [
        ([18, 22, 20, 20], None, 0, 0.4, 3, 0.9402424948393607),
        ([28, 17, 5], [25, 15, 10], 0, 3.126666666666667, 2, 0.2094367837566573),
        ([28, 17, 5], [25, 15, 10], np.int64(1), 3.126666666666667, 1, 0.07702107471383619),
    ],
)
def test_chi2_gof(observed, expected, ddof, chi2, dof, pval):
    # Reference: R's chisq.test() and pchisq() for the adjusted degrees of freedom.
    result = pg.chi2_gof(observed, expected, ddof=ddof)
    expected_result = pd.DataFrame({"chi2": [chi2], "dof": [dof], "pval": [pval]})
    pd.testing.assert_frame_equal(result, expected_result, rtol=1e-12, atol=1e-14)


def test_chi2_gof_exact_fit_at_count_threshold():
    result = pg.chi2_gof(pd.Series([5, 5]), np.array([5.0, 5.0]))
    expected_result = pd.DataFrame({"chi2": [0.0], "dof": [1], "pval": [1.0]})
    pd.testing.assert_frame_equal(result, expected_result, check_exact=True)


def test_chi2_gof_accepts_roundoff_in_expected_total():
    result = pg.chi2_gof([10, 10], [10.0, 10.0 + 1e-8])
    assert 0 < result.at[0, "chi2"] < 1e-15
    assert result.at[0, "pval"] == pytest.approx(1.0, abs=1e-8)


def test_chi2_gof_accepts_float32_roundoff_in_expected_total():
    expected = np.full(3, 1 / 3, dtype=np.float32) * np.float32(100)
    result = pg.chi2_gof([33, 33, 34], expected)
    assert result.at[0, "chi2"] == pytest.approx(0.02)
    assert result.at[0, "dof"] == 2
    assert result.at[0, "pval"] == pytest.approx(np.exp(-0.01))


@pytest.mark.parametrize(
    ("observed", "expected", "ddof", "message"),
    [
        ([[10, 10]], None, 0, "one-dimensional"),
        ([20], None, 0, "at least two counts"),
        (["10", "10"], None, 0, "observed counts must be finite real numbers"),
        (np.ma.array([10, 100, 10], mask=[0, 1, 0]), None, 0, "observed.*masked"),
        ([10, np.nan], None, 0, "finite positive total"),
        ([1e308, 1e308], None, 0, "finite positive total"),
        ([-1, 21], None, 0, "nonnegative"),
        ([0, 0], None, 0, "positive total"),
        ([10, 10], [10], 0, "same shape"),
        ([10, 10], [10 + 0j, 10 + 0j], 0, "expected counts must be finite real numbers"),
        ([40, 40, 40], np.ma.array([10, 100, 10], mask=[0, 1, 0]), 0, "expected.*masked"),
        ([10, 10], [20, 0], 0, "strictly positive"),
        ([10, 10], [21, -1], 0, "strictly positive"),
        ([10, 10], [10, np.nan], 0, "finite total"),
        ([10, 10], [10, np.inf], 0, "finite total"),
        ([10, 10], [10, 11], 0, "same total"),
        ([10, 10], [10, 10 + 1e-6], 0, "same total"),
        ([33, 33, 34], np.array([33, 33, 34.001], dtype=np.float32), 0, "same total"),
        ([10, 10], None, -1, "nonnegative integer"),
        ([10, 10], None, 1, "positive degrees of freedom"),
        ([10, 10], None, 0.5, "nonnegative integer"),
        ([10, 10, 10], None, True, "nonnegative integer"),
        ([10, 10, 10], None, np.bool_(True), "nonnegative integer"),
    ],
)
def test_chi2_gof_invalid(observed, expected, ddof, message):
    with pytest.raises(ValueError, match=message):
        pg.chi2_gof(observed, expected, ddof=ddof)


def test_chi2_gof_sparse_counts():
    with pytest.warns(UserWarning, match="Low count"):
        result = pg.chi2_gof([0, 6, 6])
    assert result.at[0, "chi2"] == pytest.approx(6.0)
    assert result.at[0, "pval"] == pytest.approx(0.04978706836786394)


@pytest.mark.filterwarnings("ignore:Low count:UserWarning")
def test_chi2_independence():
    """Test function chi2_independence."""
    # Setup
    rng = np.random.RandomState(42)
    mean, cov = [0.5, 0.5], [(1, 0.6), (0.6, 1)]
    x, y = rng.multivariate_normal(mean, cov, 30).T
    data = pd.DataFrame({"x": x, "y": y})
    mask_class_1 = data > 0.5
    data[mask_class_1] = 1
    data[~mask_class_1] = 0

    # Comparing results with SciPy
    with pytest.warns(UserWarning, match="Low count"):
        _, _, stats = pg.chi2_independence(data, x="x", y="y")
    contingency_table = pd.crosstab(data["x"], data["y"])
    for i in stats.index:
        lambda_ = stats.at[i, "lambda"]
        dof = stats.at[i, "dof"]
        chi2 = stats.at[i, "chi2"]
        p = round(stats.at[i, "pval"], 6)
        sp_chi2, sp_p, sp_dof, _ = chi2_contingency(contingency_table, lambda_=lambda_)
        np.testing.assert_allclose([chi2, p, dof], [sp_chi2, sp_p, sp_dof], rtol=1e-4)

    # Yates' correction cannot exceed the deviation between observed and expected
    data_small = pd.DataFrame(
        {"x": [0] * 20 + [1] * 21, "y": [0] * 10 + [1] * 10 + [0] * 10 + [1] * 11}
    )
    _, _, stats = pg.chi2_independence(data_small, x="x", y="y")
    sp_chi2, sp_p, _, _ = chi2_contingency(pd.crosstab(data_small["x"], data_small["y"]))
    np.testing.assert_allclose(stats.loc[0, ["chi2", "pval"]].astype(float), [sp_chi2, sp_p])

    # Testing resilience to NaN
    _, _, stats_full = pg.chi2_independence(data, x="x", y="y")
    data_nan = pd.concat(
        [data, pd.DataFrame({"x": [np.nan] * 20, "y": [1.0] * 20})], ignore_index=True
    )
    _, _, stats_nan = pg.chi2_independence(data_nan, x="x", y="y")
    # Rows with missing values are not counted in the sample size (Cramer's V and power)
    pd.testing.assert_frame_equal(stats_full, stats_nan)
    mask_nan = rng.random_sample(data.shape) > 0.8  # ~20% NaN values
    data[mask_nan] = np.nan
    _, observed, stats_nan = pg.chi2_independence(data, x="x", y="y")
    assert observed.to_numpy().sum() == data.dropna().shape[0]
    pd.testing.assert_frame_equal(stats_nan, pg.chi2_independence(data.dropna(), "x", "y")[2])

    # Testing validations
    def expect_error(error, *params, **kwargs):
        with pytest.raises(error):
            pg.chi2_independence(*params, **kwargs)

    expect_error(TypeError, 1, "x", "y")  # Not a pd.DataFrame
    expect_error(TypeError, data, x, "y")  # Not a string
    expect_error(TypeError, data, "x", y)  # Not a string
    expect_error(ValueError, data, "x", "z")  # Not a column of data
    expect_error(TypeError, data, "x", "y", correction=1)  # Not a boolean

    # Testing "no data" ValueError
    data["x"] = np.nan
    with pytest.raises(ValueError):
        pg.chi2_independence(data, x="x", y="y")

    # Testing degenerated case (observed == expected)
    data["x"] = 1
    data["y"] = 1
    expected, observed, stats = pg.chi2_independence(data, "x", "y")
    assert expected.iloc[0, 0] == observed.iloc[0, 0]
    assert stats.at[0, "dof"] == 0
    for i in stats.index:
        chi2 = stats.at[i, "chi2"]
        p = stats.at[i, "pval"]
        assert (chi2, p) == (0.0, 1.0)

    # Testing warning on low count
    data.iloc[0, 0] = 0
    with pytest.warns(UserWarning):
        pg.chi2_independence(data, "x", "y")

    # Comparing results with R
    # 2 x 2 contingency table (dof = 1)
    # >>> tbl = table(df$sex, df$target)
    # >>> chisq.test(tbl, correct = TRUE)
    # >>> cramersV(tbl)
    _, _, stats = pg.chi2_independence(df_ind, "sex", "target")
    assert round(stats.at[0, "chi2"], 3) == 22.717
    assert stats.at[0, "dof"] == 1
    assert np.isclose(stats.at[0, "pval"], 1.877e-06)
    assert round(stats.at[0, "cramer"], 2) == 0.27

    # 4 x 2 contingency table
    _, _, stats = pg.chi2_independence(df_ind, "cp", "target")
    assert round(stats.at[0, "chi2"], 3) == 81.686
    assert stats.at[0, "dof"] == 3.0
    assert stats.at[0, "pval"] < 2.2e-16
    assert round(stats.at[0, "cramer"], 3) == 0.519
    assert np.isclose(stats.at[0, "power"], 1.0)

    # 3 x 3 contingency table (min(r, c) > 2, so Cohen's w != Cramer's V)
    rows = (
        [(0, 0)] * 12
        + [(0, 1)] * 6
        + [(0, 2)] * 6
        + [(1, 0)] * 6
        + [(1, 1)] * 12
        + [(1, 2)] * 6
        + [(2, 0)] * 6
        + [(2, 1)] * 6
        + [(2, 2)] * 12
    )
    df_3x3 = pd.DataFrame(rows, columns=["x", "y"])
    _, _, stats = pg.chi2_independence(df_3x3, "x", "y")
    # R: chisq.test(matrix(c(12, 6, 6, 6, 12, 6, 6, 6, 12), 3))$statistic = 9, and
    # power = 1 - pchisq(qchisq(.95, 4), 4, ncp = 72 * w^2) with w = cramer * sqrt(2)
    assert np.isclose(stats.at[0, "chi2"], 9.0)
    assert stats.at[0, "dof"] == 4
    expected_cramer = [0.25, 0.247252, 0.242676, 0.240012, 0.237977, 0.235702]
    expected_power = [0.663486, 0.652414, 0.633722, 0.622712, 0.614243, 0.604725]
    assert np.allclose(stats["cramer"], expected_cramer)
    assert np.allclose(stats["power"], expected_power)


def test_chi2_independence_power():
    """Test function chi2_independence: power calculation (issue #575)."""
    # On 2 x 2 tables, Yates' correction applies to the chi2 statistic and the
    # p-value only: the power is computed from Cohen's w of the observed
    # proportions, i.e. from the statistic of the uncorrected table.
    rows = [(0, 0)] * 10 + [(0, 1)] * 2 + [(1, 0)] * 3 + [(1, 1)] * 9
    df = pd.DataFrame(rows, columns=["x", "y"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, stats = pg.chi2_independence(df, "x", "y")  # correction=True
        _, _, stats_nc = pg.chi2_independence(df, "x", "y", correction=False)
    assert round(stats.at[0, "chi2"], 3) == 6.042  # Corrected statistic
    assert round(stats_nc.at[0, "chi2"], 3) == 8.224  # Uncorrected statistic
    assert np.isclose(stats.at[0, "power"], stats_nc.at[0, "power"])
    assert round(stats.at[0, "power"], 3) == 0.818

    # When an observed cell is zero, the statistics with lambda < 0 are
    # non-finite: the power is 1 when chi2 is infinite, and NaN otherwise.
    rows = (
        [(0, 0)] * 12
        + [(0, 1)] * 6
        + [(0, 2)] * 3
        + [(1, 1)] * 12
        + [(1, 2)] * 6
        + [(2, 0)] * 6
        + [(2, 2)] * 12
    )
    df = pd.DataFrame(rows, columns=["x", "y"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, stats = pg.chi2_independence(df, "x", "y")
    stats = stats.set_index("test")
    assert stats.at["mod-log-likelihood", "chi2"] == np.inf
    assert stats.at["mod-log-likelihood", "power"] == 1.0
    assert np.isnan(stats.at["freeman-tukey", "power"])
    assert np.isnan(stats.at["neyman", "power"])

    # On a 2 x 2 table with a zero cell, the uncorrected statistic is
    # non-finite for lambda < 0, but the Yates-corrected statistic is finite
    # and not significant: the power then falls back to the corrected effect
    # size, so it stays finite instead of 1.0 or NaN.
    rows = [(0, 1)] * 4 + [(1, 0)] * 4 + [(1, 1)] * 4  # table [[0, 4], [4, 4]]
    df = pd.DataFrame(rows, columns=["x", "y"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, stats = pg.chi2_independence(df, "x", "y")  # correction=True
    stats = stats.set_index("test")
    assert np.isfinite(stats["power"]).all()
    assert round(stats.at["freeman-tukey", "power"], 3) == 0.219
    assert round(stats.at["mod-log-likelihood", "power"], 3) == 0.235
    assert round(stats.at["neyman", "power"], 3) == 0.286


def test_chi2_mcnemar():
    """Test function chi2_mcnemar."""
    # Setup
    rng = np.random.RandomState(42)
    mean, cov = [0.5, 0.5], [(1, 0.6), (0.6, 1)]
    x, y = rng.multivariate_normal(mean, cov, 30).T
    data = pd.DataFrame({"x": x, "y": y})
    mask_class_1 = data > 0.5
    data[mask_class_1] = 1
    data[~mask_class_1] = 0

    # Testing validations
    def expect_error(error, *params):
        with pytest.raises(error):
            pg.chi2_mcnemar(*params)

    expect_error(TypeError, 1, "x", "y")  # Not a pd.DataFrame
    expect_error(TypeError, data, x, "y")  # Not a string
    expect_error(TypeError, data, "x", y)  # Not a string
    expect_error(ValueError, data, "x", "z")  # Not a column of data

    # Testing happy-day
    observed, stats = pg.chi2_mcnemar(data, "x", "y")
    assert observed.to_numpy().sum() == data.shape[0]
    np.testing.assert_array_equal(observed.to_numpy(), pd.crosstab(data["x"], data["y"]))
    assert stats.columns.tolist() == ["chi2", "dof", "p_approx", "p_exact"]
    assert 0 <= stats.at["mcnemar", "p_approx"] <= 1

    # Testing NaN incompatibility
    data.iloc[0, 0] = np.nan
    with pytest.raises(ValueError):
        pg.chi2_mcnemar(data, "x", "y")

    # Testing invalid dichotomous value
    data.iloc[0, 0] = 3
    with pytest.raises(ValueError):
        pg.chi2_mcnemar(data, "x", "y")

    # Testing error when b == 0 and c == 0
    data = pd.DataFrame({"x": [0, 0, 0, 1, 1, 1], "y": [0, 0, 0, 1, 1, 1]})
    with pytest.raises(ValueError):
        pg.chi2_mcnemar(data, "x", "y")

    # Equal discordant counts (b == c > 0) with continuity correction should give chi2=0, p_approx=1
    for n_disc in (1, 5):
        data_eq = pd.DataFrame({"x": [0] * n_disc + [1] * n_disc, "y": [1] * n_disc + [0] * n_disc})
        _, stats_eq = pg.chi2_mcnemar(data_eq, "x", "y", correction=True)
        assert stats_eq.at["mcnemar", "chi2"] == 0.0
        assert stats_eq.at["mcnemar", "p_approx"] == 1.0
        assert stats_eq.at["mcnemar", "p_exact"] == 1.0

    # All the subjects switched: the crosstab has a single non-zero (discordant) cell
    observed, stats = pg.chi2_mcnemar(pd.DataFrame({"x": [0] * 10, "y": [1] * 10}), "x", "y")
    np.testing.assert_array_equal(observed.to_numpy(), [[0, 10], [0, 0]])
    assert np.isclose(stats.at["mcnemar", "p_exact"], 2 * 0.5**10)
    # NumPy scalars in an object column
    data = pd.DataFrame({"x": np.array([0, 1] * 5, dtype=object), "y": [np.int64(1)] * 10})
    observed, stats = pg.chi2_mcnemar(data, "x", "y")
    observed_int, stats_int = pg.chi2_mcnemar(data.astype(int), "x", "y")
    assert observed.equals(observed_int)
    assert stats.equals(stats_int)

    # Comparing results with R
    # 2 x 2 contingency table (dof = 1)
    # >>> tbl = table(df$treatment_X, df$treatment_Y)
    # >>> mcnemar.test(tbl, correct = TRUE)
    _, stats = pg.chi2_mcnemar(df_mcnemar, "treatment_X", "treatment_Y")
    assert round(stats.at["mcnemar", "chi2"], 3) == 20.021
    assert stats.at["mcnemar", "dof"] == 1
    assert np.isclose(stats.at["mcnemar", "p_approx"], 7.66e-06)
    # Results are compared to the exact2x2 R package
    # >>> exact2x2(tbl, paired = TRUE, midp = FALSE)
    assert np.isclose(stats.at["mcnemar", "p_exact"], 3.305e-06)
    # midp gives slightly different results
    # assert np.allclose(stats.at['mcnemar', 'p_mid'], 3.305e-06)


def test_dichotomize_series():
    """Test function _dichotomize_series."""
    # Integer
    a = pg.contingency._dichotomize_series(data_ct, "A").to_numpy()
    b = pg.contingency._dichotomize_series(data_ct, "B").to_numpy()
    d = pg.contingency._dichotomize_series(data_ct, "D").to_numpy()
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(b, d)
    with pytest.raises(ValueError):
        pg.contingency._dichotomize_series(data_ct, "C")
    # Strings that are not recognized as dichotomous values
    with pytest.raises(ValueError, match="maybe"):
        pg.contingency._dichotomize_series(pd.DataFrame({"x": ["yes", "maybe"]}), "x")


def test_dichotomous_crosstab():
    """Test function dichotomous_crosstab."""
    # Integer
    d1 = pg.dichotomous_crosstab(data_ct, "A", "B")
    d2 = pg.dichotomous_crosstab(data_ct, "A", "D")
    assert d1.equals(d2)
    np.testing.assert_array_equal(
        pg.dichotomous_crosstab(data_ct, "E", "A").to_numpy(),
        pg.dichotomous_crosstab(data_ct, "A", "E").to_numpy().T,
    )
    # Missing levels are filled with zero counts
    np.testing.assert_array_equal(
        pg.dichotomous_crosstab(data_ct, "E", "E").to_numpy(), [[0, 0], [0, 4]]
    )
    np.testing.assert_array_equal(
        pg.dichotomous_crosstab(data_ct, "A", "E").to_numpy(), [[0, 3], [0, 1]]
    )
