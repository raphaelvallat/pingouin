import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import stats

from pingouin import read_dataset
from pingouin.parametric import ancova, anova, mixed_anova, rm_anova, ttest, welch_anova

# Generate random data for ANOVA
df = read_dataset("mixed_anova.csv")

# With missing values
df_nan = df.copy()
df_nan.iloc[[4, 15], 0] = np.nan

# With categorical!
df_cat = df.copy()
df_cat[["Time", "Group", "Subject"]] = df_cat[["Time", "Group", "Subject"]].astype("category")
# Let's complicate things even more and add "ghost" Categories
df_cat["Time"] = df_cat["Time"].cat.add_categories("Casper")
df_cat["Group"] = df_cat["Group"].cat.add_categories("The Friendly Ghost")

# Create random normal variables
rng = np.random.RandomState(1234)
x = rng.normal(scale=1.0, size=100)
y = rng.normal(scale=0.8, size=100)
del rng


@pytest.fixture(scope="module")
def df_pain():
    return read_dataset("anova")


@pytest.fixture(scope="module")
def df_rm_wide():
    return read_dataset("rm_anova_wide")


def test_ttest():
    """Test function ttest.
    Compare with Matlab, R and JASP.
    """
    # Test different combination of argments, compare with SciPy
    h = np.random.default_rng(42).normal(scale=0.9, size=95)
    tt = ttest(x, 0.5)
    sp_tt = stats.ttest_1samp(x, 0.5)
    assert np.isclose(tt.at["T_test", "T"], sp_tt.statistic)
    assert np.isclose(tt.at["T_test", "p_val"], sp_tt.pvalue)
    assert tt.at["T_test", "dof"] == 99
    # correction="auto" only applies the Welch correction if the sample sizes are unequal
    tt_student = ttest(x, y, paired=False, correction=False)
    pd.testing.assert_frame_equal(ttest(x, y, paired=False, correction="auto"), tt_student)
    sp_tt = stats.ttest_ind(x, y)
    assert np.isclose(tt_student.at["T_test", "p_val"], sp_tt.pvalue)
    assert tt_student.at["T_test", "dof"] == 198
    tt_welch = ttest(x, y, paired=False, correction=True)
    sp_tt = stats.ttest_ind(x, y, equal_var=False)
    assert np.isclose(tt_welch.at["T_test", "p_val"], sp_tt.pvalue)
    assert np.isclose(tt_welch.at["T_test", "dof"], sp_tt.df)
    pd.testing.assert_frame_equal(
        ttest(x, h, correction="auto"), ttest(x, h, correction=True), check_exact=False
    )
    # The Cauchy scale r only changes the Bayes Factor
    tt_r = ttest(x, y, paired=False, r=0.5)
    pd.testing.assert_frame_equal(tt_r.drop(columns="BF10"), tt_student.drop(columns="BF10"))
    assert tt_r.at["T_test", "BF10"] != tt_student.at["T_test", "BF10"]
    with pytest.warns(UserWarning, match="unequal sizes"):
        tt = ttest(x, h, paired=True)
    # Unequal sizes: paired is ignored
    pd.testing.assert_frame_equal(tt, ttest(x, h, correction="auto"))

    # Invalid correction choice
    with pytest.raises(ValueError, match=r"'yes' is not a valid choice for 'correction'\."):
        ttest(x, y, correction="yes")
    with pytest.raises(ValueError, match=r"'1' is not a valid choice for 'correction'\."):
        ttest(x, y, correction=1)
    with pytest.raises(ValueError, match=r"'1.0' is not a valid choice for 'correction'\."):
        ttest(x, y, correction=1.0)
    with pytest.raises(ValueError, match=r"'correction' must be a scalar"):
        ttest(x, y, correction=np.array([True, False]))
    # np.bool_ is accepted and correctly routes to Welch / Student
    tt_welch = ttest(x, y, correction=True)
    pd.testing.assert_frame_equal(ttest(x, y, correction=np.True_), tt_welch)
    pd.testing.assert_frame_equal(ttest(x, y, correction=np.False_), tt_student)
    # Invalid confidence
    with pytest.raises(ValueError, match=r"'confidence' must be between 0 and 1\."):
        ttest(x, y, confidence=95)
    with pytest.raises(TypeError, match=r"'confidence' must be a real number"):
        ttest(x, y, confidence="0.95")

    a = [4, 7, 8, 6, 3, 2]
    b = [6, 8, 7, 10, 11, 9]

    # 1) One sample with y=0
    # R: t.test(a, mu=0)
    # Two-sided
    tt = ttest(a, y=0, alternative="two-sided")
    assert round(tt.loc["T_test", "T"], 5) == 5.17549
    assert tt.loc["T_test", "dof"] == 5
    assert round(tt.loc["T_test", "p_val"], 5) == 0.00354
    assert_array_equal(np.round(tt.loc["T_test", "CI95"], 2), [2.52, 7.48])
    # Using a different confidence level
    tt = ttest(a, y=0, alternative="two-sided", confidence=0.90)
    assert_array_equal(np.round(tt.loc["T_test", "CI90"], 3), [3.053, 6.947])

    # One-sided (greater)
    tt = ttest(a, y=0, alternative="greater")
    assert round(tt.loc["T_test", "T"], 5) == 5.17549
    assert tt.loc["T_test", "dof"] == 5
    assert round(tt.loc["T_test", "p_val"], 5) == 0.00177
    assert_array_equal(np.round(tt.loc["T_test", "CI95"], 2), [3.05, np.inf])
    # One-sided (less)
    tt = ttest(a, y=0, alternative="less")
    assert round(tt.loc["T_test", "T"], 5) == 5.17549
    assert tt.loc["T_test", "dof"] == 5
    assert round(tt.loc["T_test", "p_val"], 5) == 0.99823
    assert_array_equal(np.round(tt.loc["T_test", "CI95"], 2), [-np.inf, 6.95])

    # 2) One sample with y=4
    # R: t.test(a, mu=4)
    # Two-sided
    tt = ttest(a, y=4, alternative="two-sided")
    assert round(tt.loc["T_test", "T"], 5) == 1.0351
    assert tt.loc["T_test", "dof"] == 5
    assert round(tt.loc["T_test", "p_val"], 5) == 0.34807
    assert_array_equal(np.round(tt.loc["T_test", "CI95"], 2), [2.52, 7.48])
    # One-sided (greater)
    tt = ttest(a, y=4, alternative="greater")
    assert round(tt.loc["T_test", "T"], 5) == 1.0351
    assert tt.loc["T_test", "dof"] == 5
    assert round(tt.loc["T_test", "p_val"], 5) == 0.17403
    assert_array_equal(np.round(tt.loc["T_test", "CI95"], 2), [3.05, np.inf])
    # One-sided (less)
    tt = ttest(a, y=4, alternative="less")
    assert round(tt.loc["T_test", "T"], 5) == 1.0351
    assert tt.loc["T_test", "dof"] == 5
    assert round(tt.loc["T_test", "p_val"], 5) == 0.82597
    assert_array_equal(np.round(tt.loc["T_test", "CI95"], 2), [-np.inf, 6.95])

    # 3) Paired two-sample
    # R: t.test(a, b, paired=TRUE)
    # Two-sided
    tt = ttest(a, b, paired=True, alternative="two-sided")
    assert round(tt.loc["T_test", "T"], 5) == -2.44451
    assert tt.loc["T_test", "dof"] == 5
    assert round(tt.loc["T_test", "p_val"], 5) == 0.05833
    assert_array_equal(np.round(tt.loc["T_test", "CI95"], 2), [-7.18, 0.18])
    # One-sided (greater)
    tt = ttest(a, b, paired=True, alternative="greater")
    assert round(tt.loc["T_test", "T"], 5) == -2.44451
    assert tt.loc["T_test", "dof"] == 5
    assert round(tt.loc["T_test", "p_val"], 5) == 0.97084
    assert_array_equal(np.round(tt.loc["T_test", "CI95"], 2), [-6.39, np.inf])
    # With a different confidence level
    tt = ttest(a, b, paired=True, alternative="greater", confidence=0.99)
    assert_array_equal(np.round(tt.loc["T_test", "CI99"], 3), [-8.318, np.inf])

    # One-sided (less)
    tt = ttest(a, b, paired=True, alternative="less")
    assert round(tt.loc["T_test", "T"], 5) == -2.44451
    assert tt.loc["T_test", "dof"] == 5
    assert round(tt.loc["T_test", "p_val"], 5) == 0.02916
    assert_array_equal(np.round(tt.loc["T_test", "CI95"], 2), [-np.inf, -0.61])

    # Paired achieved power must use Cohen's d_z and match the equivalent one-sample test on x - y
    pre = np.array([5.5, 2.4, 6.8, 9.6, 4.2])
    post = np.array([6.4, 3.4, 6.4, 11.0, 4.8])
    for alt in ("two-sided", "less", "greater"):
        tt_paired = ttest(pre, post, paired=True, alternative=alt)
        tt_diff = ttest(pre - post, 0, alternative=alt)
        assert np.isclose(tt_paired.loc["T_test", "power"], tt_diff.loc["T_test", "power"])

    # `paired` accepts any boolean-like value (e.g. numpy bool)
    pd.testing.assert_frame_equal(ttest(a, b, paired=np.True_), ttest(a, b, paired=True))
    pd.testing.assert_frame_equal(ttest(a, b, paired=0), ttest(a, b, paired=False))

    # When the two arrays are identical
    with pytest.warns(UserWarning, match="x and y are equals"):
        tt = ttest(a, a, paired=True)
    assert str(tt.loc["T_test", "T"]) == str(np.nan)
    assert str(tt.loc["T_test", "p_val"]) == str(np.nan)
    assert tt.loc["T_test", "cohen_d"] == 0.0
    assert np.isnan(tt.loc["T_test", "power"])
    assert tt.loc["T_test", "BF10"] == str(np.nan)
    # Equal up to rounding is identical, not a tiny shift
    z = np.array([0.1, 0.2, 0.3, 0.7])
    assert np.isnan(ttest(z, (z * 3) / 3, paired=True).loc["T_test", "power"])
    # One large pair must not widen the constant-difference tolerance for the others
    z = np.array([1e12, 1.0, 2.0, 3.0])
    assert np.isfinite(float(ttest(z, z - [5, 5.001, 5, 4.999], paired=True).loc["T_test", "BF10"]))

    # 4) Independent two-samples, equal variance (no correction)
    # R: t.test(a, b, paired=FALSE, var.equal=TRUE)
    # Two-sided
    tt = ttest(a, b, correction=False, alternative="two-sided")
    assert round(tt.loc["T_test", "T"], 5) == -2.84199
    assert tt.loc["T_test", "dof"] == 10
    assert round(tt.loc["T_test", "p_val"], 5) == 0.01749
    assert_array_equal(np.round(tt.loc["T_test", "CI95"], 2), [-6.24, -0.76])
    # One-sided (greater)
    tt = ttest(a, b, correction=False, alternative="greater")
    assert round(tt.loc["T_test", "T"], 5) == -2.84199
    assert tt.loc["T_test", "dof"] == 10
    assert round(tt.loc["T_test", "p_val"], 5) == 0.99126
    assert_array_equal(np.round(tt.loc["T_test", "CI95"], 2), [-5.73, np.inf])
    # One-sided (less)
    tt = ttest(a, b, correction=False, alternative="less")
    assert round(tt.loc["T_test", "T"], 5) == -2.84199
    assert tt.loc["T_test", "dof"] == 10
    assert round(tt.loc["T_test", "p_val"], 5) == 0.00874
    assert_array_equal(np.round(tt.loc["T_test", "CI95"], 2), [-np.inf, -1.27])

    # 5) Independent two-samples, Welch correction
    # R: t.test(a, b, paired=FALSE, var.equal=FALSE)
    # Two-sided
    tt = ttest(a, b, correction=True, alternative="two-sided")
    assert round(tt.loc["T_test", "T"], 5) == -2.84199
    assert round(tt.loc["T_test", "dof"], 5) == 9.49438
    assert round(tt.loc["T_test", "p_val"], 5) == 0.01837
    assert_array_equal(np.round(tt.loc["T_test", "CI95"], 2), [-6.26, -0.74])
    # One-sided (greater)
    tt = ttest(a, b, correction=True, alternative="greater")
    assert round(tt.loc["T_test", "T"], 5) == -2.84199
    assert round(tt.loc["T_test", "dof"], 5) == 9.49438
    assert round(tt.loc["T_test", "p_val"], 5) == 0.99082
    assert_array_equal(np.round(tt.loc["T_test", "CI95"], 2), [-5.74, np.inf])
    # One-sided (less)
    tt = ttest(a, b, correction=True, alternative="less")
    assert round(tt.loc["T_test", "T"], 5) == -2.84199
    assert round(tt.loc["T_test", "dof"], 5) == 9.49438
    assert round(tt.loc["T_test", "p_val"], 5) == 0.00918
    assert_array_equal(np.round(tt.loc["T_test", "CI95"], 2), [-np.inf, -1.26])


def test_ttest_paired_unsigned_input():
    """Paired differences of unsigned integers must not wrap around (GH-580)."""
    x = np.array([120, 135, 150, 101, 160, 142, 128, 110])
    y = np.array([131, 140, 149, 115, 171, 150, 140, 118])
    result = ttest(x.astype(np.uint8), y.astype(np.uint8), paired=True)
    reference = ttest(x.astype(np.float64), y.astype(np.float64), paired=True)
    pd.testing.assert_frame_equal(result, reference)


def test_anova(df_pain):
    """Test function anova.
    Compare results to JASP.
    """
    # Pain dataset. A single between factor can be passed as a string or a list
    aov = anova(dv="Pain threshold", between=["Hair color"], data=df_pain)
    pd.testing.assert_frame_equal(
        aov, anova(dv="Pain threshold", between="Hair color", data=df_pain)
    )
    assert aov.columns.tolist() == ["Source", "ddof1", "ddof2", "F", "p_unc", "np2"]
    # Compare with JASP
    aov = anova(dv="Pain threshold", between="Hair color", data=df_pain, detailed=True).round(3)
    assert aov.at[0, "F"] == 6.791
    assert aov.at[0, "p_unc"] == 0.004
    assert aov.at[0, "np2"] == 0.576
    aov = anova(
        dv="Pain threshold", between="Hair color", data=df_pain, effsize="n2", detailed=True
    ).round(3)
    assert aov.at[0, "n2"] == 0.576

    # Unbalanced and with missing values
    df_pain = df_pain.copy()
    df_pain.loc[[17, 18], "Pain threshold"] = np.nan
    aov = df_pain.anova(dv="Pain threshold", between="Hair color").round(3)
    assert aov.at[0, "ddof1"] == 3
    assert aov.at[0, "ddof2"] == 13
    assert aov.at[0, "F"] == 4.359
    assert aov.at[0, "p_unc"] == 0.025
    assert aov.at[0, "np2"] == 0.501
    # Error: between is an empty list
    with pytest.raises(ValueError):
        anova(dv="Pain threshold", between=[], data=df_pain)
    with pytest.raises(ValueError, match="is not a valid choice for 'effsize'"):
        anova(dv="Pain threshold", between="Hair color", data=df_pain, effsize="eta")

    # Unbalanced and with missing values AND between as a categorical
    df_paincat = df_pain.copy()
    df_paincat["Hair color"] = df_paincat["Hair color"].astype("category")
    df_paincat["Hair color"] = df_paincat["Hair color"].cat.add_categories("Bald")
    aov = df_paincat.anova(dv="Pain threshold", between="Hair color").round(3)
    assert aov.at[0, "ddof1"] == 3
    assert aov.at[0, "ddof2"] == 13
    assert aov.at[0, "F"] == 4.359
    assert aov.at[0, "p_unc"] == 0.025
    assert aov.at[0, "np2"] == 0.501

    # Two-way ANOVA with balanced design
    df_aov2 = read_dataset("anova2")
    aov2 = anova(dv="Yield", between=["Blend", "Crop"], data=df_aov2).round(4)
    assert_array_equal(aov2.loc[:, "MS"], [2.0417, 1368.2917, 1180.0417, 541.8472])
    assert_array_equal(aov2.loc[[0, 1, 2], "F"], [0.0038, 2.5252, 2.1778])
    assert_array_equal(aov2.loc[[0, 1, 2], "p_unc"], [0.9517, 0.1080, 0.1422])
    assert_array_equal(aov2.loc[[0, 1, 2], "np2"], [0.0002, 0.2191, 0.1948])
    # Same but with standard eta-square
    aov2 = anova(dv="Yield", between=["Blend", "Crop"], data=df_aov2, effsize="n2").round(4)
    assert_array_equal(aov2.loc[[0, 1, 2], "n2"], [0.0001, 0.1843, 0.1589])
    with pytest.raises(ValueError, match="at least 5 non-missing values"):
        anova(dv="Yield", between=["Blend", "Crop"], data=df_aov2.iloc[:4])

    # Two-way ANOVA with unbalanced design
    df_aov2 = read_dataset("anova2_unbalanced")
    aov2 = df_aov2.anova(dv="Scores", between=["Diet", "Exercise"]).round(3)
    assert_array_equal(aov2.loc[:, "MS"], [390.625, 180.625, 15.625, 52.625])
    assert_array_equal(aov2.loc[[0, 1, 2], "F"], [7.423, 3.432, 0.297])
    assert_array_equal(aov2.loc[[0, 1, 2], "p_unc"], [0.034, 0.113, 0.605])
    assert_array_equal(aov2.loc[[0, 1, 2], "np2"], [0.553, 0.364, 0.047])

    # Two-way ANOVA with unbalanced design and missing values
    df_aov2.loc[9, "Scores"] = np.nan
    # Type 2
    aov2 = anova(dv="Scores", between=["Diet", "Exercise"], data=df_aov2).round(3)
    assert_array_equal(aov2.loc[[0, 1, 2], "F"], [10.403, 5.167, 0.761])
    assert_array_equal(aov2.loc[[0, 1, 2], "p_unc"], [0.023, 0.072, 0.423])
    assert_array_equal(aov2.loc[[0, 1, 2], "np2"], [0.675, 0.508, 0.132])
    # Type 1
    aov2_ss1 = anova(dv="Scores", between=["Diet", "Exercise"], ss_type=1, data=df_aov2).round(3)
    assert not aov2.equals(aov2_ss1)

    # Two-way ANOVA with an empty cell (same number of observations in the other cells)
    df_empty = pd.DataFrame(
        {
            "A": np.repeat(["a1", "a1", "a2"], 4),
            "B": np.repeat(["b1", "b2", "b1"], 4),
            "Y": np.arange(12.0),
        }
    )
    with pytest.raises(ValueError, match="empty cells"):
        anova(dv="Y", between=["A", "B"], data=df_empty)
    # Same but unbalanced
    with pytest.raises(ValueError, match="empty cells"):
        anova(dv="Y", between=["A", "B"], data=df_empty.iloc[1:])
    # Three-way ANOVA with an empty cell
    df_aov3 = read_dataset("anova3")
    is_cell = df_aov3[["Sex", "Risk", "Drug"]].eq(["M", "High", "A"]).all(axis=1)
    with pytest.raises(ValueError, match="empty cells"):
        anova(dv="Cholesterol", between=["Sex", "Risk", "Drug"], data=df_aov3[~is_cell])
    with pytest.raises(ValueError, match="at least 5 non-missing values"):
        anova(dv="Cholesterol", between=["Sex", "Risk", "Drug"], data=df_aov3.iloc[:4])

    # Three-way ANOVA using statsmodels
    # Balanced
    aov3_ss1 = anova(
        dv="Cholesterol", between=["Sex", "Risk", "Drug"], ss_type=1, data=df_aov3
    ).round(3)
    aov3_ss2 = anova(
        dv="Cholesterol", between=["Sex", "Risk", "Drug"], ss_type=2, data=df_aov3
    ).round(3)
    aov3_ss3 = anova(
        dv="Cholesterol", between=["Sex", "Risk", "Drug"], ss_type=3, data=df_aov3
    ).round(3)
    # Check that type 1 == type 2 == type 3
    assert aov3_ss1.equals(aov3_ss2)
    # Unused levels of a categorical factor are ignored
    drug_cat = pd.Categorical(df_aov3["Drug"], categories=[*df_aov3["Drug"].unique(), "X"])
    aov3_cat = anova(
        dv="Cholesterol", between=["Sex", "Risk", "Drug"], data=df_aov3.assign(Drug=drug_cat)
    ).round(3)
    assert aov3_ss2.equals(aov3_cat)
    assert aov3_ss2.equals(aov3_ss3)
    # Compare with JASP
    assert_array_equal(
        aov3_ss1.loc[:, "F"], [2.462, 13.449, 0.484, 0.139, 1.522, 1.446, 1.094, np.nan]
    )
    assert_array_equal(
        aov3_ss1.loc[:, "np2"], [0.049, 0.219, 0.020, 0.003, 0.060, 0.057, 0.044, np.nan]
    )
    assert_array_equal(
        aov3_ss1.loc[:, "p_unc"], [0.123, 0.001, 0.619, 0.711, 0.229, 0.245, 0.343, np.nan]
    )
    # Unbalanced
    df_aov3 = read_dataset("anova3_unbalanced")
    aov3_ss1 = anova(
        dv="Cholesterol", between=["Sex", "Risk", "Drug"], ss_type=1, data=df_aov3
    ).round(3)
    aov3_ss2 = anova(
        dv="Cholesterol", between=["Sex", "Risk", "Drug"], ss_type=2, data=df_aov3
    ).round(3)
    aov3_ss3 = anova(
        dv="Cholesterol", between=["Sex", "Risk", "Drug"], ss_type=3, data=df_aov3
    ).round(3)
    # Compare with JASP
    # Type 1
    assert_array_equal(
        aov3_ss1.loc[:, "F"], [4.155, 15.166, 0.422, 0.085, 0.859, 1.170, 0.505, np.nan]
    )
    assert_array_equal(
        aov3_ss1.loc[:, "np2"], [0.068, 0.210, 0.015, 0.001, 0.029, 0.039, 0.017, np.nan]
    )
    assert_array_equal(
        aov3_ss1.loc[:, "p_unc"], [0.046, 0.0, 0.658, 0.772, 0.429, 0.318, 0.606, np.nan]
    )
    assert_array_equal(
        aov3_ss1.loc[:, "Source"],
        [
            "Sex",
            "Risk",
            "Drug",
            "Sex * Risk",
            "Sex * Drug",
            "Risk * Drug",
            "Sex * Risk * Drug",
            "Residual",
        ],
    )
    # Type 2
    assert_array_equal(
        aov3_ss2.loc[:, "F"], [3.759, 15.169, 0.429, 0.099, 0.739, 1.170, 0.505, np.nan]
    )
    assert_array_equal(
        aov3_ss2.loc[:, "np2"], [0.062, 0.210, 0.015, 0.002, 0.025, 0.039, 0.017, np.nan]
    )
    assert_array_equal(
        aov3_ss2.loc[:, "p_unc"], [0.057, 0.0, 0.653, 0.754, 0.482, 0.318, 0.606, np.nan]
    )

    # Type 3
    assert_array_equal(
        aov3_ss3.loc[:, "F"], [3.910, 15.555, 0.484, 0.079, 0.750, 1.060, 0.505, np.nan]
    )
    assert_array_equal(
        aov3_ss3.loc[:, "np2"], [0.064, 0.214, 0.017, 0.001, 0.026, 0.036, 0.017, np.nan]
    )
    assert_array_equal(
        aov3_ss3.loc[:, "p_unc"], [0.053, 0.0, 0.619, 0.779, 0.477, 0.353, 0.606, np.nan]
    )

    aov3_ss3 = anova(
        dv="Cholesterol", between=["Sex", "Risk", "Drug"], ss_type=3, data=df_aov3, effsize="n2"
    ).round(3)
    assert_array_equal(
        aov3_ss3.loc[:, "n2"], [0.048, 0.189, 0.012, 0.001, 0.018, 0.026, 0.012, np.nan]
    )

    # Column names are never evaluated as code in the model formula (any name is accepted)
    aov3 = anova(dv="Cholesterol", between=["Sex", "Risk", "Drug"], data=df_aov3)
    for names in [
        {"Cholesterol": "C", "Sex": "Q", "Risk": "risk (a, b): 'x'", "Drug": 2},
        {"Sex": "Sex') + __import__('builtins').exit(\"INJECTED\") + C(Q('Risk"},
    ]:
        names = {"Cholesterol": "Cholesterol", "Risk": "Risk", "Drug": "Drug"} | names
        aov_names = anova(
            dv=names["Cholesterol"],
            between=[names["Sex"], names["Risk"], names["Drug"]],
            data=df_aov3.rename(columns=names),
        )
        pd.testing.assert_frame_equal(aov3.drop(columns="Source"), aov_names.drop(columns="Source"))
        sex, risk, drug = names["Sex"], names["Risk"], names["Drug"]
        assert aov_names["Source"].tolist() == [
            sex,
            risk,
            str(drug),
            f"{sex} * {risk}",
            f"{sex} * {drug}",
            f"{risk} * {drug}",
            f"{sex} * {risk} * {drug}",
            "Residual",
        ]


def test_welch_anova(df_pain):
    """Test function welch_anova."""
    # Pain dataset
    aov = welch_anova(dv="Pain threshold", between="Hair color", data=df_pain).round(4)
    # A group with a single observation or zero variance is not supported
    df_one = pd.DataFrame({"g": ["a"] * 5 + ["b"] * 5 + ["c"], "y": np.arange(11.0) ** 2})
    with pytest.raises(ValueError, match="at least two observations"):
        welch_anova(dv="y", between="g", data=df_one)
    with pytest.raises(ValueError, match="non-zero variance"):
        welch_anova(dv="y", between="g", data=df_one.assign(y=[1.0] * 5 + [2, 3, 4, 5, 6, 7]))
    # Compare with JASP
    assert aov.at[0, "ddof1"] == 3
    assert aov.at[0, "ddof2"] == 8.3298
    assert aov.at[0, "F"] == 5.8901
    assert aov.at[0, "p_unc"] == 0.0188
    assert aov.at[0, "np2"] == 0.5760
    # Missing values in the dv or between factor are removed
    df_nan = df_pain.copy()
    df_nan.loc[0, "Hair color"] = np.nan
    df_nan.loc[5, "Pain threshold"] = np.nan
    pd.testing.assert_frame_equal(
        welch_anova(dv="Pain threshold", between="Hair color", data=df_nan),
        welch_anova(dv="Pain threshold", between="Hair color", data=df_nan.dropna()),
    )


def test_rm_anova(df_rm_wide):
    """Test function rm_anova.

    Compare with JAMOVI. As of March 2022, the calculation of the eta-squared is wrong in JASP.

    https://github.com/raphaelvallat/pingouin/issues/251
    """
    # Invalid arguments
    with pytest.raises(ValueError, match="is not a valid choice for 'effsize'"):
        rm_anova(df_rm_wide, effsize="eta")
    with pytest.raises(ValueError, match="Within cannot be empty"):
        rm_anova(dv="Scores", within=[], subject="Subject", data=df)
    with pytest.raises(TypeError, match="'data' must be a pandas DataFrame"):
        rm_anova([1, 2, 3])
    with pytest.raises(ValueError, match="at least 3 non-missing rows"):
        rm_anova(df_rm_wide.iloc[:2])
    with pytest.raises(ValueError, match="at least two columns"):
        rm_anova(df_rm_wide.iloc[:, :1])
    df_nan_within = df.copy()
    df_nan_within.loc[0, "Time"] = np.nan
    with pytest.raises(ValueError, match="missing values in `within`"):
        rm_anova(dv="Scores", within="Time", subject="Subject", data=df_nan_within)
    df_nan_subj = df.copy()
    df_nan_subj.loc[0, "Subject"] = np.nan
    with pytest.raises(ValueError, match="missing values in `subject`"):
        rm_anova(dv="Scores", within="Time", subject="Subject", data=df_nan_subj)

    # Boolean-like correction (e.g. numpy bool) behaves like a Python bool
    aov_true = rm_anova(df_rm_wide, correction=True)
    assert "p_GG_corr" in aov_true.columns
    assert aov_true.equals(rm_anova(df_rm_wide, correction=np.bool_(True)))
    kwargs = dict(dv="Scores", within="Time", subject="Subject", between="Group")
    aov_true = mixed_anova(df, correction=True, **kwargs)
    assert "p_GG_corr" in aov_true.columns
    assert aov_true.equals(mixed_anova(df, correction=np.bool_(True), **kwargs))
    # Columns of the non-detailed output, with and without correction
    aov = rm_anova(
        dv="Scores", within="Time", subject="Subject", data=df, correction=False, detailed=False
    )
    cols = ["Source", "ddof1", "ddof2", "F", "p_unc", "ng2", "eps"]
    assert aov.columns.tolist() == cols
    aov_corr = rm_anova(
        dv="Scores", within="Time", subject="Subject", data=df, correction=True, detailed=False
    )
    assert aov_corr.columns.tolist() == [
        *cols[:5],
        "p_GG_corr",
        *cols[5:],
        "sphericity",
        "W_spher",
        "p_spher",
    ]
    # The correction does not change the uncorrected statistics
    pd.testing.assert_frame_equal(aov_corr[cols], aov)
    assert aov_corr.at[0, "p_GG_corr"] >= aov_corr.at[0, "p_unc"]
    # Compare with JAMOVI
    aov = rm_anova(
        dv="Scores", within="Time", subject="Subject", data=df, correction="auto", detailed=True
    ).round(5)
    assert aov.at[0, "F"] == 3.91280
    assert aov.at[0, "p_unc"] == 0.02263
    assert aov.at[0, "ng2"] == 0.03998

    # Same but with categorical columns
    aov = rm_anova(
        dv="Scores",
        within="Time",
        subject="Subject",
        data=df_cat,
        correction="auto",
        detailed=True,
    ).round(5)
    assert aov.at[0, "F"] == 3.91280
    assert aov.at[0, "p_unc"] == 0.02263
    assert aov.at[0, "ng2"] == 0.03998

    # With different effect sizes
    aov = rm_anova(
        dv="Scores", within="Time", subject="Subject", data=df, correction="auto", effsize="n2"
    ).round(5)
    assert aov.at[0, "n2"] == 0.03998  # n2 == ng2
    aov = rm_anova(
        dv="Scores",
        within="Time",
        subject="Subject",
        data=df,
        correction="auto",
        detailed=True,
        effsize="np2",
    ).round(5)
    assert aov.at[0, "np2"] == 0.06219

    aov = rm_anova(
        dv="Scores", within="Time", subject="Subject", data=df, correction=True, detailed=True
    )
    assert aov["Source"].tolist() == ["Time", "Error"]
    # 60 subjects and 3 levels
    assert aov["DF"].tolist() == [2, 118]
    assert "p_GG_corr" in aov.columns
    # Subjects with missing values are removed (listwise deletion)
    subj_nan = df.loc[df_nan["Scores"].isna(), "Subject"]
    pd.testing.assert_frame_equal(
        rm_anova(dv="Scores", within=["Time"], subject="Subject", data=df_nan),
        rm_anova(
            dv="Scores", within="Time", subject="Subject", data=df[~df["Subject"].isin(subj_nan)]
        ),
    )

    # Using a wide dataframe with NaN and compare with JAMOVI
    data = df_rm_wide
    aov = data.rm_anova(detailed=True, correction=True).round(5)
    assert aov.at[0, "F"] == 5.20065
    assert aov.at[0, "p_unc"] == 0.00656
    assert aov.at[0, "ng2"] == 0.34639
    assert aov.at[0, "eps"] == 0.69433
    assert aov.at[0, "W_spher"] == 0.30678
    assert aov.at[0, "p_GG_corr"] == 0.01670
    # With different effect sizes
    aov = data.rm_anova(detailed=True, correction=True, effsize="n2").round(5)
    assert aov.at[0, "n2"] == 0.34639  # n2 == ng2
    aov = data.rm_anova(detailed=True, correction=True, effsize="np2").round(5)
    assert aov.at[0, "np2"] == 0.39397  # np2 is bigger than n2


def test_rm_anova2():
    """Test function rm_anova2.

    Compare with JAMOVI.
    """
    data = read_dataset("rm_anova2")
    aov = rm_anova(data=data, subject="Subject", within=["Time", "Metric"], dv="Performance").round(
        5
    )
    assert_array_equal(aov.loc[:, "MS"], [828.81667, 682.61667, 112.21667])
    assert_array_equal(aov.loc[:, "F"], [33.85228, 26.95919, 12.63227])
    assert_array_equal(aov.loc[:, "ng2"], [0.25401, 0.35933, 0.08442])
    assert_array_equal(aov.loc[:, "eps"], [1.0, 0.96910, 0.72717])
    # Time has only two levels: sphericity is always met
    assert aov["sphericity"].all()
    assert np.isnan(aov.at[0, "W_spher"])
    assert_array_equal(aov.loc[:, "p_spher"], [1.0, 0.87844, 0.15239])
    assert_array_equal(aov.loc[1:, "W_spher"], [0.96812, 0.6248])

    # With categorical
    data_cat = data.copy()
    data_cat[["Subject", "Time", "Metric"]] = data_cat[["Subject", "Time", "Metric"]].astype(
        "category"
    )
    data_cat["Time"] = data_cat["Time"].cat.add_categories("Casper")
    aov = rm_anova(
        data=data_cat, subject="Subject", within=["Time", "Metric"], dv="Performance"
    ).round(5)
    assert_array_equal(aov.loc[:, "MS"], [828.81667, 682.61667, 112.21667])
    assert_array_equal(aov.loc[:, "F"], [33.85228, 26.95919, 12.63227])
    assert_array_equal(aov.loc[:, "ng2"], [0.25401, 0.35933, 0.08442])
    assert_array_equal(aov.loc[:, "eps"], [1.0, 0.96910, 0.72717])

    # With different effect sizes
    aov = rm_anova(
        data=data, subject="Subject", within=["Time", "Metric"], dv="Performance", effsize="n2"
    ).round(5)
    assert_array_equal(aov.loc[:, "n2"], [0.17080, 0.28134, 0.04625])

    aov = rm_anova(
        data=data, subject="Subject", within=["Time", "Metric"], dv="Performance", effsize="np2"
    ).round(5)
    assert_array_equal(aov.loc[:, "np2"], [0.78998, 0.74972, 0.58395])

    # Non-spherical (3, 3) design: epsilon of the interaction must be computed from the
    # Kronecker product of the contrasts of each factor. Compare with R afex::aov_ez.
    # See https://github.com/raphaelvallat/pingouin/issues/19
    rng = np.random.default_rng(1)
    rows = []
    for s in range(15):
        b = rng.normal()
        for i, fa in enumerate("abc"):
            for j, fb in enumerate("xyz"):
                rows.append(
                    (s, fa, fb, b + 0.5 * i + 0.3 * j * i + rng.normal(0, 0.3 + 0.5 * i * j))
                )
    df33 = pd.DataFrame(rows, columns=["S", "A", "B", "y"])
    aov = rm_anova(data=df33, subject="S", within=["A", "B"], dv="y").round(5)
    assert_array_equal(aov.loc[:, "F"], [53.9024, 3.53315, 3.05294])
    assert_array_equal(aov.loc[:, "eps"], [0.76334, 0.86145, 0.67162])
    assert_array_equal(aov.loc[:, "p_GG_corr"], [0.0, 0.05118, 0.04513])
    # Mauchly's test of sphericity (compare with R afex::aov_ez)
    assert_array_equal(aov.loc[:, "W_spher"], [0.68997, 0.83917, 0.32683])
    assert_array_equal(aov.loc[:, "p_spher"], [0.08962, 0.31991, 0.12972])
    assert aov["sphericity"].all()
    # (3, 4) design: compare with R afex::aov_ez. The p-value of the main effect with 4 levels
    # uses the same chi-square approximation as R (k = n_a * n_b), and therefore very slightly
    # differs from pingouin.sphericity (0.84364) which only sees the main effect.
    rng = np.random.RandomState(123)
    df34 = pd.DataFrame(
        {
            "y": rng.normal(scale=3, size=600),
            "A": np.repeat(["P1", "P2", "P3"], 200),
            "B": np.tile(np.repeat(["A", "B", "C", "D"], 50), 3),
            "S": np.tile(np.tile(np.arange(50), 4), 3),
        }
    )
    aov = rm_anova(data=df34, subject="S", within=["A", "B"], dv="y").round(5)
    assert_array_equal(aov.loc[:, "eps"], [0.99633, 0.97163, 0.85621])
    assert_array_equal(aov.loc[:, "W_spher"], [0.99631, 0.95816, 0.58944])
    assert_array_equal(aov.loc[:, "p_spher"], [0.91519, 0.84365, 0.21311])

    # 2 factors with missing values. Cannot compare with JASP directly
    # because Pingouin applies an automatic removal of missing values
    # (on the last factor). JASP uses a regression-based approach which
    # can handle missing values.
    df2 = read_dataset("rm_missing")
    aov = df2.rm_anova(dv="BOLD", within=["Session", "Time"], subject="Subj")
    # Subjects with a missing value are removed (listwise deletion)
    subj_nan = df2.loc[df2["BOLD"].isna(), "Subj"].unique()
    pd.testing.assert_frame_equal(
        aov,
        df2[~df2["Subj"].isin(subj_nan)].rm_anova(
            dv="BOLD", within=["Session", "Time"], subject="Subj"
        ),
    )
    assert aov["Source"].tolist() == ["Session", "Time", "Session * Time"]
    assert (aov["ddof2"] == df2["Subj"].nunique() - len(subj_nan) - 1).all()

    # Error: more than two factors
    with pytest.raises(ValueError):
        df2.rm_anova(dv="BOLD", within=["Session", "Time", "Wrong"], subject="Subj")
    # Error: missing values in a within factor
    df2.loc[0, "Session"] = np.nan
    with pytest.raises(ValueError, match="missing values in Session"):
        df2.rm_anova(dv="BOLD", within=["Session", "Time"], subject="Subj")


def test_mixed_anova():
    """Test function anova.
    Compare with JASP and ezANOVA.
    """
    with pytest.raises(ValueError, match="is not a valid choice for 'effsize'"):
        mixed_anova(
            dv="Scores", within="Time", subject="Subject", between="Group", data=df, effsize="eta"
        )
    # trigger error when specifying more than one within or between factor
    with pytest.raises(ValueError, match="/pingouin/issues/136"):
        mixed_anova(
            dv="Scores",
            within=["Time"],
            subject="Subject",
            between="Group",
            data=df,
        )

    # Balanced design, two groups, three within factors
    aov = mixed_anova(
        dv="Scores", within="Time", subject="Subject", between="Group", data=df, correction=True
    ).round(5)
    assert_array_equal(aov.loc[:, "SS"], [5.45996, 7.62843, 5.16719])
    assert_array_equal(aov.loc[:, "DF1"], [1, 2, 2])
    assert_array_equal(aov.loc[:, "DF2"], [58, 116, 116])
    assert_array_equal(aov.loc[:, "F"], [5.05171, 4.02739, 2.72800])
    assert_array_equal(aov.loc[:, "np2"], [0.08012, 0.06493, 0.04492])
    # Compare with R afex::aov_ez (= JAMOVI)
    assert_array_equal(aov.loc[1:, "eps"], [0.99812, 0.99812])
    assert_array_equal(aov.loc[1:, "W_spher"], [0.99812, 0.99812])
    assert_array_equal(aov.loc[1:, "p_spher"], [0.94769, 0.94769])
    assert_array_equal(aov.loc[1:, "p_GG_corr"], [0.02044, 0.06966])
    # With categorical: should be the same
    aov = mixed_anova(
        dv="Scores",
        within="Time",
        subject="Subject",
        between="Group",
        data=df_cat,
        correction=True,
    ).round(5)
    assert_array_equal(aov.loc[:, "SS"], [5.45996, 7.62843, 5.16719])
    assert_array_equal(aov.loc[:, "DF1"], [1, 2, 2])
    assert_array_equal(aov.loc[:, "DF2"], [58, 116, 116])
    assert_array_equal(aov.loc[:, "F"], [5.05171, 4.02739, 2.72800])
    assert_array_equal(aov.loc[:, "np2"], [0.08012, 0.06493, 0.04492])
    # Compare with R afex::aov_ez (= JAMOVI)
    assert_array_equal(aov.loc[1:, "eps"], [0.99812, 0.99812])
    assert_array_equal(aov.loc[1:, "W_spher"], [0.99812, 0.99812])
    assert_array_equal(aov.loc[1:, "p_spher"], [0.94769, 0.94769])
    assert_array_equal(aov.loc[1:, "p_GG_corr"], [0.02044, 0.06966])

    # Same with different effect sizes (compare with JAMOVI)
    aov = mixed_anova(
        dv="Scores", within="Time", subject="Subject", between="Group", data=df, effsize="n2"
    ).round(5)
    assert_array_equal(aov.loc[:, "n2"], [0.02862, 0.03998, 0.02708])
    aov = mixed_anova(
        dv="Scores", within="Time", subject="Subject", between="Group", data=df, effsize="ng2"
    ).round(5)
    assert_array_equal(aov.loc[:, "ng2"], [0.03067, 0.04234, 0.02908])

    # With missing values
    df_nan2 = df_nan.copy()
    df_nan2.iloc[158, 0] = np.nan
    aov = mixed_anova(
        dv="Scores",
        within="Time",
        subject="Subject",
        between="Group",
        data=df_nan2,
        correction=True,
    ).round(3)
    assert_array_equal(aov.loc[:, "F"], [5.692, 3.054, 3.502])
    assert_array_equal(aov.loc[:, "np2"], [0.094, 0.053, 0.060])
    # Compare with R afex::aov_ez
    assert aov.at[1, "eps"] == 0.996
    assert aov.at[1, "W_spher"] == 0.996
    assert_array_equal(aov.loc[1:, "p_GG_corr"], [0.051, 0.034])

    # Unbalanced group
    df_unbalanced = df[df["Subject"] <= 54]
    aov = mixed_anova(
        data=df_unbalanced,
        dv="Scores",
        subject="Subject",
        within="Time",
        between="Group",
        correction=True,
    ).round(3)
    assert_array_equal(aov.loc[:, "F"], [3.561, 2.421, 1.828])
    assert_array_equal(aov.loc[:, "np2"], [0.063, 0.044, 0.033])
    # Compare with R afex::aov_ez and JASP
    assert aov.at[1, "eps"] == 0.998
    assert aov.at[1, "W_spher"] == 0.998
    assert_array_equal(aov.loc[1:, "p_GG_corr"], [0.094, 0.166])

    # With three groups and four time points, unbalanced (JASP -- type II)
    df_unbalanced = read_dataset("mixed_anova_unbalanced.csv")
    aov = mixed_anova(
        data=df_unbalanced,
        dv="Scores",
        subject="Subject",
        correction=True,
        within="Time",
        between="Group",
    ).round(4)
    assert_array_equal(aov.loc[:, "DF1"], [2, 3, 6])
    assert_array_equal(aov.loc[:, "DF2"], [23, 69, 69])
    assert_array_equal(aov.loc[:, "F"], [2.3026, 1.7071, 0.8877])
    assert_array_equal(aov.loc[:, "p_unc"], [0.1226, 0.1736, 0.5088])
    assert_array_equal(aov.loc[:, "np2"], [0.1668, 0.0691, 0.0717])
    # Check correction: compare with R afex::aov_ez / ezANOVA
    assert_array_equal(aov.loc[1:, "eps"], [0.9254, 0.9254])
    assert_array_equal(aov.loc[1:, "p_GG_corr"], [0.1779, 0.5031])
    assert_array_equal(aov.loc[1:, "W_spher"], [0.8850, 0.8850])
    assert_array_equal(aov.loc[1:, "p_spher"], [0.7535, 0.7535])

    # Same but with different effect sizes
    aov = mixed_anova(
        data=df_unbalanced,
        dv="Scores",
        subject="Subject",
        within="Time",
        between="Group",
        effsize="n2",
    ).round(4)
    assert_array_equal(aov.loc[:, "n2"], [0.0332, 0.0516, 0.0537])
    aov = mixed_anova(
        data=df_unbalanced,
        dv="Scores",
        subject="Subject",
        within="Time",
        between="Group",
        effsize="ng2",
    ).round(4)
    assert_array_equal(aov.loc[:, "ng2"], [0.0371, 0.0566, 0.0587])

    # Non-spherical data with a strong group x time interaction.
    # Epsilon and Mauchly must be computed from the pooled within-group covariance,
    # and the GG-corrected p-values from the mixed-design F-values.
    # See https://github.com/raphaelvallat/pingouin/issues/524
    rng = np.random.default_rng(0)
    rows = []
    for g, shift in [("A", np.array([0.0, 1.0, 2.0])), ("B", np.array([2.0, 1.0, 0.0]))]:
        for i in range(10):
            base = rng.normal(0, 1)
            e = rng.normal(0, [0.3, 1.0, 2.0])
            for t in range(3):
                rows.append((f"{g}{i}", g, f"T{t}", base + shift[t] + e[t] + 0.5 * t))
    df_spher = pd.DataFrame(rows, columns=["Subject", "Group", "Time", "Scores"])
    aov = mixed_anova(
        data=df_spher,
        dv="Scores",
        subject="Subject",
        within="Time",
        between="Group",
        correction=True,
    ).round(5)
    # Compare with R afex::aov_ez
    assert_array_equal(aov.loc[:, "F"].round(4), [4.3177, 7.8161, 11.7164])
    assert_array_equal(aov.loc[1:, "eps"], [0.73320, 0.73320])
    assert_array_equal(aov.loc[1:, "W_spher"], [0.63611, 0.63611])
    assert_array_equal(aov.loc[1:, "p_spher"], [0.02138, 0.02138])
    assert_array_equal(aov.loc[1:, "p_GG_corr"], [0.00454, 0.00067])
    assert not aov.at[1, "sphericity"]
    # correction="auto" applies the correction since sphericity is violated
    aov_auto = mixed_anova(
        data=df_spher, dv="Scores", subject="Subject", within="Time", between="Group"
    ).round(5)
    assert_array_equal(aov_auto.loc[1:, "p_GG_corr"], [0.00454, 0.00067])

    # No correction
    aov = mixed_anova(
        data=df_spher,
        dv="Scores",
        subject="Subject",
        within="Time",
        between="Group",
        correction=False,
    )
    assert "p_GG_corr" not in aov.columns
    assert "W_spher" not in aov.columns

    # Only two repeated measures: sphericity is always met, no correction
    df_two = df[df["Time"] != "January"]
    for correction in [True, "auto"]:
        aov = mixed_anova(
            data=df_two,
            dv="Scores",
            subject="Subject",
            within="Time",
            between="Group",
            correction=correction,
        )
        assert "p_GG_corr" not in aov.columns
        assert_array_equal(aov.loc[1:, "eps"], [1.0, 1.0])

    # With overlapping subject IDs in the between-subject groups
    df_overlap = df.copy()
    df_overlap["Subject"] = df_overlap.groupby(["Group"], group_keys=False)["Subject"].apply(
        lambda x: x - x.min()
    )
    with pytest.raises(ValueError):
        mixed_anova(dv="Scores", within="Time", subject="Subject", between="Group", data=df_overlap)

    df_overlap = df.copy()
    df_overlap["Subject"] = df_overlap["Subject"].replace(57, 3)
    with pytest.raises(ValueError):
        mixed_anova(dv="Scores", within="Time", subject="Subject", between="Group", data=df_overlap)


def test_ancova():
    """Test function ancovan.
    Compare with JASP.
    """
    df = read_dataset("ancova")
    # With one covariate, balanced design, no missing values
    aov = ancova(data=df, dv="Scores", covar="Income", between="Method").round(4)
    assert_array_equal(aov["DF"], [3, 1, 31])
    assert_array_equal(aov["F"], [3.3365, 29.4194, np.nan])
    assert_array_equal(aov["p_unc"], [0.0319, 0.000, np.nan])
    # Unused levels of a categorical factor are ignored
    df_cat = df.assign(
        Method=pd.Categorical(df["Method"], categories=[*df["Method"].unique(), "X"])
    )
    aov_cat = ancova(data=df_cat, dv="Scores", covar="Income", between="Method").round(4)
    pd.testing.assert_frame_equal(aov, aov_cat)
    assert_array_equal(aov["np2"], [0.2441, 0.4869, np.nan])
    aov = ancova(data=df, dv="Scores", covar="Income", between="Method", effsize="n2").round(4)
    assert_array_equal(aov["n2"], [0.1421, 0.4177, np.nan])
    # Invalid arguments
    kwargs = dict(dv="Scores", covar="Income", between="Method")
    with pytest.raises(ValueError, match="is not a valid choice for 'effsize'"):
        ancova(data=df, effsize="eta", **kwargs)
    with pytest.raises(TypeError, match="'data' must be a pandas DataFrame"):
        ancova(data=df.to_numpy(), **kwargs)
    with pytest.raises(TypeError, match="between must be a string"):
        ancova(data=df, dv="Scores", covar="Income", between=["Method"])
    with pytest.raises(ValueError, match="Wrong is not in data"):
        ancova(data=df, dv="Wrong", covar="Income", between="Method")
    with pytest.raises(ValueError, match="Wrong is not in data"):
        ancova(data=df, dv="Scores", covar="Income", between="Wrong")
    with pytest.raises(TypeError, match="'covar' must be a str or a list"):
        ancova(data=df, dv="Scores", covar=1, between="Method")
    with pytest.raises(ValueError, match="covariate Wrong is not in data"):
        ancova(data=df, dv="Scores", covar="Wrong", between="Method")
    with pytest.raises(ValueError, match="covariate Method is not numeric"):
        ancova(data=df, dv="Scores", covar="Method", between="Method")
    # With one covariate, missing values and unbalanced design
    df.loc[[1, 2], "Scores"] = np.nan
    aov = ancova(data=df, dv="Scores", covar=["Income"], between="Method").round(4)
    assert_array_equal(aov["DF"], [3, 1, 29])
    assert_array_equal(aov["F"], [3.1471, 19.7811, np.nan])
    assert_array_equal(aov["p_unc"], [0.0400, 0.0001, np.nan])
    assert_array_equal(aov["np2"], [0.2456, 0.4055, np.nan])
    # With two covariates, missing values and unbalanced design
    aov = ancova(data=df, dv="Scores", covar=["Income", "BMI"], between="Method").round(4)
    assert_array_equal(aov["DF"], [3, 1, 1, 28])
    assert_array_equal(aov["F"], [3.0186, 19.6045, 1.2279, np.nan])
    assert_array_equal(aov["p_unc"], [0.0464, 0.0001, 0.2772, np.nan])
    assert_array_equal(aov["np2"], [0.2444, 0.4118, 0.0420, np.nan])
    # Same but using standard eta-squared
    aov = ancova(
        data=df, dv="Scores", covar=["Income", "BMI"], between="Method", effsize="n2"
    ).round(4)
    assert_array_equal(aov["n2"], [0.1564, 0.3387, 0.0212, np.nan])
    # A single covariate can be passed as a string or a list
    pd.testing.assert_frame_equal(
        ancova(data=df, dv="Scores", covar="Income", between="Method"),
        ancova(data=df, dv="Scores", covar=["Income"], between="Method"),
    )
    # Column names are never evaluated as code in the model formula (any name is accepted)
    aov = ancova(data=df, dv="Scores", covar=["Income", "BMI"], between="Method")
    names = {
        "Scores": "C",
        "Method": "Q",
        "Income": "family's income",
        "BMI": "BMI') + __import__('builtins').exit(\"INJECTED\") + Q('Income",
    }
    aov_names = ancova(
        data=df.rename(columns=names),
        dv="C",
        covar=[names["Income"], names["BMI"]],
        between="Q",
    )
    assert aov_names["Source"].tolist() == ["Q", names["Income"], names["BMI"], "Residual"]
    pd.testing.assert_frame_equal(aov.drop(columns="Source"), aov_names.drop(columns="Source"))
    assert aov_names.bw_ == aov.bw_


# SciPy warns about catastrophic cancellation for zero-variance data; the results are what matter
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize(
    "x",
    [np.arange(4.0), np.array([0.1, 0.2, 0.3, 0.7]), np.array([100.0, 200.0, 300.0, 700.0])],
)
@pytest.mark.parametrize("shift", [-0.1, 1])
@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
def test_constant_difference(x, shift, paired, alternative):
    # Paired x + shift vs x, or one-sample x + shift vs mean x, has a constant difference. As
    # floats, (x + 0.1) - x varies by a few ulps, which an exact zero-variance check would miss.
    # Those ulps scale with x, not with the shift, hence the large-valued x. The one-sample case
    # tests x.max() + shift against a population mean of x.max(), at each scale.
    if paired:
        result = ttest(x + shift, x, paired=True, alternative=alternative)
        center = shift
    else:
        result = ttest(np.full(4, x.max() + shift), x.max(), alternative=alternative)
        center = x.max() + shift
    expected = (
        alternative == "two-sided"
        or (alternative == "greater" and shift > 0)
        or (alternative == "less" and shift < 0)
    )
    assert result.loc["T_test", "power"] == float(expected)
    lower = -np.inf if alternative == "less" else center
    upper = np.inf if alternative == "greater" else center
    assert_allclose(result.loc["T_test", "CI95"], [lower, upper])
    if alternative == "two-sided":
        assert float(result.loc["T_test", "BF10"]) > 1e10
