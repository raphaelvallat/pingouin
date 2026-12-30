"""Test pingouin to Pandas methods.

Authors
- Nicolas Legrand <nicolaslegrand21@gmail.com>
- Raphael Vallat <raphaelvallat9@gmail.com>
"""

import numpy as np
import pandas as pd
import pytest

import pingouin as pg


@pytest.fixture(scope="module")
def df():
    return pg.read_dataset("mixed_anova")


@pytest.fixture(scope="module")
def df_aov3():
    return pg.read_dataset("anova3_unbalanced")


@pytest.fixture(scope="module")
def df_anc():
    return pg.read_dataset("ancova")


@pytest.fixture(scope="module")
def df_corr():
    return pg.read_dataset("pairwise_corr").iloc[:, 1:]


@pytest.fixture(scope="module")
def data():
    return pg.read_dataset("mediation")


def test_pandas(df, df_aov3, df_anc, df_corr, data):
    """Test pandas method."""
    # Test the ANOVA (Pandas)
    aov = df.anova(dv="Scores", between="Group", detailed=True)
    assert aov.equals(pg.anova(dv="Scores", between="Group", detailed=True, data=df))
    aov3_ss1 = df_aov3.anova(dv="Cholesterol", between=["Sex", "Drug"], ss_type=1)
    aov3_ss2 = df_aov3.anova(dv="Cholesterol", between=["Sex", "Drug"], ss_type=2)
    aov3_ss2_pg = pg.anova(dv="Cholesterol", between=["Sex", "Drug"], data=df_aov3, ss_type=2)
    assert not aov3_ss1.equals(aov3_ss2)
    assert aov3_ss2.round(3).equals(aov3_ss2_pg.round(3))

    # Test the Welch ANOVA (Pandas)
    aov = df.welch_anova(dv="Scores", between="Group")
    assert aov.equals(pg.welch_anova(dv="Scores", between="Group", data=df))

    # Test the ANCOVA
    aov = df_anc.ancova(dv="Scores", covar="Income", between="Method").round(3)
    assert aov.equals(
        pg.ancova(data=df_anc, dv="Scores", covar="Income", between="Method").round(3)
    )

    # Test the repeated measures ANOVA (Pandas)
    aov = df.rm_anova(dv="Scores", within="Time", subject="Subject", detailed=True)
    assert aov.equals(
        pg.rm_anova(dv="Scores", within="Time", subject="Subject", detailed=True, data=df)
    )

    # FDR-corrected post hocs with Hedges'g effect size
    ttests = df.pairwise_tests(
        dv="Scores", within="Time", subject="Subject", padjust="fdr_bh", effsize="hedges"
    )
    assert ttests.equals(
        pg.pairwise_tests(
            dv="Scores",
            within="Time",
            subject="Subject",
            padjust="fdr_bh",
            effsize="hedges",
            data=df,
        )
    )

    # Pairwise Tukey
    tukey = df.pairwise_tukey(dv="Scores", between="Group")
    assert tukey.equals(pg.pairwise_tukey(data=df, dv="Scores", between="Group"))

    # Pairwise Games-Howell
    gh = df.pairwise_gameshowell(dv="Scores", between="Group")
    assert gh.equals(pg.pairwise_gameshowell(data=df, dv="Scores", between="Group"))

    # Test two-way mixed ANOVA
    aov = df.mixed_anova(
        dv="Scores", between="Group", within="Time", subject="Subject", correction=False
    )
    assert aov.equals(
        pg.mixed_anova(
            dv="Scores",
            between="Group",
            within="Time",
            subject="Subject",
            correction=False,
            data=df,
        )
    )

    # Test pairwise correlations
    corrs = data.pairwise_corr(columns=["X", "M", "Y"], method="spearman")
    corrs2 = pg.pairwise_corr(data=data, columns=["X", "M", "Y"], method="spearman")
    assert corrs["r"].equals(corrs2["r"])

    # Test partial correlation
    corrs = data.partial_corr(x="X", y="Y", covar="M", method="spearman")
    corrs2 = pg.partial_corr(x="X", y="Y", covar="M", method="spearman", data=data)
    assert corrs["r"].equals(corrs2["r"])

    # Test partial correlation matrix (compare with the ppcor package)
    corrs = data.iloc[:, :5].pcorr().round(3)
    np.testing.assert_array_equal(corrs.iloc[0, :].to_numpy(), [1, 0.392, 0.06, -0.014, -0.149])
    # Now compare against Pingouin's own partial_corr function
    corrs = data[["X", "Y", "M"]].pcorr()
    corrs2 = data.partial_corr(x="X", y="Y", covar="M")
    assert np.isclose(corrs.at["X", "Y"], corrs2.at["pearson", "r"])
    # All off-diagonal values must be within [-1, 1] (clipping, improvement #7)
    assert (corrs.values >= -1).all() and (corrs.values <= 1).all()
    # Rank-deficient covariance matrix raises UserWarning (improvement #3)
    data_rank = data[["X", "Y", "M"]].copy()
    data_rank["M2"] = data_rank["M"] + data_rank["X"]  # Perfect linear combination
    with pytest.warns(UserWarning, match="rank-deficient"):
        data_rank.pcorr()

    # Test rcorr (correlation matrix with p-values)
    # We compare against Pingouin pairwise_corr function
    corrs = df_corr.rcorr(padjust="holm", decimals=4)
    corrs2 = df_corr.pairwise_corr(padjust="holm").round(4)
    assert corrs.at["Neuroticism", "Agreeableness"] == "*"
    assert corrs.at["Agreeableness", "Neuroticism"] == str(corrs2.at[2, "r"])
    corrs = df_corr.rcorr(padjust="holm", stars=False, decimals=4)
    assert corrs.at["Neuroticism", "Agreeableness"] == str(corrs2.at[2, "p_corr"].round(4))
    corrs = df_corr.rcorr(upper="n", decimals=5)
    corrs2 = df_corr.pairwise_corr().round(5)
    assert corrs.at["Extraversion", "Openness"] == corrs2.at[4, "n"]
    assert corrs.at["Openness", "Extraversion"] == str(corrs2.at[4, "r"])
    # The method is passed to pairwise_corr
    corrs = df_corr.rcorr(method="spearman", decimals=4)
    corrs2 = df_corr.pairwise_corr(method="spearman").round(4)
    assert corrs.at["Openness", "Extraversion"] == str(corrs2.at[4, "r"])
    assert df_corr.rcorr().equals(pg.rcorr(df_corr))

    # Test mediation analysis
    med = data.mediation_analysis(x="X", m="M", y="Y", seed=42, n_boot=500)
    np.testing.assert_array_equal(
        med.loc[:, "coef"].round(4).to_numpy(), [0.5610, 0.6542, 0.3961, 0.0396, 0.3565]
    )


@pytest.mark.parametrize("sparse", [False, True])
def test_pcorr_boolean(sparse):
    """Boolean columns are 0/1 covariates, as in ppcor::pcor (see tests/R/test_correlation.R)."""
    data = pg.read_dataset("penguins")[["species", "bill_length_mm", "bill_depth_mm"]].dropna()
    data = data.join(pd.get_dummies(data["species"], drop_first=True, sparse=sparse))
    corrs = data.pcorr()
    np.testing.assert_allclose(corrs.iloc[0], [1, 0.5278776224, 0.8268043623, 0.8184482832])
    # Constant columns are NaN and do not affect the others. Here, Gentoo once its rows are excluded
    # (in second position, pinv returns rounding errors for it), and 0.1 (its std is 1e-17, not 0).
    cols = ["bill_length_mm", "Gentoo", "bill_depth_mm", "Chinstrap"]
    data = data.loc[data["species"] != "Gentoo", cols].assign(constant=0.1)
    with pytest.warns(UserWarning, match="rank-deficient"):
        corrs = data.pcorr()
    np.testing.assert_allclose(corrs.iloc[0], [1, np.nan, 0.4767384244, 0.8766031607, np.nan])


def test_registered_methods(df):
    """Test that the data-first functions are registered as DataFrame methods."""
    methods = [
        "anova",
        "ancova",
        "box_m",
        "chi2_independence",
        "chi2_mcnemar",
        "cochran",
        "cronbach_alpha",
        "dichotomous_crosstab",
        "epsilon",
        "friedman",
        "homoscedasticity",
        "intraclass_corr",
        "kruskal",
        "linear_regression",
        "logistic_regression",
        "mediation_analysis",
        "mixed_anova",
        "normality",
        "pairwise_corr",
        "pairwise_gameshowell",
        "pairwise_tests",
        "pairwise_tukey",
        "partial_corr",
        "pcorr",
        "ptests",
        "rcorr",
        "rm_anova",
        "rm_corr",
        "sphericity",
        "welch_anova",
    ]
    for name in methods:
        assert getattr(pd.DataFrame, name) is getattr(pg, name), name
    # The DataFrame is passed as the first argument
    pd.testing.assert_frame_equal(
        df.kruskal(dv="Scores", between="Group"),
        pg.kruskal(data=df, dv="Scores", between="Group"),
    )
    pd.testing.assert_frame_equal(
        df.normality(dv="Scores", group="Group"),
        pg.normality(df, dv="Scores", group="Group"),
    )
