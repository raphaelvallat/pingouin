
    >>> import pandas as pd
    >>> import pingouin as pg
    >>> from scipy.stats import multivariate_normal as mvn
    >>> data = pd.DataFrame(mvn.rvs(size=(100, 3), random_state=42), columns=["A", "B", "C"])
    >>> data["group"] = [1] * 25 + [2] * 25 + [3] * 25 + [4] * 25
    >>> data.head()
              A         B         C  group
    0  0.496714 -0.138264  0.647689      1
    1  1.523030 -0.234153 -0.234137      1
    2  1.579213  0.767435 -0.469474      1
    3  0.542560 -0.463418 -0.465730      1
    4  0.241962 -1.913280 -1.724918      1


    >>> pg.box_m(data, dvs=["A", "B", "C"], group="group")
              Chi2    df      pval  equal_cov
    box  11.634185  18.0  0.865537       True


    2. Box M test with 3 dependent variables of 2 groups (unequal sample size)


    >>> data = pd.DataFrame(mvn.rvs(size=(30, 2), random_state=42), columns=["A", "B"])
    >>> data["group"] = [1] * 20 + [2] * 10
    >>> pg.box_m(data, dvs=["A", "B"], group="group")
             Chi2   df      pval  equal_cov
    box  0.706709  3.0  0.871625       True
    """
    # Safety checks
    from scipy.stats import chi2


    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"'data' must be a pandas DataFrame, but received {type(data).__name__}.")
    if group not in data.columns:
        raise ValueError("The grouping variable is not in data.")
    if not set(dvs).issubset(data.columns):
        raise ValueError("The DVs are not in data.")
    # Missing values are removed listwise within each group so that the
    # covariance matrices and sample sizes are based on the same observations.
    grp = data.loc[data[dvs].notna().all(axis=1)].groupby(group, observed=True)[dvs]
    if grp.ngroups <= 1:
        raise ValueError("Data must have at least two groups.")


    # Calculate covariance matrix and descriptive statistics
    # - n_covs is the number of covariance matrices
    # - n_dvs is the number of variables
    # - n_samp is the number of samples in each covariance matrix
    # - nobs is the total number of observations
    covs = grp.cov(numeric_only=True)
    n_covs, n_dvs = covs.index.levshape
    n_samp = grp.count().iloc[:, 0].to_numpy()  # NaN are excluded by .count
    nobs = n_samp.sum()
    v = n_samp - 1


    # Calculate pooled covariance matrix (S) and log-likelihood ratio
    covs = covs.to_numpy().reshape(n_covs, n_dvs, -1)
    S = (covs * v[..., None, None]).sum(axis=0) / (nobs - n_covs)
    S_sign, S_logdet = np.linalg.slogdet(S)
    signs, logdets = np.linalg.slogdet(covs)
    # Keep invalid negative determinants from becoming valid log-absolute-determinants.
    if S_sign < 0 or np.any(signs < 0):  # pragma: no cover
        log_M = np.nan
    else:
        log_M = ((logdets - S_logdet) * (v / 2)).sum()


    # Calculate C in reference [1] (page 257-259)
    if len(np.unique(n_samp)) == 1:
        # All groups have same number of samples
        c = ((n_covs + 1) * (2 * n_dvs**2 + 3 * n_dvs - 1)) / (
            6 * n_covs * (n_dvs + 1) * (nobs / n_covs - 1)
        )
    else:
        # Unequal sample size
        c = (2 * n_dvs**2 + 3 * n_dvs - 1) / (6 * (n_dvs + 1) * (n_covs - 1))
        c *= (1 / v).sum() - 1 / v.sum()


    # Calculate U statistics and degree of fredom
    u = -2 * (1 - c) * log_M
    df = 0.5 * n_dvs * (n_dvs + 1) * (n_covs - 1)
    p = chi2.sf(u, df)
    equal_cov = True if p > alpha else False
    stats = pd.DataFrame(
        index=["box"], data={"Chi2": [u], "df": [df], "pval": [p], "equal_cov": [equal_cov]}
    )
    return _postprocess_dataframe(stats)

