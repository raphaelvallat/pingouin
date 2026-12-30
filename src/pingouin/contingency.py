# Date: May 2019
import numbers
import warnings

import numpy as np
import pandas as pd
from scipy.stats import binom, chisquare, power_divergence
from scipy.stats import chi2 as sp_chi2
from scipy.stats.contingency import expected_freq

from .power import power_chi2
from .utils import _postprocess_dataframe, _register_dataframe_method

__all__ = ["chi2_gof", "chi2_independence", "chi2_mcnemar", "dichotomous_crosstab"]


###############################################################################
# CHI-SQUARED TESTS
###############################################################################


def chi2_gof(observed, expected=None, *, ddof=0):
    """
    Pearson's chi-square goodness-of-fit test for categorical counts.

    Parameters
    ----------
    observed : array_like
        One-dimensional observed counts, in category order. Counts must be
        finite and nonnegative, with a positive total and at least two
        categories.
    expected : array_like, optional
        One-dimensional expected counts, in the same category order as
        ``observed``. Counts must be finite and strictly positive, with the
        same total as the observed counts (up to floating-point tolerance).
        If omitted, all categories are assumed equally likely. To use
        hypothesized probabilities, multiply them by the total observed count.
        Masked entries are rejected in either input.
    ddof : int, optional
        Nonnegative adjustment to the degrees of freedom. The default is
        zero. The resulting degrees of freedom, ``len(observed) - 1 - ddof``,
        must be positive.

    Returns
    -------
    stats : :py:class:`pandas.DataFrame`
        A one-row DataFrame with ``'chi2'`` (test statistic), ``'dof'``
        (degrees of freedom), and ``'pval'`` (p-value).

    See Also
    --------
    chi2_independence : Chi-square test of independence in a contingency table.
    chi2_mcnemar : McNemar's test for paired binary observations.

    Notes
    -----
    The null hypothesis is that independent observations come from a
    categorical distribution with specified probabilities. For example, if
    the null probabilities are 0.5, 0.3 and 0.2 and there are 50 observations,
    the expected counts are 25, 15 and 10.

    For :math:`k` categories, Pearson's statistic is

    .. math::

        X^2 = \\sum_{i=1}^{k} \\frac{(O_i - E_i)^2}{E_i},

    where :math:`O_i` and :math:`E_i` are the observed and expected counts in
    category :math:`i`. The p-value is the upper-tail probability of a
    chi-square distribution with ``k - 1 - ddof`` degrees of freedom. This
    function wraps :py:func:`scipy.stats.chisquare` for one sample.

    The chi-square approximation can be unreliable with sparse counts. A
    warning is issued if any expected count is below five. If parameters
    were estimated from the data, the appropriate degrees of freedom depend
    on how they were fitted. If the usual chi-square approximation applies
    after efficient maximum likelihood estimation, set ``ddof`` to the number
    of fitted parameters. Do not use this test for paired or repeated
    observations.

    Examples
    --------
    Test whether four categories are equally likely.

    >>> import pingouin as pg
    >>> pg.chi2_gof([18, 22, 20, 20]).round(3)
       chi2  dof  pval
    0   0.4    3  0.94

    Test a hypothesized 5:3:2 ratio among 50 observations.

    >>> pg.chi2_gof([28, 17, 5], expected=[25, 15, 10]).round(3)
        chi2  dof   pval
    0  3.127    2  0.209
    """
    if np.ma.is_masked(observed):
        raise ValueError("observed counts must not contain masked entries.")
    observed = np.asarray(observed)
    if observed.ndim != 1 or observed.size < 2:
        raise ValueError("observed must be one-dimensional with at least two counts.")
    if observed.dtype.kind not in "iuf":
        raise ValueError("observed counts must be finite real numbers.")
    # Keep the double-precision tolerance and allow for rounding before conversion.
    rtol = np.sqrt(np.finfo(float).eps)
    if observed.dtype.kind == "f":
        rtol = max(rtol, 2 * float(np.finfo(observed.dtype).eps))
    with np.errstate(over="ignore"):
        observed = observed.astype(float)
        total = observed.sum()
    if not np.isfinite(total) or total <= 0 or (observed < 0).any():
        raise ValueError("observed counts must be nonnegative with a finite positive total.")

    if expected is None:
        expected = np.full(observed.size, total / observed.size)
    else:
        if np.ma.is_masked(expected):
            raise ValueError("expected counts must not contain masked entries.")
        expected = np.asarray(expected)
        if expected.shape != observed.shape:
            raise ValueError("expected must have the same shape as observed.")
        if expected.dtype.kind not in "iuf":
            raise ValueError("expected counts must be finite real numbers.")
        if expected.dtype.kind == "f":
            rtol = max(rtol, 2 * float(np.finfo(expected.dtype).eps))
        with np.errstate(over="ignore"):
            expected = expected.astype(float)
    if (expected <= 0).any():
        raise ValueError("expected counts must be strictly positive.")
    with np.errstate(over="ignore"):
        expected_total = expected.sum()
    if not np.isfinite(expected_total):
        raise ValueError("expected counts must have a finite total.")
    if abs(total - expected_total) > rtol * min(total, expected_total):
        raise ValueError("observed and expected counts must have the same total.")

    if (
        isinstance(ddof, (bool, np.bool_))
        or not isinstance(ddof, numbers.Integral)
        or not 0 <= ddof < observed.size - 1
    ):
        raise ValueError("ddof must be a nonnegative integer leaving positive degrees of freedom.")
    ddof = int(ddof)

    chi2, pval = chisquare(observed, expected, ddof=ddof, sum_check=False)
    if (expected < 5).any():
        warnings.warn("Low count: some expected counts are less than 5.", UserWarning, stacklevel=2)

    dof = observed.size - 1 - ddof
    return _postprocess_dataframe(pd.DataFrame({"chi2": [chi2], "dof": [dof], "pval": [pval]}))


@_register_dataframe_method
def chi2_independence(data, x, y, correction=True):
    """
    Chi-squared independence tests between two categorical variables.

    The test is computed for different values of :math:`\\lambda`: 1, 2/3, 0,
    -1/2, -1 and -2 (Cressie and Read, 1984).

    Parameters
    ----------
    data : :py:class:`pandas.DataFrame`
        The dataframe containing the ocurrences for the test.
    x, y : string
        The variables names for the Chi-squared test. Must be names of columns
        in ``data``.
    correction : bool
        Whether to apply Yates' correction when the degree of freedom of the
        observed contingency table is 1 (Yates 1934).

    Returns
    -------
    expected : :py:class:`pandas.DataFrame`
        The expected contingency table of frequencies.
    observed : :py:class:`pandas.DataFrame`
        The (corrected or not) observed contingency table of frequencies.
    stats : :py:class:`pandas.DataFrame`
        The test summary, containing seven columns:

        * ``'test'``: The statistic name
        * ``'lambda'``: The :math:`\\lambda` value used for the power\
                        divergence statistic
        * ``'chi2'``: The test statistic
        * ``'dof'``: The degrees of freedom
        * ``'pval'``: The p-value of the test
        * ``'cramer'``: The Cramer's V effect size
        * ``'power'``: The achieved power of the test at alpha = 0.05,
          computed with Cohen's :math:`w = \\sqrt{\\chi^2 / n}`, not
          Cramer's V. The two differ when both dimensions of the table
          exceed 2, so power cannot be reproduced from ``'cramer'`` then.
          On 2x2 tables with ``correction=True``, the power is computed
          from the statistic of the uncorrected table (Yates' correction
          applies to the reported ``'chi2'`` and ``'pval'`` only), while
          ``'cramer'`` uses the corrected statistic. When the statistic
          is not finite, the power is 1 if chi2 is infinite and NaN
          otherwise.

    Notes
    -----
    From Wikipedia:

    *The chi-squared test is used to determine whether there is a significant
    difference between the expected frequencies and the observed frequencies
    in one or more categories.*

    As application examples, this test can be used to *i*) evaluate the
    quality of a categorical variable in a classification problem or to *ii*)
    check the similarity between two categorical variables. In the first
    example, a good categorical predictor and the class column should present
    high :math:`\\chi^2` and low p-value. In the second example, similar
    categorical variables should present low :math:`\\chi^2` and high p-value.

    This function is a wrapper around the
    :py:func:`scipy.stats.power_divergence` function.

    .. warning :: As a general guideline for the consistency of this test, the
        observed and the expected contingency tables should not have cells
        with frequencies lower than 5.

    References
    ----------
    .. [1] Cressie, N., & Read, T. R. (1984). Multinomial goodness‐of‐fit
           tests. Journal of the Royal Statistical Society: Series B
           (Methodological), 46(3), 440-464.

    .. [2] Yates, F. (1934). Contingency Tables Involving Small Numbers and the
           :math:`\\chi^2` Test. Supplement to the Journal of the Royal
           Statistical Society, 1, 217-235.

    Examples
    --------
    Let's see if gender is a good categorical predictor for the presence of
    heart disease.

    >>> import pingouin as pg
    >>> data = pg.read_dataset('chi2_independence')
    >>> data['sex'].value_counts(ascending=True)
    sex
    0     96
    1    207
    Name: count, dtype: int64

    If gender is not a good predictor for heart disease, we should expect the
    same 96:207 ratio across the target classes.

    >>> expected, observed, stats = pg.chi2_independence(data, x='sex',
    ...                                                  y='target')
    >>> expected
    target          0           1
    sex
    0       43.722772   52.277228
    1       94.277228  112.722772

    Let's see what the data tells us.

    >>> observed
    target      0     1
    sex
    0        24.5  71.5
    1       113.5  93.5

    The proportion is lower on the class 0 and higher on the class 1. The
    tests should be sensitive to this difference.

    >>> stats.round(3)
                     test  lambda    chi2  dof  pval  cramer  power
    0             pearson   1.000  22.717  1.0   0.0   0.274  0.998
    1        cressie-read   0.667  22.931  1.0   0.0   0.275  0.998
    2      log-likelihood   0.000  23.557  1.0   0.0   0.279  0.999
    3       freeman-tukey  -0.500  24.220  1.0   0.0   0.283  0.999
    4  mod-log-likelihood  -1.000  25.071  1.0   0.0   0.288  0.999
    5              neyman  -2.000  27.458  1.0   0.0   0.301  1.000

    Very low p-values indeed. The gender qualifies as a good predictor for the
    presence of heart disease on this dataset.
    """
    # Python code inspired by SciPy's chi2_contingency
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"'data' must be a pandas DataFrame, but received {type(data).__name__}.")
    for name, col in (("x", x), ("y", y)):
        if not isinstance(col, (str, int)):
            raise TypeError(f"'{name}' must be a string or int, but received {type(col).__name__}.")
    if not all(col in data.columns for col in (x, y)):
        raise ValueError("columns are not in dataframe.")
    if not isinstance(correction, bool):
        raise TypeError(
            f"'correction' must be a boolean, but received {type(correction).__name__}."
        )

    observed = pd.crosstab(data[x], data[y])

    if observed.size == 0:
        raise ValueError("No data; observed has size 0.")

    expected = pd.DataFrame(expected_freq(observed), index=observed.index, columns=observed.columns)

    # All count frequencies should be at least 5
    for df, name in zip([observed, expected], ["observed", "expected"], strict=True):
        if (df < 5).any(axis=None):
            warnings.warn(f"Low count on {name} frequencies.", stacklevel=2)

    dof = float(expected.size - sum(expected.shape) + expected.ndim - 1)

    # Number of observations in the table (rows with missing values are dropped by crosstab)
    n = observed.to_numpy().sum()

    # The table before Yates' correction (the correction below rebinds
    # `observed`, so this keeps the uncorrected values): achieved power is
    # computed from Cohen's w of the observed proportions (see the loop below).
    observed_raw = observed

    if dof == 1 and correction:
        # Adjust `observed` according to Yates' correction for continuity. Same as
        # scipy.stats.chi2_contingency, the correction cannot exceed the observed deviation.
        diff = expected - observed
        observed = observed + np.sign(diff) * np.minimum(0.5, np.abs(diff))

    ddof = observed.size - 1 - dof
    dof_cramer = min(expected.shape) - 1
    tests = {
        "pearson": 1.0,
        "cressie-read": 2 / 3,
        "log-likelihood": 0.0,
        "freeman-tukey": -1 / 2,
        "mod-log-likelihood": -1.0,
        "neyman": -2.0,
    }
    stats = []
    for name, lambda_ in tests.items():
        if dof == 0:
            chi2, p, cramer, power = 0.0, 1.0, np.nan, np.nan
        else:
            chi2, p = power_divergence(
                observed.to_numpy(), expected.to_numpy(), ddof=ddof, axis=None, lambda_=lambda_
            )
            cramer = np.sqrt(chi2 / (n * dof_cramer))
            if dof == 1 and correction:
                # Yates' correction was applied to `observed` above, but it
                # only applies to the reported chi2 statistic and p-value:
                # Cohen's w (and hence the power) is computed from the
                # statistic of the original, uncorrected table.
                chi2_raw = power_divergence(
                    observed_raw.to_numpy(),
                    expected.to_numpy(),
                    ddof=ddof,
                    axis=None,
                    lambda_=lambda_,
                )[0]
                w = np.sqrt(chi2_raw / n)
                if not np.isfinite(w) and np.isfinite(chi2):
                    # A zero cell makes the uncorrected statistic non-finite
                    # for lambda < 0, while the Yates-corrected statistic is
                    # finite: fall back to the corrected effect size so the
                    # power stays finite and consistent with the reported
                    # chi2 and p-value.
                    w = np.sqrt(chi2 / n)
            else:
                w = np.sqrt(chi2 / n)
            # The statistics with lambda < 0 are undefined when an observed
            # cell is zero, which gives a non-finite chi2: the power is then
            # 1 when chi2 is infinite, and NaN otherwise.
            if np.isfinite(w):
                power = power_chi2(dof=dof, w=w, n=n, alpha=0.05)
            else:
                power = 1.0 if np.isinf(w) else np.nan
        stats.append(
            {
                "test": name,
                "lambda": lambda_,
                "chi2": chi2,
                "dof": dof,
                "pval": p,
                "cramer": cramer,
                "power": power,
            }
        )

    return expected, observed, _postprocess_dataframe(pd.DataFrame(stats))


@_register_dataframe_method
def chi2_mcnemar(data, x, y, correction=True):
    """
    Performs the exact and approximated versions of McNemar's test.

    Parameters
    ----------
    data : :py:class:`pandas.DataFrame`
        The dataframe containing the ocurrences for the test. Each row must
        represent either a subject or a pair of subjects.
    x, y : string
        The variables names for the McNemar's test. Must be names of columns
        in ``data``.

        If each row of ``data`` represents a subject, then ``x`` and ``y`` must
        be columns containing dichotomous measurements in two different
        contexts. For instance: the presence of pain before and after a certain
        treatment.

        If each row of ``data`` represents a pair of subjects, then ``x`` and
        ``y`` must be columns containing dichotomous measurements for each of
        the subjects. For instance: a positive response to a certain drug in
        the control group and in the test group, supposing that each pair
        contains a subject in each group.

        The 2x2 crosstab is created using the
        :py:func:`pingouin.dichotomous_crosstab` function.

        .. warning:: Missing values are not allowed.

    correction : bool
        Whether to apply the correction for continuity (Edwards, A. 1948).

    Returns
    -------
    observed : :py:class:`pandas.DataFrame`
        The observed contingency table of frequencies.
    stats : :py:class:`pandas.DataFrame`
        The test summary:

        * ``'chi2'``: The test statistic
        * ``'dof'``: The degree of freedom
        * ``'p_approx'``: The approximated p-value
        * ``'p_exact'``: The exact p-value

    Notes
    -----
    The McNemar's test is compatible with dichotomous paired data, generally
    used to assert the effectiveness of a certain procedure, such as a
    treatment or the use of a drug. "Dichotomous" means that the values of the
    measurements are binary. "Paired data" means that each measurement is done
    twice, either on the same subject in two different moments or in two
    similar (paired) subjects from different groups (e.g.: control/test). In
    order to better understand the idea behind McNemar's test, let's illustrate
    it with an example.

    Suppose that we wanted to compare the effectiveness of two different
    treatments (X and Y) for athlete's foot on a certain group of `n` people.
    To achieve this, we measured their responses to such treatments on each
    foot. The observed data summary was:

    * Number of people with good responses to X and Y: `a`
    * Number of people with good response to X and bad response to Y: `b`
    * Number of people with bad response to X and good response to Y: `c`
    * Number of people with bad responses to X and Y: `d`

    Now consider the two groups:

    1. The group of people who had good response to X (`a` + `b` subjects)
    2. The group of people who had good response to Y (`a` + `c` subjects)

    If the treatments have the same effectiveness, we should expect the
    probabilities of having good responses to be the same, regardless of the
    treatment. Mathematically, such statement can be translated into the
    following equation:

    .. math::

        \\frac{a+b}{n} = \\frac{a+c}{n} \\Rightarrow b = c

    Thus, this test should indicate higher statistical significances for higher
    distances between `b` and `c` (McNemar, Q. 1947):

    .. math::

        \\chi^2 = \\frac{(b - c)^2}{b + c}

    References
    ----------
    .. [1] Edwards, A. L. (1948). Note on the "correction for continuity" in
           testing the significance of the difference between correlated
           proportions. Psychometrika, 13(3), 185-187.

    .. [2] McNemar, Q. (1947). Note on the sampling error of the difference
           between correlated proportions or percentages. Psychometrika, 12(2),
           153-157.

    Examples
    --------
    >>> import pingouin as pg
    >>> data = pg.read_dataset("chi2_mcnemar")
    >>> observed, stats = pg.chi2_mcnemar(data, "treatment_X", "treatment_Y")
    >>> observed
    treatment_Y   0   1
    treatment_X
    0            20  40
    1             8  12

    In this case, `c` (40) seems to be a significantly greater than `b` (8).
    The McNemar test should be sensitive to this.

    >>> stats
                chi2  dof  p_approx   p_exact
    mcnemar  20.020833    1  0.000008  0.000003
    """
    # Python code initially inspired by statsmodel's mcnemar
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"'data' must be a pandas DataFrame, but received {type(data).__name__}.")
    for name, col in (("x", x), ("y", y)):
        if not isinstance(col, (str, int)):
            raise TypeError(f"'{name}' must be a string or int, but received {type(col).__name__}.")
    if not all(column in data.columns for column in (x, y)):
        raise ValueError("columns are not in dataframe.")

    for column in (x, y):
        if data[column].isna().any():
            raise ValueError("Null values are not allowed.")

    observed = dichotomous_crosstab(data, x, y)
    # Careful, the order of b and c is inverted compared to wikipedia
    # because the colums / rows of the crosstab is [0, 1] and not [1, 0].
    c, b = observed.at[0, 1], observed.at[1, 0]
    n_discordants = b + c

    if (b, c) == (0, 0):
        raise ValueError(
            "McNemar's test does not work if the secondary "
            "diagonal of the observed data summary does not "
            "have values different from 0."
        )

    chi2 = max(0, abs(b - c) - int(correction)) ** 2 / n_discordants
    pexact = min(1, 2 * binom.cdf(min(b, c), n_discordants, 0.5))
    stats = {
        "chi2": chi2,
        "dof": 1,
        "p_approx": sp_chi2.sf(chi2, 1),
        "p_exact": pexact,
    }

    stats = pd.DataFrame(stats, index=["mcnemar"])

    return observed, _postprocess_dataframe(stats)


###############################################################################
# DICHOTOMOUS CONTINGENCY TABLES
###############################################################################


def _dichotomize_series(data, column):
    """Converts the values of a pd.DataFrame column into 0 or 1"""
    series = data[column]
    if series.dtype == bool:
        return series.astype(int)

    def convert_elem(elem):
        if isinstance(elem, (numbers.Real, np.bool_)) and elem in (0, 1):
            return int(elem)
        if isinstance(elem, str):
            lower = elem.lower()
            if lower in ("n", "no", "absent", "false", "f", "negative"):
                return 0
            elif lower in ("y", "yes", "present", "true", "t", "positive", "p"):
                return 1
        raise ValueError(
            f"Invalid value to build a 2x2 contingency table on column {column}: {elem}"
        )

    # Convert each unique value only once
    return series.map({elem: convert_elem(elem) for elem in series.unique()})


@_register_dataframe_method
def dichotomous_crosstab(data, x, y):
    """
    Generates a 2x2 contingency table from a :py:class:`pandas.DataFrame` that
    contains only dichotomous entries, which are converted to 0 or 1.

    Parameters
    ----------
    data : :py:class:`pandas.DataFrame`
        Pandas dataframe
    x, y : string
        Column names in ``data``.

        Currently, Pingouin recognizes the following values as dichotomous
        measurements:

        * ``0``, ``0.0``, ``False``, ``'No'``, ``'N'``, ``'Absent'``,\
        ``'False'``, ``'F'`` or ``'Negative'`` for negative cases;

        * ``1``, ``1.0``, ``True``, ``'Yes'``, ``'Y'``, ``'Present'``,\
        ``'True'``, ``'T'``, ``'Positive'`` or ``'P'``,  for positive cases;

        If strings are used, Pingouin will recognize them regardless of their
        uppercase/lowercase combinations.

    Returns
    -------
    crosstab : :py:class:`pandas.DataFrame`
        The 2x2 crosstab. See :py:func:`pandas.crosstab` for more details.

    Examples
    --------
    >>> import pandas as pd
    >>> import pingouin as pg
    >>> df = pd.DataFrame({'A': ['Yes', 'No', 'No'], 'B': [0., 1., 0.]})
    >>> pg.dichotomous_crosstab(data=df, x='A', y='B')
    B  0  1
    A
    0  1  1
    1  1  0
    """
    crosstab = pd.crosstab(_dichotomize_series(data, x), _dichotomize_series(data, y))
    # Add the missing level(s) with a count of zero, e.g. if all the values of x are 1
    return crosstab.reindex(index=[0, 1], columns=[0, 1], fill_value=0)
