# Author: Antoine Weill--Duflos <antoine@weill-duflos.fr>
# Date July 2019
import warnings

import numpy as np
import pytest

from pingouin import options
from pingouin.equivalence import tost


def test_tost():
    """Test function tost.
    Compare to R package equivalence (function `tost`).
    """
    a = np.random.RandomState(1234).normal(scale=1.0, size=600)  # a has a mean of 0
    b = a + 25  # b has a mean of ~25

    # Simple safety check
    assert tost(a, a).at["TOST", "pval"] < 0.05
    assert tost(a, a, paired=True).at["TOST", "pval"] < 0.05
    assert tost(a, b).at["TOST", "pval"] > 0.5
    # A constant paired difference: SciPy warns about precision loss, which is beside the point here
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert tost(a, b, paired=True).at["TOST", "pval"] > 0.5

    # Check all arguments with good data
    a = np.array([4, 7, 8, 6, 3, 2])
    b = np.array([6, 8, 7, 10, 11, 9])
    # The test is symmetric
    assert tost(a, b).equals(tost(b, a))
    assert tost(a, b).equals(tost(-1 * a, -1 * b))
    assert tost(a, b, paired=True).equals(tost(b, a, paired=True))

    # Compare with R
    # R: tost(a, b, epsilon = 1, var.equal = TRUE)
    assert tost(a, b).at["TOST", "dof"] == 10
    assert np.isclose(tost(a, b).at["TOST", "pval"], 0.9650974)

    # R: tost(a, b)
    assert round(tost(a, b, correction=True).at["TOST", "dof"], 2) == 9.49
    assert np.isclose(tost(a, b, bound=1, correction=True).at["TOST", "pval"], 0.9643479)
    assert np.isclose(tost(a, b, bound=10).at["TOST", "pval"], 0.00017933)

    # Paired
    assert tost(a, b, paired=True).at["TOST", "dof"] == 5
    assert np.isclose(tost(a, b, paired=True).at["TOST", "pval"], 0.9293826)
    assert np.isclose(tost(a, b, bound=2, paired=True).at["TOST", "pval"], 0.8286101)

    # One-sample test yield slightly different results than the equivalence
    # package. Not sure to understand why, but I think it has to do with
    # the way that they estimate the p-value of the one-sample test.
    assert tost(a, 0).at["TOST", "pval"] > tost(a, 5).at["TOST", "pval"]
    assert tost(a, 5, bound=3).at["TOST", "pval"] < 0.5
    with pytest.raises(TypeError, match="'bound' must be a real number"):
        tost(a, b, bound="1")

    # Rounding options only apply to the output, not to the internal T-tests
    pval = tost(a, b, bound=10).at["TOST", "pval"]
    # The options are restored after the test by the autouse fixture in conftest.py
    options["round.column.p_val"] = 1
    assert tost(a, b, bound=10).at["TOST", "pval"] == pval


def test_tost_paired_unsigned_input():
    """Paired differences of unsigned integers must not wrap around (GH-580)."""
    x = np.array([2, 3, 4, 5, 6, 7, 8, 9])
    y = np.array([3, 3, 5, 6, 5, 8, 9, 9])
    result = tost(x.astype(np.uint8), y.astype(np.uint8), bound=4, paired=True)
    reference = tost(x.astype(np.float64), y.astype(np.float64), bound=4, paired=True)
    np.testing.assert_allclose(result.to_numpy(), reference.to_numpy())
