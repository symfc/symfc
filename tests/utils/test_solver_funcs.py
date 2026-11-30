"""Tests of functions in solver_funcs."""

import numpy as np
import pytest
import scipy.linalg

from symfc.utils.solver_funcs import (
    fit,
    get_batch_slice,
    get_displacement_sparse_matrix,
    solve_linear_equation,
)


def _X_with_undetermined_coef() -> np.ndarray:
    """Return a design matrix whose third column is zero.

    The coefficient of the third column is not determined by the data, so
    X.T @ X is singular.  Its third diagonal element and the elements above
    it are exactly zero, so the third Cholesky pivot is exactly zero with
    any LAPACK.

    """
    X = np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 2.0, 4.0, 8.0],
            [1.0, 4.0, 16.0, 64.0],
            [1.0, 6.0, 36.0, 216.0],
            [1.0, 8.0, 64.0, 512.0],
            [1.0, 10.0, 100.0, 1000.0],
        ]
    )
    X[:, 2] = 0.0
    return X


def test_solve_linear_equation_singular():
    """Test that a singular X.T @ X raises LinAlgError.

    posv returns X.T @ y unchanged in this case, which was returned as the
    solution before.

    """
    X = _X_with_undetermined_coef()
    y = X @ np.array([3.0, 2.0, 0.0, 1.0])
    with pytest.raises(scipy.linalg.LinAlgError, match="info=3"):
        solve_linear_equation(X.T @ X, X.T @ y)
    with pytest.raises(scipy.linalg.LinAlgError, match="info=3"):
        fit(X, y)


def test_solve_linear_equation_singular_with_penalty():
    """Test that a positive penalty solves a singular X.T @ X.

    The undetermined coefficient is zero with the penalty, and the penalty
    is removed from the diagonal of A after the solve.

    """
    X = _X_with_undetermined_coef()
    y = X @ np.array([3.0, 2.0, 0.0, 1.0])
    A = X.T @ X
    A_orig = A.copy()
    coefs = solve_linear_equation(A, X.T @ y, penalty=1e-8)
    np.testing.assert_allclose(coefs, [3.0, 2.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_array_equal(A, A_orig)


def test_solve_linear_equation_restores_A_on_error():
    """Test that the penalty is removed from A when the solve fails."""
    A = np.diag([1.0, -1.0])
    A_orig = A.copy()
    with pytest.raises(scipy.linalg.LinAlgError, match="info=2"):
        solve_linear_equation(A, np.ones(2), penalty=0.5)
    np.testing.assert_array_equal(A, A_orig)


def test_fit():
    """Test linear regression fit."""
    X = np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 2.0, 4.0, 8.0],
            [1.0, 4.0, 16.0, 64.0],
            [1.0, 6.0, 36.0, 216.0],
            [1.0, 8.0, 64.0, 512.0],
            [1.0, 10.0, 100.0, 1000.0],
        ]
    )
    y = np.array([14.1, 41.9, 179.2, 458.7, 931.0, 1642.6])
    coefs = fit(X, y)
    np.testing.assert_allclose(coefs, [3.18818393, 3.46030191, 6.13455974, 0.99131806])


def test_batch_slice():
    """Test get_batch_slice."""
    begin, end = get_batch_slice(n_data=500, batch_size=50)
    assert len(begin) == len(end) == 10
    diff = np.array(end) - np.array(begin)
    np.testing.assert_array_equal(diff, [50] * 10)

    begin, end = get_batch_slice(n_data=1000, batch_size=36)
    assert len(begin) == len(end) == 28
    diff = np.array(end) - np.array(begin)
    np.testing.assert_array_equal(diff[:-1], [36] * 27)
    assert diff[-1] == 28


def test_sparse_matrix():
    """Test get_displacement_sparse_matrix."""
    n_atom = 64
    atoms = np.array([0, 0, 32, 32])
    displacements = [
        [0.01, 0.0, 0.02],
        [0.0, 0.01, 0.0],
        [0.01, 0.02, 0.0],
        [0.0, 0.01, 0.0],
    ]
    displacements = np.array(displacements)
    mat = get_displacement_sparse_matrix(atoms, displacements, n_atom, tol=1e-15)
    rows, cols = mat.nonzero()
    assert list(rows) == [0, 0, 1, 2, 2, 3]
    assert list(cols) == [0, 2, 1, 96, 97, 97]
    assert list(mat.data) == [0.01, 0.02, 0.01, 0.01, 0.02, 0.01]
