"""Solver functions."""

from __future__ import annotations

import numpy as np
import scipy.linalg
from numpy.typing import NDArray
from scipy.linalg.lapack import get_lapack_funcs
from scipy.sparse import csr_array


def solve_linear_equation(
    A: NDArray, b: NDArray, penalty: float | None = None
) -> NDArray:
    """Solve A x = b for a symmetric positive-definite A by Cholesky.

    A is the matrix X.T @ X of a normal equation and b is X.T @ y.  The
    equation is solved with LAPACK posv from scipy, which is equivalent to
    scipy.linalg.solve(A, b, assume_a='pos').

    When X.T @ X is singular, some coefficients are not determined by the
    data.  Cholesky then fails, and posv returns b unchanged instead of a
    solution.  This function raises an error in that case.

    Parameters
    ----------
    A : ndarray
        Symmetric matrix, shape (n, n).  With penalty, penalty is added to
        its diagonal during the solve and subtracted afterwards, also when
        an error is raised.
    b : ndarray
        Right-hand side, shape (n,) or (n, m).
    penalty : float, optional
        Solve (A + penalty * I) x = b instead (ridge regression).

    Returns
    -------
    ndarray
        Solution x, with the shape of b.

    Raises
    ------
    scipy.linalg.LinAlgError
        If A (+ penalty * I) is not positive definite.

    """
    if penalty is not None:
        if penalty < 0.0:
            raise ValueError("Set positive penalty.")
        idx = np.arange(A.shape[0])
        A[idx, idx] += penalty

    try:
        (posv,) = get_lapack_funcs(("posv",), (A, b))
        _, x, info = posv(A, b, lower=False, overwrite_a=False, overwrite_b=False)
    finally:
        if penalty is not None:
            A[idx, idx] -= penalty

    if info > 0:
        raise scipy.linalg.LinAlgError(
            "The least-squares fit of the force constants failed, because the "
            f"matrix X^T X of the normal equation is not positive definite "
            f"(LAPACK posv info={info}).  The displacement-force dataset does "
            "not determine all coefficients of the basis set.  Add supercells "
            "with displacements to the dataset, or solve with a positive "
            "penalty (ridge regression)."
        )
    if info < 0:
        raise ValueError(f"Argument {-info} of LAPACK posv has an illegal value.")

    return x


def fit(X: NDArray, y: NDArray) -> NDArray:
    """Solve a normal equation in least-squares.

    (X.T @ X) @ coefs = X.T @ y

    n_samples, n_features = X.shape

    """
    coefs = solve_linear_equation(X.T @ X, X.T @ y)
    return coefs


def get_batch_slice(n_data: int, batch_size: int) -> tuple[list[int], list[int]]:
    """Calculate slice indices for a given batch size."""
    begin_batch = list(range(0, n_data, batch_size))
    if len(begin_batch) > 1:
        end_batch = list(begin_batch[1:]) + [n_data]
        if (end_batch[-1] - end_batch[-2]) < batch_size // 5:
            end_batch[-2] = end_batch[-1]
            begin_batch = begin_batch[:-1]
            end_batch = end_batch[:-1]
    else:
        end_batch = [n_data]
    return begin_batch, end_batch


def shuffle_batch_order(batch_size: int):
    """Return shuffled batch order."""
    order = np.arange(batch_size)
    np.random.shuffle(order)
    return order


def get_displacement_sparse_matrix(
    atoms: NDArray,
    displacements: NDArray,
    n_atom: int,
    tol: float = 1e-15,
) -> csr_array:
    """Return sparse matrix with displacements.

    Parameter
    ---------
    atoms: Indices of atoms displaced, shape = (n_snapshot).
    displacements: Displacement vectors, shape = (n_snapshot, 3).
    n_atom: Number of atoms in structure.
    tol: Tolerance value for defining nonzero elements.
    """
    if atoms.shape[0] != displacements.shape[0]:
        raise RuntimeError("Sizes of atoms and displacements are inconsistent.")

    N3 = n_atom * 3
    nonzero = np.abs(displacements) > tol
    rows, cols = np.where(nonzero)
    cols += atoms[rows] * 3

    mat = csr_array(
        (displacements[nonzero], (rows, cols)),
        shape=(displacements.shape[0], N3),
        dtype="double",
    )
    return mat


def update_coefs_adam(
    coefs: NDArray,
    grad: NDArray,
    magn: NDArray,
    rate: float,
    eps_grad: float = 1e-14,
):
    """Update coefficients using gradients in Adam."""
    magn_sqrt = np.sqrt(magn)
    magn_sqrt[magn_sqrt < eps_grad] = np.inf
    coefs -= rate * grad / magn_sqrt
    return coefs


def update_gradients_adam(
    grad_current: NDArray,
    grad_prev: NDArray,
    magn_prev: NDArray,
    beta: float,
    beta2: float,
):
    """Update gradients in Adam."""
    grad = beta * grad_prev + (1 - beta) * grad_current
    magn = beta2 * magn_prev + (1 - beta2) * (grad_current**2)
    return grad, magn


def calc_gradient_stats(grad: NDArray):
    """Calculate average and maximum gradients."""
    grad_abs = np.abs(grad)
    grad_ave = np.average(grad_abs)
    grad_max = np.max(grad_abs)
    return grad_ave, grad_max
