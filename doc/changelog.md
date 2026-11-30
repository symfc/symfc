(changelog)=

# Change Log

## Nov-30-2026: Version 1.9.0

- Drop support for Python 3.10. symfc requires Python 3.11 or later.
- Add the `penalty` parameter to `Symfc.run`, `Symfc.solve` and
  `Symfc.solve_dense` for ridge regression. With `penalty`, the normal
  equation is solved with X^T X + penalty * I instead of X^T X. It works
  with the dense solvers of FC2, FC3, FC4 and their combinations.
  `NotImplementedError` is raised when it is combined with the sparse solver
  or with the gradient-based solver.
- Raise `scipy.linalg.LinAlgError` when the matrix X^T X of the normal
  equation is not positive definite, i.e., when the displacement-force
  dataset does not determine all coefficients of the basis set. Before, a
  wrong solution was returned without warning.

## Nov-06-2026: Version 1.8.0

- Add the `symprec` parameter to the `Symfc` class and to the basis set classes.
  It sets the tolerance for finding symmetry operations. The default value is
  1e-5, which is the value that was fixed in the code before.
- Add a solver of FC2 for large basis sets. `FCSolverO2.solve` selects this
  solver automatically when the basis set is large. It can also be selected with
  `use_large_basis_solver=True`.
- The `batch_size` parameter of `Symfc.solve` is now passed to the dense solvers
  of FC2, FC3 and FC4. As a result, the default batch size of FC4 through
  `Symfc.solve` changes from 36 to 100.

## Jun-29-2026: Version 1.7.3

- Maintenance release with minor performance improvements.

## May-27-2026: Version 1.7.2

- Add gradient-based iterative solvers for FC2 and FC3.
- Fix permutation handling for FC4.
- Switch to git-tag based versioning (setuptools_scm) and release via PyPI
  Trusted Publishing.

## May-20-2026: Version 1.7.1

- Fix eigen-solver for large systems.

## Apr-23-2026: Version 1.7.0

- Refactoring of block matrix class.

## Jan-29-2026: Version 1.6.1

- Refactored `matrix.py` and `eig_tools*.py`.
- Added dependency constraint to exclude scipy 1.17.0.

## Nov-30-2025: Version 1.6.0

- Sparse solver for FC2.
- Deprecated `displacements` and `forces` parameters for instantiating the
  `Symfc` class. Use its attributes after instantiation.

## Jul-21-2025: Version 1.5.4

- Improve eigensolver for large projector.
- Check symmetric property of projector and make it symmetric unless the
  symmetry is largely broken.

## Jul-15-2025: Version 1.5.3

- More optimization for basis set computations.

## Jul-14-2025: Version 1.5.2

- Improve memory efficiency and calculation performance for basis set
  computations using block matrix tree.

## Jul-10-2025: Version 1.5.1

- Improve memory efficiency and calculation performance for basis set
  computations. The current implementation shows particular effectiveness with
  `use_mkl=True` (requires sparse-dot-mkl) for large systems.

## Jul-3-2025: Version 1.5.0

- Improve memory efficiency in computing basis sets

## Jun-26-2025: Version 1.4.1

- Small fix for specific case

## May-31-2025: Version 1.4.0

- Maintenance release after refactoring

## Feb-25-2025: Version 1.3.4

- Maintenance release after refactoring

## Feb-11-2025: Version 1.3.3

- Fix minor translational invariance issues in O2, O3, and O4

## Feb-10-2025: Version 1.3.2

- Use numerically stable version of O3 translational invariance

## Feb-5-2025: Version 1.3.1

- Enabled cutoff parameter for fc2.

## Feb-4-2025: Version 1.3.0

- Add `Symfc.estimate_basis_set()`.
