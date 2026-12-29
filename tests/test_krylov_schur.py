import numpy as np
import pytest
import scipy as sp

from arnoldi import Which, partial_schur
from arnoldi._matrices import mark

from .common import random_unitary_matrix

norm = np.linalg.norm

# Complex only for now: real arithmetic is not supported yet
DTYPES = [np.complex64, np.complex128]


def _assert_partial_schur(A, Q, T):
    """ Q, T are a partial Schur decomposition of A, in the precision of A.

    The tolerance is partial_schur's default stopping criterion, sqrt(eps),
    relative to the norm of A.
    """
    assert Q.dtype == A.dtype
    assert T.dtype == A.dtype
    residuals = norm(A @ Q - Q @ T, axis=1)
    A_dense = A.toarray() if sp.sparse.issparse(A) else A
    tol = np.sqrt(np.finfo(A.dtype).eps) * norm(A_dense, 2)
    np.testing.assert_allclose(residuals, 0, atol=tol)
    return tol


@pytest.mark.parametrize("dtype", DTYPES)
class TestPartialSchur:
    def test_mark10(self, dtype):
        ## Given
        A = mark(10).astype(dtype)
        m = 5
        k = 3
        max_restarts = 1000

        ## When
        Q, T, _ = partial_schur(
            A, k, max_dim=m, which="LR", max_restarts=max_restarts
        )

        ## Then
        _assert_partial_schur(A, Q, T)

    def test_simple_diagonal(self, dtype):
        # Test a simple orthonormally projected diagonal matrix

        ## Given
        D = np.diag([7, 7, 5, 4, 3, 2, 1])
        n = D.shape[0]
        M = np.random.randn(n, n)
        Q, _ = np.linalg.qr(M)
        A = (Q.T @ D @ Q).astype(dtype)

        k = 3
        m = n - 1
        max_restarts = 1000

        ## When
        Q, T, _ = partial_schur(
            A, k, max_dim=m, which="LR", max_restarts=max_restarts
        )

        ## Then
        _assert_partial_schur(A, Q, T)


    def test_v0(self, dtype):
        ## Given
        A = random_unitary_matrix(50, rng=0).astype(dtype)
        k = 3
        m = 12
        # Not normalized: partial_schur normalizes it
        v0 = np.ones(A.shape[0])
        v0_copy = v0.copy()

        ## When
        Q1, T1, _ = partial_schur(A, k, max_dim=m, v0=v0)
        Q2, T2, _ = partial_schur(A, k, max_dim=m, v0=v0)

        ## Then
        _assert_partial_schur(A, Q1, T1)
        # The start vector alone determines the result, the random generator
        # is not used
        np.testing.assert_array_equal(Q1, Q2)
        np.testing.assert_array_equal(T1, T2)
        # The caller's array is not modified
        np.testing.assert_array_equal(v0, v0_copy)

    def test_matvec_count(self, dtype):
        ## Given
        A = random_unitary_matrix(50, rng=0).astype(dtype)
        k = 3
        m = 12

        n_matvecs = 0

        def matvec(x):
            nonlocal n_matvecs
            n_matvecs += 1
            return A @ x

        op = sp.sparse.linalg.LinearOperator(A.shape, matvec=matvec, dtype=A.dtype)

        ## When
        _, _, history = partial_schur(op, k, max_dim=m, v0=np.ones(A.shape[0]))

        ## Then
        assert history.total_matvecs == n_matvecs
        # Several restarts, so the count is not just the first Arnoldi run
        assert history.total_restarts > 1
        # Each eigenvalue converged at some restart, at most at the last one
        assert np.all(history.restarts >= 1)
        assert np.all(history.restarts <= history.total_restarts)
        assert np.all(history.matvecs <= history.total_matvecs)

    def test_v0_unwanted_eigenvector(self, dtype):
        ## Given
        # v0 is an eigenvector: the Krylov space is invariant from the first
        # step (happy breakdown), and holds none of the wanted eigenvalues
        n = 50
        A = np.diag(np.arange(1.0, n + 1)).astype(dtype)
        v0 = np.zeros(n)
        v0[0] = 1

        ## When
        Q, T, _ = partial_schur(A, 3, max_dim=12, v0=v0)

        ## Then
        tol = _assert_partial_schur(A, Q, T)
        np.testing.assert_allclose(np.diag(T), [50, 49, 48], atol=tol)

    def test_v0_invariant_subspace(self, dtype):
        ## Given
        # v0 is in a 2-dimensional invariant subspace, smaller than max_dim
        n = 50
        A = np.diag(np.arange(1.0, n + 1)).astype(dtype)
        v0 = np.zeros(n)
        v0[:2] = 1

        ## When
        Q, T, _ = partial_schur(A, 4, max_dim=6, which="LR", v0=v0)

        ## Then
        tol = _assert_partial_schur(A, Q, T)
        np.testing.assert_allclose(np.diag(T), [50, 49, 48, 47], atol=tol)

    def test_small_eigenvalues_with_large_tol(self, dtype):
        # Regression test. partial_schur used to pass tol to the Arnoldi
        # steps, to decide when the new vector A v_j is in the span of the
        # basis (breakdown): when its part outside the span was below
        # tol * ||A v_j||, it was dropped and H set to 0 at that step.
        #
        # This was wrong: tol is the accuracy wanted on the eigenvalues, not
        # the size of rounding errors. The dropped part is not rounding
        # errors, it is part of A v_j: dropping it makes H the projection of
        # a different matrix, A + E with ||E|| up to tol * ||A||. The
        # eigenvalues of the block of H above that step are then exact for
        # A + E, so that they look converged, but their error for A is of
        # the order of tol * ||A||, much more than tol times the eigenvalue
        # when it is small next to ||A||.
        #
        # Here the wanted eigenvalues, 0.01 to 0.03, are tiny next to the
        # others, around -100 and spread over 0.1. Once the Krylov space
        # holds the wanted eigenvectors, the new vectors are about 1e-3 times
        # smaller than A v_j, below tol = 1e-2: dropping them gave eigenvalues
        # wrong in the second digit.

        ## Given
        rng = np.random.default_rng(0)
        n = 200
        tol = 1e-2
        wanted = np.array([0.03, 0.02, 0.01])
        eigenvalues = np.concatenate([-100 + 0.1 * rng.random(n - 3), wanted])
        A = np.diag(eigenvalues).astype(dtype)
        v0 = rng.standard_normal(n)

        ## When
        _, T, _ = partial_schur(
            A, 3, max_dim=10, which="LR", stopping_criterion=tol, v0=v0,
        )

        ## Then
        # Converged as requested: relative error <= tol on each eigenvalue
        found = np.linalg.eigvals(T)
        found = found[np.argsort(-found.real)]
        np.testing.assert_allclose(found, wanted, rtol=tol)


class TestRealMatrix:
    # Real arithmetic is not supported yet: a real matrix is computed in the
    # complex dtype of its precision
    @pytest.mark.parametrize("dtype, expected", [
        (np.float32, np.complex64),
        (np.float64, np.complex128),
    ])
    def test_complex_result(self, dtype, expected):
        ## Given
        A = mark(10).astype(dtype)

        ## When
        Q, T, _ = partial_schur(A, 3, max_dim=20, which="LR", max_restarts=1000)

        ## Then
        assert Q.dtype == np.dtype(expected)
        assert T.dtype == np.dtype(expected)
        _assert_partial_schur(A.astype(expected), Q, T)


class TestRepeatedEigenvalues:
    # Known limitation of single vector Krylov methods: the Krylov space of a
    # start vector only holds 1 direction of each eigenspace. Missing copies of
    # a repeated eigenvalue only enter through rounding errors, and may not
    # converge before other eigenvalues do, silently replacing the copies in
    # the result. ARPACK has the same issue: on such matrices, both miss copies
    # at similar rates. Block Krylov-Schur is the fix.
    @pytest.mark.xfail(
        strict=True,
        reason="single vector Krylov-Schur misses copies of repeated "
        "eigenvalues: needs block Krylov-Schur",
    )
    @pytest.mark.parametrize("multiplicity", [2, 3])
    def test_finds_all_copies(self, multiplicity):
        ## Given
        # Dominant eigenvalue of the given multiplicity, close to the rest of
        # the spectrum: the seed is one for which copies are missed
        rng = np.random.default_rng(0)
        n = 100
        eigenvalue = 10.0
        eigenvalues = np.concatenate([
            np.full(multiplicity, eigenvalue),
            rng.uniform(0.1, 9.95, n - multiplicity),
        ])
        A = random_unitary_matrix(eigenvalues, rng=rng)
        v0 = rng.standard_normal(n)
        k = multiplicity + 1

        ## When
        _, T, _ = partial_schur(A, k, max_dim=10, v0=v0, max_restarts=1000)

        ## Then
        found = np.diag(T)
        n_copies = np.sum(np.abs(found - eigenvalue) < 1e-6 * eigenvalue)
        assert n_copies == multiplicity


@pytest.mark.parametrize("dtype", DTYPES)
class TestWhichMode:
    """ Check that each which mode finds the wanted eigenvalues, in order. """

    def _check_partial_schur(self, A, k, m, which):
        ## Given
        eigvals = sp.linalg.eig(A, right=False)
        expected = eigvals[Which(which).sort_function(eigvals)[:k]]

        ## When
        Q, T, _ = partial_schur(A, k, max_dim=m, which=which, max_restarts=1000)

        ## Then
        tol = _assert_partial_schur(A, Q, T)

        # A is normal, so each Ritz value is within the residual norm of an
        # eigenvalue
        np.testing.assert_allclose(np.diag(T), expected, atol=tol)

    @pytest.mark.parametrize("which", ["LM", "LR", "LI", "SM", "SR", "SI"])
    def test_random_unitary(self, dtype, which):
        # Complex, generic spectrum: every mode has a well-defined wanted set.
        # The shift moves the spectrum away from 0, so that the smallest
        # magnitude eigenvalues are on its exterior: Krylov methods without
        # shift-invert misconverge on interior eigenvalues.
        A = random_unitary_matrix(50, rng=0) + 3 * np.eye(50)

        self._check_partial_schur(A.astype(dtype), k=4, m=12, which=which)

    # LI and SI are left out: with a real spectrum, every eigenvalue ties on
    # the imaginary part, so the wanted set is not defined
    @pytest.mark.parametrize("which", ["LM", "LR", "SM", "SR"])
    def test_diagonal(self, dtype, which):
        # Real spectrum 1..n: the smallest magnitude eigenvalues are on its
        # exterior, so SM converges without a shift
        A = np.diag(np.arange(1.0, 201.0)).astype(dtype)

        self._check_partial_schur(A, k=3, m=20, which=which)
