import numpy as np
import pytest
import scipy as sp

from arnoldi.krylov_schur import partial_schur
from arnoldi.matrices import mark
from arnoldi.utils import Which

from .common import random_unitary_matrix

norm = np.linalg.norm


class TestPartialSchur:
    def test_mark10(self):
        ## Given
        A = mark(10)
        m = 5
        k = 3
        max_restarts = 1000

        ## When
        Q, T, _ = partial_schur(
            A, k, max_dim=m, which="LR", max_restarts=max_restarts
        )

        ## Then
        residuals = norm(A @ Q - Q @ T, axis=1)
        np.testing.assert_allclose(residuals, 0, rtol=1e-4, atol=1e-08)

    def test_simple_diagonal(self):
        # Test a simple orthonormally projected diagonal matrix

        ## Given
        D = np.diag([7, 7, 5, 4, 3, 2, 1])
        n = D.shape[0]
        M = np.random.randn(n, n)
        Q, _ = np.linalg.qr(M)
        A = Q.T @ D @ Q

        k = 3
        m = n - 1
        max_restarts = 1000

        ## When
        Q, T, _ = partial_schur(
            A, k, max_dim=m, which="LR", max_restarts=max_restarts
        )

        ## Then
        residuals = norm(A @ Q - Q @ T, axis=1)
        np.testing.assert_allclose(residuals, 0, rtol=1e-4, atol=1e-08)


    def test_v0(self):
        ## Given
        A = random_unitary_matrix(50, rng=0)
        k = 3
        m = 12
        # Not normalized: partial_schur normalizes it
        v0 = np.ones(A.shape[0])
        v0_copy = v0.copy()

        ## When
        Q1, T1, _ = partial_schur(A, k, max_dim=m, v0=v0)
        Q2, T2, _ = partial_schur(A, k, max_dim=m, v0=v0)

        ## Then
        residuals = norm(A @ Q1 - Q1 @ T1, axis=1)
        np.testing.assert_allclose(residuals, 0, atol=1e-8)
        # The start vector alone determines the result, the random generator
        # is not used
        np.testing.assert_array_equal(Q1, Q2)
        np.testing.assert_array_equal(T1, T2)
        # The caller's array is not modified
        np.testing.assert_array_equal(v0, v0_copy)

    def test_matvec_count(self):
        ## Given
        A = random_unitary_matrix(50, rng=0)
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

    def test_v0_unwanted_eigenvector(self):
        ## Given
        # v0 is an eigenvector: the Krylov space is invariant from the first
        # step (happy breakdown), and holds none of the wanted eigenvalues
        n = 50
        A = np.diag(np.arange(1.0, n + 1))
        v0 = np.zeros(n)
        v0[0] = 1

        ## When
        Q, T, _ = partial_schur(A, 3, max_dim=12, v0=v0)

        ## Then
        residuals = norm(A @ Q - Q @ T, axis=1)
        tol = np.sqrt(np.finfo(A.dtype).eps) * norm(A, 2)
        np.testing.assert_allclose(residuals, 0, atol=tol)
        np.testing.assert_allclose(np.diag(T), [50, 49, 48], atol=tol)

    def test_v0_invariant_subspace(self):
        ## Given
        # v0 is in a 2-dimensional invariant subspace, smaller than max_dim
        n = 50
        A = np.diag(np.arange(1.0, n + 1))
        v0 = np.zeros(n)
        v0[:2] = 1

        ## When
        Q, T, _ = partial_schur(A, 4, max_dim=6, which="LR", v0=v0)

        ## Then
        residuals = norm(A @ Q - Q @ T, axis=1)
        tol = np.sqrt(np.finfo(A.dtype).eps) * norm(A, 2)
        np.testing.assert_allclose(residuals, 0, atol=tol)
        np.testing.assert_allclose(np.diag(T), [50, 49, 48, 47], atol=tol)


class TestWhichMode:
    """ Check that each which mode finds the wanted eigenvalues, in order. """

    def _check_partial_schur(self, A, k, m, which):
        ## Given
        eigvals = sp.linalg.eig(A, right=False)
        expected = eigvals[Which(which).sort_function(eigvals)[:k]]

        ## When
        Q, T, _ = partial_schur(A, k, max_dim=m, which=which, max_restarts=1000)

        ## Then
        # partial_schur's stopping criterion is relative: scale the residual
        # tolerance by the norm of A
        residuals = norm(A @ Q - Q @ T, axis=1)
        tol = np.sqrt(np.finfo(A.dtype).eps) * norm(A, 2)
        np.testing.assert_allclose(residuals, 0, atol=tol)

        # A is normal, so each Ritz value is within the residual norm of an
        # eigenvalue
        np.testing.assert_allclose(np.diag(T), expected, atol=tol)

    @pytest.mark.parametrize("which", ["LM", "LR", "LI", "SM", "SR", "SI"])
    def test_random_unitary(self, which):
        # Complex, generic spectrum: every mode has a well-defined wanted set.
        # The shift moves the spectrum away from 0, so that the smallest
        # magnitude eigenvalues are on its exterior: Krylov methods without
        # shift-invert misconverge on interior eigenvalues.
        A = random_unitary_matrix(50, rng=0) + 3 * np.eye(50)

        self._check_partial_schur(A, k=4, m=12, which=which)

    # LI and SI are left out: with a real spectrum, every eigenvalue ties on
    # the imaginary part, so the wanted set is not defined
    @pytest.mark.parametrize("which", ["LM", "LR", "SM", "SR"])
    def test_diagonal(self, which):
        # Real spectrum 1..n: the smallest magnitude eigenvalues are on its
        # exterior, so SM converges without a shift
        A = np.diag(np.arange(1.0, 201.0))

        self._check_partial_schur(A, k=3, m=20, which=which)
