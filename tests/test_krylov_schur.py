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
