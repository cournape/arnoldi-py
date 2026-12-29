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

    @pytest.mark.parametrize("which", ["LM", "LR", "LI"])
    def test_which(self, which):
        ## Given
        # Complex, generic spectrum: every mode has a well-defined wanted set
        A = random_unitary_matrix(50, rng=0)
        k = 4
        m = 12
        max_restarts = 1000

        eigvals = sp.linalg.eig(A, right=False)
        expected = eigvals[Which(which).sort_function(eigvals)[:k]]

        ## When
        Q, T, _ = partial_schur(
            A, k, max_dim=m, which=which,
            max_restarts=max_restarts
        )

        ## Then
        residuals = norm(A @ Q - Q @ T, axis=1)
        np.testing.assert_allclose(residuals, 0, rtol=1e-4, atol=1e-08)

        np.testing.assert_allclose(np.diag(T), expected, atol=1e-6)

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
