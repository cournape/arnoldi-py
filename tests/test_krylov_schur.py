import warnings

import numpy as np
import pytest
import scipy as sp

from arnoldi import (
    ArnoldiError,
    Callback,
    HasNotConverged,
    PartialSchurResult,
    Which,
    partial_schur,
)
from arnoldi._matrices import mark
from arnoldi._utils import _schur_eigvals

from .common import global_random_state_unused, random_unitary_matrix

norm = np.linalg.norm

REAL_DTYPES = [np.float32, np.float64]
COMPLEX_DTYPES = [np.complex64, np.complex128]
DTYPES = [*REAL_DTYPES, *COMPLEX_DTYPES]


def _normal_matrix(n, dtype, rng):
    """ Dense normal matrix in dtype, with a generic spectrum for that dtype:
    complex eigenvalues for complex dtypes, real ones for real dtypes.
    """
    if np.dtype(dtype).kind == "c":
        return random_unitary_matrix(n, rng=rng).astype(dtype)
    rng = np.random.default_rng(rng)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (Q @ np.diag(rng.standard_normal(n)) @ Q.T).astype(dtype)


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


class TestPartialSchur:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_mark10(self, dtype):
        ## Given
        A = mark(10).astype(dtype)
        m = 5
        k = 3
        max_restarts = 1000

        ## When
        result = partial_schur(
            A, k, max_dim=m, which="LR", max_restarts=max_restarts
        )
        Q, T = result.Q, result.T

        ## Then
        _assert_partial_schur(A, Q, T)

    @pytest.mark.parametrize("dtype", DTYPES)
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
        result = partial_schur(
            A, k, max_dim=m, which="LR", max_restarts=max_restarts
        )
        Q, T = result.Q, result.T

        ## Then
        _assert_partial_schur(A, Q, T)


    @pytest.mark.parametrize("dtype", DTYPES)
    def test_v0(self, dtype):
        ## Given
        A = _normal_matrix(50, dtype, rng=0)
        k = 3
        m = 12
        # Not normalized: partial_schur normalizes it
        v0 = np.ones(A.shape[0])
        v0_copy = v0.copy()

        ## When
        result = partial_schur(A, k, max_dim=m, v0=v0)
        Q1, T1 = result.Q, result.T
        result = partial_schur(A, k, max_dim=m, v0=v0)
        Q2, T2 = result.Q, result.T

        ## Then
        _assert_partial_schur(A, Q1, T1)
        # The start vector alone determines the result, the random generator
        # is not used
        np.testing.assert_array_equal(Q1, Q2)
        np.testing.assert_array_equal(T1, T2)
        # The caller's array is not modified
        np.testing.assert_array_equal(v0, v0_copy)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_matvec_count(self, dtype):
        ## Given
        A = _normal_matrix(50, dtype, rng=0)
        k = 3
        m = 12

        n_matvecs = 0

        def matvec(x):
            nonlocal n_matvecs
            n_matvecs += 1
            return A @ x

        op = sp.sparse.linalg.LinearOperator(A.shape, matvec=matvec, dtype=A.dtype)

        ## When
        result = partial_schur(op, k, max_dim=m, v0=np.ones(A.shape[0]))

        ## Then
        assert result.n_matvecs == n_matvecs
        # Several restarts, so the count is not just the first Arnoldi run
        assert result.n_restarts > 1

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_v0_unwanted_eigenvector(self, dtype):
        ## Given
        # v0 is an eigenvector: the Krylov space is invariant from the first
        # step (happy breakdown), and holds none of the wanted eigenvalues
        n = 50
        A = np.diag(np.arange(1.0, n + 1)).astype(dtype)
        v0 = np.zeros(n)
        v0[0] = 1

        ## When
        result = partial_schur(A, 3, max_dim=12, v0=v0)
        Q, T = result.Q, result.T

        ## Then
        tol = _assert_partial_schur(A, Q, T)
        np.testing.assert_allclose(np.diag(T), [50, 49, 48], atol=tol)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_v0_invariant_subspace(self, dtype):
        ## Given
        # v0 is in a 2-dimensional invariant subspace, smaller than max_dim
        n = 50
        A = np.diag(np.arange(1.0, n + 1)).astype(dtype)
        v0 = np.zeros(n)
        v0[:2] = 1

        ## When
        result = partial_schur(A, 4, max_dim=6, which="LR", v0=v0)
        Q, T = result.Q, result.T

        ## Then
        tol = _assert_partial_schur(A, Q, T)
        np.testing.assert_allclose(np.diag(T), [50, 49, 48, 47], atol=tol)

    @pytest.mark.parametrize("dtype", DTYPES)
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
        result = partial_schur(
            A, 3, max_dim=10, which="LR", stopping_criterion=tol, v0=v0,
        )
        T = result.T

        ## Then
        # Converged as requested: relative error <= tol on each eigenvalue
        found = np.linalg.eigvals(T)
        found = found[np.argsort(-found.real)]
        np.testing.assert_allclose(found, wanted, rtol=tol)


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
        result = partial_schur(A, k, max_dim=10, v0=v0, max_restarts=1000)
        T = result.T

        ## Then
        found = np.diag(T)
        n_copies = np.sum(np.abs(found - eigenvalue) < 1e-6 * eigenvalue)
        assert n_copies == multiplicity


class TestWhichMode:
    """ Check that each which mode finds the wanted eigenvalues, in order. """

    def _check_partial_schur(self, A, k, m, which):
        ## Given
        eigvals = sp.linalg.eig(A, right=False)
        expected = eigvals[Which(which).sort_function(eigvals)[:k]]

        ## When
        result = partial_schur(A, k, max_dim=m, which=which, max_restarts=1000)
        Q, T = result.Q, result.T

        ## Then
        tol = _assert_partial_schur(A, Q, T)

        # A is normal, so each Ritz value is within the residual norm of an
        # eigenvalue
        np.testing.assert_allclose(np.diag(T), expected, atol=tol)

    # Complex only: a real matrix cannot have this generic spectrum, not
    # symmetric about the real axis. Real matrices with complex pairs are
    # covered by TestRealArithmetic
    @pytest.mark.parametrize("dtype", COMPLEX_DTYPES)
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
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("which", ["LM", "LR", "SM", "SR"])
    def test_diagonal(self, dtype, which):
        # Real spectrum 1..n: the smallest magnitude eigenvalues are on its
        # exterior, so SM converges without a shift
        A = np.diag(np.arange(1.0, 201.0)).astype(dtype)

        self._check_partial_schur(A, k=3, m=20, which=which)


def _real_matrix(reals, pairs, seed=0):
    """ Real normal matrix Q D Q^T, with D block diagonal: the given real
    eigenvalues, and a 2x2 block [[a, b], [-b, a]] per pair a +/- ib.
    """
    n = len(reals) + 2 * len(pairs)
    D = np.zeros((n, n))
    D[:len(reals), :len(reals)] = np.diag(reals)
    for i, (a, b) in enumerate(pairs):
        j = len(reals) + 2 * i
        D[j:j+2, j:j+2] = [[a, b], [-b, a]]
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return Q @ D @ Q.T


# Wanted sets by magnitude: the pair +/-5i, 4.5, the pair 3 +/- 3i, the pair
# +/-4i. By real part: 4.5, the pair 3 +/- 3i.
_PAIRS = _real_matrix(
    reals=[4.5, *np.linspace(-1, 1, 30)], pairs=[(0, 5), (3, 3), (0, 4)],
)


def _assert_real_partial_schur(A, Q, T):
    """ Q, T are a real partial Schur decomposition of A: T is quasi upper
    triangular, with each 2x2 block in LAPACK standard form [[a, b], [c, a]],
    b * c < 0.
    """
    tol = _assert_partial_schur(A, Q, T)
    eps = np.finfo(A.dtype).eps
    k = Q.shape[1]
    np.testing.assert_allclose(Q.T @ Q, np.eye(k), atol=10 * A.shape[0] * eps)

    np.testing.assert_array_equal(np.tril(T, -2), 0)
    starts = np.flatnonzero(np.diag(T, -1))
    # 2x2 blocks do not overlap
    assert np.all(np.diff(starts) > 1)
    for i in starts:
        assert T[i, i] == T[i+1, i+1]
        assert T[i, i+1] * T[i+1, i] < 0
    return tol


@pytest.mark.parametrize("dtype", REAL_DTYPES)
class TestRealArithmetic:
    def test_real_spectrum(self, dtype):
        # Real eigenvalues only: T is triangular
        A = mark(10).astype(dtype)

        result = partial_schur(A, 3, max_dim=20, which="LR", max_restarts=1000)
        Q, T = result.Q, result.T

        _assert_real_partial_schur(A, Q, T)
        np.testing.assert_array_equal(np.diag(T, -1), 0)

    @pytest.mark.parametrize("which, nev, size", [
        ("LM", 1, 2),  # nev cuts the pair +/-5i
        ("LM", 2, 2),
        ("LM", 3, 3),
        ("LM", 4, 5),  # nev cuts the pair 3 +/- 3i
        ("LR", 1, 1),
        ("LR", 2, 3),  # nev cuts the pair 3 +/- 3i
        # As ARPACK, LI is on |Im|: the pairs +/-5i, +/-4i, 3 +/- 3i
        ("LI", 2, 2),
        ("LI", 3, 4),  # nev cuts the pair +/-4i
    ])
    def test_pairs_are_not_split(self, dtype, which, nev, size):
        # As ARPACK, nev is increased by 1 when it would split a pair
        ## Given
        A = _PAIRS.astype(dtype)
        eigvals = np.linalg.eigvals(_PAIRS)
        sort_function = Which(which).sort_function_for(dtype)
        expected = eigvals[sort_function(eigvals)[:size]]

        ## When
        result = partial_schur(A, nev, max_dim=20, which=which,
                                max_restarts=1000)
        Q, T = result.Q, result.T

        ## Then
        tol = _assert_real_partial_schur(A, Q, T)
        assert T.shape == (size, size)
        # Each found eigenvalue is an expected one, and conversely. Not
        # sort_complex: real parts at rounding level would order them randomly
        distances = np.abs(_schur_eigvals(T)[:, None] - expected[None, :])
        assert np.all(distances.min(axis=0) <= tol)
        assert np.all(distances.min(axis=1) <= tol)

    @pytest.mark.parametrize("p", [None, *range(4, 12)])
    def test_truncation_does_not_split_pairs(self, dtype, p):
        # Splitting a pair at the truncation would break the Krylov-Schur
        # relation A V_p = V_{p+1} H_p at the next restart
        ## Given
        A = _PAIRS.astype(dtype)
        tol = np.sqrt(np.finfo(dtype).eps) * norm(A, 2)

        class CheckRelation(Callback):
            def on_arnoldi_start(self, restart, A_, V, H, start_dim, max_dim):
                assert V.dtype == H.dtype == A.dtype
                k = start_dim
                np.testing.assert_allclose(
                    A @ V[:, :k], V[:, :k+1] @ H[:k+1, :k], atol=tol
                )

        ## When/Then
        partial_schur(A, 4, max_dim=12, p=p, max_restarts=1000,
                      callback=CheckRelation())

    def test_fixed_p_does_not_drift(self, dtype):
        # Keeping a pair at the truncation moves p by 1 for that restart
        # only: it should not carry over to the next restarts
        ## Given
        rng = np.random.default_rng(0)
        n, p = 400, 13
        A = (rng.standard_normal((n, n)) / np.sqrt(n)
             + np.diag(np.linspace(0, 3, n))).astype(dtype)
        start_dims = []

        class RecordStartDim(Callback):
            def on_arnoldi_start(self, restart, A_, V, H, start_dim, max_dim):
                start_dims.append(start_dim)

        ## When
        partial_schur(A, 6, max_dim=20, p=p, max_restarts=1000,
                      callback=RecordStartDim(), v0=rng.standard_normal(n))

        ## Then
        assert set(start_dims[1:]) <= {p - 1, p, p + 1}

    def test_pairs_converge_together(self, dtype):
        ## Given
        A = _PAIRS.astype(dtype)
        pair_errors = []

        class RecordPairErrors(Callback):
            def on_restart_end(self, restart, n_conv, ritz_values, errors):
                # A pair: nonreal Ritz value followed by its conjugate
                for i in range(len(ritz_values) - 1):
                    if (ritz_values[i].imag > 0
                            and ritz_values[i + 1] == ritz_values[i].conj()):
                        pair_errors.append((errors[i], errors[i + 1]))

        ## When
        # The pair +/-5i, 4.5, and the pair 3 +/- 3i. A small Krylov space,
        # for convergence over several restarts: in complex arithmetic, the
        # members of the pair +/-5i converge at different restarts
        result = partial_schur(
            A, 5, max_dim=8, max_restarts=1000, callback=RecordPairErrors()
        )
        Q, T = result.Q, result.T

        ## Then
        _assert_real_partial_schur(A, Q, T)
        # Both members of a pair have the same error: they converge together
        assert len(pair_errors) > 1
        for first, second in pair_errors:
            assert first == second

    def test_complex_v0(self, dtype):
        A = _PAIRS.astype(dtype)
        v0 = np.ones(A.shape[0], dtype=np.complex128)

        with pytest.raises(ValueError, match="v0 must be real"):
            partial_schur(A, 2, v0=v0)



@pytest.mark.parametrize("dtype", DTYPES)
class TestConvergenceFloor:
    # Small Ritz values are floored as in ARPACK
    def test_errors(self, dtype):
        ## Given
        ritz_values = np.array([0, 1e-30, 2], dtype=np.complex128)
        beta_m = np.finfo(dtype).dtype.type(1e-20)
        q_m = np.ones(3, dtype=dtype)
        eps23 = (np.finfo(dtype).eps / 2) ** (2 / 3)

        ## When
        with np.errstate(all="raise"):
            errors = Callback().on_convergence_check(
                0, None, ritz_values, beta_m, q_m
            )

        ## Then
        np.testing.assert_allclose(
            errors, [1e-20 / eps23, 1e-20 / eps23, 1e-20 / 2], rtol=1e-5
        )

    def test_zero_eigenvalue(self, dtype):
        # The wanted Ritz value and its residual are 0
        ## Given
        n = 30
        A = np.diag(np.r_[5.0, np.zeros(n - 1)]).astype(dtype)
        v0 = np.zeros(n)
        v0[:2] = 1

        ## When
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = partial_schur(
                A, 1, max_dim=6, which="SM", v0=v0, rng=0
            )
            Q, T = result.Q, result.T

        ## Then
        tol = _assert_partial_schur(A, Q, T)
        np.testing.assert_allclose(np.diag(T), 0, atol=tol)
        assert result.n_restarts == 1


@pytest.mark.parametrize("dtype", DTYPES)
class TestNotConverged:
    def test_partial_result(self, dtype):
        # The 4 isolated eigenvalues converge in a few restarts. The other
        # requested ones never do, whatever the number of restarts: their
        # errors are set to inf
        ## Given
        n = 100
        A = np.diag(np.r_[500, 400, 300, 200, np.arange(1.0, n - 3)])
        A = A.astype(dtype)
        max_restarts = 20

        class NeverBelow150(Callback):
            def on_convergence_check(self, restart, A, ritz_values, beta_m,
                                     q_m):
                errors = super().on_convergence_check(
                    restart, A, ritz_values, beta_m, q_m
                )
                return np.where(np.abs(ritz_values) < 150, np.inf, errors)

        ## When
        try:
            partial_schur(
                A, 6, max_dim=12, max_restarts=max_restarts,
                callback=NeverBelow150(), rng=0,
            )
        except ArnoldiError as e:
            error = e
        else:
            pytest.fail("partial_schur did not raise")

        ## Then
        assert isinstance(error, HasNotConverged)
        assert str(error) == (
            f"4 of 6 Schur vectors converged after {max_restarts} restarts"
        )
        result = error.result
        assert isinstance(result, PartialSchurResult)
        assert not result.has_converged
        assert result.n_converged == 4
        assert result.nev == 6
        assert result.n_restarts == max_restarts
        assert result.n_matvecs > 0

        # The converged part is a partial Schur form of A
        Q, T = result.Q, result.T
        assert Q.shape == (n, 4)
        assert T.shape == (4, 4)
        assert Q.dtype == T.dtype == dtype
        eps = np.finfo(dtype).eps
        # Orthogonality is lost linearly with the number of restarts
        np.testing.assert_allclose(Q.conj().T @ Q, np.eye(4), atol=n * eps)
        tol = 10 * np.sqrt(eps) * norm(A, 2)
        np.testing.assert_allclose(norm(A @ Q - Q @ T, axis=0), 0, atol=tol)

        # And gives the 4 eigenpairs that converged, most wanted first
        eigenvalues, eigenvectors = result.extract_eigenpairs()
        np.testing.assert_allclose(eigenvalues, [500, 400, 300, 200], atol=tol)
        residuals = norm(A @ eigenvectors - eigenvectors * eigenvalues, axis=0)
        np.testing.assert_allclose(residuals, 0, atol=tol)


def _assert_same_result(result, expected):
    """ partial_schur results are bitwise equal. """
    np.testing.assert_array_equal(result.Q, expected.Q)
    np.testing.assert_array_equal(result.T, expected.T)
    assert result.n_converged == expected.n_converged
    assert result.n_restarts == expected.n_restarts
    assert result.n_matvecs == expected.n_matvecs



@pytest.mark.parametrize("dtype", DTYPES)
class TestRng:
    # All the randomness comes from rng, never from numpy's global random
    # state: a fixed rng gives the same result
    def test_start_vector(self, dtype):
        # Without v0, the start vector is drawn from rng
        ## Given
        A = _normal_matrix(50, dtype, rng=0)

        ## When
        with global_random_state_unused():
            result = partial_schur(A, 3, max_dim=12, rng=0)
            expected = partial_schur(A, 3, max_dim=12, rng=0)

        ## Then
        _assert_same_result(result, expected)

    def test_breakdown(self, dtype):
        # With v0, a breakdown still draws from rng: v0 is an eigenvector, so
        # that the rest of the Krylov basis is made of random vectors
        ## Given
        n = 50
        A = np.diag(np.arange(1.0, n + 1)).astype(dtype)
        v0 = np.zeros(n)
        v0[0] = 1

        ## When
        with global_random_state_unused():
            result = partial_schur(A, 3, max_dim=12, v0=v0, rng=0)
            expected = partial_schur(A, 3, max_dim=12, v0=v0, rng=0)

        ## Then
        _assert_same_result(result, expected)


def test_global_random_state_unused_detects_use():
    # The guard of TestRng fails on a draw from the global random state
    ## When/Then
    with pytest.raises(AssertionError), global_random_state_unused():
        np.random.standard_normal()
