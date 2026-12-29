import numpy as np
import pytest
import scipy.sparse as sp
from hypothesis import given
from hypothesis import strategies as st

from arnoldi._decomposition import RitzDecomposition, arnoldi_decompose
from arnoldi._matrices import laplace, mark
from arnoldi._utils import rand_normalized_vector

from .common import (
    MAX_RETRIES_SHORT,
    assert_invariants,
    basis_vector,
    tolerances,
)
from .strategies import arnoldi_inputs, diagonal_eigenproblems, eigenproblems

DTYPES = [
    np.complex128,
    np.complex64,
]

ALL_DTYPES = [*DTYPES, np.float64, np.float32]

norm = np.linalg.norm

def sort_by_criteria(x):
    idx = np.argsort(np.abs(x))
    return x[idx]


def inject_noise(A):
    A[:] = np.random.randn(*A.shape)


def _as_dtype(x, dtype):
    """ x in dtype, x being real for real dtypes, e.g. a real eigenvector
    computed in complex arithmetic.
    """
    return (x.real if np.dtype(dtype).kind == "f" else x).astype(dtype)


def _arnoldi_arrays(v0, m):
    """ V, H arrays for an Arnoldi decomposition of dimension m from v0. """
    n = v0.shape[0]
    V = np.zeros((n, m+1), dtype=v0.dtype)
    H = np.zeros((m+1, m), dtype=v0.dtype)
    V[:, 0] = v0
    return V, H


class TestArnoldiDecompositionFunction:
    @pytest.mark.parametrize("dtype", ALL_DTYPES)
    def test_invariant_simple(self, dtype):
        ## Given
        n = 10
        m = 6
        _, atol = tolerances(dtype)

        A = sp.random(n, n, density=5 / n, dtype=dtype)
        A += sp.diags_array(np.ones(n, dtype=dtype))

        V, H = _arnoldi_arrays(rand_normalized_vector(n, dtype), m)

        ## When
        Va, Ha, n_iter = arnoldi_decompose(A, V, H, atol)

        ## Then
        assert_invariants(A, Va, Ha, n_iter)

    @pytest.mark.parametrize("dtype", ALL_DTYPES)
    def test_max_dim_support(self, dtype):
        ## Given
        n = 10
        m = 6
        max_dim = 3
        _, atol = tolerances(dtype)

        A = sp.random(n, n, density=5 / n, dtype=dtype)
        A += sp.diags_array(np.ones(n, dtype=dtype))

        V, H = _arnoldi_arrays(rand_normalized_vector(n, dtype), m)

        ## When
        Va, Ha, n_iter = arnoldi_decompose(A, V, H, atol, max_dim=max_dim)

        ## Then
        assert Va.shape == (n, max_dim+1)
        assert Ha.shape == (max_dim+1, max_dim)
        assert_invariants(A, Va, Ha, n_iter)

    @pytest.mark.parametrize("dtype", ALL_DTYPES)
    def test_converge_first_iteration(self, dtype):
        ## Given
        n = 10
        m = 6
        _, atol = tolerances(dtype)

        A = sp.random(n, n, density=5 / n, dtype=dtype)
        A += sp.diags_array(np.ones(n, dtype=dtype))

        ## When
        # the Arnoldi decomposition is initialized with an eigenvector
        _, r_vecs = sp.linalg.eigs(A)

        V, H = _arnoldi_arrays(_as_dtype(r_vecs[:, 0], dtype), m)

        Vm, Hm, n_iter = arnoldi_decompose(A, V, H, atol)

        ## Then
        # Only one iteration is expected
        assert n_iter == 1
        assert Vm.shape == (n, n_iter+1)
        assert Hm.shape == (n_iter+1, 1)
        assert_invariants(A, Vm, Hm, n_iter)

    @pytest.mark.parametrize("dtype", ALL_DTYPES)
    def test_restart_on_breakdown(self, dtype):
        ## Given
        n = 10
        m = 6
        _, atol = tolerances(dtype)

        A = sp.random(n, n, density=5 / n, dtype=dtype)
        A += sp.diags_array(np.ones(n, dtype=dtype))

        # the Arnoldi decomposition is initialized with an eigenvector
        _, r_vecs = sp.linalg.eigs(A)

        V, H = _arnoldi_arrays(_as_dtype(r_vecs[:, 0], dtype), m)

        ## When
        Vm, Hm, n_iter = arnoldi_decompose(
            A, V, H, atol, restart_on_breakdown=True
        )

        ## Then
        # The basis is extended past the breakdown, up to max_dim
        assert n_iter == m
        assert Vm.shape == (n, m+1)
        assert Hm.shape == (m+1, m)
        # The invariant subspace is decoupled from the rest of the basis
        assert Hm[1, 0] == 0
        assert_invariants(A, Vm, Hm, n_iter)

    @pytest.mark.parametrize("scale", [1e-9, 1e9])
    @pytest.mark.parametrize("dtype", ALL_DTYPES)
    def test_breakdown_is_scale_invariant(self, dtype, scale):
        # The breakdown test is relative to ||A v_j||: scaling A does neither
        # trigger spurious breakdowns (small scale), nor hide actual ones
        # (large scale), with the default invariant tolerance

        ## Given
        n = 50
        m = 10
        rng = np.random.default_rng(0)

        A = sp.random(n, n, density=0.2, dtype=dtype, rng=rng)
        A += sp.diags_array(np.ones(n, dtype=dtype))
        A = scale * A.tocsr()

        # A has nonnegative entries: its dominant eigenvector is real (Perron
        # Frobenius), so that it is an eigenvector in real arithmetic as well
        r_vals, r_vecs = np.linalg.eig(A.toarray().astype(np.complex128))
        eigenvector = _as_dtype(r_vecs[:, np.argmax(np.abs(r_vals))], dtype)
        eigenvector /= norm(eigenvector)

        ## When
        _, _, n_iter_random = arnoldi_decompose(
            A, *_arnoldi_arrays(rand_normalized_vector(n, dtype), m)
        )
        V, H, n_iter_eigenvector = arnoldi_decompose(
            A, *_arnoldi_arrays(eigenvector, m)
        )

        ## Then
        assert n_iter_random == m
        assert n_iter_eigenvector == 1
        # The residual left by the breakdown is discarded, whatever its scale
        np.testing.assert_array_equal(V[:, n_iter_eigenvector], 0)
        assert H[n_iter_eigenvector, n_iter_eigenvector - 1] == 0
        assert_invariants(A, V, H, n_iter_eigenvector)

    @pytest.mark.parametrize("dtype", ALL_DTYPES)
    def test_restart_on_breakdown_whole_space(self, dtype):
        ## Given
        n = 5
        _, atol = tolerances(dtype)

        A = np.diag(np.arange(1, n+1)).astype(dtype)

        V, H = _arnoldi_arrays(basis_vector(n, 1, dtype), n)

        ## When
        # Every step breaks down: e_1, then each random vector is replaced
        Vm, Hm, n_iter = arnoldi_decompose(
            A, V, H, atol, restart_on_breakdown=True
        )

        ## Then
        # Once the basis spans the whole space, the residual vector is 0
        assert n_iter == n
        np.testing.assert_array_equal(Vm[:, n], 0)
        assert Hm[n, n-1] == 0
        assert_invariants(A, Vm, Hm, n_iter)


class TestArnoldiDecompositionDtypes:
    """ A gives the dtype of the computation: V and H must have it. """

    def test_unsupported_dtype(self):
        ## Given
        n = m = 4
        A = np.eye(n, dtype=object)
        V = np.zeros((n, m+1))
        H = np.zeros((m+1, m))

        ## When/Then
        with pytest.raises(ValueError, match="Unsupported dtype"):
            arnoldi_decompose(A, V, H)


def _astype(inputs, dtype):
    """ arnoldi_inputs, rounded to the working precision dtype. """
    problem, v0, m = inputs
    return problem.astype(dtype), v0.astype(dtype), m


@pytest.mark.parametrize("dtype", DTYPES)
class TestArnoldiDecompositionProperties:
    @given(
        inputs=arnoldi_inputs(eigenproblems(
            hermitian=st.booleans(), multiplicities=1, cond=st.floats(1, 1e3),
        )),
        restart_on_breakdown=st.booleans(),
    )
    def test_invariants(self, dtype, inputs, restart_on_breakdown):
        self.check_invariants(dtype, inputs, restart_on_breakdown)

    @given(
        inputs=arnoldi_inputs(eigenproblems(
            hermitian=st.booleans(), multiplicities=3, cond=st.floats(1, 1e3),
        )),
        restart_on_breakdown=st.booleans(),
    )
    def test_invariants_with_multiplicity(self, dtype, inputs,
                                          restart_on_breakdown):
        # Repeated eigenvalues make the Krylov space invariant early: this
        # exercises the breakdown paths
        self.check_invariants(dtype, inputs, restart_on_breakdown)

    def check_invariants(self, dtype, inputs, restart_on_breakdown):
        ## Given
        problem, v0, m = _astype(inputs, dtype)
        # A residual discarded on a breakdown is below atol * ||A v_j||
        # <= atol * ||A||: within the tolerance of assert_invariants
        _, atol = tolerances(dtype)

        ## When
        V, H, n_iter = arnoldi_decompose(
            problem.A, *_arnoldi_arrays(v0, m), atol,
            restart_on_breakdown=restart_on_breakdown,
        )

        ## Then
        assert V.dtype == dtype
        assert H.dtype == dtype
        assert 1 <= n_iter <= m
        if restart_on_breakdown:
            assert n_iter == m
        assert_invariants(problem.A, V, H, n_iter)

    @given(inputs=arnoldi_inputs(diagonal_eigenproblems(
        # 1 or 2 distinct eigenvalues, each of multiplicity 1 to 8
        multiplicities=st.lists(st.integers(1, 8), min_size=1, max_size=2),
    )))
    def test_stops_at_krylov_grade(self, dtype, inputs):
        # The Krylov space of a diagonalizable matrix is invariant after at
        # most as many steps as distinct eigenvalues: the decomposition breaks
        # down by then, e.g. after 2 steps for 2 eigenvalues of multiplicity 4.
        #
        # This only holds reliably for few distinct eigenvalues. A is diagonal,
        # so that its eigenvalues are exactly repeated in any precision, but
        # Arnoldi computes the exact decomposition of a nearby A + E,
        # ||E|| ~ eps ||A||, whose repeated eigenvalues are split. The residual
        # at the Krylov grade is that splitting, amplified by a factor growing
        # quickly with the number of distinct eigenvalues. Relative to
        # ||A v_j||, as the breakdown test, it is measured up to 5e-14 for 2
        # distinct eigenvalues in double precision, but already 3.5e-5 in
        # single precision: hence the default invariant tolerance sqrt(eps)
        # (1.5e-8, 3.4e-4), instead of the atol of the other tests.

        ## Given
        problem, v0, m = _astype(inputs, dtype)

        ## When
        _, _, n_iter = arnoldi_decompose(problem.A, *_arnoldi_arrays(v0, m))

        ## Then
        assert n_iter <= problem.n_distinct

    @given(inputs=arnoldi_inputs(eigenproblems(
        hermitian=True, multiplicities=3,
    )))
    def test_hermitian_is_tridiagonal(self, dtype, inputs):
        # For a Hermitian A, H_m = V_m^H A V_m is Hermitian, hence tridiagonal:
        # Arnoldi is Lanczos

        ## Given
        problem, v0, m = _astype(inputs, dtype)
        rtol, atol = tolerances(dtype)

        ## When
        _, H, n_iter = arnoldi_decompose(
            problem.A, *_arnoldi_arrays(v0, m), atol
        )

        ## Then
        H_m = H[:n_iter, :n_iter]
        np.testing.assert_allclose(
            H_m, H_m.conj().T, rtol=rtol, atol=atol * norm(problem.A)
        )

    @given(
        inputs=arnoldi_inputs(eigenproblems(
            hermitian=st.booleans(), multiplicities=3, cond=st.floats(1, 1e3),
        )),
        exponent=st.integers(-20, 20),
    )
    def test_scaling(self, dtype, inputs, exponent):
        # Arnoldi of alpha * A is (V, alpha * H): the breakdown test is
        # relative, so that it does not depend on the scaling of A. Powers of
        # 2 make the scaling exact, so that both decompositions take the same
        # breakdown decisions.
        # On a breakdown, the last column of V is the residual, not
        # normalized, which is scaled by alpha: only the basis V_m is compared.

        ## Given
        problem, v0, m = _astype(inputs, dtype)
        alpha = 2.0 ** exponent
        rtol, atol = tolerances(dtype)

        ## When
        V, H, n_iter = arnoldi_decompose(
            problem.A, *_arnoldi_arrays(v0, m), atol
        )
        V_s, H_s, n_iter_s = arnoldi_decompose(
            alpha * problem.A, *_arnoldi_arrays(v0, m), atol
        )

        ## Then
        assert n_iter_s == n_iter
        np.testing.assert_allclose(
            V_s[:, :n_iter], V[:, :n_iter], rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            H_s, alpha * H, rtol=rtol, atol=alpha * atol * norm(problem.A)
        )


class TestEigenValues:
    @pytest.mark.parametrize(
        "m,d", [(5, 0), (10, 1), (15, 2), (20, 3), (25, 5), (30, 7)]
    )
    @pytest.mark.flaky(reruns=MAX_RETRIES_SHORT)
    def test_mark10(self, m, d):
        # For the numerical value, see table 6.1 of Numerical Methods for Large
        # Eigenvalue Problems, 2nd edition.

        ## Given
        dtype = np.complex128
        A = mark(10).astype(dtype)
        n = A.shape[0]
        k = 2

        ## When
        V, H = _arnoldi_arrays(rand_normalized_vector(n, dtype), m)
        V, H, _ = arnoldi_decompose(A, V, H)

        ritz = RitzDecomposition.from_v_and_h(V, H, k)

        val = ritz.values[0]
        vec = ritz.vectors[:, 0]

        ## Then
        residual = norm(A @ vec - val * vec)
        assert residual <= 2 * 10**(-d)


class TestRitzDecomposition:
    def compute_ritz(self, A, m, k, sort_function=None):
        n = A.shape[0]
        dtype = np.complex128

        V, H = _arnoldi_arrays(rand_normalized_vector(n, dtype), m)

        V, H, _ = arnoldi_decompose(A.astype(dtype), V, H)
        return RitzDecomposition.from_v_and_h(V, H, k, sort_function=sort_function)

    @pytest.mark.parametrize(
        "which, sort_function", [
            ("LM", lambda x: np.argsort(-np.abs(x))),
            ("LR", lambda x: np.argsort(-np.real(x))),
        ]
    )
    @pytest.mark.flaky(reruns=MAX_RETRIES_SHORT)
    def test_simple(self, which, sort_function):
        ## Given
        A = mark(10)
        m = 30
        k = 2
        precision = 3

        r_vecs = sp.linalg.eigs(A, k, which=which)[1]

        ## When
        ritz = self.compute_ritz(A, m, k, sort_function=sort_function)

        ## Then
        rtol, atol = tolerances(ritz.vectors.dtype)
        overlap = np.linalg.norm(ritz.vectors.T @ r_vecs) / np.sqrt(k)
        np.testing.assert_allclose(overlap, 1, rtol=rtol, atol=atol)

        residuals = norm(A @ ritz.vectors - ritz.values * ritz.vectors)
        assert residuals <= 2 * 10**(-precision)

    @pytest.mark.parametrize(
        "A,m", [(mark(10), 20), (laplace(100), 10)]
    )
    def test_residual_computation(self, A, m):
        ## Given
        k = 2

        ## When
        ritz = self.compute_ritz(A, m, k)

        ## Then
        rtol, atol = tolerances(ritz.vectors.dtype)
        residuals = norm(A @ ritz.vectors - ritz.values * ritz.vectors, axis=0)
        np.testing.assert_allclose(ritz.compute_true_residuals(A),
                                   residuals, rtol=rtol, atol=atol)
        np.testing.assert_allclose(ritz.approximate_residuals, residuals,
                                   rtol=rtol, atol=atol)

    def test_max_dim(self):
        # Ensure max_dim is correctly implemented in RitzDecomposition
        ## Given
        dtype = np.complex128
        A = mark(10).astype(dtype)
        n = A.shape[0]
        m = 20
        k = 2
        max_dim = m - 5

        ## When
        V, H = _arnoldi_arrays(rand_normalized_vector(n, dtype), m)
        V, H, _ = arnoldi_decompose(A, V, H)

        inject_noise(V[:, max_dim:])
        inject_noise(H[max_dim+1:,max_dim:])

        broken_ritz = RitzDecomposition.from_v_and_h(V, H, k)
        ritz = RitzDecomposition.from_v_and_h(V, H, k, max_dim=max_dim)

        ## Then
        rtol, atol = tolerances(dtype)
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(broken_ritz.compute_true_residuals(A),
                                       broken_ritz.approximate_residuals,
                                       rtol=rtol, atol=atol)

        np.testing.assert_allclose(ritz.compute_true_residuals(A),
                                   ritz.approximate_residuals, rtol=rtol,
                                   atol=atol)
