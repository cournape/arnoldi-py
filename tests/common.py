import contextlib

import numpy as np
import scipy.sparse as sp

# Max retries for short tests
MAX_RETRIES_SHORT = 3


@contextlib.contextmanager
def global_random_state_unused():
    """ Fail if the block draws from numpy's global random state, e.g. with
    np.random.randn: SPEC 7, randomness only comes from an explicit rng.
    """
    before = np.random.get_state()
    yield
    after = np.random.get_state()
    # (bit generator name, keys, position, has_gauss, cached_gaussian)
    assert after[0] == before[0]
    np.testing.assert_array_equal(after[1], before[1])
    assert after[2:] == before[2:], "numpy's global random state was used"

# (rtol, atol) per dtype. The atol is also used as the invariant (breakdown)
# tolerance of the decomposition in tests.
TOLERANCES = {
    np.dtype(np.float64): (1e-4, 1e-8),
    np.dtype(np.complex128): (1e-4, 1e-8),
    np.dtype(np.float32): (1e-3, 1e-5),
    np.dtype(np.complex64): (1e-3, 1e-5),
}


def tolerances(dtype):
    """ (rtol, atol) for the given dtype. """
    return TOLERANCES[np.dtype(dtype)]


def basis_vector(n, k, dtype=np.int64):
    """Create the basis vector e_k in R^n, aka e_k is (n,), and with e_k[k-1] =
    1
    """
    ret = np.zeros(n, dtype=dtype)
    ret[k - 1] = 1
    return ret


def _frobenius_norm(A):
    if sp.issparse(A):
        return sp.linalg.norm(A)
    return np.linalg.norm(A)


def assert_invariants(A, V, H, m):
    """Raise an assertion error if Arnoldi decomposition invariants are not
    respected.

    The key Arnoldi invariant are
    1. V should be orthonormal
    2. A * V_m ~ V_m * H_m + h_{m+1,m} v_{m+1}
    3. V_m` * A * V_m ~ H_m, with H_m Hessenberg matrix

    Only V[:, :m+1] and H[:m+1, :m] are checked. The atol of the invariants
    involving A is scaled by ||A||, so that they hold for any scaling of A.

    Reference
    ---------
    See eqs. 6.8 and 6.9 of Numerical Methods for Large Eigenvalue
    Problems, 2nd edition.
    """
    rtol, atol = tolerances(V.dtype)
    atol_A = atol * _frobenius_norm(A)
    e_m = basis_vector(m, m, V.dtype)

    V_m = V[:, :m]
    H_m = H[:m, :m]
    v = V[:, m]
    h = H[m, m-1]

    # H is upper Hessenberg
    np.testing.assert_array_equal(np.tril(H[:m+1, :m], -2), 0)

    # the arnoldi basis V is orthonormal, and v_{m+1} orthogonal to it
    np.testing.assert_allclose(
        V_m.conj().T @ V_m, np.eye(m), rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(V_m.conj().T @ v, 0, rtol=rtol, atol=atol)

    # the arnoldi decomposition invariants are respected
    np.testing.assert_allclose(
        A @ V_m,
        V_m @ H_m + h * np.outer(v, e_m),
        rtol=rtol,
        atol=atol_A,
    )

    np.testing.assert_allclose(
        V_m.conj().T @ A @ V_m, H_m, rtol=rtol, atol=atol_A
    )


def random_unitary_matrix(eigenvalues, rng=None):
    """ Create a dense normal matrix A = U D U^H with a known spectrum.

    U is a random unitary matrix, and D the diagonal matrix
    of eigenvalues.

    Parameters
    ----------
    eigenvalues : int or array-like
        If an int n, the dimension of the matrix: n complex eigenvalues are
        drawn from a standard complex normal distribution. Otherwise, the
        eigenvalues of the matrix.
    rng : None, int or np.random.Generator
        Seed or generator, as accepted by np.random.default_rng.

    Returns
    -------
    A : ndarray of shape (n, n), dtype complex128
    """
    rng = np.random.default_rng(rng)

    if isinstance(eigenvalues, (int, np.integer)):
        n = int(eigenvalues)
        eigenvalues = (
            rng.standard_normal(n) + 1j * rng.standard_normal(n)
        ) / np.sqrt(2)
    else:
        eigenvalues = np.asarray(eigenvalues, dtype=np.complex128)
        if eigenvalues.ndim != 1:
            raise ValueError("eigenvalues must be an int or a 1d array-like")
        n = eigenvalues.shape[0]

    # Complex (not real) U: a real orthogonal U would make A complex symmetric
    Z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    U, _ = np.linalg.qr(Z)

    return (U * eigenvalues) @ U.conj().T
