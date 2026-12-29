import numpy as np

# Max retries for short tests
MAX_RETRIES_SHORT = 3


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
