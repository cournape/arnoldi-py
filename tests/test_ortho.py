import numpy as np
import pytest

from arnoldi._ortho import dgks_gs, dgks_mgs, double_gs

ORTHONORMALIZERS = [dgks_mgs, dgks_gs, double_gs]

# (rtol, atol) per dtype
TOLERANCES = {
    np.dtype(np.complex128): (1e-10, 1e-12),
    np.dtype(np.complex64): (1e-4, 1e-5),
    np.dtype(np.float64): (1e-10, 1e-12),
    np.dtype(np.float32): (1e-4, 1e-5),
}

DTYPES = [
    np.complex128,
    np.complex64,
    np.float64,
    np.float32,
]


def _random(shape, dtype, rng):
    x = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.standard_normal(shape)
    return x.astype(dtype)


def random_basis(n, j, dtype, rng):
    Q, _ = np.linalg.qr(_random((n, j), dtype, rng))
    return np.asfortranarray(Q)


def random_vector(n, dtype, rng):
    return _random(n, dtype, rng)


@pytest.mark.parametrize("orthonormalize", ORTHONORMALIZERS)
@pytest.mark.parametrize("dtype", DTYPES)
class TestOrthonormalizers:
    def test_orthogonal(self, orthonormalize, dtype):
        ## Given
        rng = np.random.default_rng(0)
        n, j = 50, 10
        rtol, atol = TOLERANCES[np.dtype(dtype)]

        V = random_basis(n, j, dtype, rng)
        w = random_vector(n, dtype, rng)
        w0 = w.copy()
        h = np.zeros(j, dtype=dtype)

        ## When
        beta, breakdown = orthonormalize(w, V, h)

        ## Then
        assert not breakdown
        # w is orthogonal to V
        np.testing.assert_allclose(V.conj().T @ w / beta, 0, atol=atol)
        # w0 = V h + w, and beta is the norm of w
        np.testing.assert_allclose(V @ h + w, w0, rtol=rtol, atol=atol)
        np.testing.assert_allclose(beta, np.linalg.norm(w), rtol=rtol)

    def test_breakdown(self, orthonormalize, dtype):
        ## Given
        rng = np.random.default_rng(0)
        n, j = 50, 10
        _, atol = TOLERANCES[np.dtype(dtype)]

        V = random_basis(n, j, dtype, rng)
        # w in the span of V
        w = V @ random_vector(j, dtype, rng)
        h = np.zeros(j, dtype=dtype)

        ## When
        _, breakdown = orthonormalize(w, V, h, atol)

        ## Then
        assert breakdown

    def test_working_precision(self, orthonormalize, dtype):
        # The computation runs in the precision of the inputs: beta has the
        # real dtype matching w
        ## Given
        rng = np.random.default_rng(0)
        n, j = 50, 10

        V = random_basis(n, j, dtype, rng)
        w = random_vector(n, dtype, rng)
        h = np.zeros(j, dtype=dtype)

        ## When
        beta, _ = orthonormalize(w, V, h)

        ## Then
        assert np.asarray(beta).dtype == np.finfo(dtype).dtype
        assert w.dtype == dtype
        assert h.dtype == dtype
