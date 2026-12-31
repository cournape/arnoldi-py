import numpy as np
import pytest

from arnoldi._ortho import dgks_gs, dgks_mgs, double_gs

norm = np.linalg.norm

ORTHONORMALIZERS = [dgks_mgs, dgks_gs, double_gs]

# (rtol, atol) per dtype
TOLERANCES = {
    np.dtype(np.complex128): (1e-10, 1e-12),
    np.dtype(np.complex64): (1e-4, 1e-5),
}

DTYPES = [
    np.complex128,
    np.complex64,
]


def random_basis(n, j, dtype, rng):
    Z = rng.standard_normal((n, j)) + 1j * rng.standard_normal((n, j))
    Q, _ = np.linalg.qr(Z)
    return np.asfortranarray(Q.astype(dtype))


def random_vector(n, dtype, rng):
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(dtype)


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

    def test_breakdown_on_zero(self, orthonormalize, dtype):
        ## Given
        rng = np.random.default_rng(0)
        n, j = 50, 10

        V = random_basis(n, j, dtype, rng)
        w = np.zeros(n, dtype=dtype)
        h = np.zeros(j, dtype=dtype)

        ## When
        beta, breakdown = orthonormalize(w, V, h)

        ## Then
        assert breakdown
        assert beta == 0
        np.testing.assert_array_equal(h, 0)

    @pytest.mark.parametrize("seed", range(20))
    def test_in_span(self, orthonormalize, dtype, seed):
        # w in the span of V leaves rounding noise after the first pass. It
        # is either discarded (breakdown), or, when it survives the second
        # pass, kept as a valid new direction: orthogonal to V to working
        # precision. Either way, beta is at the rounding level of ||w||.
        ## Given
        rng = np.random.default_rng(seed)
        n, j = 50, 10
        _, atol = TOLERANCES[np.dtype(dtype)]
        eps = np.finfo(dtype).eps

        V = random_basis(n, j, dtype, rng)
        x = random_vector(j, dtype, rng)
        w = V @ x
        w0 = w.copy()
        h = np.zeros(j, dtype=dtype)

        ## When
        beta, breakdown = orthonormalize(w, V, h)

        ## Then
        assert beta <= n * eps * np.linalg.norm(w0)
        np.testing.assert_allclose(h, x, rtol=0, atol=n * eps * norm(x))
        if not breakdown:
            np.testing.assert_allclose(V.conj().T @ w / beta, 0, atol=atol)

    @pytest.mark.parametrize("scale", [1e-10, 1.0, 1e10])
    def test_small_new_direction(self, orthonormalize, dtype, scale):
        # A genuine new direction is kept, however small relative to w: here
        # 1e3 eps, below any tolerance based breakdown test, e.g. sqrt(eps),
        # but well above the rounding level. Whatever the scale of w.
        ## Given
        rng = np.random.default_rng(0)
        n, j = 50, 10
        _, atol = TOLERANCES[np.dtype(dtype)]
        delta = 1e3 * np.finfo(dtype).eps

        Q = random_basis(n, j + 1, dtype, rng)
        V, u = np.asfortranarray(Q[:, :j]), Q[:, j]
        x = random_vector(j, dtype, rng)
        x /= norm(x)
        w = (scale * (V @ x + delta * u)).astype(dtype)
        h = np.zeros(j, dtype=dtype)

        ## When
        beta, breakdown = orthonormalize(w, V, h)

        ## Then
        assert not breakdown
        np.testing.assert_allclose(beta, scale * delta, rtol=1e-2)
        np.testing.assert_allclose(V.conj().T @ w / beta, 0, atol=atol)
        # w / beta is u, up to a phase
        np.testing.assert_allclose(abs(np.vdot(u, w / beta)), 1, rtol=1e-2)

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
